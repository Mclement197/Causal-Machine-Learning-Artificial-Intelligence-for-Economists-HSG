"""Dispatch independent stages and record their inputs, splits and artifacts."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter
from uuid import uuid4
import warnings

from .config import DEFAULT, ROOT, STAGES, load_config, require
from .files import write_json
from exercises.almp_fingerprint import csv_sha256


MODULES = {"prediction": "exam.prediction", "ate": "exam.ate", "simulation": "exam.simulation",
           "cate": "exercises.lecture04.solve", "policy": "exercises.lecture05.solve"}
PACKAGES = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "scikit-learn": "sklearn",
            "doubleml": "doubleml", "mcf": "mcf", "statsmodels": "statsmodels", "matplotlib": "matplotlib",
            "joblib": "joblib", "threadpoolctl": "threadpoolctl", "polars": "polars", "ipykernel": "ipykernel",
            "jinja2": "jinja2", "numba": "numba"}


def environment():
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=platform.python_version(), executable=sys.executable, platform=platform.platform(),
                packages=packages)


def check():
    info = environment()
    expected = (ROOT / ".python-version").read_text().strip()
    require(platform.python_version().startswith(expected+"."), f"Expected Python {expected}; run uv sync --locked")
    require(Path(sys.prefix).resolve() == (ROOT / ".venv").resolve(), "Use the project interpreter: uv run python pipeline.py check")
    for name, mod in PACKAGES.items():
        try:
            importlib.import_module(mod)
        except ImportError as exc:
            raise ValueError(f"Cannot import {name}: {exc}. Run uv sync --locked") from exc
    import ipykernel.kernelspec
    uv = shutil.which("uv")
    require(uv, "Install uv and run uv sync --locked")
    for command in ([uv, "lock", "--check"], [uv, "pip", "check", "--python", sys.executable]):
        subprocess.run(command, cwd=ROOT, check=True)
    info.update(kernel_argv=ipykernel.kernelspec.get_kernel_dict()["argv"], xelatex=shutil.which("xelatex"))
    return info


def code_state():
    digest = hashlib.sha256()
    paths = [ROOT/s for s in ("pipeline.py", "main.py", "pyproject.toml", "uv.lock", ".python-version")]
    for directory in ("exam", "exercises", "presentation/build"):
        paths.extend((ROOT/directory).rglob("*.py"))
    for p in sorted(paths):
        digest.update(p.relative_to(ROOT).as_posix().encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n"))
    git = shutil.which("git")
    def read_git(*args):
        if git:
            r = subprocess.run([git, *args], cwd=ROOT, capture_output=True, text=True)
            if r.returncode == 0:
                return r.stdout.strip()
        return None
    return dict(revision=read_git("rev-parse", "HEAD"), git_status=read_git("status", "--porcelain"),
                source_sha256=digest.hexdigest())


def preflight(c, mode, frame, stages):
    """Validate the actual analysis cohort and split feasibility before fitting any stage."""
    import numpy as np
    from .data import actions, code_values, group_counts, mcf_features, outcome
    if "seco" in stages:
        from .seco import partition
        partition(c, frame)
    if "prediction" in stages:
        from .prediction import split
        for task, target, _ in c.prediction.tasks():
            split(outcome(frame, c.outcomes[target]).to_numpy(), task == "classification", c.prediction, c.seed)
    if "ate" in stages:
        from .ate import populations
        for name, part in populations(frame, c):
            group_counts(actions(part, c.treatment).ne(0).astype(int), [0, 1], 2 * mode.folds, f"IRM {name}")
    if "cate" in stages:
        from sklearn.model_selection import train_test_split
        f = c.cate
        d = actions(frame, c.treatment).ne(0).astype(int)
        train, test = train_test_split(np.arange(len(d)), stratify=d, test_size=f.test_share, random_state=f.seed)
        group_counts(d.iloc[train], [0, 1], 4*f.min_treated_leaf, "MCF train")
        group_counts(d.iloc[test], [0, 1], 2, "MCF evaluation")
        mcf_features(frame, c.controls("cate"), c.features.categorical, train, c.data.id)
        require(not set(f.outcomes + ["binary_treatment"]) & set(c.controls("cate") + [c.data.id])
                and "binary_treatment" not in f.outcomes, "MCF outcome/ID/feature name collision")
        for k in f.groups:
            require(2 <= frame[k].nunique() <= 30, f"Use a discrete MCF subgroup (2–30 levels): {k}")
            require(set(frame[k].iloc[test]) == set(frame[k].iloc[train]), f"MCF subgroup levels differ across split: {k}")
        for q in c.questions.values():
            if q.estimand == "pooled_binary_gate":
                require(code_values(frame.iloc[test][q.feature], [q.level]).eq(q.level).any(),
                        f"Missing requested GATE level: {q.feature}={q.level}")
    if "policy" in stages:
        from exercises.lecture05.scores import partition
        a = actions(frame, c.treatment).to_numpy()
        first, train, test = partition(a, c.policy)
        for ids in (first, train, test):
            group_counts(a[ids], range(len(c.treatment.arms)), 2, "policy split")
        features = list(dict.fromkeys(sum(c.policy.feature_sets.values(), [])))
        mcf_features(frame.iloc[np.r_[train, test]], features, c.features.categorical, np.arange(len(train)), c.data.id)
        strata = frame[c.policy.support_by]
        require(set(strata) <= set(strata.iloc[first[a[first] == 0]]), "Control lacks nuisance-sample support in a stratum")


def comparison(path, c, frame, manifest):
    """Only attach DML results with an auditable source cohort and common target definitions."""
    import pandas as pd
    from .data import actions, code_values
    old = json.loads((path/"manifest.json").read_text("utf-8"))
    require(old["status"] == "complete" and old["stages"].get("ate", {}).get("status") == "complete",
            "DML comparison needs a completed ATE run")
    for key in ("input_sha256", "cohort_sha256"):
        require(old[key] == manifest[key], f"Incompatible DML comparison: {key}")
    config = old["config"]
    require(config["data"]["id"] == c.data.id and config["data"]["adapter"] == c.data.adapter
            and config["treatment"] == asdict(c.treatment), "Incompatible DML ID, adapter or treatment comparison")
    a = config["ate"]
    require(not a["groups"] or a["group_by"] in c.cate.groups, "DML subgroups must be configured forest subgroups")
    estimates = path/"ate"/"estimates.csv"
    require(csv_sha256(estimates) == old["stages"]["ate"]["estimates_sha256"], "DML estimates changed since fitting")
    table = pd.read_csv(estimates, dtype={"group": str}, keep_default_na=False)
    for target in c.cate.outcomes:
        require(target in a["outcomes"] and config["outcomes"][target] == asdict(c.outcomes[target]),
                f"Incompatible DML outcome/units: {target}")
    table = table[table.outcome.isin(c.cate.outcomes)].copy()
    group_by = a["group_by"]
    table["group_variable"] = group_by
    table.loc[table.group == "All", "group_variable"] = ""
    table["group_level"] = table.group.map(a["groups"]).fillna("")
    for group, rows in table.groupby("group"):
        part = frame if group == "All" else frame[code_values(frame[group_by], a["groups"].values()) == a["groups"][group]]
        treated = actions(part, c.treatment).ne(0).sum()
        require((rows.n == len(part)).all() and (rows.treated == treated).all(), f"Incompatible DML population: {group}")
    return table


def run_stage(config=DEFAULT, stage="all", mode="smoke", *, dml_run=None, jobs=None, trees=None):
    from threadpoolctl import threadpool_limits
    from .data import load_data

    c = load_config(config)
    stages = c.stages if stage == "all" else [stage]
    require(mode in ("smoke", "full") and all(s in STAGES and (s == "simulation" or getattr(c, s)) for s in stages),
            f"Stage/mode not configured: {stage}, {mode}")
    require(dml_run is None or "cate" in stages, "--dml-run requires the cate stage")
    settings = getattr(c, mode)
    if jobs is not None:
        require(jobs >= 1, "jobs must be positive")
        c.jobs = jobs
    if trees is not None:
        require(stage == "cate" and trees >= 1, "--trees overrides the causal forest size")
        settings.cate_trees = trees
    started = datetime.now(timezone.utc)
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{mode}-{stage}-{uuid4().hex[:8]}"
    root = Path(c.data.output)/run_id
    root.mkdir(parents=True)
    print(f"Run: {root}", file=sys.stderr, flush=True)
    path = root/"manifest.json"
    start = perf_counter()
    manifest = dict(run_id=run_id, status="running", started_utc=started.isoformat(), mode=mode, config=asdict(c),
                    config_file=str(Path(config).resolve()),
                    code=code_state(), environment=environment(), input_sha256=None, cohort_sha256=None,
                    stages={}, exclusions={}, warnings=[], files=[])
    write_json(path, manifest)
    frame, audit, bench = None, {}, None
    current = None
    try:
        if set(stages) != {"simulation"}:
            source = Path(c.data.input)
            before = source.stat()
            manifest["input_sha256"] = csv_sha256(source)
            frame, audit = load_data(c, stages)
            after = source.stat()
            require((before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns),
                    "Input changed during validation; start a new run")
            audit["sha256"] = manifest["input_sha256"]
            if settings.sample and len(frame) > settings.sample:
                frame = frame.sample(n=settings.sample, random_state=c.seed).sort_index().reset_index(drop=True)
            digest = hashlib.sha256()
            for identifier in frame[c.data.id]:
                digest.update(json.dumps(identifier, ensure_ascii=True).encode() + b"\n")
            manifest["cohort_sha256"] = digest.hexdigest()
            manifest["exclusions"] = dict(exact_duplicates=audit["exact_duplicates_removed"],
                                          mode_subsample=audit["unique_people"]-len(frame))
            audit["analysis_n"] = len(frame)
            write_json(root/"audit.json", audit)
            preflight(c, settings, frame, stages)
            if dml_run is not None:
                bench = comparison(Path(dml_run), c, frame, manifest)
                manifest["dml_comparison_run"] = str(Path(dml_run).resolve())
        os.environ.setdefault("MPLBACKEND", "Agg")
        for s in stages:
            out = root/s
            out.mkdir()
            current = manifest["stages"][s] = {"status": "running"}
            write_json(path, manifest)
            tick = perf_counter()
            print(f"{s} ({mode})", file=sys.stderr, flush=True)
            with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
                warnings.simplefilter("once")
                try:
                    details = importlib.import_module(MODULES[s]).run(c, settings, frame, out, audit)
                finally:
                    manifest["warnings"].extend(sorted({f"{s}: {w.category.__name__}: {w.message}" for w in caught}))
                    current["seconds"] = round(perf_counter()-tick, 3)
            if s == "cate" and bench is not None:
                report = json.loads((out/"results.json").read_text("utf-8"))
                gates = {(r["outcome"], r["feature"], str(r["level"])): r for r in report["gates"]}
                attached = []
                for row in bench.to_dict("records"):
                    if row["group"] != "All":
                        key = row["outcome"], row["group_variable"], row["group_level"]
                        require(key in gates, f"No corresponding supported forest subgroup for DML {key}")
                        row = dict(row, dml_group=row["group"], group=gates[key]["label"])
                    attached.append(row)
                bench.to_csv(out/"dml-comparison.csv", index=False)
                report["lecture3"] = attached
                write_json(out/"results.json", report)
            current.update(details)
            if "split_file" in current:
                current["split_sha256"] = csv_sha256(out/current["split_file"])
            if (out/"estimates.csv").exists():
                current["estimates_sha256"] = csv_sha256(out/"estimates.csv")
            current["status"] = "complete"
            current = None
        manifest["status"] = "complete"
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        if current:
            current["status"] = "failed"
        raise
    finally:
        manifest["seconds"] = round(perf_counter()-start, 3)
        manifest["files"] = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        write_json(path, manifest)
    return root
