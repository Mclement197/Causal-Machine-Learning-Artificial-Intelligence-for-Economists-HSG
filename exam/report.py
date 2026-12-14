"""Fit-free reporting for a single, explicitly identified assessment run."""

from dataclasses import asdict
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from .checkpoints import now
from . import ate_report
from .config import require
from .files import file_hash, fingerprint, read_json, write_json, write_text


def one(records, **match):
    rows = [r for r in records if all(str(r[k]) == str(v) for k, v in match.items())]
    require(len(rows) == 1, f"Expected one saved result for {match}; found {len(rows)}")
    return rows[0]


def evidence(q, c, paths):
    """Read *only* the sealed dependencies of this question. No estimator imports."""
    import pandas as pd
    src = paths["result"]
    def csv(name, directory=src, **kwargs):
        return pd.read_csv(directory/name, float_precision="round_trip", **kwargs)
    tables = {}
    units = c.outcomes[q.outcome].units if q.outcome else "simulated outcome units"
    lo = hi = None
    if q.stage == "simulation":
        df = csv("simulation.csv")
        row = one(df.to_dict("records"), selection=q.selection, power=q.power, model=q.method)
        value, lo, hi = (row[k] for k in ("estimate", "lo", "hi"))
        population, n = "simulated fit sample", row["train_n"]
        method = f"OLS ({q.method}); selection={q.selection}, outcome power={q.power}, seed={c.seed}"
        metric = "Treatment coefficient"
        splits = dict(fit=row["train_n"], test=row["test_n"])
        checks = {k: row[k] for k in ("true_effect", "train_rmse", "test_rmse")}
        limitation = "Known simulated effect; design-specific, not an empirical programme effect."
        tables["designs"] = df
    elif q.stage == "prediction":
        task = next(t for t, target, models in c.prediction.tasks() if target == q.outcome and q.method in models)
        row = read_json(src/f"{task}-{q.method}-metrics.json")
        one([row], model=q.method, outcome=q.outcome, task=task)
        metric = "Brier score" if task == "classification" else "RMSE"
        value = row["brier" if task == "classification" else "rmse"]
        if task == "classification":
            units = "squared probability error"
        population, n = f"held-out {task} cases", row["n_test"]
        method = f"{q.method}; selected parameters {row['selected_parameters']}; training-fitted preprocessing"
        splits = dict(fit=row["n_fit"], validation=row["n_validation"], test=n)
        checks = {k: row[k] for k in ("validation_loss", "threshold", "roc_auc", "accuracy", "tn", "fp",
                                      "fn", "tp", "mae", "r2", "undefined") if k in row}
        limitation = "Held-out predictive performance; no sampling interval estimated. No causal interpretation."
        tables["metrics"] = csv("metrics.csv")
        tables["validation"] = pd.DataFrame(read_json(src/"validation.json"))
    elif q.stage == "ate":
        return ate_report.evidence(q, c, paths)
    elif q.stage == "cate":
        r = read_json(paths["core"]/"core.json")
        audit = r["audit"]
        row = one(r["ate"], outcome=q.outcome)
        population = "supported evaluation cohort"
        metric = f"Forest ATE: {row['comparison']}"
        gates = [g for g in r["gates"] if g["outcome"] == q.outcome]
        if q.estimand == "pooled_binary_gate":
            row = one(gates, feature=q.feature, level=q.level)
            population += f", {q.feature}={row['label']}"
            metric = f"GATE: {c.treatment.comparison}"
        value, lo, hi, n = (row[k] for k in ("estimate", "lo", "hi", "n"))
        splits = {k: audit[k] for k in ("train_n", "evaluation_n", "support_n", "forest_fit_n")}
        checks = {k: audit[k] for k in ("removed_evaluation", "training_off_support", "minimum_propensity",
                                        "propensity_quantiles")}
        method = f"Modified causal forest, {audit['trees']} trees; split outcome {c.cate.outcomes[0]}"
        limitation = "Evaluation population after overlap restriction; group effects are not realised individual effects."
        tables.update(average=pd.DataFrame([one(r["ate"], outcome=q.outcome)]), groups=pd.DataFrame(gates))
        if q.estimand == "iate_distribution":
            post = read_json(src/"results.json")
            dist = post["iates"][q.outcome]
            metric, value, lo, hi = "Mean estimated individual effect", dist["mean"], None, None
            tables.update(quantiles=pd.DataFrame(dist["quantiles"]), clusters=pd.json_normalize(post["clusters"]))
            checks.update(negative_share=dist["negative_share"], cluster_fit_n=post["audit"].get("cluster_fit_n"),
                          cluster_skip=post["audit"].get("cluster_skip"))
            limitation += " Descriptive distribution; no interval for this mean."
    else:
        r = read_json(src/"results.json")
        meta = r["meta"]
        row = one(r["contrasts"], a=q.rule, b=q.benchmark)
        rule = one(r["policies"]+r["support_refits"], id=q.rule)
        fixed = one(r["baselines"], id=q.benchmark)
        value, lo, hi = (row[k] for k in ("diff", "lo", "hi"))
        n, population = rule["test"]["n"], "policy test cohort"
        metric = f"Paired difference: {q.rule} minus {q.benchmark}"
        method = f"Doubly robust policy value; depth {rule['depth']}, features {meta['feature_sets'][rule['set']]}"
        splits = {k: meta[k] for k in ("n_nuisance", "n_train", "n_test")}
        checks = dict(unsupported=rule["test"]["unsupported_action_count"], support_by=c.policy.support_by,
                      best_fixed_train=meta["best_fixed_train"], policy_value=rule["test"]["value"],
                      benchmark_value=fixed["test"]["value"], propensity_floor=meta["propensity_floor"],
                      holdout_outcome_rmse=r["diagnostics"]["test"]["observed_outcome_rmse"])
        limitation = "Pointwise paired 95% holdout CI conditional on training; empirical support is not eligibility."
        if meta["direction"] == "minimize":
            limitation += " The objective is minimised: a negative difference favours the candidate rule."
        tables.update(contrast=pd.DataFrame([row]), values=pd.DataFrame(
            [dict(rule=v["id"], **v["test"]) for v in [fixed, rule]]))
    require(math.isfinite(value) and n > 0 and (lo is None and hi is None or
            math.isfinite(lo) and math.isfinite(hi) and lo <= value <= hi), "Invalid saved estimate or interval")
    pp = q.stage in ("ate", "cate", "policy") and c.outcomes[q.outcome].kind == "indicator"
    result = dict(metric=metric, estimate=value, lo=lo, hi=hi, units=units, population=population, n=n,
                  method=method, splits=splits, diagnostics=checks, limitation=limitation,
                  display_multiplier=100 if pp else 1, display_units="percentage points" if pp else units)
    return result, tables


def render_question(store, c, key):
    """Publish a new immutable export directory only after all its files exist."""
    import pandas as pd
    from . import export
    export.matplotlib.use("Agg")
    m, root, q = store.m, store.root, c.questions[key]
    state = m["questions"][key]
    paths = {name: store.verify(task) for name, task in state["sources"].items()}
    receipts = {task: m["tasks"][task]["signature"] for task in state["sources"].values()}
    version = fingerprint([file_hash(__file__), file_hash(export.__file__), file_hash(ate_report.__file__),
                           asdict(q), receipts])
    old = state.get("export", {})
    if old.get("version") == version and valid_export(root, old):
        return
    dest = root/"exports"/key/uuid4().hex[:12]
    dest.mkdir(parents=True)
    if q.stage == "seco":
        from shutil import copyfile
        src = paths["result"]
        if q.estimand == "allocation":
            src = src/"q08"
        result = read_json(src/"metric.json")
        require(all(isinstance(result.get(k), str) and result[k].strip()
                    for k in ("point","units","metric","population","interval")), "Missing display fields")
        result["summary"] = (src/"summary.md").read_text("utf-8")
        for p in src.iterdir():
            if p.is_file() and p.suffix in (".csv",".png",".pdf"):
                copyfile(p, dest/p.name)
        extras = {"q04":"earnings","q05":"iate","q08":"subgroups"}
        for name in ["evidence"] + ([extras[key]] if key in extras else []):
            require(all((dest/f"{name}.{ext}").is_file() for ext in ("pdf","png")), "Missing SECO figure")
        tables = {}
    else:
        result, tables = evidence(q, c, paths)
    result.update(question=key, selector=asdict(q), run_id=m["run_id"], kind=m["kind"], mode=m["mode"],
                  input_sha256=m["input_sha256"], analysis_identity=m["analysis_identity"], receipts=receipts)
    write_json(dest/"values.json", result)
    for name, df in tables.items():
        df.to_csv(dest/f"{name}.csv", index=False)
    scale = result.get("display_multiplier", 1)
    title = f"{key} · {q.outcome or 'simulation'} · {m['kind']}"
    if q.stage == "seco":
        pass  # Figures already sealed alongside their source tables.
    elif q.stage == "ate":
        export.ate_figure(result, tables, dest)
    elif result["lo"] is not None:
        if q.estimand == "pooled_binary_gate":
            rows = tables["groups"].loc[lambda d: d.feature == q.feature].copy()
            labels = rows.label
        else:
            rows = pd.DataFrame([result])
            labels = [q.method or q.rule or "forest"]
        rows[["lo", "hi", "estimate"]] *= scale
        export.intervals(rows, labels, title, result["display_units"], dest, "evidence")
    else:
        from matplotlib import pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 3))
        if "quantiles" in tables:
            curve = tables["quantiles"]
            ax.plot(100*curve.p, scale*curve.value, color="#23786d")
            ax.set(xlabel="Percentile", ylabel=result["display_units"])
        else:
            ax.barh([q.method], [result["estimate"]], color="#23786d")
            ax.set_xlabel(result["metric"]+" · "+result["display_units"])
        ax.set_title(title)
        export.save(fig, dest, "evidence")
    files = {p.name: file_hash(p) for p in dest.iterdir()}
    state["export"] = dict(directory=dest.relative_to(root).as_posix(), files=files, version=version)
    print(f"Exported {key}: {dest}", flush=True)


def valid_export(root, entry):
    if not entry or not isinstance(entry.get("directory"), str) or not isinstance(entry.get("files"), dict):
        return False
    directory = (root/entry["directory"]).resolve()
    return (directory.is_relative_to((root/"exports").resolve()) and
            {"values.json", "evidence.pdf", "evidence.png"} <= entry["files"].keys() and
            all(Path(f).name == f and (f.endswith(".csv") or f == "values.json" or
                (Path(f).stem in ("evidence","earnings","iate","subgroups") and Path(f).suffix in (".pdf",".png")))
                and (directory/f).is_file() and file_hash(directory/f) == digest for f, digest in entry["files"].items()))


def display(value):
    if isinstance(value, float):
        return f"{value:,.4g}"
    if isinstance(value, dict):
        return "; ".join(f"{k}: {display(v)}" for k, v in value.items())
    return "not estimated" if value is None else str(value)


def milestone_files(key):
    if key.startswith("policy/rule/"):
        return ["evaluation.json"]
    if key == "policy/scores":
        return ["score-diagnostics.json"]
    if key == "cate/core":
        return ["estimates.csv", "gates.csv"]
    if key.startswith("ate/propensity/"):
        return ["overlap.csv"]
    if key.startswith("ate/effect/"):
        return ["estimate.json"]
    return []


def publish_bundle(staged, destination):
    """A Windows reader can briefly block replacement of the progress ZIP."""
    for delay in (0, .05, .1, .2, .4, .8, 1, 1):
        if delay:
            sleep(delay)
        try:
            staged.replace(destination)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (None, 5, 32, 33):
                raise
            if not delay:
                print(f"Retrying locked bundle: {destination}", flush=True)
    # Preserve the previous snapshot. Never truncate it or claim a new receipt.
    raise PermissionError(f'Cannot replace {destination}. Close any open ZIP and run '
                          f'uv run pipeline.py export --run-dir "{destination.parent}" --partial')


def report(root, m, *, bundle=False):
    cfg = m["config"]
    data_id = m["input_sha256"] or ("seeded simulation" if cfg["stages"] == ["simulation"] else "unverified")
    lines = [f"# Results · {cfg['assessment']['name']}", "",
             f"**{m['kind'].upper()} / {m['mode']}** · `{m['run_id']}` · **{m['status']}**", "",
             f"Started {m['started_utc']} · updated {m['updated_utc']}.",
             f"Required analyses complete: **{m.get('required_complete', False)}**. "
             f"Execution: {m.get('stop_reason', 'in progress')}.",
             f"Results deadline: {m['timing']['results_deadline'] or 'none (rehearsal)'}.",
             f"Main target: {m['timing']['main_target'] or 'none'}; required results first ready: "
             f"{m.get('main_results_utc') or 'pending'}.",
             f"Configuration: `{m['config_file']}` · analysis identity `{m['analysis_identity']}`.",
             f"Data: `{cfg['data']['input']}` · SHA-256 `{data_id}`.",
             f"Full model settings: `{cfg['full']}`; seed {cfg['seed']}, maximum {cfg['jobs']} worker(s)."]
    if m.get("audit"):
        audit = m["audit"]
        lines += [f"Rows: {audit['source_rows']:,}; analysis cohort: {audit['analysis_n']:,}; exact duplicates "
                  f"removed: {audit['exact_duplicates_removed']:,}. Missing used features: {audit['missing_used_features']}.",
                  f"Cohort ID digest: `{m['cohort_sha256']}`."]
    if m.get("error"):
        lines += ["", f"Execution error: {m['error']}"]
    if m.get("compute_stopped_utc"):
        lines += [f"Computation stopped {m['compute_stopped_utc']}; configured cutoff: "
                  f"{m['timing']['compute_cutoff'] or 'none'}."]
    if m["timing"]["results_deadline"] and now() > m["timing"]["results_deadline"]:
        lines += ["", "**Late report:** this snapshot was prepared after the original handoff deadline."]
    files = []
    if cfg["stages"] == ["seco"]:
        lines += ["", "## SECO decision", "",
                  "Do active labour market programmes improve employment or earnings, who benefits, "
                  "and how should caseworkers choose among all five options? Compare expected outcomes "
                  "with observed training assignments and assess transfer to Switzerland.",
                  "", "The primary endpoint is employment in Q4 19X9. The six outcome definitions are"]
        lines += ["- "+spec["units"]+" from "+spec["columns"][0] for spec in cfg["outcomes"].values()]
    for key, q in cfg["questions"].items():
        s = m["questions"][key]
        lines += ["", f"## {key} · {q['text']}", "",
                  f"**{'Required' if q['required'] else 'Optional'} · {s['status']}** · `{q['estimand']}`"]
        selected = {k: q[k] for k in ("method", "feature", "level", "rule", "benchmark") if q[k]}
        if q["stage"] == "ate":
            selected["population"] = " minus ".join(q["groups"]) if q.get("groups") else q["population"]
            if q["estimand"] == "ate_sensitivity":
                selected["methods"] = ", ".join(cfg["ate"]["methods"])
        if selected:
            lines.append("Selected specification: "+display(selected)+".")
        if q["outcome"]:
            spec = cfg["outcomes"][q["outcome"]]
            lines += [f"Outcome: **{q['outcome']}** ({spec['units']}); {spec['kind']} from "
                      + ", ".join(f"`{v}`" for v in spec["columns"])
                      + (f"; event `{spec['event']}`, allowed codes {spec['codes']}." if spec["codes"] else ".")]
        if q["stage"] in ("ate", "cate", "policy"):
            t = cfg["treatment"]
            comparison = (q["rule"]+" vs "+q["benchmark"] if q["stage"] == "policy"
                          else " + ".join(t["treated"])+" vs "+t["control"])
            lines += [f"Comparison: {comparison}; action mapping `{t['actions']}`."]
        if s.get("error"):
            lines += ["", s["error"]]
        if s["status"] != "complete" or not s.get("export"):
            lines += ["", "No validated reportable result for this question."]
            continue
        entry = s["export"]
        require(valid_export(root, entry), f"{key}: damaged report artifacts")
        directory = entry["directory"]
        r = read_json(root/directory/"values.json")
        require(all(r[k] == m[k] for k in ("run_id", "analysis_identity", "input_sha256", "kind", "mode")) and
                r["question"] == key and r["selector"] == q and
                r["receipts"] == {t: m["tasks"][t]["signature"] for t in s["sources"].values()},
                f"{key}: report source mismatch")
        if q["stage"] == "seco":
            lines += ["", r["summary"], "",
                      " · ".join(f"[{f}]({directory}/{f})" for f in sorted(entry["files"]))]
            files += [directory+"/"+f for f in entry["files"]]
            continue
        scale = r["display_multiplier"] if q["stage"] == "ate" else 1
        amount = f"{display(scale*r['estimate'])} {r['display_units'] if scale == 100 else r['units']}"
        if r["lo"] is not None:
            amount += f" (95% CI {display(scale*r['lo'])} to {display(scale*r['hi'])})"
        diagnostics = r["diagnostics"].copy()
        if diagnostics.get("p_value") is not None and diagnostics["p_value"] < .0001:
            diagnostics["p_value"] = "<0.0001"
        lines += ["", f"**{r['metric']}: {amount}.**", "", f"Method: {r['method']}.",
                  f"Population: {r['population']} (n={r['n']:,}); {display(r['splits'])}.",
                  f"Diagnostics: {display(diagnostics)}.", r["limitation"], ""]
        if q["stage"] == "ate":
            lines += ate_report.details(r, root/directory, cfg)
        lines += [" · ".join(f"[{f}]({directory}/{f})" for f in sorted(entry["files"]))]
        files += [directory+"/"+f for f in entry["files"]]
    supplements = [
        ("mcf","Additional heterogeneity analysis",{"differences.csv","gates.csv","iate.csv","ate.csv",
                                                     "gates.pdf","iate.pdf"}),
        ("trees","Additional policy tree comparisons",{"rules.csv","values.csv","shares.csv","paired.csv","by_sex.csv",
                                                       "current.pdf","extended.pdf","exploratory.pdf","frozen.json"})]
    for topic,heading,required in supplements:
        supplement = root/topic/"export.json"
        if cfg["stages"] != ["seco"] or not supplement.is_file():
            continue
        extra = read_json(supplement)
        directory = extra["directory"]
        exported = (root/directory).resolve()
        require(extra["run_id"] == m["run_id"] and extra["analysis_identity"] == m["analysis_identity"]
                and exported.is_relative_to((root/topic/"exports").resolve())
                and required | {"RESULTS.md","source.json","comparison.pdf"} <= extra["files"].keys()
                and all(Path(name).name == name and (exported/name).is_file() and
                        file_hash(exported/name) == h for name,h in extra["files"].items()),
                f"Invalid {topic} supplement source or files")
        lines += ["", "## "+heading, "", (exported/"RESULTS.md").read_text("utf-8"),
                  "", " · ".join(f"[{name}]({directory}/{name})" for name in sorted(extra["files"]))]
        files.extend([directory+"/"+name for name in extra["files"]]+[topic+"/export.json"])
    partials = []
    for key, task in m["tasks"].items():
        if task["status"] != "complete" or task.get("verified_in") != m["attempt"]:
            continue
        for name in milestone_files(key):
            relative = task["directory"]+"/"+name
            path = (root/relative).resolve()
            if (not path.is_relative_to((root/"checkpoints").resolve()) or not path.is_file()
                    or file_hash(path) != task["hashes"].get(name)):
                partials.append(f"- `{key}`: rejected missing or changed {name}")
                continue
            partials.append(f"- `{key}`: [{name}]({relative})")
            files.append(relative)
    if partials:
        lines += ["", "## Saved intermediate evidence", "",
                  "These checkpoints can be used even when a later question or supported refit is unfinished.", *partials]
    if m.get("warnings"):
        lines += ["", "## Recorded warnings", "", *("- "+w for w in m["warnings"])]
    if m.get("tasks"):
        lines += ["", "## Computation", "", "| Task | Status | Seconds |", "|---|---|---:|"]
        lines += [f"| `{k}` | {v['status']} | {display(v.get('seconds'))} |" for k, v in m["tasks"].items()]
    write_text(root/"RESULTS.md", "\n".join(lines)+"\n")
    if bundle:
        meta = {k: m[k] for k in ("run_id", "kind", "mode", "status", "started_utc", "updated_utc", "timing",
                                  "analysis_identity", "analysis_code", "input_sha256", "cohort_sha256", "required_complete",
                                  "config", "environment", "code", "questions", "stop_reason")}
        meta["audit"] = m.get("audit")
        meta["main_results_utc"] = m.get("main_results_utc")
        meta["tasks"] = {key: {k: task[k] for k in ("status", "signature", "dependencies", "seconds", "error") if k in task}
                         for key, task in m["tasks"].items()}
        meta["bundle_created_utc"] = now()
        write_json(root/"source.json", meta)
        with NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
                for name in ["RESULTS.md", "source.json", *files]:
                    archive.write(root/name, name)
            publish_bundle(path, root/"presentation_bundle.zip")
            published = now()
            m["bundle"] = dict(published_utc=published, attempt=m["attempt"], status=m["status"],
                               required_complete=m["required_complete"])
            if m["required_complete"]:
                m.setdefault("first_required_bundle_utc", published)
            write_json(root/"manifest.json", m)
        finally:
            path.unlink(missing_ok=True)


def bind_deck(root, m, deck):
    # The binding changes first. Old per-run figures can never satisfy a new ID.
    write_json(deck/"generated"/"selected.json", dict(run_id=m["run_id"], directory=str(root), kind=m["kind"],
               mode=m["mode"], analysis_identity=m["analysis_identity"], questions=m["config"]["questions"],
               input_sha256=m["input_sha256"]))
    publish_deck(root, m, deck)


def publish_deck(root, m, deck):
    from shutil import copyfile
    selected = deck/"generated"/"selected.json"
    if not selected.is_file() or read_json(selected)["run_id"] != m["run_id"]:
        return
    base = selected.parent/m["run_id"]
    items = {}
    for key, s in m["questions"].items():
        if s["status"] != "complete" or not s.get("export"):
            continue
        entry = s["export"]
        src = root/entry["directory"]
        # Immutable per-export folder; switch the small index only after copies finish.
        dest = base/key/src.name
        dest.mkdir(parents=True, exist_ok=True)
        imports = ["values.json", *(f for f in entry["files"] if f.endswith(".pdf"))]
        for f in imports:
            if not (dest/f).exists() or file_hash(dest/f) != entry["files"][f]:
                require(file_hash(src/f) == entry["files"][f], f"Damaged source {src/f}")
                copyfile(src/f, dest/f)
        items[key] = dict(directory=dest.relative_to(base).as_posix(), export=entry["directory"],
                          hashes={f: entry["files"][f] for f in imports})
    write_json(base/"index.json", dict(run_id=m["run_id"], analysis_identity=m["analysis_identity"], items=items,
                                       cohort_n=m.get("audit", {}).get("analysis_n")))
