"""Run the configured assignment locally. Only the supervisor owns the deadline."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import threading
from time import monotonic
import traceback
from uuid import uuid4
import warnings

from .checkpoints import Store, now
from .config import EXAM, ROOT, load_config, parse_config, require
from .files import exclusive, fingerprint, read_json, write_json
from .report import bind_deck, milestone_files, publish_deck, render_question, report, valid_export
from .runs import code_state, environment, preflight
from .supervise import supervised
from exercises.almp_fingerprint import csv_sha256

DECK = ROOT/"presentation"/"real-exam"
FORMAT = "assessment-v1"


def analysis_code():
    # Reporting/TeX/CLI wording and dashboard changes are not estimation changes.
    files = [*("exam/"+p+".py" for p in ("config", "data", "files", "runs", "tasks", "checkpoints", "simulation",
                                          "prediction", "ate", "seco", "seco_effects", "seco_policy")),
             "exercises/lecture04/solve.py", "exercises/lecture05/solve.py", "exercises/lecture05/scores.py",
             "exercises/almp_fingerprint.py", "uv.lock", ".python-version", "pyproject.toml"]
    hashes = {f: hashlib.sha256((ROOT/f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in files}
    hashes["cohort_builder"] = inspect.getsource(validate_data)
    return fingerprint(hashes)


def identity(c, env, source, code):
    settings = asdict(c)
    settings.pop("smoke")
    for q in settings["questions"].values():
        q.pop("text")
    return fingerprint([FORMAT, settings, env, source, code])


def select_run(output, signature):
    candidates = []
    for path in output.glob("*/manifest.json"):
        try:
            m = read_json(path)
        except (OSError, ValueError) as exc:
            print(f"Skipping unreadable {path}: {exc}", flush=True)
            continue
        if isinstance(m, dict) and m.get("format") == FORMAT and m.get("analysis_identity") == signature:
            require(m["run_id"] == path.parent.name and m["mode"] == "full", "Inconsistent saved run identity")
            saved = parse_config(m["config"], path.parent)
            require(identity(saved, m["environment"], m["input_sha256"], m["analysis_code"]) == signature
                    and saved.assessment.kind == m["kind"], f"Inconsistent saved configuration: {path}")
            candidates.append((datetime.fromisoformat(m["started_utc"]), path.parent, m))
    if candidates:
        _, root, manifest = max(candidates, key=lambda item: item[:2])
        return root, manifest
    raise ValueError("No compatible assessment run (check data, configuration, analysis code and environment). "
                     "Use uv run pipeline.py to start a new run.")


def update_status(m):
    for stage in m["config"]["stages"]:
        states = [m["questions"][k]["status"] for k, q in m["config"]["questions"].items() if q["stage"] == stage]
        m["stages"][stage] = {"status": "complete" if all(s == "complete" for s in states) else "incomplete"}
    m["required_complete"] = all(m["questions"][key]["status"] == "complete" for key, q in
                                 m["config"]["questions"].items() if q["required"])
    if m["required_complete"] and not m.get("main_results_utc"):
        m["main_results_utc"] = now()


def validate_data(c, m, store):
    if set(c.stages) == {"simulation"}:
        return None, {}
    from .data import load_data
    source = Path(c.data.input)
    before = source.stat()
    frame, audit = load_data(c, c.stages)
    require(csv_sha256(source) == m["input_sha256"] and source.stat().st_mtime_ns == before.st_mtime_ns,
            "Input changed between run selection and preflight")
    preflight(c, c.full, frame, c.stages)
    digest = hashlib.sha256()
    for identifier in frame[c.data.id]:
        digest.update(json.dumps(identifier, ensure_ascii=True).encode()+b"\n")
    cohort = digest.hexdigest()
    require(m["cohort_sha256"] in (None, cohort), "Cohort identity differs from the saved split population")
    audit.update(analysis_n=len(frame), sha256=m["input_sha256"])
    m.update(cohort_sha256=cohort, audit=audit, exclusions={"exact_duplicates": audit["exact_duplicates_removed"],
                                                         "mode_subsample": 0})
    write_json(store.root/"audit.json", audit)
    store.save()
    return frame, audit


def work(root, deck):
    from threadpoolctl import threadpool_limits
    from .tasks import Analysis
    m = read_json(root/"manifest.json")
    c = parse_config(m["config"], root)
    store = Store(root, m)
    def publish(operation):
        try:
            operation()
        except Exception as exc:
            text = f"Progress export: {type(exc).__name__}: {exc}"
            if text not in m["warnings"]:
                m["warnings"].append(text)
            traceback.print_exc()
            store.save()
    def progress(key):
        if milestone_files(key):
            publish(lambda: report(root, m))
    store.on_complete = progress
    try:
        print("Preflight: validating every selected stage and its planned splits.", flush=True)
        m["preflight"] = "validating"
        store.save()
        frame, audit = validate_data(c, m, store)
        m["preflight"] = "complete"
        store.save()
        if m["tasks"]:
            # Restore all available answers before starting any unfinished fit.
            for key, entry in m["tasks"].items():
                if entry["status"] == "complete":
                    try:
                        dest = store.verify(key)
                        print(f"Reuse verified {key}: {dest}", flush=True)
                    except (KeyError, ValueError, OSError):
                        traceback.print_exc()
            recover_reports(store, c, refresh=True)
            update_status(m)
            store.save()
            publish(lambda: report(root, m))
            publish(lambda: publish_deck(root, m, deck))
        analysis = Analysis(c, frame, audit, store)
        with threadpool_limits(limits=1):
            for key, q in sorted(c.questions.items(), key=lambda item: not item[1].required):
                require(analysis_code() == m["analysis_code"], "Analysis code changed after run selection")
                s = m["questions"][key]
                if s["status"] == "complete":
                    continue
                s.update(status="running")
                s.pop("error", None)
                store.save()
                print(f"{key}: {'required' if q.required else 'optional'} · {q.text}", flush=True)
                with warnings.catch_warnings():
                    warnings.simplefilter("once")
                    def log_warning(message, category, filename, lineno, file=None, line=None):
                        text = f"{key}: {category.__name__}: {message}"
                        print(text, flush=True)
                        if text not in m["warnings"]:
                            m["warnings"].append(text)
                    warnings.showwarning = log_warning
                    try:
                        s["sources"] = analysis.question(q)
                        render_question(store, c, key)
                        s.update(status="complete", finished_utc=now())
                    except Exception as exc:
                        s.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                        s.pop("export", None)
                        traceback.print_exc()
                update_status(m)
                store.save()
                # A usable handoff exists as soon as all required answers are ready,
                # even if an optional fit or later finalisation is interrupted.
                last_required = q.required and m["required_complete"]
                publish(lambda: report(root, m, bundle=last_required))
                publish(lambda: publish_deck(root, m, deck))
    except BaseException as exc:
        if m.get("preflight") == "validating":
            m["preflight"] = "failed"
        m["error"] = f"{type(exc).__name__}: {exc}"
        store.save()
        raise


def finish_state(m, reason):
    m["stop_reason"] = reason
    m["updated_utc"] = now()
    for entry in [*m["tasks"].values(), *m["questions"].values()]:
        if entry["status"] in ("running", "pending"):
            entry.update(status="not_run" if entry["status"] == "pending" else "interrupted",
                         error=f"Not completed: {reason}")
            if "started_utc" in entry:
                entry["seconds"] = (datetime.fromisoformat(m["updated_utc"]) -
                                    datetime.fromisoformat(entry["started_utc"])).total_seconds()
    update_status(m)
    m["status"] = "complete" if all(s["status"] == "complete" for s in m["questions"].values()) else "incomplete"


def recover_reports(store, c, *, refresh):
    from .tasks import source_keys
    if store.m.get("preflight") != "complete":
        return
    for key, q in c.questions.items():
        state = store.m["questions"][key]
        if not refresh and state["status"] == "complete" and valid_export(store.root, state.get("export")):
            continue
        sources = source_keys(q, c)
        if not all(store.m["tasks"].get(k, {}).get("status") == "complete" for k in sources.values()):
            if state["status"] == "complete":
                state.update(status="failed", error="Missing or rejected checkpoint")
                state.pop("export", None)
            continue
        try:
            state["sources"] = sources
            render_question(store, c, key)
            state.update(status="complete")
            state.pop("error", None)
        except Exception as exc:
            state.update(status="failed", error=f"Rejected saved evidence: {exc}")
            state.pop("export", None)
            traceback.print_exc()


def finalise(root, deck, *, refresh=False):
    m = read_json(root/"manifest.json")
    store = Store(root, m)
    recover_reports(store, parse_config(m["config"], root), refresh=refresh)
    finish_state(m, m["stop_reason"])
    store.save()
    report(root, m, bundle=True)
    publish_deck(root, m, deck)
    return m


def run_assessment(config=EXAM, *, resume=False, deck=DECK):
    c = load_config(config)
    require(c.assessment is not None, "Normal execution requires [assessment] and [questions] settings")
    started = datetime.now(timezone.utc)
    output = Path(c.data.output)
    env = environment()
    expected = (ROOT/".python-version").read_text().strip()
    require(env["python"].startswith(expected+".") and all(env["packages"].values()),
            "Check the locked project environment with uv run pipeline.py check")
    source = None
    if set(c.stages) != {"simulation"}:
        try:
            source = csv_sha256(Path(c.data.input))
        except OSError:
            if resume:
                raise
            # Still bind a new, pending run. Strict preflight records the actual
            # input error and traceback; old slides cannot masquerade as its data.
    code = analysis_code()
    signature = identity(c, env, source, code)
    with exclusive(deck/"build"/"work"/"assessment.lock"):
        if resume:
            root, m = select_run(output, signature)
            require(m["timing"] == c.assessment.timing(), "Cannot change the original deadline on resume")
        else:
            root = output/f"{started:%Y%m%dT%H%M%SZ}-{c.assessment.kind}-{uuid4().hex[:8]}"
            root.mkdir(parents=True)
            m = dict(format=FORMAT, run_id=root.name, mode="full", kind=c.assessment.kind,
                     started_utc=started.isoformat(), input_sha256=source, cohort_sha256=None,
                     timing=c.assessment.timing(), analysis_identity=signature, analysis_code=code,
                     code=code_state(), environment=env, tasks={}, stages={}, questions={}, warnings=[])
        with exclusive(root/"run.lock"):
            if resume:
                m = read_json(root/"manifest.json")
            return execute(root, m, config, c, deck, resume)


def record_handoff(root, m, final):
    snapshot = m.get("bundle", {})
    handoff = snapshot.get("published_utc") if snapshot.get("attempt") == m["attempt"] else None
    deadline = m["timing"]["results_deadline"]
    m.update(handoff_utc=handoff, finalisation=final)
    m["handoff_on_time"] = (handoff is not None and handoff <= deadline) if deadline else None
    write_json(root/"manifest.json", m)
    return handoff


def execute(root, m, config, c, deck, resume):
    lock = threading.Lock()
    with (root/"run.log").open("a", encoding="utf-8", buffering=1) as stream:
        def log(message):
            with lock:
                stream.write(message+"\n")
                try:
                    print(message, flush=True)
                except UnicodeEncodeError:
                    print(message.encode(sys.stdout.encoding, "backslashreplace").decode(sys.stdout.encoding), flush=True)
        log(f"{'Resume selected' if resume else 'New run'}: {root}")
        if m["timing"]["end_at"]:
            log(f"{m['kind']} · full data · main target {m['timing']['main_target']} · "
                f"compute cutoff {m['timing']['compute_cutoff']} · results deadline {m['timing']['results_deadline']}")
        else:
            log("REHEARSAL · full data · no assessment deadline")
        m.update(config=asdict(c), config_file=str(Path(config).resolve()), status="running", attempt=uuid4().hex,
                 updated_utc=now(), required_complete=False, stop_reason="in progress")
        m.pop("error", None)
        for field in ("compute_stopped_utc", "handoff_utc", "handoff_on_time", "finalisation"):
            m.pop(field, None)
        for key in c.questions:
            m["questions"].setdefault(key, {})["status"] = "pending"
            m["questions"][key].pop("error", None)
        update_status(m)
        # A newly selected run starts with pending values, before preflight or fitting.
        write_json(root/"manifest.json", m)
        bind_deck(root, m, deck)
        report(root, m)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                   NUMBA_NUM_THREADS=str(min(c.jobs, os.process_cpu_count() or 1)),
                   POLARS_MAX_THREADS=str(c.jobs), LOKY_MAX_CPU_COUNT=str(c.jobs))
        command = [sys.executable, "-u", "-m", "exam.assessment"]
        # The last published bundle is an immutable snapshot until the new
        # finalisation succeeds. All timestamps refer to the original end time.
        start = monotonic()
        try:
            reason = supervised([*command, "work", str(root), str(deck)], ROOT, m["timing"]["compute_cutoff"], log, env=env)
        except KeyboardInterrupt:
            reason = "Ctrl+C"
        except Exception:
            log(traceback.format_exc())
            reason = "supervision failed"
        m = read_json(root/"manifest.json")
        finish_state(m, reason)
        m["compute_stopped_utc"] = now()
        m["attempt_seconds"] = monotonic()-start
        write_json(root/"manifest.json", m)
        log(f"Computation stopped: {reason}; required complete: {m['required_complete']}. Finalising.")
        deadline = m["timing"]["results_deadline"]
        # Once the absolute deadline has passed, only a labelled late, fit-free
        # recovery is possible. Never extend the computation window on resume.
        late = deadline and now() >= deadline
        try:
            final = supervised([*command, "finalise", str(root), str(deck)], ROOT, None if late else deadline, log, env=env)
        except KeyboardInterrupt:
            final = "interrupted"
        except Exception:
            log(traceback.format_exc())
            final = "failed"
        m = read_json(root/"manifest.json")
        handoff = record_handoff(root, m, final)
        log(f"Finalisation: {final}; handoff: {m['handoff_utc']}; on time: {m['handoff_on_time']}. "
            f"Report: {root/'RESULTS.md'}")
        if handoff:
            log(f"Presentation bundle: {root/'presentation_bundle.zip'}")
        return root


def export_assessment(root, *, partial=False, deck=DECK):
    """Explicit, read-only-with-respect-to-estimation replay (also after cutoff)."""
    with exclusive(root/"run.lock"):
        m = read_json(root/"manifest.json")
        complete = (m["status"] == "complete" and all(s["status"] == "complete" for s in m["questions"].values())
                    and all(s["status"] == "complete" for s in m["stages"].values()))
        require(partial or complete, "Export requires a completed run; use --partial for saved tasks")
        m = finalise(root, deck, refresh=True)
        require(partial or m["status"] == "complete", "Corrupt/incomplete results; see RESULTS.md")
        # A failed supervisor may have left an earlier, still-running snapshot.
        # Keep the original handoff for the audit and never reset the deadline.
        if m["status"] == "complete" and m.get("finalisation") != "finished":
            require(m["bundle"]["attempt"] == m["attempt"] and m["bundle"]["status"] == "complete",
                    "No final bundle for this attempt")
            m["before_recovery"] = {k: m.get(k) for k in ("finalisation", "handoff_utc", "handoff_on_time")}
            handoff = record_handoff(root, m, "finished")
            with (root/"run.log").open("a", encoding="utf-8") as stream:
                print(f"{handoff} Finalisation recovered by fit-free export. Bundle: "
                      f"{root/'presentation_bundle.zip'}", file=stream)
        return root/"exports"


if __name__ == "__main__":
    operation, run_path, deck_path = sys.argv[1:]
    if sys.stdin.readline().strip() != "start":
        raise SystemExit("Supervisor closed before assigning the worker")
    root, deck = Path(run_path), Path(deck_path)
    if operation == "work":
        work(root, deck)
    elif operation == "finalise":
        finalise(root, deck)
    else:
        raise ValueError(operation)
