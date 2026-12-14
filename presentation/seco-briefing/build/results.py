"""Snapshot the explicitly bound run for one pair of TeX builds. Standard library only."""

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tomllib


SECTIONS = {"simulation": "simulation", "prediction": "prediction", "ate": "ate",
            "cate": "heterogeneity", "policy": "policy", "seco": "policy"}


def check(ok, message):
    if not ok:
        raise ValueError("Real-exam deck: "+message)


def read(path):
    return json.loads(path.read_text("utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tex(text):
    escapes = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&", "%": r"\%",
               "$": r"\$", "#": r"\#", "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    return "".join(escapes.get(ch, ch) for ch in str(text).replace("\n", " "))


def command(name, value):
    return "\\def\\"+name+"{"+tex(value)+"}\n"


def number(x):
    return f"{x:,.3f}".rstrip("0").rstrip(".").replace("-", "−") if abs(x) >= .001 or x == 0 else f"{x:.2g}"


def narrative(root, name, final):
    source = root/name
    if final:
        content = "\n".join(line.split("%", 1)[0] for line in source.read_text("utf-8").splitlines())
        check(not re.search(r"\\Prompt\s*\{|[{]\s*\[[^\]\n]+\]|\bTODO\b", content),
              f"unresolved required placeholder in {name}")
    return name


def prepare(root, work, final):
    generated = root/"generated"
    selected = generated/"selected.json"
    index, origin = {}, {}
    sources = {}
    review = None
    if selected.exists():
        binding = read(selected)
        run = binding["run_id"]
        check(re.fullmatch(r"\d{8}T\d{6}Z-(?:assessment|rehearsal)-[0-9a-f]{8}", run), "invalid run ID")
        kind = binding["kind"]
        check(binding["mode"] == "full" and kind in ("rehearsal", "assessment") and f"-{kind}-" in run,
              "run kind or mode mismatch (smoke is never an assessment source)")
        check(not final or kind == "assessment", "--final needs a full assessment source, not rehearsal data")
        base = generated/run
        if (base/"index.json").exists():
            index = read(base/"index.json")
            check(index["run_id"] == run and index["analysis_identity"] == binding["analysis_identity"],
                  "generated index belongs to another source")
            sources = index["items"]
        questions = binding["questions"]
        origin_root = Path(binding["directory"])
        if final or (origin_root/"manifest.json").exists():
            origin = read(origin_root/"manifest.json")
            check(all(origin[k] == binding[k] for k in ("run_id", "kind", "mode", "analysis_identity", "input_sha256"))
                  and origin["config"]["questions"] == questions and origin["format"] == "assessment-v1",
                  "binding differs from source manifest")
            # Edited interpretations belong exclusively to the reviewed run.
            # A new or partial selection keeps the generic question drafts.
            if origin.get("status") == "complete" and set(sources) == set(questions) and (root/"slides"/run).is_dir():
                review = Path("slides")/run
            if final or review:
                check(index.get("cohort_n") == origin.get("audit", {}).get("analysis_n"), "cohort size differs from source")
        label = f"{kind.upper()} · {run}"
    else:
        check(not final, "no selected assessment run")
        # Use the active question order even before the first fit. A standalone
        # copy of the deck can still preview its individual question files.
        config = root.parents[1]/"configs"/"exam.toml"
        if config.is_file():
            draft = tomllib.loads(config.read_text("utf-8-sig"))
            questions = draft.get("questions", {})
            kind = draft["assessment"]["kind"]+" draft"
        else:
            kind = "draft"
            questions = {p.stem.removeprefix("question-"): dict(stage="ate", required=True)
                         for p in sorted((root/"slides").glob("question-*.tex"))}
        if not questions:
            kind = "draft"
            questions = {s: dict(stage=s, required=True) for s in SECTIONS}
        label = f"{kind.upper()} · no results imported"
    narrative(root, "metadata.tex", final)
    narrative(root, "slides/opening.tex", final)
    for section in ("appendix", "guide", "map", "discussion"):
        narrative(root, "slides/"+section+".tex", final)
    inputs = command("ExamOrigin", label) + command("ExamKind", kind.upper())
    inputs += command("ExamCohort", f"{index['cohort_n']:,}" if index.get("cohort_n") else "—")
    slides = []
    for key, q in questions.items():
        check(re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", key) and q["stage"] in SECTIONS, "invalid question selector")
        if final and not q["required"]:
            continue
        section = f"slides/{SECTIONS[q['stage']]}.tex"
        if (root/f"slides/question-{key}.tex").is_file():
            section = f"slides/question-{key}.tex"
        if review and (root/review/f"question-{key}.tex").is_file():
            section = (review/f"question-{key}.tex").as_posix()
        narrative(root, section, final)
        entry = sources.get(key)
        fields = dict(ExamPoint="Pending", ExamMetric="Awaiting verified result", ExamUnits="",
                      ExamInterval="No result available", ExamPopulation="", ExamQuestion=key)
        figure = ""
        extra = {"q04":"earnings", "q05":"iate", "q08":"subgroups"}.get(key) if q["stage"]=="seco" else None
        expected = {"values.json","evidence.pdf"}
        if extra:
            expected.add(extra+".pdf")
        second = ""
        if entry:
            directory = (base/entry["directory"]).resolve()
            check(directory.is_relative_to(base.resolve()) and set(entry["hashes"]) == expected,
                  f"invalid import directory/files for {key}")
            for f, h in entry["hashes"].items():
                check((directory/f).is_file() and digest(directory/f) == h, f"missing or changed {key}/{f}")
            r = read(directory/"values.json")
            check(all(r[k] == binding[k] for k in ("run_id", "kind", "mode", "analysis_identity", "input_sha256"))
                  and r["question"] == key and r["selector"] == q, f"inconsistent result selectors/source for {key}")
            if final or review:
                state = origin["questions"][key]
                check(state["status"] == "complete" and state["export"]["directory"] == entry["export"]
                      and r["receipts"] == {t: origin["tasks"][t]["signature"] for t in state["sources"].values()}
                      and all(origin["tasks"][t]["status"] == "complete" for t in r["receipts"]),
                      f"{key} has no matching complete source")
                for f, h in entry["hashes"].items():
                    check(state["export"]["files"][f] == h and digest(origin_root/entry["export"]/f) == h,
                          f"{key}/{f} differs from source run")
            if q["stage"] == "seco":
                check(all(isinstance(r.get(k),str) and r[k].strip() for k in
                          ("point","units","interval","metric","population")), "Incomplete SECO evidence")
                fields.update(ExamPoint=r["point"], ExamMetric=r["metric"], ExamUnits=r["units"],
                              ExamInterval=r["interval"], ExamPopulation=r["population"])
                if extra:
                    copy = work/f"figure-{extra}.pdf"
                    shutil.copyfile(directory/(extra+".pdf"), copy)
                    second = copy.relative_to(root).as_posix()
            else:
                scale = r["display_multiplier"]
                check(scale in (1, 100) and math.isfinite(r["estimate"]) and r["n"] > 0 and r["units"]
                      and r["display_units"] and r["population"], f"invalid units, estimate or population for {key}")
                interval = "Range across models" if q.get("estimand") == "ate_sensitivity" else "No interval estimated"
                if r["lo"] is not None or r["hi"] is not None:
                    check(math.isfinite(r["lo"]) and math.isfinite(r["hi"]) and r["lo"] <= r["estimate"] <= r["hi"],
                          f"invalid interval for {key}")
                    interval = f"95% CI: {number(scale*r['lo'])} to {number(scale*r['hi'])}"
                fields.update(ExamPoint=number(scale*r["estimate"]), ExamMetric=r["metric"],
                              ExamUnits=r["display_units"]+(" (probability × 100)" if scale == 100 else ""),
                              ExamInterval=interval, ExamPopulation=f"{r['population']} · n={r['n']:,}")
            copied = work/f"figure-{key}.pdf"
            shutil.copyfile(directory/"evidence.pdf", copied)
            figure = copied.relative_to(root).as_posix()
        else:
            check(not final, f"missing required result/figure for {key}")
        slides.extend(command(k, v) for k, v in fields.items())
        if extra:
            slides.append(r"\def\Seco"+extra+"{"+second+"}\n")
        slides += [r"\def\ExamFigure{"+figure+"}\n", r"\input{"+section+"}\n"]
        supplements = {
            "q05": ("mcf","forest",("comparison","iate"),("differences.csv","gates.csv","ate.csv","iate.csv")),
            "q07": ("trees","trees",("comparison","depth2"),("values.csv","paired.csv","by_sex.csv","rules.csv","frozen.json"))
        }
        if review and key in supplements:
            topic, prefix, figures, tables = supplements[key]
            section = (review/(prefix+".tex")).as_posix()
            if not (root/section).exists():
                continue
            extra = read(origin_root/topic/"export.json")
            directory = (origin_root/extra["directory"]).resolve()
            check(directory.is_relative_to((origin_root/topic/"exports").resolve())
                  and all(extra[k] == binding[k] for k in ("run_id","analysis_identity")),
                  f"{topic} evidence belongs to another run")
            for name in ("source.json", *tables, *(f+".pdf" for f in figures)):
                check(digest(directory/name)==extra["files"][name], f"changed {topic} evidence {name}")
            fit = read(directory/"source.json")["fit"]
            check(all(fit[k] == binding[k] for k in ("run_id","analysis_identity","input_sha256"))
                  and fit == read(origin_root/topic/"checkpoint.json"), f"{topic} checkpoint mismatch")
            for name in figures:
                copy = work/f"{prefix}-{name}.pdf"
                shutil.copyfile(directory/(name+".pdf"),copy)
                macro = "shallow" if name=="depth2" else name
                slides.append(r"\def\Seco"+prefix+macro+"{"+copy.relative_to(root).as_posix()+"}\n")
            slides.append(r"\input{"+narrative(root,section,final)+"}\n")
    path = work/"questions.tex"
    path.write_text("".join(slides), "utf-8")
    inputs += r"\def\ExamQuestions{\input{"+path.relative_to(root).as_posix()+"}}\n"
    path = work/"inputs.tex"
    path.write_text(inputs, "utf-8")
    return (r"\def\ExamFinal{1}" if final else "")+r"\def\ExamInputs{"+path.relative_to(root).as_posix()+"}"
