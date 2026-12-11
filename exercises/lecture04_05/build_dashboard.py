"""Build the standalone Lecture 4/5 report from the executed exercises."""

import argparse
import sys
import json
from pathlib import Path

# Each lecture can be run directly from its own script.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from exam.data import almp_checks, complete, read_csv, validate_ids
from exercises.almp_fingerprint import csv_sha256


HERE = Path(__file__).resolve().parent


def validate_source(repo):
    path = repo / "data" / "ALMP_data.csv"
    digest = csv_sha256(path)
    source, _ = validate_ids(read_csv(path, ["pers"]), "pers")
    complete(source, ["age", "ptype", "emplx9_4", "earnx9_4", "voc_deg", "empl_x0", "unem_x0", "olf_x0",
                      "c_t1", "c_t2", "c_t3", "c_t4"])
    checks = almp_checks(source)
    df = source.rename(columns=str.upper)
    labels = ["No programme", "Training T1", "Training T2", "Employment E1", "Employment E2"]
    if set(df["PTYPE"].unique()) != set(range(5)):
        raise ValueError("Unexpected PTYPE levels")
    if set(df["EMPLX9_4"].unique()) != {1, 2, 3}:
        raise ValueError("Unexpected employment status levels")
    raw = []
    for label, mask in [("No programme", df["PTYPE"].eq(0)), ("Any programme", df["PTYPE"].ne(0))]:
        raw.append({
            "name": label, "n": int(mask.sum()),
            "earnings": float(df.loc[mask, "EARNX9_4"].mean()),
            "employment": float(df.loc[mask, "EMPLX9_4"].eq(1).mean()),
        })
    return {
        "sha256": digest,
        "n": len(df),
        "cols": len(df.columns),
        "ids": int(df["PERS"].nunique()),
        "duplicates": int(df.duplicated().sum()),
        "missing": int(df.isna().sum().sum()),
        "age": [int(df["AGE"].min()), int(df["AGE"].max())],
        "n_cancelled": checks["cancellations"],
        "cancelled_in_none": checks["cancelled_untreated"],
        "positive_earnings_not_employed": int((df["EARNX9_4"].gt(0) & df["EMPLX9_4"].ne(1)).sum()),
        "months_sum_120": checks["empl_x0_unem_x0_olf_x0_identity_checked"],
        "degree_n": checks["graduates"],
        "degree_in_employment_programme": checks["graduates_in_employment_programme"],
        "raw": raw,
        "arms": [{"code": i, "name": name, "n": int(df["PTYPE"].eq(i).sum())} for i, name in enumerate(labels)],
    }


def load_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def check_run_design(path, stage):
    manifest = path.parent.parent / "manifest.json"
    if not manifest.is_file():
        return  # historical standalone aggregate; fingerprint and partition checks below
    run = load_json(manifest)
    c = run["config"]
    t = c["treatment"]
    earnings = c["outcomes"].get("earnings", {})
    compatible = (run["status"] == "complete" and run["mode"] == "full" and c["data"]["adapter"] == "almp"
                  and c["data"]["id"] == "pers" and earnings.get("columns") == ["earnx9_4"] and earnings.get("kind") == "numeric"
                  and t["column"] == "ptype" and t["control"] == "none" and t["treated"] == ["training", "employment"]
                  and t["actions"] == {"0": "none", "1": "training", "2": "training", "3": "employment", "4": "employment"})
    if stage == "cate":
        emp = c["outcomes"].get("employment", {})
        compatible = compatible and (c[stage]["outcomes"] == ["earnings", "employment"] and emp.get("kind") == "indicator"
                                     and emp.get("event") == "1" and emp.get("columns") == ["emplx9_4"])
    else:
        compatible = compatible and c[stage]["support_by"] == "voc_deg"
    if not compatible:
        raise ValueError(f"The {stage} run differs from the course dashboard design. Use pipeline.py export.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=HERE.parents[1])
    parser.add_argument("--lecture4", type=Path, default=HERE.parent / "lecture04" / "results.json")
    parser.add_argument("--lecture5", type=Path, default=HERE.parent / "lecture05" / "results.json")
    parser.add_argument("--output", type=Path, default=HERE / "almp_lectures_4_5_dashboard.html")
    args = parser.parse_args()
    check_run_design(args.lecture4, "cate")
    check_run_design(args.lecture5, "policy")
    data = {"audit": validate_source(args.repo_root), "lecture4": load_json(args.lecture4), "lecture5": load_json(args.lecture5)}
    fingerprints = {
        data["audit"]["sha256"],
        data["lecture4"]["audit"]["sha256"],
        data["lecture5"]["meta"]["audit"]["source_sha256"],
    }
    if len(fingerprints) != 1:
        raise ValueError("The results and input refer to different data versions. Rerun both exercises.")
    model4 = data["lecture4"]["audit"]
    model5 = data["lecture5"]["meta"]
    n = data["audit"]["n"]
    if model4["train_n"] + model4["evaluation_n"] != n or model5["n_nuisance"] + model5["n_train"] + model5["n_test"] != n:
        raise ValueError("The exercise partitions must cover the full source cohort.")
    l4, l5 = data["lecture4"], data["lecture5"]
    if ({r["outcome"] for r in l4["ate"]} != {"earnings", "employment"}
            or {r["feature"] for r in l4["gates"]} != {"sex", "voc_deg", "age", "nation"}
            or {r["id"] for r in l5["policies"]} != {"expanded_2", "expanded_3", "restricted_2", "restricted_3"}
            or model5["feature_sets"] != {"restricted": ["voc_deg", "earn_x0", "unem_x0"],
                                          "expanded": ["voc_deg", "earn_x0", "unem_x0", "sex", "nation"]}
            or model5.get("direction", "maximize") != "maximize" or model5.get("outcome", "earnings") != "earnings"):
        raise ValueError("This dashboard uses the full ALMP Lecture 4/5 design. Use pipeline.py export for other designs.")
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "dashboard.template.html").read_text(encoding="utf-8")
    for placeholder in ("__REPORT_DATA__", "__REPORT_JS__"):
        if template.count(placeholder) != 1:
            raise ValueError(f"Expected a single {placeholder} in the dashboard template")
    code = "\n\n".join((HERE / name).read_text(encoding="utf-8") for name in ("lecture4.js", "lecture5.js", "overview.js"))
    output = template.replace("__REPORT_JS__", code).replace("__REPORT_DATA__", content)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8", newline="\n")
    print(f"Wrote {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
