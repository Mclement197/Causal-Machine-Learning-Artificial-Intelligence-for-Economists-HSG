"""Build the standalone Lecture 4/5 report from the executed exercises."""

import argparse
import sys
import json
from pathlib import Path

import pandas as pd

# Each lecture can be run directly from its own script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from almp_fingerprint import csv_sha256


HERE = Path(__file__).resolve().parent


def validate_source(repo):
    path = repo / "data" / "ALMP_data.csv"
    digest = csv_sha256(path)
    expected = repo / "exercises" / "ALMP_data.csv"
    duplicate_matches = None
    if expected.exists():
        duplicate_matches = csv_sha256(expected) == digest
        if not duplicate_matches:
            raise ValueError("The two ALMP_data.csv copies differ. Check the inputs before comparing lectures.")
    df = pd.read_csv(path)
    labels = ["No programme", "Training T1", "Training T2", "Employment E1", "Employment E2"]
    if set(df["PTYPE"].unique()) != set(range(5)):
        raise ValueError("Unexpected PTYPE levels")
    if set(df["EMPLX9_4"].unique()) != {1, 2, 3}:
        raise ValueError("Unexpected employment status levels")
    cancelled = df[["C_T1", "C_T2", "C_T3", "C_T4"]].eq(1).any(axis=1)
    history = df["UNEM_X0"] + df["OLF_X0"] + df["EMPL_X0"]
    raw = []
    for label, mask in [("No programme", df["PTYPE"].eq(0)), ("Any programme", df["PTYPE"].ne(0))]:
        raw.append({
            "name": label, "n": int(mask.sum()),
            "earnings": float(df.loc[mask, "EARNX9_4"].mean()),
            "employment": float(df.loc[mask, "EMPLX9_4"].eq(1).mean()),
        })
    return {
        "sha256": digest,
        "copy_matches": duplicate_matches,
        "n": len(df),
        "cols": len(df.columns),
        "ids": int(df["PERS"].nunique()),
        "duplicates": int(df.duplicated().sum()),
        "missing": int(df.isna().sum().sum()),
        "age": [int(df["AGE"].min()), int(df["AGE"].max())],
        "n_cancelled": int(cancelled.sum()),
        "cancelled_in_none": int((cancelled & df["PTYPE"].eq(0)).sum()),
        "positive_earnings_not_employed": int((df["EARNX9_4"].gt(0) & df["EMPLX9_4"].ne(1)).sum()),
        "months_sum_120": int(history.eq(120).sum()),
        "degree_n": int(df["VOC_DEG"].eq(2).sum()),
        "degree_in_employment_programme": int((df["VOC_DEG"].eq(2) & df["PTYPE"].isin([3, 4])).sum()),
        "raw": raw,
        "arms": [{"code": i, "name": name, "n": int(df["PTYPE"].eq(i).sum())} for i, name in enumerate(labels)],
    }


def load_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=HERE.parents[1])
    parser.add_argument("--lecture4", type=Path, default=HERE.parent / "lecture04" / "results.json")
    parser.add_argument("--lecture5", type=Path, default=HERE.parent / "lecture05" / "results.json")
    parser.add_argument("--output", type=Path, default=HERE / "almp_lectures_4_5_dashboard.html")
    args = parser.parse_args()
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
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = (HERE / "dashboard.template.html").read_text(encoding="utf-8")
    for placeholder in ("__REPORT_DATA__", "__REPORT_JS__"):
        if template.count(placeholder) != 1:
            raise ValueError(f"Expected a single {placeholder} in the dashboard template")
    code = "\n\n".join((HERE / name).read_text(encoding="utf-8") for name in ("lecture4.js", "lecture5.js", "overview.js"))
    output = template.replace("__REPORT_JS__", code).replace("__REPORT_DATA__", content)
    args.output.write_text(output, encoding="utf-8", newline="\n")
    print(f"Wrote {args.output} ({args.output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
