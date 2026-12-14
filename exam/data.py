"""Strict CSV input, task-specific validation and the ALMP codebook."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from .config import require


def almp_baseline():
    return ["age", "sex", "school", "voc_deg", "nation", "region", "reg_al", "reg_prg", "reg_ser",
            "reg_pro", "reg_agri", "sect_al", "prof_al", "specia_cw", "lmp_cw", "empl_x0", "unem_x0",
            "olf_x0", "earn_x0", *[f"{v}x{y}_{q}" for v in ("earn", "empl") for y in (1, 2) for q in range(1, 5)]]


ALMP_LABELS = {"sex": {"1": "Women", "2": "Men"},
               "voc_deg": {"0": "No vocational degree", "1": "Below university", "2": "University"},
               "nation": {"1": "Local", "2": "Other European", "3": "Asian", "4": "African", "5": "American"}}
ALMP_FEATURE_LABELS = {"voc_deg": "Vocational degree", "earn_x0": "Prior average monthly earnings",
                       "unem_x0": "Prior months unemployed", "sex": "Sex", "nation": "Nationality"}


def read_csv(path, string_columns=()):
    path = Path(path)
    with path.open("rb") as f:
        if f.read(5) == b"%PDF-":
            raise ValueError(f"{path}: PDF header on line 1; expected a CSV header. Obtain the original tabular export.")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        try:
            header = next(reader, [])
            names = [s.strip().lower() for s in header]
            require(names and all(names), f"{path}: empty column name/header")
            duplicates = {s for s in names if names.count(s) > 1}
            require(not duplicates, f"{path}: duplicate column names after normalization: {duplicates}")
            for row in reader:
                if len(row) != len(names):
                    raise ValueError(f"{path}, line {reader.line_num}: expected {len(names)} fields, found {len(row)}")
        except csv.Error as exc:
            raise ValueError(f"{path}, line {reader.line_num}: {exc}") from exc
    return pd.read_csv(path, names=names, header=0, encoding="utf-8-sig", keep_default_na=False,
                       na_values=[""], dtype={s: "str" for s in string_columns if s in names}, low_memory=False)


def required(frame, columns):
    missing = set(columns).difference(frame.columns)
    require(not missing, f"Missing required columns: {sorted(missing)}")


def complete(frame, columns):
    required(frame, columns)
    counts = frame[list(columns)].isna().sum()
    require(not counts.any(), f"Missing required values: {counts[counts > 0].to_dict()}")


def numeric(series):
    try:
        x = pd.to_numeric(series, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid numeric value in {series.name}: {exc}") from exc
    require(not np.isinf(x.to_numpy(dtype=float)).any(), f"Infinite value in {series.name}")
    return x


def code_values(series, allowed):
    # CSV exports sometimes spell integer status codes as '2.0'. Preserve
    # literal string codes (including leading zeros) if they are in the codebook.
    s = series.astype("str")
    return s.where(s.isin(allowed), s.str.replace(r"^(-?(?:0|[1-9]\d*))\.0+$", r"\1", regex=True))


def codes(series, allowed):
    s = code_values(series, allowed)
    invalid = ~s.isin(allowed)
    require(not invalid.any(), f"{series.name}: unknown or missing codes {s[invalid].value_counts(dropna=False).head().to_dict()}")
    return s


def outcome(frame, spec):
    complete(frame, spec.columns)
    if spec.kind == "numeric":
        return numeric(frame[spec.columns[0]])
    indicators = [codes(frame[c], spec.codes).eq(spec.event).astype(int) for c in spec.columns]
    return sum(indicators)


def actions(frame, t):
    required(frame, [t.column])
    action = codes(frame[t.column], t.actions).map(t.actions)
    return action.map({name: i for i, name in enumerate(t.arms)}).astype(int)


def validate_ids(frame, identifier, *, remove_exact=False):
    complete(frame, [identifier])
    require(frame[identifier].astype("str").str.strip().ne("").all(), f"Blank {identifier}")
    dup = frame.duplicated()
    if remove_exact and dup.any():
        frame = frame.loc[~dup]
    bad = frame.loc[frame[identifier].duplicated(), identifier]
    require(bad.empty, f"Duplicate {identifier}: {bad.head().tolist()}; expected one record per identifier")
    require(len(frame), "Empty dataset")
    return frame.reset_index(drop=True), int(dup.sum())


def almp_checks(frame):
    report = {}
    for cols, total in [(["empl_x0", "unem_x0", "olf_x0"], 120), (["reg_agri", "reg_pro", "reg_ser"], 100)]:
        if set(cols) <= set(frame):
            x = frame[cols].apply(numeric).dropna()
            require(np.allclose(x.sum(axis=1), total, rtol=0, atol=1e-8), f"ALMP identity failed: {' + '.join(cols)} = {total}")
            report[f"{'_'.join(cols)}_identity_checked"] = len(x)
    if {"voc_deg", "ptype"} <= set(frame):
        graduates = numeric(frame.voc_deg).eq(2)
        report.update(graduates=int(graduates.sum()),
                      graduates_in_employment_programme=int((graduates & numeric(frame.ptype).isin([3, 4])).sum()))
    flags = [f"c_t{i}" for i in range(1, 5)]
    if set(flags + ["ptype"]) <= set(frame):
        cancelled = frame[flags].apply(numeric).eq(1).any(axis=1)
        report.update(cancellations=int(cancelled.sum()), cancelled_untreated=int((cancelled & numeric(frame.ptype).eq(0)).sum()))
    return report


def load_data(c, stages):
    strings = [c.data.id, *c.features.categorical]
    if c.treatment:
        strings.append(c.treatment.column)
    for spec in c.outcomes.values():
        if spec.codes:
            strings.extend(spec.columns)
    raw = read_csv(c.data.input, strings)
    required(raw, [c.data.id])
    if raw[c.data.id].duplicated().any():
        # Compare original field values, including unused fields; numeric type
        # inference must not turn distinct records for one ID into an exact copy.
        raw = read_csv(c.data.input, raw.columns)
    frame, removed = validate_ids(raw, c.data.id, remove_exact=c.assessment is None or c.data.adapter == "almp")
    used = set()
    targets = set()
    for stage in stages:
        if stage == "seco":
            used.update(c.features.controls)
            targets.update(c.outcomes)
        if stage == "prediction":
            used.update(c.prediction.predictors)
            targets.update(target for _, target, _ in c.prediction.tasks())
        if stage in ("ate", "cate", "policy"):
            used.update(c.controls(stage))
            targets.update([c.policy.outcome] if stage == "policy" else getattr(c, stage).outcomes)
        if stage == "ate" and c.ate.group_by:
            used.add(c.ate.group_by)
        if stage == "policy":
            used.update([c.policy.support_by, *c.policy.subgroups])
            for cols in c.policy.feature_sets.values():
                used.update(cols)
    required(frame, used)
    for col in used.intersection(c.features.numeric):
        frame[col] = numeric(frame[col])
    for name in sorted(targets):
        outcome(frame, c.outcomes[name])
    counts = {}
    if set(stages) & {"ate", "cate", "policy", "seco"}:
        action = actions(frame, c.treatment)
        counts = action.map(dict(enumerate(c.treatment.arms))).value_counts().to_dict()
    if "seco" in stages:
        complete(frame, sorted(used))
        for col in used | {c.treatment.column} | {o.columns[0] for o in c.outcomes.values()}:
            frame[col] = numeric(frame[col])
        for col, allowed in dict(voc_deg=range(3), age=range(30,51), sex=(1,2), lmp_cw=range(1,5),
                                 nation=range(1,6), region=range(1,86), specia_cw=(0,1),
                                 school=(8,9,10,12), unem_x0=range(121)).items():
            require(frame[col].isin(allowed).all(), f"Unexpected {col} code")
        for col in (v for v in used if v.startswith("emplx")):
            require(frame[col].isin([1,2,3]).all(), f"Unexpected {col} code")
    if "cate" in stages:
        complete(frame, c.controls("cate"))
    if "policy" in stages:
        complete(frame, list(dict.fromkeys([c.policy.support_by, *c.policy.subgroups,
                                            *sum(c.policy.feature_sets.values(), [])])))
    if "ate" in stages and c.ate.group_by:
        complete(frame, [c.ate.group_by])
    missing = frame[sorted(used)].isna().sum()
    audit = dict(source_rows=len(raw), columns=len(raw.columns), unique_people=len(frame),
                 exact_duplicates_removed=removed, missing_cells=int(raw.isna().sum().sum()),
                 missing_used_features=missing[missing > 0].to_dict(), action_counts=counts)
    if c.data.adapter == "almp":
        audit.update(almp_checks(frame))
    return frame, audit


def preprocessor(columns, categorical):
    cats = [c for c in columns if c in categorical]
    nums = [c for c in columns if c not in cats]
    # keep_empty_features makes even an all-missing training-fold column well defined.
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), nums),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), cats),
    ])


def mcf_features(frame, columns, categorical, train, identifier):
    """MCF expects numeric codes and IDs. Learn any string codebook on training rows."""
    x = frame[columns].copy()
    x[identifier] = np.arange(len(x))  # stable positional key into this validated cohort
    decode = {}
    for col in (k for k in columns if k in categorical):
        levels = sorted(x.iloc[train][col].dropna().unique())
        mapping = {v: i + 1 for i, v in enumerate(levels)}
        encoded = x[col].map(mapping)
        require(not encoded.isna().any(), f"MCF: missing or unseen evaluation category in {col}")
        x[col] = encoded.astype(int)
        decode[col] = {i: str(v) for v, i in mapping.items()}
    return x, decode


def group_counts(y, levels, minimum, label):
    counts = pd.Series(y).value_counts().reindex(levels, fill_value=0)
    require(counts.min() >= minimum, f"{label}: need at least {minimum} per group; counts {counts.to_dict()}")
