"""Independent first-stage estimation of the multi-action policy scores (Lecture 5)."""

from pathlib import Path

import numpy as np
import pandas as pd
from mcf.mcf_estimation_generic import classif_instance, regress_instance
from sklearn.compose import ColumnTransformer
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


SEED = 5042026
N_TREES = 300
PROPENSITY_FLOOR = 0.025
ARMS = ["No programme", "Training programme", "Employment programme"]
FEATURES = {
    "restricted": ["voc_deg", "earn_x0", "unem_x0"],
    "expanded": ["voc_deg", "earn_x0", "unem_x0", "sex", "nation"],
}
FEATURE_LABELS = {
    "voc_deg": "Vocational degree",
    "earn_x0": "Prior average monthly earnings",
    "unem_x0": "Prior months unemployed",
    "sex": "Sex",
    "nation": "Nationality",
}
# REGION's five local labour-market measures are available at the decision date.
# UNEM_X0 and OLF_X0 jointly determine EMPL_X0 (120 minus their sum).
NUMERIC = [
    "AGE", "SCHOOL", "VOC_DEG", "REG_AL", "REG_PRG", "REG_SER", "REG_PRO",
    "REG_AGRI", "SECT_AL", "PROF_AL", "LMP_CW", "SPECIA_CW", "UNEM_X0",
    "OLF_X0", "EARN_X0",
] + [f"EARNX{year}_{quarter}" for year in (1, 2) for quarter in range(1, 5)]
CATEGORICAL = ["SEX", "NATION", "REGION"] + [
    f"EMPLX{year}_{quarter}" for year in (1, 2) for quarter in range(1, 5)
]


def load_data(repo_root: Path):
    """Preserve one observation per person, and never feed post-assignment fields to a learner."""
    frame = pd.read_csv(repo_root / "data" / "ALMP_data.csv")
    n_rows = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True).copy()
    needed = ["PERS", "PTYPE", "EARNX9_4", *NUMERIC, *CATEGORICAL]
    if frame[needed].isna().any().any() or frame.PERS.duplicated().any():
        raise ValueError("Unexpected missing inputs or nonidentical records with the same PERS.")
    if not frame.PTYPE.isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Unknown programme code, consult the codebook.")
    frame["action"] = frame.PTYPE.map({0: 0, 1: 1, 2: 1, 3: 2, 4: 2})
    cancellation = frame[["C_T1", "C_T2", "C_T3", "C_T4"]].eq(1).any(axis=1)
    audit = {
        "n_source": n_rows,
        "exact_duplicates_removed": n_rows - len(frame),
        "programme_counts": frame.PTYPE.value_counts().sort_index().to_dict(),
        "action_counts": frame.action.value_counts().sort_index().tolist(),
        "cancellations": int(cancellation.sum()),
        "cancelled_without_programme": int((cancellation & frame.action.eq(0)).sum()),
    }
    return frame, audit


def partition(frame):
    indices = np.arange(len(frame))
    first, rest = train_test_split(indices, test_size=0.5, random_state=SEED,
                                   stratify=frame.action)
    train, test = train_test_split(rest, test_size=0.4, random_state=SEED + 1,
                                   stratify=frame.action.to_numpy()[rest])
    assert len(np.unique(np.concatenate([first, train, test]))) == len(frame)
    return first, train, test


def nuisance_predictions(frame, first, other, jobs):
    """Fit all first stages once, exclusively on the independent nuisance sample."""
    transform = ColumnTransformer([
        ("numeric", "passthrough", NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         CATEGORICAL),
    ])
    x0 = transform.fit_transform(frame.iloc[first]).astype(np.float32)
    x1 = transform.transform(frame.iloc[other]).astype(np.float32)
    y0 = frame.EARNX9_4.to_numpy()[first]
    a0 = frame.action.to_numpy()[first]
    settings = dict(n_estimators=N_TREES, max_features=0.45, min_samples_leaf=14,
                    max_samples=0.8, n_jobs=jobs, random_state=SEED)
    print(f"Estimating propensities on {len(first):,} observations", flush=True)
    model = classif_instance("RandomForestClass5", settings)
    model.fit(x0, a0)
    assert np.array_equal(model.classes_, np.arange(len(ARMS)))
    # Fixed tree-summation order keeps otherwise-equivalent policy splits reproducible.
    model.set_params(n_jobs=1)
    ps = model.predict_proba(x1)
    mu = np.empty((len(other), len(ARMS)))
    for arm, name in enumerate(ARMS):
        print(f"Estimating conditional earnings for {name}", flush=True)
        reg = regress_instance("RandomForest", {**settings, "random_state": SEED + arm + 1})
        reg.fit(x0[a0 == arm], y0[a0 == arm])
        reg.set_params(n_jobs=1)
        mu[:, arm] = reg.predict(x1)
    assert np.allclose(ps.sum(axis=1), 1) and np.isfinite(mu).all()
    return mu, ps


def policy_scores(y, a, mu, ps, floor=PROPENSITY_FLOOR):
    """For each arm, add its inverse-probability-weighted observable residual."""
    scores = mu.copy()
    i = np.arange(len(a))
    scores[i, a] += (y - mu[i, a]) / np.maximum(ps[i, a], floor)
    return scores


def diagnostics(y, a, mu, ps):
    observed = ps[np.arange(len(a)), a]
    return {
        "observed_probability_quantiles": np.quantile(observed, [0, .01, .5, .99, 1]).tolist(),
        "observed_probabilities_below_floor": int((observed < PROPENSITY_FLOOR).sum()),
        "arm_probability_first_percentile": np.quantile(ps, .01, axis=0).tolist(),
        "arm_probability_minimum": ps.min(axis=0).tolist(),
        "rows_with_any_arm_below_floor": int((ps.min(axis=1) < PROPENSITY_FLOOR).sum()),
        "multiclass_log_loss": float(log_loss(a, ps, labels=range(len(ARMS)))),
        "observed_outcome_rmse": float(np.sqrt(np.mean((y - mu[np.arange(len(a)), a]) ** 2))),
    }
