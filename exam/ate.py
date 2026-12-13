"""Lecture 3: cross-fitted nuisance predictions and DoubleML's binary IRM ATE."""

from itertools import combinations
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import require
from .data import actions, code_values, group_counts, outcome, preprocessor
from .files import write_json
from .ate_report import difference


def populations(frame, c):
    yield "All", frame
    for label, code in c.ate.groups.items():
        values = code_values(frame[c.ate.group_by], c.ate.groups.values())
        yield label, frame.loc[values.eq(code)]


def learners(c, mode, method, cols):
    transform = preprocessor(cols, c.features.categorical + c.ate.extra_categorical)
    if method == "forest":
        params = dict(n_estimators=mode.trees, min_samples_leaf=10, max_features=.7, random_state=c.seed, n_jobs=c.jobs)
        return (make_pipeline(clone(transform), RandomForestRegressor(**params)),
                make_pipeline(transform, RandomForestClassifier(**params)), "random forest", "random forest")
    regressors = {
        "ridge": (Ridge(alpha=c.ate.ridge_alpha), "Ridge"),
        "ols": (LinearRegression(tol=1e-8), "OLS"),
        "lasso": (Lasso(alpha=c.ate.lasso_alpha, max_iter=30000), "LASSO"),
        "elastic_net": (ElasticNet(alpha=c.ate.lasso_alpha, l1_ratio=.5, max_iter=30000), "Elastic net"),
        "mlp": (MLPRegressor(hidden_layer_sizes=(32,), early_stopping=True, max_iter=200,
                             random_state=c.seed), "Neural network"),
        "mean": (DummyRegressor(strategy="mean"), "Arm mean"),
    }
    g, label = regressors[method]
    if c.ate.standardize_target:
        # Inverse transform before scoring, so penalties are comparable across
        # outcomes while the causal score remains in the original units.
        g = TransformedTargetRegressor(regressor=g, transformer=StandardScaler())
    return (make_pipeline(clone(transform), StandardScaler(), g),
            make_pipeline(transform, StandardScaler(), LogisticRegression(max_iter=2000)), label, "L2 logistic")


def estimate(y, d, folds, g, m, raw, clip):
    from doubleml import DoubleMLData, DoubleMLIRM
    from doubleml.utils import PSProcessorConfig

    # DoubleML's supported external_predictions interface lets sklearn fit named,
    # mixed-type DataFrames within each arm/fold. IRM requires an X matrix even
    # when all nuisances are supplied. This constant never enters a learner.
    data = DoubleMLData.from_arrays(np.ones((len(y), 1)), y, d)
    model = DoubleMLIRM(data, g, m, n_folds=len(folds), score="ATE", draw_sample_splitting=False,
                        ps_processor_config=PSProcessorConfig(clipping_threshold=clip))
    model.set_sample_splitting(folds)
    model.fit(external_predictions={data.d_cols[0]: {k: v[:, None] for k, v in raw.items()}})
    lo, hi = model.confint(level=.95).iloc[0]
    return dict(estimate=model.coef[0], se=model.se[0], lo=lo, hi=hi, p_value=model.pval[0])


def design(c, mode, part):
    x = part[c.controls("ate")]
    d = actions(part, c.treatment).ne(0).to_numpy(dtype=int)
    folds = list(StratifiedKFold(mode.folds, shuffle=True, random_state=c.seed).split(x, d))
    return x, d, folds


def propensity(c, mode, label, part, method, out):
    x, d, folds = design(c, mode, part)
    group_counts(d, [0, 1], 2 * mode.folds, f"ATE {label}")
    _, m, _, _ = learners(c, mode, method, list(x))
    ps = np.empty(len(d))
    splits = part[[c.data.id]].copy()
    splits["group"] = label
    fold_ids = np.empty(len(d), dtype=int)
    mappings, overlap = [], []
    for k, (train, valid) in enumerate(folds):
        m.fit(x.iloc[train], d[train])
        ps[valid] = m.predict_proba(x.iloc[valid])[:, 1]
        fold_ids[valid] = k
        mappings.append(dict(group=label, method=method, fold=k, learner="propensity",
                             features=m.steps[0][1].get_feature_names_out().tolist()))
    require(np.all((ps >= 0) & (ps <= 1)), "Invalid out-of-fold propensity")
    splits["validation_fold"] = fold_ids
    splits.to_csv(out/"splits.csv", index=False)
    np.save(out/"propensity.npy", ps, allow_pickle=False)
    bins = np.linspace(0., 1., 41)
    distribution = pd.DataFrame({"left": bins[:-1], "right": bins[1:]})
    for arm in (0, 1):
        values = ps[d == arm]
        distribution["treated" if arm else "control"] = np.histogram(values, bins)[0] / len(values)
        p = np.clip(values, c.ate.propensity_clip, 1-c.ate.propensity_clip)
        weights = 1 / (p if arm else 1-p)
        overlap.append(dict(group=label, method=method, treated=arm, n=len(values), minimum=values.min(),
                            p01=np.quantile(values,.01), median=np.median(values), p99=np.quantile(values,.99),
                            maximum=values.max(), effective_n=weights.sum()**2 / (weights @ weights),
                            outside_clip=int(((values < c.ate.propensity_clip) |
                                                                   (values > 1-c.ate.propensity_clip)).sum())))
    distribution.to_csv(out/"distribution.csv", index=False)
    pd.DataFrame(overlap).to_csv(out/"overlap.csv", index=False)
    write_json(out/"features.json", mappings)


def fit_outcome(c, mode, label, part, method, target, cache, out):
    cols = c.controls("ate")
    x, d, folds = design(c, mode, part)
    splits = pd.read_csv(cache/"splits.csv", dtype={c.data.id: str, "group": str}, keep_default_na=False)
    require(np.array_equal(splits[c.data.id], part[c.data.id]) and splits.group.eq(label).all(),
            "Saved propensity population differs")
    for k, (_, valid) in enumerate(folds):
        require(np.array_equal(np.flatnonzero(splits.validation_fold == k), valid), "Saved propensity folds differ")
    g, m, g_name, m_name = learners(c, mode, method, cols)
    y = outcome(part, c.outcomes[target]).to_numpy(dtype=float)
    raw = {"ml_m": np.load(cache/"propensity.npy", allow_pickle=False)}
    mappings = []
    for arm in (0, 1):
        preds = np.empty(len(d))
        for k, (train, valid) in enumerate(folds):
            fit = train[d[train] == arm]
            g.fit(x.iloc[fit], y[fit])
            preds[valid] = g.predict(x.iloc[valid])
            mappings.append(dict(group=label, method=method, fold=k, learner=f"outcome_arm_{arm}",
                                 features=g.steps[0][1].get_feature_names_out().tolist()))
        raw[f"ml_g{arm}"] = preds
    require(all(v.shape == d.shape and np.isfinite(v).all() for v in raw.values()), "Invalid out-of-fold predictions")
    factual = np.where(d, raw["ml_g1"], raw["ml_g0"])
    brier = np.mean((d-raw["ml_m"])**2)
    inference = estimate(y, d, folds, g, m, raw, c.ate.propensity_clip)
    row = dict(estimand="ATE", comparison=c.treatment.comparison, outcome=target, units=c.outcomes[target].units,
               group=label, population="analysis cohort (untrimmed)", method=method, outcome_learner=g_name,
               propensity_learner=m_name, n=len(d), treated=int(d.sum()), control=int(len(d)-d.sum()),
               outcome_rmse=np.sqrt(np.mean((y-factual)**2)), propensity_brier=brier,
               **inference)
    write_json(out/"estimate.json", row)
    write_json(out/"features.json", mappings)
    return row


def run(c, mode, frame, out, audit):
    a = c.ate
    rows, overlap, split_rows, mappings, differences = [], [], [], [], []
    for i, (label, part) in enumerate(populations(frame, c)):
        for j, method in enumerate(a.methods):
            cache = out/"parts"/str(i)/method
            cache.mkdir(parents=True)
            propensity(c, mode, label, part, method, cache)
            if j == 0:
                split_rows.append(pd.read_csv(cache/"splits.csv", dtype={c.data.id: str}, keep_default_na=False))
            overlap.extend(pd.read_csv(cache/"overlap.csv").to_dict("records"))
            mappings.extend(json.loads((cache/"features.json").read_text("utf-8")))
            for target in a.outcomes:
                dest = cache/target
                dest.mkdir()
                rows.append(fit_outcome(c, mode, label, part, method, target, cache, dest))
                if target == a.outcomes[0]:
                    mappings.extend(json.loads((dest/"features.json").read_text("utf-8")))
    estimates = pd.DataFrame(rows)
    for (target, method), group in estimates.groupby(["outcome", "method"]):
        for left, right in combinations(group[group.group != "All"].itertuples(), 2):
            differences.append(dict(outcome=target, method=method, **difference(right, left)))
    estimates.to_csv(out / "estimates.csv", index=False)
    if differences:
        pd.DataFrame(differences).to_csv(out / "subgroup-differences.csv", index=False)
    pd.concat(split_rows).to_csv(out / "splits.csv", index=False)
    pd.DataFrame(overlap).to_csv(out / "overlap.csv", index=False)
    write_json(out / "features.json", mappings)
    return {"split_file": "splits.csv", "preprocessing": "Fold-local median + missing indicators, mode and one-hot categories; outcome fits arm-specific",
            "population": "Full analysis cohort within each named group; clipping probabilities excludes no rows",
            "propensity_clip": a.propensity_clip}
