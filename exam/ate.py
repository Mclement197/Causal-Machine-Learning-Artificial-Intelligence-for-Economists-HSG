"""Lecture 3: cross-fitted nuisance predictions and DoubleML's binary IRM ATE."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import require
from .data import actions, code_values, group_counts, outcome, preprocessor
from .files import write_json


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
    g = Ridge(alpha=c.ate.ridge_alpha) if method == "ridge" else Lasso(alpha=c.ate.lasso_alpha, max_iter=30000)
    return (make_pipeline(clone(transform), StandardScaler(), g),
            make_pipeline(transform, StandardScaler(), LogisticRegression(max_iter=2000)), method, "L2 logistic")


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


def run(c, mode, frame, out, audit):
    a = c.ate
    cols = c.controls("ate")
    rows, overlap, split_rows, mappings, differences = [], [], [], [], []
    for label, part in populations(frame, c):
        x = part[cols]
        d = actions(part, c.treatment).ne(0).to_numpy(dtype=int)
        group_counts(d, [0, 1], 2 * mode.folds, f"ATE {label}")
        folds = list(StratifiedKFold(mode.folds, shuffle=True, random_state=c.seed).split(x, d))
        for k, (_, valid) in enumerate(folds):
            split_rows.append(pd.DataFrame({c.data.id: part[c.data.id].iloc[valid], "group": label, "validation_fold": k}))
        for method in a.methods:
            g, m, g_name, m_name = learners(c, mode, method, cols)
            ps = np.empty(len(d))
            for k, (train, valid) in enumerate(folds):
                m.fit(x.iloc[train], d[train])
                ps[valid] = m.predict_proba(x.iloc[valid])[:, 1]
                mappings.append(dict(group=label, method=method, fold=k, learner="propensity",
                                     features=m.steps[0][1].get_feature_names_out().tolist()))
            for arm in (0, 1):
                values = ps[d == arm]
                overlap.append(dict(group=label, method=method, treated=arm, n=len(values), minimum=values.min(),
                                    p01=np.quantile(values,.01), median=np.median(values), p99=np.quantile(values,.99),
                                    maximum=values.max(), outside_clip=int(((values < a.propensity_clip) |
                                                                           (values > 1-a.propensity_clip)).sum())))
            for target in a.outcomes:
                y = outcome(part, c.outcomes[target]).to_numpy(dtype=float)
                raw = {"ml_m": ps}
                for arm in (0, 1):
                    preds = np.empty(len(d))
                    for k, (train, valid) in enumerate(folds):
                        fit = train[d[train] == arm]
                        g.fit(x.iloc[fit], y[fit])
                        preds[valid] = g.predict(x.iloc[valid])
                        if target == a.outcomes[0]:
                            mappings.append(dict(group=label, method=method, fold=k, learner=f"outcome_arm_{arm}",
                                                 features=g.steps[0][1].get_feature_names_out().tolist()))
                    raw[f"ml_g{arm}"] = preds
                require(all(np.isfinite(v).all() for v in raw.values()), "Non-finite out-of-fold nuisance predictions")
                inference = estimate(y, d, folds, g, m, raw, a.propensity_clip)
                rows.append(dict(estimand="ATE", comparison=c.treatment.comparison, outcome=target,
                                 units=c.outcomes[target].units, group=label, population="analysis cohort (untrimmed)",
                                 method=method, outcome_learner=g_name, propensity_learner=m_name,
                                 n=len(d), treated=int(d.sum()), control=int(len(d)-d.sum()), **inference))
    estimates = pd.DataFrame(rows)
    for (target, method), group in estimates.groupby(["outcome", "method"]):
        for left, right in combinations(group[group.group != "All"].itertuples(), 2):
            delta = right.estimate - left.estimate
            se = np.hypot(left.se, right.se)
            differences.append(dict(outcome=target, method=method, contrast=f"{right.group} minus {left.group}",
                                    estimate=delta, se=se, lo=delta-norm.ppf(.975)*se, hi=delta+norm.ppf(.975)*se,
                                    p_value=2*norm.sf(abs(delta/se)) if se > 0 else None))
    estimates.to_csv(out / "estimates.csv", index=False)
    if differences:
        pd.DataFrame(differences).to_csv(out / "subgroup-differences.csv", index=False)
    pd.concat(split_rows).to_csv(out / "splits.csv", index=False)
    pd.DataFrame(overlap).to_csv(out / "overlap.csv", index=False)
    write_json(out / "features.json", mappings)
    return {"split_file": "splits.csv", "preprocessing": "Fold-local median + missing indicators, mode and one-hot categories; outcome fits arm-specific",
            "population": "Full analysis cohort within each named group; clipping probabilities excludes no rows",
            "propensity_clip": a.propensity_clip}
