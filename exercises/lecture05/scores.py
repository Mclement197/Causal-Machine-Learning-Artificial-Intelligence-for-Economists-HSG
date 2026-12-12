"""Independent first stages and multi-action doubly robust scores (Lecture 5)."""

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from exam.config import require
from exam.data import group_counts, preprocessor


def partition(a, p):
    first, rest = train_test_split(np.arange(len(a)), train_size=p.nuisance_share,
                                   random_state=p.seed, stratify=a)
    train, test = train_test_split(rest, test_size=p.test_share/(1-p.nuisance_share),
                                   random_state=p.seed+1, stratify=a[rest])
    require(len(np.unique(np.r_[first, train, test])) == len(a), "Policy partitions overlap")
    return first, train, test


def nuisance_predictions(frame, y, a, first, other, c, mode, *, checkpoint=None):
    from mcf.mcf_estimation_generic import classif_instance, regress_instance

    cols = c.controls("policy")
    transform = preprocessor(cols, c.features.categorical + c.policy.extra_categorical)
    x0 = transform.fit_transform(frame.iloc[first][cols]).astype(np.float32)
    x1 = transform.transform(frame.iloc[other][cols]).astype(np.float32)
    y0, a0 = y[first], a[first]
    arms = np.arange(len(c.treatment.arms))
    group_counts(a0, arms, 2, "nuisance sample")
    params = dict(n_estimators=mode.policy_trees, max_features=.45, min_samples_leaf=14,
                  max_samples=.8, n_jobs=c.jobs, random_state=c.policy.seed)
    def propensity():
        model = classif_instance("RandomForestClass5", params)
        model.fit(x0, a0)
        require(np.array_equal(model.classes_, arms), "Probability columns and configured actions do not match")
        model.set_params(n_jobs=1)  # deterministic tree-summation order
        return model.predict_proba(x1)

    def regression(arm):
        reg = regress_instance("RandomForest", {**params, "random_state": c.policy.seed + int(arm) + 1})
        reg.fit(x0[a0 == arm], y0[a0 == arm])
        reg.set_params(n_jobs=1)
        return reg.predict(x1)

    def predictions(key, calculate, shape):
        def validated():
            values = calculate()
            require(values.shape == shape and np.isfinite(values).all(), f"Invalid policy nuisance predictions: {key}")
            if key == ("propensity",):
                require(np.all((values >= 0) & (values <= 1)) and np.allclose(values.sum(axis=1), 1),
                        "Invalid policy propensity probabilities")
            return values
        if checkpoint is None:
            return validated()
        dest = checkpoint(key, lambda out: np.save(out/"predictions.npy", validated(), allow_pickle=False))
        return np.load(dest/"predictions.npy", allow_pickle=False)

    ps = predictions(("propensity",), propensity, (len(other), len(arms)))
    mu = np.empty_like(ps)
    for arm in arms:
        mu[:, arm] = predictions(("outcome", c.treatment.arms[arm]), lambda: regression(arm), (len(other),))
    return mu, ps


def policy_scores(y, a, mu, ps, floor=.025):
    """One column per action, in configured order; floor only the observed residual weight."""
    y, a, mu, ps = map(np.asarray, (y, a, mu, ps))
    require(mu.ndim == 2 and mu.shape == ps.shape and y.shape == a.shape == (len(mu),),
            "Misaligned outcome, action, propensity or outcome predictions")
    require(np.issubdtype(a.dtype, np.integer) and np.all((a >= 0) & (a < mu.shape[1])), "Invalid action index")
    require(0 < floor < 1 and np.isfinite(mu).all() and np.isfinite(y).all() and np.all((ps >= 0) & (ps <= 1))
            and np.allclose(ps.sum(axis=1), 1), "Invalid nuisance probabilities, outcomes or floor")
    score = mu.astype(float, copy=True)
    row = np.arange(len(y))
    score[row, a] += (y - mu[row, a]) / np.maximum(ps[row, a], floor)
    return score


def diagnostics(y, a, mu, ps, floor):
    chosen = np.arange(len(a)), a
    observed = ps[chosen]
    return dict(observed_probability_quantiles=np.quantile(observed, [0, .01, .5, .99, 1]).tolist(),
                observed_probabilities_below_floor=int((observed < floor).sum()),
                arm_probability_first_percentile=np.quantile(ps, .01, axis=0).tolist(),
                arm_probability_minimum=ps.min(axis=0).tolist(),
                rows_with_any_arm_below_floor=int((ps.min(axis=1) < floor).sum()),
                multiclass_log_loss=log_loss(a, ps, labels=range(ps.shape[1])),
                observed_outcome_rmse=np.sqrt(np.mean((y-mu[chosen])**2)))
