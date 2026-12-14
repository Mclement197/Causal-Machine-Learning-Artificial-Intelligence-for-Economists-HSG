"""Five-arm SECO design. Only fit/validation rows enter model selection."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import require
from .data import group_counts


def partition(c, frame):
    s = c.seco
    a = frame.ptype.to_numpy(int)
    main, test = train_test_split(np.arange(len(a)), test_size=s["test_share"],
                                  random_state=c.seed, stratify=a)
    fit, valid = train_test_split(main, test_size=s["validation_share"],
                                  random_state=c.seed+1, stratify=a[main])
    ids = np.r_[fit, valid, test]
    require(np.array_equal(np.sort(ids), np.arange(len(a))), "Invalid partition")
    for idx in (fit, valid, test):
        group_counts(a[idx], range(5), 2*c.full.folds, "SECO partition")
    training = frame.iloc[np.r_[fit, valid]].reset_index(drop=True)
    splitter = StratifiedKFold(c.full.folds, random_state=c.seed+2, shuffle=True)
    folds = list(splitter.split(fit, a[fit]))
    # Validation predictions use the whole development set. No validation outcomes
    # can feed back into the OOF predictions used to train either tree.
    folds.append((np.arange(len(fit)), np.arange(len(fit), len(training))))
    for learn, hold in folds:
        counts = pd.crosstab(training.voc_deg.iloc[learn], training.ptype.iloc[learn])
        require(counts.shape == (3,5) and counts.loc[[0,1]].min().min() > 0
                and counts.loc[2,[0,1]].min() > 0 and counts.loc[2,[2,3,4]].sum() == 0,
                "Recheck empirical degree support before using the SECO design")
        require(not np.intersect1d(learn, hold).size, "OOF leakage")
    return training, frame.iloc[test].reset_index(drop=True), folds, len(fit)


def predict(c, train, hold, target):
    """Histogram binning and all learner state are estimated on the fit rows only."""
    columns = c.features.controls
    x = train[columns].to_numpy(float)
    z = hold[columns].to_numpy(float)
    a = train.ptype.to_numpy(int)
    params = dict(max_iter=c.full.trees, max_leaf_nodes=15, min_samples_leaf=40,
                  learning_rate=.08, l2_regularization=2., early_stopping=False,
                  random_state=c.seed, categorical_features=[v in c.features.categorical for v in columns])
    if target == "propensity":
        model = HistGradientBoostingClassifier(**params).fit(x, a)
        require(np.array_equal(model.classes_, np.arange(5)), "Misordered action probabilities")
        values = model.predict_proba(z)
        # Respect empty degree cells even if the booster smooths over them.
        values[hold.voc_deg.to_numpy() == 2, 2:] = 0
        values /= values.sum(axis=1, keepdims=True)
    else:
        spec = c.outcomes[target]
        binary = spec.kind == "indicator"
        y = train[spec.columns[0]].to_numpy(float)
        if binary:
            y = (y == int(spec.event)).astype(int)
        values = np.empty((len(hold), 5))
        for arm in range(5):
            mask = a == arm
            if np.ptp(y[mask]) == 0:
                values[:,arm] = y[mask][0]
                continue
            cls = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
            model = cls(**params).fit(x[mask], y[mask])
            values[:,arm] = model.predict_proba(z)[:,1] if binary else model.predict(z)
    require(np.isfinite(values).all(), f"Invalid {target} predictions")
    return values


def execute(c, frame, store, step):
    from . import seco_effects as effects
    main, test, folds, n = partition(c, frame)
    fit, valid = main.iloc[:n], main.iloc[n:].reset_index(drop=True)
    split = "seco/split"

    def save_split(out):
        labels = np.empty(len(main), dtype=int)
        for i, (_, hold) in enumerate(folds):
            labels[hold] = i
        pd.concat([main[["pers","ptype"]].assign(fold=labels, role=np.where(labels == c.full.folds, "validation","fit")),
                   test[["pers","ptype"]].assign(fold=-1, role="test")]).to_csv(out/"splits.csv", index=False)

    store.task(split, save_split)
    deps = [split]

    def checkpoint(key, build):
        return store.task("seco/"+key, build, deps)

    def predictions(target, outer=False):
        values = np.empty((len(test if outer else main),5))
        parts = [(main, test, slice(None))] if outer else [
            (main.iloc[i], main.iloc[j], j) for i,j in folds]
        for k, (train, hold, idx) in enumerate(parts):
            key = f"seco/{target}/" + ("test" if outer else f"fold{k}")
            def save(out):
                np.save(out/"pred.npy", predict(c, train, hold, target), allow_pickle=False)
            dest = store.task(key, save, [split])
            deps.append(key)
            values[idx] = np.load(dest/"pred.npy", allow_pickle=False)
        return values

    if step == "outcome_audit":
        return checkpoint(step, lambda out: effects.outcomes(c, main, out))
    if step == "sample":
        return checkpoint(step, lambda out: effects.sample(c, fit, valid, test, out))
    ps = predictions("propensity")
    if step == "support":
        return checkpoint(step, lambda out: effects.support(c, main, ps, out))
    mu = predictions("employment9")
    if step == "effects":
        means = {"employment9": mu}
        for target in c.outcomes:
            if target not in means:
                means[target] = predictions(target)
        return checkpoint(step, lambda out: effects.average(c, main, ps, means, out))
    if step == "heterogeneity":
        return checkpoint(step, lambda out: effects.groups(c, main, ps, mu, out))

    from . import seco_policy
    rules = checkpoint("selection", lambda out: seco_policy.learn(
        c, fit, valid, mu[:n], mu[n:], ps[:n], ps[n:], out))
    if step == "selection":
        return rules
    deps.append("seco/selection")
    test_ps = predictions("propensity", True)
    test_mu = predictions("employment9", True)
    return checkpoint("value", lambda out: seco_policy.evaluate(
        c, fit, valid, test, mu[:n], mu[n:], test_mu, test_ps, rules, out,
        ps_fit=ps[:n], ps_valid=ps[n:]))
