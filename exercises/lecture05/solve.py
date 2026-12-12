"""Lecture 5: train decision trees on independent scores and evaluate frozen rules."""

from importlib.metadata import version
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exam.config import require
from exam.data import ALMP_FEATURE_LABELS, ALMP_LABELS, actions, mcf_features, outcome
from exam.files import write_json
from exercises.lecture05.scores import diagnostics, nuisance_predictions, partition, policy_scores


def mean_ci(values):
    mean = values.mean()
    margin = 1.959963984540054 * values.std(ddof=1) / np.sqrt(len(values))
    return float(mean), float(mean-margin), float(mean+margin)


def tree_and_leaves(raw_tree, people, n_train, decode, code_labels):
    """Independently replay mcf's splits, retaining original category labels."""
    nodes = {node[0]: node for node in raw_tree}
    assigned = np.full(len(people), -1, dtype=int)
    leaves = []

    def visit(node, indices, path):
        key = node[5]
        values = people[key].to_numpy()[indices]
        if key in decode:
            # Binary categorical inputs use MCF's equivalent ordered split.
            cut = (sorted(int(v) for v in node[7]) if node[6] == "unord"
                   else [v for v in decode[key] if v <= node[7]])
            mask = np.isin(values, cut)
            categories = [decode[key][v] for v in cut]
            branch = {"feature": key, "categories": categories}
            names = ", ".join(code_labels.get(key, {}).get(v, v) for v in categories)
            conditions = [f"{key} in {{{names}}}", f"{key} outside {{{names}}}"]
        else:
            cut = float(node[7])
            mask = values <= cut
            branch = {"feature": key, "threshold": cut}
            conditions = [f"{key} ≤ {cut:g}", f"{key} > {cut:g}"]
        for side, direction in enumerate(("left", "right")):
            selected = indices[mask if side == 0 else ~mask]
            new_path = [*path, conditions[side]]
            if node[2+side] is None:
                action = int(node[8][side])
                assigned[selected] = action
                count = int((selected < n_train).sum())
                leaves.append(dict(conditions=new_path, action=action, n_train=count, n_test=len(selected)-count))
                branch[direction] = {"action": action}
            else:
                branch[direction] = visit(nodes[node[2+side]], selected, new_path)
        return branch

    root, = [node for node in raw_tree if node[1] is None]
    tree = visit(root, np.arange(len(people)), [])
    require((assigned >= 0).all(), "Incomplete policy tree")
    return tree, leaves, assigned


def fit_policy(x, train_scores, setting, depth, min_leaf, c, decode, labels):
    from mcf import OptimalPolicy

    p = c.policy
    cols = p.feature_sets[setting]
    unordered = [s for s in cols if len(decode.get(s, {})) > 2]
    names = [f"dr_score_{i}" for i in range(train_scores.shape[1])]
    identifier = c.data.id
    policy = OptimalPolicy(
        gen_method="policy_tree", gen_mp_parallel=1, pt_depth_tree_1=depth, pt_depth_tree_2=0,
        pt_no_of_evalupoints=p.grid, pt_eva_cat_mult=2, pt_min_leaf_size=min_leaf,
        var_x_name_ord=[s for s in cols if s not in unordered] or None,
        var_x_name_unord=unordered or None,
        var_polscore_name=names, var_id_name=identifier, gen_variable_importance=False,
        _int_with_output=False, _int_show_plots=False)
    n = len(train_scores)
    tree_input = x[[identifier, *cols]]
    train = tree_input.iloc[:n].copy()
    train[names] = train_scores
    fit, used = policy.solve(train)
    require(np.array_equal(used[identifier], train[identifier]), "MCF changed policy training IDs")
    test = policy.allocate(tree_input.iloc[n:].reset_index(drop=True))
    tree, leaves, allocation = tree_and_leaves(policy.pt_cfg.policy_tree, x, n, decode, labels)
    expected = np.r_[fit["allocation_df"].iloc[:, 0], test["allocation_df"].iloc[:, 0]]
    require(np.array_equal(allocation, expected), "Policy replay disagrees with MCF allocations")
    require(all(v["n_train"] >= min_leaf and len(v["conditions"]) <= depth for v in leaves),
            "Policy violates the specified leaf size or depth")
    return dict(id=f"{setting}_{depth}", set=setting, depth=depth, tree=tree, leaves=leaves), allocation


def score_frame(c, frame, split, y, a, mu, ps):
    _, train, test = split
    idx = np.r_[train, test]
    score = policy_scores(y[idx], a[idx], mu, ps, c.policy.propensity_floor)
    scores = pd.DataFrame({c.data.id: frame[c.data.id].iloc[idx].to_numpy(),
                           "split": np.where(np.arange(len(idx)) < len(train), "train", "test"),
                           "observed_outcome": y[idx], "observed_action": np.array(c.treatment.arms)[a[idx]]})
    for i, arm in enumerate(c.treatment.arms):
        for prefix, arr in [("mu", mu), ("p", ps), ("score", score)]:
            scores[f"{prefix}_{arm}"] = arr[:, i]
    return scores


def fit_scores(c, mode, frame, out, *, checkpoint=None):
    y = outcome(frame, c.outcomes[c.policy.outcome]).to_numpy()
    a = actions(frame, c.treatment).to_numpy()
    split = partition(a, c.policy)
    first, train, test = split
    splits = frame[[c.data.id]].copy()
    for ids, role in zip(split, ("nuisance", "train", "test"), strict=True):
        splits.loc[ids, "split"] = role
    if checkpoint is None:
        splits.to_csv(out/"splits.csv", index=False)
    else:
        checkpoint(("split",), lambda dest: splits.to_csv(dest/"splits.csv", index=False))
    mu, ps = nuisance_predictions(frame, y, a, first, np.r_[train, test], c, mode, checkpoint=checkpoint)
    scores = score_frame(c, frame, split, y, a, mu, ps)
    scores.to_csv(out/"scores.csv", index=False)
    write_json(out/"score-diagnostics.json", dict(n_nuisance=len(first), n_train=len(train), n_test=len(test),
               propensity_floor=c.policy.propensity_floor,
               holdout=diagnostics(y[test], a[test], mu[len(train):], ps[len(train):], c.policy.propensity_floor)))
    return split, y, a, mu, ps, scores


def load_scores(c, frame, src):
    y = outcome(frame, c.outcomes[c.policy.outcome]).to_numpy()
    a = actions(frame, c.treatment).to_numpy()
    split = partition(a, c.policy)
    _, train, test = split
    idx = np.r_[train, test]
    scores = pd.read_csv(src/"scores.csv", dtype={c.data.id: str, "observed_action": str}, keep_default_na=False,
                         float_precision="round_trip")
    require(np.array_equal(scores[c.data.id], frame[c.data.id].iloc[idx])
            and np.array_equal(scores.split, np.where(np.arange(len(idx)) < len(train), "train", "test"))
            and np.array_equal(scores.observed_outcome, y[idx])
            and np.array_equal(scores.observed_action, np.array(c.treatment.arms)[a[idx]]),
            "Saved policy scores do not match the configured splits, outcomes and actions")
    mu, ps = (scores[[prefix+arm for arm in c.treatment.arms]].to_numpy() for prefix in ("mu_", "p_"))
    return split, y, a, mu, ps, scores


def compute_results(c, frame, split, y_all, a_all, mu, ps, audit, mode, out, *, scores=None, only=None, checkpoint=None):
    p, t = c.policy, c.treatment
    first, train, test = split
    idx = np.r_[train, test]
    n = len(train)
    y, a = y_all[idx], a_all[idx]
    if scores is None:
        scores = score_frame(c, frame, split, y_all, a_all, mu, ps)
        scores.to_csv(out/"scores.csv", index=False)
    score = scores[["score_"+arm for arm in t.arms]].to_numpy()
    objective = score[:n] if p.direction == "maximize" else -score[:n]
    people = frame.iloc[idx].reset_index(drop=True)
    cols = list(dict.fromkeys(sum(p.feature_sets.values(), [])))
    x, decode = mcf_features(people, cols, c.features.categorical, np.arange(n), c.data.id)
    labels = ALMP_LABELS if c.data.adapter == "almp" else {}
    feature_labels = ALMP_FEATURE_LABELS if c.data.adapter == "almp" else {}
    min_leaf = max(2, int(np.ceil(n * p.min_leaf_share)))
    row = np.arange(len(y))
    arms = np.arange(len(t.arms))
    strata = frame[p.support_by].astype("str")
    table = pd.crosstab(strata.iloc[first], a_all[first]).reindex(columns=arms, fill_value=0)
    support = table.reindex(strata.iloc[idx], fill_value=0).to_numpy() > 0
    require(support[:, 0].all(), f"Control has no nuisance-sample support in a {p.support_by} stratum")
    values_by_id, allocations, policies, baselines, refits = {}, {}, [], [], []
    def record(item, alloc, values):
        for role, sl in [("train", slice(None, n)), ("test", slice(n, None))]:
            group, v = alloc[sl], values[sl]
            gain = v - score[sl, 0]
            chosen = ps[row[sl], group]
            summary = dict(n=len(v), value=v.mean(), gain_vs_control=gain.mean(),
                           shares=(np.bincount(group, minlength=len(arms))/len(v)).tolist(),
                           recommended_propensity_below_floor=int((chosen < p.propensity_floor).sum()),
                           recommended_propensity_zero=int((chosen == 0).sum()),
                           unsupported_action_count=int((~support[row[sl], group]).sum()))
            if c.data.adapter == "almp":  # retain the original dashboard schema
                summary.update(gain_vs_none=summary["gain_vs_control"],
                               unsupported_degree_action_count=summary["unsupported_action_count"])
            if role == "test":
                _, summary["lo"], summary["hi"] = mean_ci(v)
                _, summary["gain_lo"], summary["gain_hi"] = mean_ci(gain)
            item[role] = summary

    # The lecture reference includes these exploratory comparisons. A targeted
    # assessment question needs the prespecified paired holdout comparison.
    sensitivity = {str(v): policy_scores(y[n:], a[n:], mu[n:], ps[n:], v) for v in p.sensitivity_floors if only is None}

    def evaluate(item, alloc):
        record(item, alloc, score[row, alloc])
        if only is not None:
            return
        item["sensitivity"] = {k: s[np.arange(len(test)), alloc[n:]].mean() for k, s in sensitivity.items()}
        item["test_subgroups"] = []
        for col in p.subgroups:
            groups = people[col].iloc[n:].astype("str")
            for code in sorted(set(groups) | set(labels.get(col, {}))):
                group = alloc[n:][groups.eq(code)]
                shares = (np.bincount(group, minlength=len(arms))/len(group)).tolist() if len(group) else [None]*len(arms)
                item["test_subgroups"].append(dict(variable=col, code=code, label=labels.get(col, {}).get(code, code),
                                                   n=len(group), shares=shares))

    def saved(rule, calculate):
        def build(dest):
            item, alloc = calculate()
            if "tree" in item:
                evaluate(item, alloc)
            else:
                record(item, alloc, y if rule == "observed" else score[row, alloc])
            np.save(dest/"allocation.npy", alloc, allow_pickle=False)
            write_json(dest/"evaluation.json", item)
        if checkpoint:
            dest = checkpoint(rule, build)
        else:
            dest = out/"parts"/str(len(allocations))
            dest.mkdir(parents=True, exist_ok=True)
            build(dest)
        item = json.loads((dest/"evaluation.json").read_text("utf-8"))
        alloc = np.load(dest/"allocation.npy", allow_pickle=False)
        require(item["id"] == rule and alloc.shape == y.shape and np.isin(alloc, arms).all(), "Invalid saved policy")
        allocations[rule] = alloc
        values_by_id[rule] = y[n:] if rule == "observed" else score[row[n:], alloc[n:]]
        return item, alloc

    best = t.arms[int(objective.mean(axis=0).argmax())]
    for i, arm in enumerate(t.arms):
        if only is None or arm == only[1]:
            item, _ = saved(arm, lambda: (dict(id=arm, label="Always assign "+t.labels[arm]), np.full(len(y), i)))
            baselines.append(item)
    if only is None:
        item, _ = saved("observed", lambda: (dict(id="observed", label="Historical allocation"), a))
        baselines.append(item)
    for setting in p.feature_sets:
        for depth in p.depths:
            name = f"{setting}_{depth}"
            supported = "supported_" + name
            if only is not None and only[0] not in (name, supported):
                continue
            def fit(obj):
                return fit_policy(x, obj, setting, depth, min_leaf, c, decode, labels)
            item, allocation = saved(name, lambda: fit(objective))
            policies.append(item)
            needs_refit = not support[row[:n], allocation[:n]].all()
            def supported_rule():
                if needs_refit:
                    barrier = np.ptp(objective, axis=1).sum() + 1
                    constrained = np.where(support[:n], objective, objective.min(axis=1)[:, None] - barrier)
                    tree, alloc = fit(constrained)
                else:
                    tree, alloc = dict(item), allocation
                tree.update(id=supported, constrained_refit=needs_refit)
                require(support[row[:n], alloc[:n]].all(), "Constrained tree violates training support")
                tree["support_rule"] = f"If the tree action is unobserved in the nuisance {p.support_by} stratum, assign {t.control}"
                tree["fallback_count_test"] = int((~support[row[n:], alloc[n:]]).sum())
                alloc = np.where(support[row, alloc], alloc, 0)
                require(support[row, alloc].all(), "Constrained policy violated empirical support")
                return tree, alloc
            if (only is None and needs_refit) or (only is not None and only[0] == supported):
                item, _ = saved(supported, supported_rule)
                refits.append(item)
    contrasts = []
    for b, a_id in combinations(allocations, 2):
        diff, lo, hi = mean_ci(values_by_id[a_id] - values_by_id[b])
        disagree = allocations[a_id][n:] != allocations[b][n:]
        contrasts.append(dict(a=a_id, b=b, diff=diff, lo=lo, hi=hi, disagreement_count=int(disagree.sum()),
                              disagreement_share=disagree.mean()))
    if only is None:  # the reference exercise exports a wide table of all rules
        assignments = scores[[c.data.id, "split"]].copy()
        for key, alloc in allocations.items():
            assignments[key] = np.array(t.arms)[alloc]
        assignments.to_csv(out / "allocations.csv", index=False)
    arm_labels = [t.labels[k] for k in t.arms]
    counts = dict(variable=p.support_by, nuisance=table.to_numpy().tolist(),
                  full=pd.crosstab(strata, a_all).reindex(index=table.index, columns=arms, fill_value=0).to_numpy().tolist(),
                  levels=table.index.tolist(), actions=arm_labels,
                  method="Empirical nuisance-sample support, not programme eligibility.")
    result = dict(meta=dict(n_total=len(frame), n_nuisance=len(first), n_train=n, n_test=len(test), seed=p.seed,
                          arm_labels=arm_labels, feature_labels={k: feature_labels.get(k, k) for k in cols}, feature_sets=p.feature_sets,
                          code_labels=labels, grid=p.grid, min_leaf_size=min_leaf, mcf_version=version("mcf"),
                          scikit_learn_version=version("scikit-learn"), rf_trees=mode.policy_trees,
                          propensity_floor=p.propensity_floor, best_fixed_train=best, nuisance_covariates=c.controls("policy"),
                          audit=audit, units=c.outcomes[p.outcome].units, outcome=p.outcome, direction=p.direction,
                          inference="Prespecified fixed rules; pointwise 95% paired holdout intervals conditional on training."),
                policies=policies, baselines=baselines, contrasts=contrasts, support_refits=refits,
                support_counts=counts,
                diagnostics={role: diagnostics(y[s], a[s], mu[s], ps[s], p.propensity_floor)
                             for role, s in [("train", slice(None, n)), ("test", slice(n, None))]})
    if p.support_by == "voc_deg":
        result["degree_action_counts"] = dict(counts, degrees=counts["levels"])
    return result


def run(c, mode, frame, out, audit):
    split, y, a, mu, ps, scores = fit_scores(c, mode, frame, out)
    result = compute_results(c, frame, split, y, a, mu, ps, dict(audit, source_sha256=audit["sha256"]),
                             mode, out, scores=scores)
    write_json(out / "results.json", result)
    return {"split_file": "splits.csv", "score_file": "scores.csv", "best_fixed_train": result["meta"]["best_fixed_train"],
            "support_by": c.policy.support_by, "direction": c.policy.direction}


if __name__ == "__main__":
    from pipeline import lecture_main
    lecture_main("policy")
