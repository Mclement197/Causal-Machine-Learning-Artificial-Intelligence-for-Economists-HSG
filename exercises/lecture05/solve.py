"""Solve Lecture 5 slides 45–47. Run from the repository with python exercises/lecture05/solve.py."""

import argparse
import sys
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from mcf import OptimalPolicy

# Each lecture can be run directly from its own script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from almp_fingerprint import csv_sha256

from scores import (
    ARMS, CATEGORICAL, FEATURES, FEATURE_LABELS, NUMERIC, N_TREES, PROPENSITY_FLOOR,
    SEED, diagnostics, load_data, nuisance_predictions, partition, policy_scores,
)


GRID = 12
MIN_LEAF = 240  # One percent of the 24,000 policy training cases, same for every tree.
SCORE_NAMES = ["score_none", "score_training", "score_employment"]
ARM_IDS = ["none", "training", "employment"]
CODES = {"sex": {1: "female", 2: "male"},
         "voc_deg": {0: "no degree", 1: "below university", 2: "university"},
         "nation": {1: "local", 2: "other European", 3: "Asian", 4: "African", 5: "American"}}


def mean_ci(values):
    mean = float(values.mean())
    margin = 1.959963984540054 * values.std(ddof=1) / np.sqrt(len(values))
    return mean, mean - margin, mean + margin


def describe_allocation(assigned, values, none, inference):
    shares = (np.bincount(assigned, minlength=len(ARMS)) / len(assigned)).tolist()
    result = {"n": len(assigned), "value": float(values.mean()), "shares": shares,
              "gain_vs_none": float(np.mean(values - none))}
    if inference:
        _, result["lo"], result["hi"] = mean_ci(values)
        _, result["gain_lo"], result["gain_hi"] = mean_ci(values - none)
    return result


def tree_and_leaves(raw_tree, people, n_train):
    """Serialize the exact mcf split rules and independently replay each branch."""
    nodes = {node[0]: node for node in raw_tree}
    assigned = np.full(len(people), -1, dtype=int)
    leaves = []

    def visit(node, index, path):
        key = node[5]
        values = people[key].to_numpy()[index]
        names = CODES.get(key)
        if node[6] == "unord":
            threshold = sorted(int(v) for v in node[7])
            left = np.isin(values, threshold)
            branch = {"feature": key, "categories": threshold}
            left_codes = threshold
        else:
            threshold = float(node[7])
            left = values <= threshold
            branch = {"feature": key, "threshold": threshold}
            left_codes = [v for v in names if v <= threshold] if names else []
        for side, direction, mask in [(0, "left", left), (1, "right", ~left)]:
            if names:
                selected = [label for code, label in names.items() if (code in left_codes) == (side == 0)]
                condition = f"{FEATURE_LABELS[key]}: {', '.join(selected)}"
            else:
                op = "≤" if side == 0 else ">"
                cut = np.format_float_positional(threshold, trim="-")
                condition = f"{FEATURE_LABELS[key]} {op} {cut}"
            selected_index = index[mask]
            new_path = [*path, condition]
            if node[2 + side] is None:
                action = int(node[8][side])
                assigned[selected_index] = action
                leaf_train = int((selected_index < n_train).sum())
                leaves.append({"conditions": new_path, "action": action, "n_train": leaf_train,
                               "n_test": len(selected_index) - leaf_train})
                branch[direction] = {"action": action}
            else:
                branch[direction] = visit(nodes[node[2 + side]], selected_index, new_path)
        return branch

    root, = [node for node in raw_tree if node[1] is None]
    tree = visit(root, np.arange(len(people)), [])
    assert (assigned >= 0).all()
    return tree, leaves, assigned


def fit_policy(people, score, n_train, setting, depth):
    variables = FEATURES[setting]
    policy = OptimalPolicy(
        gen_method="policy_tree", gen_mp_parallel=1,
        pt_depth_tree_1=depth, pt_depth_tree_2=0, pt_no_of_evalupoints=GRID,
        pt_eva_cat_mult=2, pt_min_leaf_size=MIN_LEAF,
        var_x_name_ord=[key for key in variables if key != "nation"],
        var_x_name_unord=["nation"] if "nation" in variables else None,
        var_polscore_name=SCORE_NAMES, var_id_name="pers",
        gen_variable_importance=False, _int_with_output=False, _int_show_plots=False,
    )
    tree_input = people[["pers", *variables]].copy().reset_index(drop=True)
    train_input = tree_input.iloc[:n_train].copy()
    train_input[SCORE_NAMES] = score[:n_train]
    fit, used = policy.solve(train_input)
    if not np.array_equal(used.pers, train_input.pers):
        raise ValueError("The optimiser changed the training-row alignment.")
    # Held-out recommendations may use only policy covariates and the row identifier.
    test_allocation = policy.allocate(tree_input.iloc[n_train:].reset_index(drop=True))
    fit_allocation = fit["allocation_df"].iloc[:, 0].to_numpy(dtype=int)
    test_allocation = test_allocation["allocation_df"].iloc[:, 0].to_numpy(dtype=int)
    tree, leaves, assigned = tree_and_leaves(policy.pt_cfg.policy_tree, people, n_train)
    np.testing.assert_array_equal(assigned, np.r_[fit_allocation, test_allocation])
    assert sum(leaf["n_train"] for leaf in leaves) == n_train
    assert all(leaf["n_train"] >= MIN_LEAF for leaf in leaves)
    assert max(len(leaf["conditions"]) for leaf in leaves) <= depth
    return {"id": f"{setting}_{depth}", "set": setting, "depth": depth, "tree": tree,
            "leaves": leaves}, assigned


def compute_results(frame, audit, split, mu, ps):
    first, train, test = split
    n_train = len(train)
    people = frame.iloc[np.r_[train, test]].rename(columns=str.lower).reset_index(drop=True)
    y = people.earnx9_4.to_numpy()
    actions = people.action.to_numpy()
    score = policy_scores(y, actions, mu, ps)
    row = np.arange(len(people))
    train_slice, test_slice = slice(None, n_train), slice(n_train, None)
    if not np.isfinite(score).all():
        raise ValueError("Invalid policy score.")
    holdout = {}
    holdout_allocations = {}
    policies, baselines, contrasts, support_refits = [], [], [], []
    # Estimate empirical support using only nuisance-training data. A zero cell
    # makes the welfare of that assignment in that stratum depend on extrapolation.
    degree_codes = list(CODES["voc_deg"])
    degree_support = pd.crosstab(frame.iloc[first].VOC_DEG, frame.iloc[first].action)
    degree_support = degree_support.reindex(index=degree_codes, columns=range(len(ARMS)), fill_value=0)
    availability = degree_support.loc[people.voc_deg].to_numpy() > 0
    if not availability[:, 0].all():
        raise ValueError("The no-programme benchmark must have support in every degree stratum.")

    def record(item, allocation, outcome_values):
        item["train"] = describe_allocation(allocation[train_slice], outcome_values[train_slice],
                                            score[train_slice, 0], False)
        item["test"] = describe_allocation(allocation[test_slice], outcome_values[test_slice],
                                           score[test_slice, 0], True)
        recommended_prob = ps[row, allocation][test_slice]
        item["test"]["recommended_propensity_below_floor"] = int((recommended_prob < PROPENSITY_FLOOR).sum())
        item["test"]["recommended_propensity_zero"] = int((recommended_prob == 0).sum())
        unsupported = ~availability[row, allocation]
        item["train"]["unsupported_degree_action_count"] = int(unsupported[train_slice].sum())
        item["test"]["unsupported_degree_action_count"] = int(unsupported[test_slice].sum())
        holdout[item["id"]] = outcome_values[test_slice]
        holdout_allocations[item["id"]] = allocation[test_slice]

    for arm, (code, label) in enumerate(zip(ARM_IDS, ARMS)):
        entry = {"id": code, "label": f"Always assign {label.lower()}"}
        record(entry, np.full(len(y), arm), score[:, arm])
        baselines.append(entry)
    historical = {"id": "observed", "label": "Historical allocation"}
    record(historical, actions, y)
    baselines.append(historical)
    best_fixed = max(baselines[:len(ARMS)], key=lambda b: b["train"]["value"])["id"]

    test_people = people.iloc[n_train:]
    for setting in FEATURES:
        for depth in [2, 3]:
            print(f"Optimising {setting} policy, depth {depth}", flush=True)
            entry, allocation = fit_policy(people, score, n_train, setting, depth)
            values = score[row, allocation]
            record(entry, allocation, values)
            entry["sensitivity"] = {}
            for floor in (0.01, 0.05):
                alternative = policy_scores(y[test_slice], actions[test_slice], mu[test_slice], ps[test_slice], floor)
                v = alternative[np.arange(len(test)), allocation[test_slice]]
                entry["sensitivity"][str(floor)] = float(v.mean())
            entry["test_subgroups"] = []
            for var in ("sex", "nation"):
                for code, name in CODES[var].items():
                    group = test_people[var].to_numpy() == code
                    group_allocation = allocation[test_slice][group]
                    entry["test_subgroups"].append({
                        "variable": var, "code": code, "label": name, "n": int(group.sum()),
                        "shares": (np.bincount(group_allocation, minlength=3) / group.sum()).tolist(),
                    })
            policies.append(entry)

    # Refit any unconstrained tree that crosses an empirical zero cell in training.
    # A single forbidden training assignment must outweigh every feasible score improvement.
    fit_score = score.copy()
    barrier = float(np.ptp(score[train_slice], axis=1).sum()) + 1
    floor_by_person = score.min(axis=1) - barrier
    fit_score = np.where(availability, fit_score, floor_by_person[:, None])
    for policy in policies:
        if policy["train"]["unsupported_degree_action_count"] > 0:
            setting, depth = policy["set"], policy["depth"]
            print(f"Checking degree-stratum support constraint for {setting}, depth {depth}", flush=True)
            refit, allocation = fit_policy(people, fit_score, n_train, setting, depth)
            refit["id"] = "supported_" + policy["id"]
            if not availability[row[train_slice], allocation[train_slice]].all():
                raise RuntimeError("Constrained search retained an unsupported training assignment.")
            record(refit, allocation, score[row, allocation])
            support_refits.append(refit)

    pairs = [("expanded_2", "restricted_2"), ("expanded_3", "restricted_3"),
             ("restricted_3", "restricted_2"), ("expanded_3", "expanded_2")]
    pairs += [(entry["id"], base["id"]) for entry in policies for base in baselines]
    pairs += [(entry["id"], other) for entry in support_refits
              for other in (f"{entry['set']}_{entry['depth']}", "expanded_2", "training")
              if other != entry["id"]]
    pairs = list(dict.fromkeys(pairs))
    for a, b in pairs:
        diff, lo, hi = mean_ci(holdout[a] - holdout[b])
        disagree = holdout_allocations[a] != holdout_allocations[b]
        contrasts.append({"a": a, "b": b, "diff": diff, "lo": lo, "hi": hi,
                          "disagreement_count": int(disagree.sum()),
                          "disagreement_share": float(disagree.mean())})
    return {
        "meta": {
            "n_total": len(frame), "n_nuisance": len(first), "n_train": len(train), "n_test": len(test),
            "seed": SEED, "arm_labels": ARMS, "feature_labels": FEATURE_LABELS, "feature_sets": FEATURES,
            "code_labels": CODES, "grid": GRID, "min_leaf_size": MIN_LEAF,
            "mcf_version": version("mcf"), "scikit_learn_version": version("scikit-learn"),
            "rf_trees": N_TREES, "propensity_floor": PROPENSITY_FLOOR, "best_fixed_train": best_fixed,
            "nuisance_covariates": [*NUMERIC, *CATEGORICAL], "audit": audit,
            "units": "Average monthly earnings during Q4 19X9, in unspecified local currency.",
            "inference": "Pointwise 95% normal intervals for fixed policies using independent test-case scores and paired case-level differences. Conditional on training; no multiplicity correction.",
            "method": "Multi-action augmented inverse-probability-weighted scores, separate outcome forests per action, multiclass propensity forest, and mcf OptimalPolicy. Nuisance training, policy training and final evaluation have disjoint participants.",
        },
        "policies": policies, "baselines": baselines, "contrasts": contrasts,
        "support_refits": support_refits,
        "degree_action_counts": {
            "nuisance": degree_support.to_numpy().tolist(),
            "full": pd.crosstab(frame.VOC_DEG, frame.action).reindex(
                index=degree_codes, columns=range(len(ARMS)), fill_value=0).to_numpy().tolist(),
            "degrees": degree_codes, "actions": ARMS,
            "method": "Zero degree-by-action cells are determined on the independent nuisance sample. Supplementary policy-tree fits forbid these combinations in the policy training data; held-out counts are audited separately.",
        },
        "diagnostics": {"train": diagnostics(y[train_slice], actions[train_slice], mu[train_slice], ps[train_slice]),
                        "test": diagnostics(y[test_slice], actions[test_slice], mu[test_slice], ps[test_slice])},
    }


def save_results(results, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=output.parent,
                            prefix=output.name, suffix=".tmp") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(stream.name, output)


def main():
    local = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=local.parents[1])
    parser.add_argument("--output", type=Path, default=local / "results.json")
    parser.add_argument("--jobs", type=int, default=6, help="Worker threads for the first-stage forests")
    args = parser.parse_args()
    frame, audit = load_data(args.repo_root)
    audit["source_sha256"] = csv_sha256(args.repo_root / "data" / "ALMP_data.csv")
    split = partition(frame)
    first, train, test = split
    mu, ps = nuisance_predictions(frame, first, np.r_[train, test], args.jobs)
    save_results(compute_results(frame, audit, split, mu, ps), args.output)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
