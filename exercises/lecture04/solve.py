"""Lecture 4, slides 38–40. Estimate ALMP effect heterogeneity with mcf 0.11.

From the repository root: uv run python exercises/lecture04/solve.py
The JSON contains aggregates only. Intermediate MCF files live in a temporary folder.
"""

import argparse
from importlib.metadata import version
import sys
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from mcf import ModifiedCausalForest
from scipy.stats import norm
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

# Each lecture can be run directly from its own script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from almp_fingerprint import csv_sha256


SEED = 4145
OUTCOMES = ["earnings", "employment"]
ORDERED = [
    "age", "sex", "school", "voc_deg", "reg_al", "reg_prg", "reg_ser", "reg_pro",
    "sect_al", "prof_al", "specia_cw", "lmp_cw", "empl_x0", "unem_x0", "earn_x0",
    *[f"earnx{year}_{q}" for year in (1, 2) for q in range(1, 5)],
]
UNORDERED = ["nation", "region", *[f"emplx{y}_{q}" for y in (1, 2) for q in range(1, 5)]]
LABELS = {"sex": {1: "Women", 2: "Men"},
          "voc_deg": {0: "No vocational degree", 1: "Below university", 2: "University"},
          "nation": {1: "Local", 2: "Other European", 3: "Asian", 4: "African", 5: "American"}}
PROFILE = {"prior_earnings": "earn_x0", "prior_employment_months": "empl_x0",
           "schooling": "school", "caseworker_prospects": "lmp_cw",
           "regional_unemployment": "reg_al"}


def prepare(path):
    data = pd.read_csv(path)
    data.columns = data.columns.str.lower()
    if data.pers.duplicated().any() or data.isna().any().any():
        raise ValueError("The supplied data changed. Audit duplicate people and missing values.")
    if not (set(data.ptype.unique()) == {0, 1, 2, 3, 4}
            and set(data.emplx9_4.unique()) == {1, 2, 3}):
        raise ValueError("Unexpected programme or employment codes")
    if not np.allclose(data.empl_x0 + data.unem_x0 + data.olf_x0, 120):
        raise ValueError("The baseline labour history identity changed")
    if not np.allclose(data.reg_agri + data.reg_pro + data.reg_ser, 100):
        raise ValueError("The regional sector share identity changed")
    analysis_columns = pd.DataFrame({"treated": (data.ptype != 0).astype(int),
                                     "earnings": data.earnx9_4,
                                     "employment": (data.emplx9_4 == 1).astype(int)})
    data = pd.concat([data, analysis_columns], axis=1)
    cancelled = data[[f"c_t{i}" for i in range(1, 5)]].any(axis=1)
    audit = dict(source_rows=len(data), unique_people=int(data.pers.nunique()),
                 treated=int(data.treated.sum()), untreated=int((data.treated == 0).sum()),
                 duplicate_ids=int(data.pers.duplicated().sum()), missing_cells=int(data.isna().sum().sum()),
                 cancellations=int(cancelled.sum()), cancelled_untreated=int((cancelled & (data.treated == 0)).sum()),
                 nonemployed_positive_earnings=int(((data.employment == 0) & (data.earnings > 0)).sum()),
                 sha256=csv_sha256(path))
    return data[["pers", "treated", *OUTCOMES, *ORDERED, *UNORDERED]], audit


def estimate(data, scratch, args):
    # A disjoint, random evaluation cohort supplies the covariate distribution for prediction.
    train, evaluate = train_test_split(data, test_size=0.2, stratify=data.treated, random_state=SEED)
    forest = ModifiedCausalForest(
        var_d_name="treated", var_id_name="pers", var_y_name=OUTCOMES, var_y_tree_name="earnings",
        var_x_name_ord=ORDERED, var_x_name_unord=UNORDERED,
        var_z_name_ord=["sex", "voc_deg", "age"], var_z_name_unord=["nation"],
        cf_boot=args.trees, cf_n_min_min=35, cf_n_min_max=35, cf_n_min_treat=5,
        cf_random_thresholds=4, cf_match_nn_prog_score=True,
        cs_type=2, cs_min_p=0.025, lc_cs_cv=False, lc_cs_share=0.25, lc_estimator="RandomForestNminl5",
        p_bt_yes=False, p_gates_smooth=False, p_max_cats_z_vars=30,
        post_plots=False, post_tree=False, post_random_forest_vi=False, post_bin_corr_yes=False,
        post_kmeans_yes=True, post_kmeans_no_of_groups=[2, 3, 4, 5], post_kmeans_replications=10,
        gen_mp_parallel=args.jobs, gen_outpath=str(scratch), gen_output_type=1,
        _int_mp_backend="sequential" if args.jobs == 1 else "joblib",
        _int_mp_memmap_dir=scratch / "memmap", _int_verbose=False, _int_show_plots=False,
        _int_dpi=72, _int_descriptive_stats=False,
    )
    print(f"Training {args.trees} trees from {len(train):,} people", flush=True)
    forest.train(train.copy())
    print(f"Predicting for {len(evaluate):,} held-out people", flush=True)
    # The prediction file contains no outcomes or treatment assignment.
    results = forest.predict(evaluate[["pers", *ORDERED, *UNORDERED]].copy())
    return forest, results, train, evaluate


def ci(value, se):
    margin = norm.ppf(0.975) * se
    return float(value - margin), float(value + margin)


def aggregate(forest, results, train, evaluate, audit, root, args):
    effects = results["iate_names_dic"][1]["names_iate"]
    if len(effects) != 2 or len(results["ate_effect_list"]) != 1:
        raise ValueError("Unexpected effect dimensions")
    people = results["iate_data_df"]
    held_out = evaluate.set_index("pers").loc[people["pers"]].reset_index()
    if not np.array_equal(held_out.pers, people.pers) or not held_out.pers.is_unique:
        raise ValueError("Evaluation people and forest output do not align")
    if [name.removesuffix("_lc") for name in forest.var_cfg.y_name] != OUTCOMES:
        raise ValueError(f"Unexpected outcome order: {forest.var_cfg.y_name}")
    ate, gates, iates = [], [], {}
    for i, outcome in enumerate(OUTCOMES):
        value, se = (float(results[k][i, 0, 0]) for k in ("ate", "ate_se"))
        lo, hi = ci(value, se)
        ate.append(dict(outcome=outcome, estimate=value, se=se, lo=lo, hi=hi))
        groups = results["gate_names_values"]
        for j, feature in enumerate(groups["z_names_list"]):
            for g, level in enumerate(groups[feature]):
                values = [float(results[k][j][g, i, 0, 0]) for k in
                          ("gate", "gate_se", "gate_diff", "gate_diff_se")]
                est, err, diff, diff_err = values
                lo, hi = ci(est, err)
                diff_lo, diff_hi = ci(diff, diff_err)
                level = int(level)
                gates.append(dict(outcome=outcome, feature=feature, level=level,
                                  label=LABELS.get(feature, {}).get(level, str(level)),
                                  n=int((held_out[feature] == level).sum()), estimate=est, se=err,
                                  lo=lo, hi=hi, difference=diff, difference_se=diff_err,
                                  difference_lo=diff_lo, difference_hi=diff_hi))
        # Flag differences from the overall mean using a familywise correction across
        # all prespecified sex, vocational education, exact age and nationality levels.
        family = [row for row in gates if row["outcome"] == outcome]
        raw_p = [2 * norm.sf(abs(row["difference"] / row["difference_se"])) for row in family]
        adjusted = multipletests(raw_p, method="holm")[1]
        for row, p_value, corrected in zip(family, raw_p, adjusted):
            row.update(difference_p=float(p_value), difference_p_holm=float(corrected))
        estimates = people[effects[i]].to_numpy()
        hist, edges = np.histogram(estimates, bins=30)
        iates[outcome] = dict(n=len(estimates), mean=float(estimates.mean()), sd=float(estimates.std(ddof=1)),
                              negative_share=float((estimates < 0).mean()),
                              quantiles=[dict(p=p / 100, value=float(np.percentile(estimates, p)))
                                         for p in range(101)],
                              histogram=[dict(lo=float(l), hi=float(h), count=int(c))
                                         for l, h, c in zip(edges[:-1], edges[1:], hist)])

    # analyse() exports the sorted effects and densities in their original outcome units.
    print("Analysing sorted effects and distributions", flush=True)
    forest.analyse(results, new_keywords={"post_kmeans_yes": False})
    plot_dir = forest.p_cfg.paths["ate_iate_fig_pfad_csv"]
    for outcome, effect in zip(OUTCOMES, effects):
        # MCF supplies 16,000 smoothed ranks and 1,000 density points in the full run.
        # Retain representative plotted points, including the two endpoints, at full precision.
        suffix = effect.replace(" ", "") + "plotdat.csv"
        sorted_curve = pd.read_csv(plot_dir / ("Sorted" + suffix))
        indices = np.linspace(0, len(sorted_curve) - 1, 101).round().astype(int)
        iates[outcome]["mcf_sorted"] = [
            {"p": float(row.percentile) / 100, "value": float(row.effects)}
            for row in sorted_curve.iloc[indices].itertuples()]
        density = pd.read_csv(plot_dir / ("Density" + suffix))
        indices = np.linspace(0, len(density) - 1, 251).round().astype(int)
        iates[outcome]["mcf_density"] = [
            {"x": float(row.grid), "density": float(row.density)}
            for row in density.iloc[indices].itertuples()]
    # The package uses Euclidean distances. Give the two IATE dimensions equal scale
    # only for the second analyse() call, and retain original units in cluster summaries.
    scaled = dict(results)
    scaled_data = people.copy()
    for effect in effects:
        scaled_data[effect] = (people[effect] - people[effect].mean()) / people[effect].std(ddof=0)
    scaled["iate_data_df"] = scaled_data
    print("Clustering both standardized estimated effects with mcf.analyse", flush=True)
    clustered = forest.analyse(scaled, new_keywords={"post_kmeans_yes": True})
    labels_by_id = clustered["iate_data_df"].set_index("pers")["IATE_Cluster"]
    labels = held_out.pers.map(labels_by_id)
    if labels.isna().any():
        raise ValueError("Cluster labels missing for held-out individuals")
    details = held_out[list(PROFILE.values())].copy()
    details[OUTCOMES] = people[effects].to_numpy()
    clusters = []
    for group, rows in details.groupby(labels, sort=True):
        clusters.append(dict(cluster=int(group) + 1, n=len(rows),
                             earnings=float(rows.earnings.mean()), employment=float(rows.employment.mean()),
                             features={display: float(rows[col].mean()) for display, col in PROFILE.items()}))
    dml = pd.read_csv(root / "exercises" / "lecture3_ate_results.csv")
    dml = dml.rename(columns={"ATE": "estimate", "SE": "se", "CI_low": "lo", "CI_high": "hi"})
    dml.outcome = dml.outcome.map({"Y_earnings": "earnings", "Y_employed": "employment"})
    if len(dml) != 18 or dml.outcome.isna().any():
        raise ValueError("Unexpected Lecture 3 benchmark shape")
    # MCF's cs_t_share_deleted includes the sample reserved to fit the propensity model.
    # Count that design holdout separately from observations failing overlap.
    tree_half = len(train) // 2
    nuisance_share = forest.lc_cfg.cs_share
    cs_fit_n = sum(int(np.ceil(size * nuisance_share)) for size in (tree_half, len(train) - tree_half))
    on_support = int(forest.report["cs_t_obs_remain"])
    forest_fit_n = int(forest.cf_cfg.n_train)
    probs = results["common_support_probabilities"]["P1"]
    audit.update(train_n=len(train), evaluation_n=len(evaluate), support_n=len(people),
                 removed_evaluation=len(evaluate) - len(people), seed=SEED, trees=args.trees,
                 propensity_fit_n=cs_fit_n, training_off_support=len(train) - cs_fit_n - on_support,
                 local_centering_fit_n=on_support - forest_fit_n, forest_fit_n=forest_fit_n,
                 propensity_quantiles={str(q): float(probs.quantile(q)) for q in [0, .01, .5, .99, 1]},
                 variables_ordered=ORDERED, variables_unordered=UNORDERED,
                 minimum_propensity=0.025, cluster_candidate_k=[2, 3, 4, 5],
                 cluster_features=PROFILE, cluster_silhouette=float(silhouette_score(scaled_data[effects], labels)),
                 mcf_version=version("mcf"),
                 jobs=args.jobs)
    for target in OUTCOMES:
        for feature in LABELS.keys() | {"age"}:
            subset = [g for g in gates if g["feature"] == feature and g["outcome"] == target]
            if sum(g["n"] for g in subset) != len(people):
                raise ValueError(f"Incomplete groups for {target}, {feature}")
    return {"audit": audit, "ate": ate, "gates": gates, "iates": iates, "clusters": clusters,
            "lecture3": dml[["outcome", "group", "method", "estimate", "se", "lo", "hi"]].to_dict("records")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--repo-root", type=Path, default=here.parent.parent)
    parser.add_argument("--output", type=Path, default=here / "results.json")
    parser.add_argument("--trees", type=int, default=120)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    data, audit = prepare(args.repo_root / "data" / "ALMP_data.csv")
    # Joblib may still hold a temporary mapping on Windows when a worker shuts down.
    with tempfile.TemporaryDirectory(prefix="almp_mcf_", ignore_cleanup_errors=True) as temp, threadpool_limits(limits=2):
        trained = estimate(data, Path(temp) / "forest", args)
        report = aggregate(*trained, audit, args.repo_root, args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
