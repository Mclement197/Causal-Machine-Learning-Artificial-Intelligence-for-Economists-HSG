"""Lecture 4: honest modified causal forest, held-out effects and heterogeneity."""

from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import pairwise_distances_argmin, silhouette_score
from sklearn.model_selection import train_test_split
from statsmodels.stats.multitest import multipletests

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from exam.config import require
from exam.data import ALMP_LABELS, actions, group_counts, mcf_features, outcome
from exam.files import write_json


def estimate(c, mode, frame, scratch):
    from mcf import ModifiedCausalForest
    from numba import get_num_threads, set_num_threads

    f = c.cate
    cols = c.controls("cate")
    cats = [k for k in cols if k in c.features.categorical]
    d = actions(frame, c.treatment).ne(0).astype(int)
    train, test = train_test_split(np.arange(len(frame)), test_size=f.test_share, stratify=d, random_state=f.seed)
    group_counts(d.iloc[train], [0, 1], 4 * f.min_treated_leaf, "MCF train")
    x, decode = mcf_features(frame, cols, cats, train, c.data.id)
    # There is only one possible split of a binary category. MCF requires
    # its two numeric codes to be passed as ordered, also for GATEs.
    unordered = [k for k in cats if len(decode[k]) > 2]
    ordered = [k for k in cols if k not in unordered]
    fit = x.iloc[train].copy()
    fit["binary_treatment"] = d.iloc[train]
    for target in f.outcomes:
        fit[target] = outcome(frame.iloc[train], c.outcomes[target])
    forest = ModifiedCausalForest(
        var_d_name="binary_treatment", var_id_name=c.data.id, var_y_name=f.outcomes, var_y_tree_name=f.outcomes[0],
        var_x_name_ord=ordered or None, var_x_name_unord=unordered or None,
        var_z_name_ord=[k for k in f.groups if k in ordered] or None,
        var_z_name_unord=[k for k in f.groups if k in unordered] or None,
        cf_boot=mode.cate_trees, cf_n_min_min=f.min_leaf, cf_n_min_max=f.min_leaf, cf_n_min_treat=f.min_treated_leaf,
        cf_random_thresholds=4, cf_match_nn_prog_score=True,
        cs_type=2, cs_min_p=f.min_propensity, lc_cs_cv=False, lc_cs_share=.25, lc_estimator="RandomForestNminl5",
        p_bt_yes=False, p_gates_smooth=False, p_max_cats_z_vars=30, p_iate_se=f.individual_se,
        post_plots=False, post_tree=False, post_random_forest_vi=False, post_bin_corr_yes=False,
        post_kmeans_yes=False, post_kmeans_no_of_groups=[2, 3, 4, 5], post_kmeans_replications=10,
        _int_max_obs_kmeans=f.cluster_sample, gen_mp_parallel=c.jobs, gen_outpath=str(scratch), gen_output_type=1,
        _int_mp_backend="sequential" if c.jobs == 1 else "joblib",
        _int_mp_memmap_dir=scratch / "memmap", _int_verbose=False, _int_show_plots=False,
        _int_dpi=72, _int_descriptive_stats=False,
    )
    # MCF's prognostic-score matching runs a native Numba parallel loop in
    # the parent process. gen_mp_parallel limits its workers, not this pool.
    previous_threads = get_num_threads()
    try:
        set_num_threads(min(c.jobs, previous_threads))
        forest.train(fit)
        results = forest.predict(x.iloc[test].copy())  # only ID and pre-treatment X
    finally:
        set_num_threads(previous_threads)
    return forest, results, train, test, x, decode


def interval(value, se):
    require(np.isfinite(value) and np.isfinite(se) and se >= 0, "Invalid forest estimate or standard error")
    margin = norm.ppf(.975) * se
    return dict(estimate=float(value), se=float(se), lo=float(value-margin), hi=float(value+margin))


def group_effects(results, i, target, held, decode, c):
    rows = []
    levels = results["gate_names_values"]
    for j, feature in enumerate(levels["z_names_list"]):
        for g, level in enumerate(levels[feature]):
            val, se, diff, diff_se = (float(results[k][j][g, i, 0, 0]) for k in ("gate", "gate_se", "gate_diff", "gate_diff_se"))
            ci = interval(diff, diff_se)
            code = decode.get(feature, {}).get(level, level)
            if isinstance(code, (float, np.floating)) and code.is_integer():
                code = int(code)
            labels = ALMP_LABELS.get(feature, {}) if c.data.adapter == "almp" else {}
            rows.append(dict(outcome=target, units=c.outcomes[target].units, feature=feature, level=code,
                             label=labels.get(str(code), str(code)), n=int(held[feature].eq(level).sum()),
                             **interval(val, se), difference=diff, difference_se=diff_se,
                             difference_lo=ci["lo"], difference_hi=ci["hi"],
                             difference_p=float(2*norm.sf(abs(diff/diff_se))) if diff_se > 0 else None,
                             difference_p_holm=None))
    for feature in c.cate.groups:
        require(sum(r["n"] for r in rows if r["feature"] == feature) == len(held),
                f"MCF {feature} GATE levels do not partition the supported cohort; use discrete subgroup levels")
    # Preserve the prespecified family size even if a difference has no SE.
    adjusted = multipletests([r["difference_p"] if r["difference_p"] is not None else 1 for r in rows], method="holm")[1]
    for r, p in zip(rows, adjusted, strict=True):
        if r["difference_p"] is not None:
            r["difference_p_holm"] = float(p)
    return rows


def distributions(forest, results, effects, targets):
    forest.analyse(results)
    plot_dir = forest.p_cfg.paths["ate_iate_fig_pfad_csv"]
    iates = {}
    for name, effect in zip(targets, effects, strict=True):
        values = results["iate_data_df"][effect].to_numpy()
        hist, edges = np.histogram(values, bins=30)
        dist = dict(n=len(values), mean=values.mean(), sd=values.std(ddof=1), negative_share=np.mean(values < 0),
                    quantiles=[dict(p=p/100, value=v) for p, v in enumerate(np.percentile(values, range(101)))],
                    histogram=[dict(lo=l, hi=h, count=n) for l, h, n in zip(edges[:-1], edges[1:], hist, strict=True)])
        suffix = effect.replace(" ", "") + "plotdat.csv"
        for prefix, key, count in [("Sorted", "mcf_sorted", 101), ("Density", "mcf_density", 251)]:
            curve = pd.read_csv(plot_dir / (prefix + suffix))
            points = curve.iloc[np.unique(np.linspace(0, len(curve)-1, min(count, len(curve))).round().astype(int))]
            if prefix == "Sorted":
                dist[key] = [dict(p=r.percentile/100, value=r.effects) for r in points.itertuples()]
            else:
                dist[key] = [dict(x=r.grid, density=r.density) for r in points.itertuples()]
        iates[name] = dist
    return iates


def clusters(forest, results, effects, c):
    from mcf.mcf_post import k_means_of_x_iate

    people = results["iate_data_df"].copy()
    sd = people[effects].std(ddof=0)
    if not (sd > 0).any():
        return None, {"cluster_skip": "All estimated effects are constant"}
    people[effects] = (people[effects]-people[effects].mean()) / sd.where(sd > 0, 1)
    # Use the clustering step of mcf.analyse directly: a second analyse() would
    # also recompute every sorted-effect curve and density in standardized units.
    clustered, _ = k_means_of_x_iate(forest, {**results, "iate_data_df": people})
    sample = clustered["iate_data_df"].set_index(c.data.id)
    labels = sample["IATE_Cluster"]
    centers = sample[effects].groupby(labels).mean()
    people = people.set_index(c.data.id)
    assigned = labels.reindex(people.index)
    outside = assigned.isna()
    if outside.any():
        nearest = pairwise_distances_argmin(people.loc[outside, effects], centers)
        assigned.loc[outside] = centers.index.to_numpy()[nearest]
    return assigned.to_numpy(dtype=int) + 1, dict(cluster_candidate_k=[2, 3, 4, 5], cluster_fit_n=len(sample),
        cluster_silhouette=float(silhouette_score(sample[effects], labels)),
        cluster_sampling="MCF deterministic bounded sample (seed 124535); remaining rows assigned to nearest standardized centroid")


def fit_core(c, mode, frame, out, audit, scratch):
    f = c.cate
    identifier = c.data.id
    forest, results, train, test, x, decode = estimate(c, mode, frame, scratch)
    people = results["iate_data_df"]
    pos = people[identifier].to_numpy(dtype=int)
    require(len(pos) == len(set(pos)) and set(pos) <= set(test) and np.array_equal(pos, people[identifier]),
            "MCF returned misaligned or repeated evaluation IDs")
    held = x.iloc[pos]
    names = results["iate_names_dic"][1]
    effects = names["names_iate"]
    require([s.removesuffix("_lc") for s in forest.var_cfg.y_name] == f.outcomes
            and len(effects) == len(f.outcomes) and np.array_equal(results["ate_effect_list"], [[1, 0]]),
            "Unexpected MCF outcome or treatment comparison")
    individual = frame.iloc[pos][[identifier, *f.profile.values()]].reset_index(drop=True)
    ate, gates = [], []
    for i, target in enumerate(f.outcomes):
        ate.append(dict(outcome=target, units=c.outcomes[target].units, comparison=c.treatment.comparison,
                        population="held-out evaluation cohort after MCF overlap check", n=len(held),
                        **interval(results["ate"][i, 0, 0], results["ate_se"][i, 0, 0])))
        gates.extend(group_effects(results, i, target, held, decode, c))
        individual[target] = people[effects[i]].to_numpy()
        if f.individual_se:
            se = people[names["names_iate_se"][i]].to_numpy()
            individual[target+"_se"] = se
            individual[target+"_lo"] = individual[target] - norm.ppf(.975)*se
            individual[target+"_hi"] = individual[target] + norm.ppf(.975)*se
    require(np.isfinite(individual.drop(columns=identifier)).all().all(), "Invalid individual estimates")
    half = len(train)//2
    ps_n = sum(int(np.ceil(n * forest.lc_cfg.cs_share)) for n in (half, len(train)-half))
    remain, fit_n = int(forest.report["cs_t_obs_remain"]), int(forest.cf_cfg.n_train)
    probs = results["common_support_probabilities"]["P1"]
    info = dict(**audit, train_n=len(train), evaluation_n=len(test), support_n=len(pos),
                removed_evaluation=len(test)-len(pos), training_off_support=len(train)-ps_n-remain,
                propensity_fit_n=ps_n, local_centering_fit_n=remain-fit_n, forest_fit_n=fit_n,
                seed=f.seed, trees=mode.cate_trees, jobs=c.jobs, mcf_version=version("mcf"),
                minimum_propensity=f.min_propensity, cluster_features=f.profile,
                variables_ordered=[k for k in c.controls("cate") if len(decode.get(k, {})) <= 2],
                variables_unordered=[k for k, mapping in decode.items() if len(mapping) > 2],
                category_codes=decode, propensity_quantiles={str(q): probs.quantile(q) for q in [0, .01, .5, .99, 1]})
    splits = frame[[identifier]].copy()
    splits["split"] = "train"
    splits.loc[test, "split"] = "evaluation"
    splits["supported_prediction"] = splits.index.isin(pos)
    splits.to_csv(out / "splits.csv", index=False)
    individual.to_csv(out / "individual-estimates.csv", index=False)
    pd.DataFrame(ate).to_csv(out / "estimates.csv", index=False)
    pd.DataFrame(gates).to_csv(out / "gates.csv", index=False)
    write_json(out/"core.json", dict(audit=info, ate=ate, gates=gates))
    return forest, results, effects


def postprocess(c, core, live, out):
    forest, results, effects = live
    individual = pd.read_csv(core/"individual-estimates.csv", dtype={c.data.id: str}, float_precision="round_trip")
    iates = distributions(forest, results, effects, c.cate.outcomes)
    labels, cluster_info = clusters(forest, results, effects, c)
    profiles = []
    if labels is not None:
        individual["cluster"] = labels
        for label, rows in individual.groupby("cluster"):
            profiles.append(dict(cluster=label, n=len(rows), **rows[c.cate.outcomes].mean().to_dict(),
                                 features={k: rows[v].mean() for k, v in c.cate.profile.items()}))
    individual.to_csv(out/"individual-estimates.csv", index=False)
    report = json.loads((core/"core.json").read_text("utf-8"))
    report["audit"].update(cluster_info)
    write_json(out/"results.json", dict(report, iates=iates, clusters=profiles, lecture3=[]))
    return cluster_info


def run(c, mode, frame, out, audit):
    live = fit_core(c, mode, frame, out, audit, out/"forest")
    cluster_info = postprocess(c, out, live, out)
    info = json.loads((out/"core.json").read_text("utf-8"))["audit"]
    return {"split_file": "splits.csv", "training_off_support": info["training_off_support"],
            "excluded_evaluation_off_support": info["removed_evaluation"], **cluster_info}


if __name__ == "__main__":
    from pipeline import lecture_main
    lecture_main("cate")
