"""Fit-free treatment effect summaries, computed from verified question dependencies."""

import math

import pandas as pd
from scipy.stats import norm

from .config import require
from .files import file_hash, read_json


def difference(first, second):
    """Pointwise Wald inference for two independent, separately fitted groups."""
    delta = first.estimate - second.estimate
    se = math.hypot(first.se, second.se)
    half = norm.ppf(.975) * se
    return dict(contrast=f"{first.group} minus {second.group}", estimate=delta, se=se,
                lo=delta-half, hi=delta+half, p_value=2*norm.sf(abs(delta/se)) if se > 0 else None)


def evidence(q, c, paths):
    rows, overlap = [], []
    specs = c.ate.specifications(q)
    for i, (group, method) in enumerate(specs):
        suffix = str(i) if i else ""
        row = read_json(paths["result"+suffix]/"estimate.json")
        require((row["outcome"], row["group"], row["method"], row["units"], row["comparison"]) ==
                (q.outcome, group, method, c.outcomes[q.outcome].units, c.treatment.comparison),
                "Mismatched IRM component")
        require(row["n"] == row["treated"] + row["control"] > 0
                and all(math.isfinite(row[k]) for k in ("estimate", "lo", "hi", "se"))
                and row["lo"] <= row["estimate"] <= row["hi"] and row["se"] >= 0,
                "Invalid IRM sample or interval")
        ps = paths["propensity"+suffix]
        if i and q.estimand == "ate_sensitivity":
            require(file_hash(ps/"splits.csv") == file_hash(paths["propensity"]/"splits.csv"),
                    "Sensitivity comparisons need identical people and folds")
        checks = pd.read_csv(ps/"overlap.csv", dtype={"group": str}, keep_default_na=False)
        require(checks.group.eq(group).all() and checks.sort_values("treated").n.tolist() ==
                [row["control"], row["treated"]], "Mismatched propensity population")
        overlap.append(checks.assign(method=method))
        rows.append({**row, "outside_clip": int(checks.outside_clip.sum())})
    effects = pd.DataFrame(rows)
    tables = dict(estimate=effects, overlap=pd.concat(overlap, ignore_index=True))
    first = rows[0]
    units = first["units"]
    pp = c.outcomes[q.outcome].kind == "indicator"
    splits = dict(folds=c.full.folds, treated=first["treated"], control=first["control"])
    checks = dict(propensity_clip=c.ate.propensity_clip)
    method = f"DoubleML IRM with {first['outcome_learner']} outcome and {first['propensity_learner']} propensity"
    limitation = ("Pointwise 95% intervals assume independent people, overlap and sufficiently accurate "
                  "first-stage fits. They do not account for bias from unmeasured confounding.")
    n = first["n"]
    if q.estimand == "ate_difference":
        gap = difference(*effects.itertuples())
        value, lo, hi = gap["estimate"], gap["lo"], gap["hi"]
        tables["contrast"] = pd.DataFrame([dict(outcome=q.outcome, method=q.method, units=units, **gap)])
        n = int(effects.n.sum())
        splits.update(treated=int(effects.treated.sum()), control=int(effects.control.sum()))
        checks.update(standard_error=gap["se"], p_value=gap["p_value"], outside_clip=int(effects.outside_clip.sum()))
        metric = "ATE difference"
        population = gap["contrast"]
        method += ". Separate fits by group and a two-sided Wald test using the sum of the two variances"
        limitation += (" The gap can reflect group composition and programme mix. "
                       f"It cannot identify a causal effect of {c.ate.group_by}.")
    elif q.estimand == "ate_sensitivity":
        ref = effects.loc[effects.method == q.method, "estimate"].item()
        effects["change_vs_"+q.method] = effects.estimate - ref
        value, lo, hi = float(effects.estimate.max() - effects.estimate.min()), None, None
        checks.update(reference=q.method, lowest=effects.loc[effects.estimate.idxmin(), "method"],
                      highest=effects.loc[effects.estimate.idxmax(), "method"])
        metric, population = "Largest minus smallest ATE", "Full cohort"
        method = "DoubleML IRM on common folds, varying first-stage learners with a fixed reference"
        limitation += (" The spread and shifts are descriptive. Estimates on the same people are correlated, so "
                       "individual intervals cannot test differences across methods.")
        if "mean" in c.ate.methods:
            limitation += (" The arm mean is a deliberately weak benchmark. Its interval can be unreliable "
                           "when outcome regressions omit predictive controls.")
    else:
        value, lo, hi = first["estimate"], first["lo"], first["hi"]
        metric = f"ATE: {first['comparison']}"
        population = "Full cohort" if q.population == "All" else q.population
        checks.update(standard_error=first["se"], p_value=first["p_value"], outside_clip=first["outside_clip"],
                      outcome_rmse=first["outcome_rmse"], propensity_brier=first["propensity_brier"])
        tables["distribution"] = pd.read_csv(paths["propensity"]/"distribution.csv")
    return dict(metric=metric, estimate=value, lo=lo, hi=hi, units=units, population=population, n=n,
                method=method, splits=splits, diagnostics=checks, limitation=limitation,
                display_multiplier=100 if pp else 1, display_units="percentage points" if pp else units), tables


def details(result, directory, cfg):
    """Keep the comparisons readable in the report as well as in the CSVs."""
    q = result["selector"]
    scale = result["display_multiplier"]
    rows = pd.read_csv(directory/"estimate.csv", float_precision="round_trip")
    sensitivity = q["estimand"] == "ate_sensitivity"
    diff = q["estimand"] == "ate_difference"
    extra = f" Shift vs {q['method']} |" if sensitivity else ""
    lines = [f"**Effects in {result['display_units']}**", "",
             "| Group | Outcome model | Propensity | Treated / control | ATE | SE | Pointwise 95% CI | "
             "p | Clipped |"+extra,
             "|---|---|---|---:|---:|---:|---:|---:|---:|" + ("---:|" if sensitivity else "")]
    for row in rows.itertuples():
        shift = f" {scale*getattr(row, 'change_vs_'+q['method']):+.3f} |" if sensitivity else ""
        p_text = "<0.0001" if row.p_value < 1e-4 else f"{row.p_value:.3g}"
        lines.append(f"| {row.group} | {row.outcome_learner} | {row.propensity_learner} | "
                     f"{row.treated:,} / {row.control:,} | {scale*row.estimate:+.3f} | {scale*row.se:.3f} | "
                     f"[{scale*row.lo:.3f}, {scale*row.hi:.3f}] | {p_text} | {row.outside_clip:,} |"+shift)
    lines += [""]
    if diff:
        p = result["diagnostics"]["p_value"]
        decision = ("The test rejects equal effects" if p is not None and p < .05 else
                    "The test does not establish a difference. This leaves equality unproven")
        if p is None:
            decision = "The test is undefined because the estimated standard error is zero"
        lines += [f"**{result['population']}**. {decision} at the pointwise 5% level. "
                  f"The gap SE is {scale*result['diagnostics']['standard_error']:.3f} {result['display_units']}. "
                  "The test uses disjoint samples. There is no adjustment for testing multiple outcomes.", ""]
    elif sensitivity:
        a = cfg["ate"]
        low, high = rows.loc[rows.estimate.idxmin()], rows.loc[rows.estimate.idxmax()]
        lines += [f"Population estimates range from {scale*low.estimate:+.3f} ({low.outcome_learner}) "
                  f"to {scale*high.estimate:+.3f} ({high.outcome_learner}) {result['display_units']}. "
                  "These estimates use the same people and fold assignments. No model was selected from the effects.", ""]
        section = rows.loc[rows.method.isin(["ols", "ridge", "lasso", "elastic_net", "mlp"])]
        if len(section) == 5:
            lines += ["The regression specifications use OLS, ridge, LASSO, elastic net and neural network regression. "
                      f"With the logistic propensity fixed, these five ATEs span "
                      f"{scale*section.estimate.min():+.3f} to {scale*section.estimate.max():+.3f} "
                      f"{result['display_units']}. Ridge uses alpha {a['ridge_alpha']}. LASSO and equal-mix "
                      f"elastic net use alpha {a['lasso_alpha']}. The network has 32 hidden units with early "
                      "stopping inside training. Penalties are fixed in advance.", ""]
        if a["standardize_target"]:
            lines += ["Non-forest regressions standardise the target within each training arm and fold. "
                      "Predictions return to the original scale before scoring.", ""]
        if "forest" in a["methods"]:
            lines += [f"The forest specification changes both first stages and uses {cfg['full']['trees']} trees "
                      "per fit. Its shift therefore cannot be attributed solely to the outcome learner.", ""]
    else:
        lines += ["DoubleML averages the predicted outcome difference plus the participant residual divided "
                  "by the propensity for participants, minus the control residual divided by one minus the "
                  "propensity for controls. Treatment-stratified cross-fitting holds each person out once. "
                  "Imputation, encoding and scaling use training rows alone. Each outcome fit uses one arm. "
                  "Diagnostics use the observed arm for outcome RMSE and raw held-out probabilities for the "
                  "propensity Brier score.", ""]
    if scale == 100:
        lines += ["The indicator is modelled as a conditional mean. Raw CSV and JSON values, diagnostic "
                  "standard errors and outcome RMSE use the original 0–1 scale. Multiply effects and "
                  "interval endpoints by 100 for percentage points.", ""]
    lines += ["**Overlap before clipping**", "",
              "| Group | Propensity | Arm | 1st percentile | Median | 99th percentile | Clipped | Weighted effective n |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    ps = pd.read_csv(directory/"overlap.csv").merge(rows[["method", "group", "propensity_learner"]],
                                                   on=["group", "method"], validate="many_to_one")
    for arm in ps.drop_duplicates(["group", "propensity_learner", "treated"]).itertuples():
        lines.append(f"| {arm.group} | {arm.propensity_learner} | {'Treated' if arm.treated else 'Control'} | "
                     f"{arm.p01:.3f} | {arm.median:.3f} | {arm.p99:.3f} | {arm.outside_clip:,} | {arm.effective_n:,.0f} |")
    clip = cfg["ate"]["propensity_clip"]
    return [*lines, "", f"Propensities are bounded to [{clip:g}, {1-clip:g}] for scoring without dropping people. "
            "Effective sample size is the squared sum of the clipped inverse probability weights divided by "
            "the sum of their squares. Clipping limits extreme weights but cannot restore missing support.", ""]
