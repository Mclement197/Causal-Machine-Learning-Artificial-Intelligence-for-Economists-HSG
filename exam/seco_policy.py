"""Five-option referral rules, validation and a single paired holdout evaluation."""

from functools import lru_cache

import matplotlib
import numpy as np
import pandas as pd

from exercises.lecture05.scores import policy_scores
from exercises.lecture05.solve import mean_ci
from .config import require
from .export import save
from .files import read_json, write_json, write_text


OPTIONS = ("None", "T1", "T2", "E1", "E2")
LABELS = {"voc_deg": "Degree", "unem_x0": "Unemployment months", "earn_x0": "Prior monthly earnings"}


def _check_predictions(frame, mu, ps):
    require(mu.shape == ps.shape == (len(frame), 5)
            and np.all((mu >= 0) & (mu <= 1))
            and np.all((ps >= 0) & (ps <= 1)) and np.allclose(ps.sum(axis=1), 1),
            "Expected aligned five-option employment and propensity probabilities")


def _tree(train, scores, support, features, depths, grid, minimum):
    """Exact look-ahead search on a finite grid (Lecture 5, slides 24–33).

    Compress identical split patterns before recursion. Scores and forbidden
    action counts add within cells, so no person-level approximation is needed.
    """
    splits, masks = [], []
    for label in features:
        x = train[label].to_numpy(float)
        if label == "voc_deg":
            # For 3 categories singleton-vs-rest spans all binary partitions.
            cuts = np.unique(x)
        else:
            cuts = np.unique(np.floor(np.quantile(x, np.arange(1, grid + 1) / (grid + 1))))
        for cut in cuts:
            mask = x == cut if label == "voc_deg" else x <= cut
            if min(mask.sum(), (~mask).sum()) >= minimum:
                splits.append((label, int(cut)))
                masks.append(mask)
    patterns = np.column_stack(masks) if masks else np.zeros((len(train), 0), dtype=bool)
    cells, index = np.unique(patterns, axis=0, return_inverse=True)
    stats = np.zeros((len(cells), 11))
    np.add.at(stats, index, np.column_stack([np.ones(len(train)), scores, ~support]))

    @lru_cache(None)
    def solve(active, remaining):
        members = np.frombuffer(active, dtype=bool)
        sums = stats[members].sum(axis=0)
        reward = np.where(sums[6:] == 0, sums[1:6], -np.inf)
        choice = int(reward.argmax())
        require(np.isfinite(reward[choice]), "No common supported option in a policy leaf")
        best = reward[choice]
        node = dict(action=choice, n=int(sums[0]))
        if remaining and sums[0] >= minimum * 2:
            for (feature, cut), mask in zip(splits, cells.T, strict=True):
                left = members & mask
                size = stats[left, 0].sum()
                if min(size, sums[0] - size) < minimum:
                    continue
                a, yes = solve(left.tobytes(), remaining - 1)
                b, no = solve((members & ~mask).tobytes(), remaining - 1)
                if a + b > best + 1e-9:
                    best = a + b
                    node = dict(feature=feature, cut=cut, yes=yes, no=no)
        return best, node

    root = np.ones(len(cells), dtype=bool).tobytes()
    solutions = {f"Depth {d}": solve(root, d) for d in depths}
    solve.cache_clear()
    return solutions, splits


def _replay(tree, data, conditions=()):
    """Replay each exact split and report all terminal paths for caseworkers."""
    if "action" in tree:
        result = np.full(len(data), tree["action"], dtype=int)
        path = dict(conditions=" and ".join(conditions) or "Everyone",
                    programme=OPTIONS[tree["action"]], n_fit=tree["n"], n_replayed=len(data))
        return result, [path]
    key, cut = tree["feature"], tree["cut"]
    x = data[key].to_numpy(float)
    if key == "voc_deg":
        mask = x == cut
        ops = ["is", "is not"]
        value = ("none", "below university", "university")[cut]
    else:
        mask = x <= cut
        ops, value = ["≤", ">"], f"{cut:,}"
    result = np.full(len(data), -1, dtype=int)
    paths = []
    for side, ix, op in zip(("yes", "no"), (mask, ~mask), ops, strict=True):
        step = f"{LABELS[key]} {op} {value}"
        result[ix], leaves = _replay(tree[side], data.iloc[ix], (*conditions, step))
        paths.extend(leaves)
    return result, paths


def _allocate(model, name, data, mu, ps):
    degree = data.voc_deg.to_numpy(int)
    support = np.asarray(model["support"], dtype=bool)[degree]
    row = np.arange(len(data))
    if name == "Unrestricted":
        proposed = np.where(support, mu, -np.inf).argmax(axis=1)
    else:
        proposed, _ = _replay(model["trees"][name], data)
    require(np.isin(proposed, np.arange(5)).all(), "Invalid proposed action")
    ix = row, proposed
    defer = ~support[ix] | (ps[ix] < model["floor"])
    return proposed, defer


def _value(model, name, data, mu, ps, *, dr):
    _check_predictions(data, mu, ps)
    proposed, defer = _allocate(model, name, data, mu, ps)
    observed = data.ptype.to_numpy(int)
    y = (data.emplx9_4.to_numpy(float) == 1).astype(float)
    alloc = np.where(defer, observed, proposed)
    matrix = policy_scores(y, observed, mu, ps, model["floor"]) if dr else mu
    value = matrix[np.arange(len(data)), alloc]
    if dr:
        # Deferring leaves the historical process in place, so the paired
        # gain is exactly zero. No weak-propensity residual enters the value.
        value[defer] = y[defer]
    return value, y, observed, alloc, defer


def _paired(name, v, y, observed, alloc, defer):
    gain, lo, hi = mean_ci(100 * (v - y))
    return dict(rule=name, n=len(y), observed_pct=y.mean()*100, estimated_pct=v.mean()*100,
                gain_pp=gain, lo_pp=lo, hi_pp=hi, reassigned_pct=100*(observed != alloc).mean(),
                deferred_n=int(defer.sum()))


@matplotlib.rc_context({"font.size": 12, "pdf.fonttype": 42, "axes.spines.top": False,
                        "axes.spines.right": False, "text.color": "#203934"})
def _plot(df, labels, title, out, *, paired=False, name="evidence"):
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(9.2, 4.1))
    at = np.arange(len(df))
    if paired:
        for field, caption, shift, color in [("observed_pct", "Observed", -.18, "#8c6850"),
                                              ("estimated_pct", "Proposed", .18, "#17604b")]:
            bars = ax.bar(at + shift, df[field], width=.34, color=color, label=caption)
            ax.bar_label(bars, fmt="%.1f", padding=3)
        ax.set_xticks(at, labels)
        ax.set_ylim(0, max(df.observed_pct.max(), df.estimated_pct.max(), 1) * 1.30)
        ax.legend(frameon=False, ncol=2, loc="upper center")
        ax.set_ylabel("Percent")
    else:
        ax.axvline(0, color="#869d97", linewidth=1)
        ax.hlines(at, df.lo_pp, df.hi_pp, color="#23786d", linewidth=2.5)
        ax.scatter(df.gain_pp, at, color="#103e34", zorder=3, s=50)
        ax.set_yticks(at, labels)
        ax.set_ylim(len(df)-.5, -.5)
        ax.set_xlabel("Employment gain in percentage points (95% CI)")
        ax.grid(axis="x", alpha=.15)
    ax.set_title(title, fontweight="bold", pad=10)
    save(fig, out, name)


def learn(c, train, valid, mu_fit, mu_valid, ps_fit, ps_valid, out):
    cfg = c.seco
    _check_predictions(train, mu_fit, ps_fit)
    degree, action = train.voc_deg.to_numpy(int), train.ptype.to_numpy(int)
    counts = np.zeros((3, 5), dtype=int)
    np.add.at(counts, (degree, action), 1)
    support = counts > 0
    require(support[:, 0].all(), "Missing non-participation support by qualification")
    minimum = max(2, int(np.ceil(len(train)*cfg["min_leaf_share"])))
    model = dict(support=support.tolist(), floor=cfg["propensity_floor"], minimum=minimum,
                 degree_action_counts=counts.tolist(), trees={})
    # A weak propensity means leaving the historical referral unchanged.
    fallback = mu_fit[np.arange(len(train)), action, None]
    scores = np.where(ps_fit < model["floor"], fallback, mu_fit)
    solutions, model["candidate_splits"] = _tree(
        train, scores, support[degree], cfg["tree_features"], cfg["depths"], cfg["grid"], minimum)
    paths = []
    for name, (objective, tree) in solutions.items():
        model["trees"][name] = tree
        proposed, rules = _replay(tree, train)
        require(all(r["n_fit"] == r["n_replayed"] >= minimum for r in rules)
                and support[degree, proposed].all()
                and np.isclose(scores[np.arange(len(train)), proposed].sum(), objective),
                "Policy replay failed support, leaf-size or objective check")
        paths.extend(dict(rule=name, **leaf) for leaf in rules)
    pd.DataFrame(paths).to_csv(out/"tree_rules.csv", index=False)
    rows = []
    for name in [*model["trees"], "Unrestricted"]:
        rows.append(_paired(name, *_value(model, name, valid, mu_valid, ps_valid, dr=True)))
    result = pd.DataFrame(rows)
    result.to_csv(out/"validation.csv", index=False)
    winner = result.loc[result.gain_pp.idxmax()]
    model["selected"] = winner.rule
    write_json(out/"rules.json", model)
    _plot(result, result.rule, "Validation gains against observed referrals", out)
    write_json(out/"metric.json", dict(metric="Selected referral rule", point=winner.rule.replace("Unrestricted", "Max prob."),
               units=f"Validation gain {winner.gain_pp:+.2f} pp", interval="Selection only",
               population=f"Validation n = {len(valid):,}"))
    lines = [
        f"**{winner.rule}** had the largest doubly robust (DR) validation gain. Freeze this choice "
        f"before testing. Exact ties favour the first rule below.",
        "", "| Rule | Validation n | Employment (%) | Gain (pp) | Pointwise 95% CI (pp) | Deferred |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {r.rule} | {r.n:,} | {r.estimated_pct:.2f} | {r.gain_pp:+.2f} | "
          f"[{r.lo_pp:+.2f}, {r.hi_pp:+.2f}] | {r.deferred_n} |" for r in result.itertuples()],
        "", f"Observed validation employment was {winner.observed_pct:.2f}%. The selection step makes "
        "the winning validation gain optimistic. Use the independent test for inference.",
        "", f"Within {len(train):,} inner training cases, maximize out-of-fold predicted Q4 19X9 "
        f"employment. Compare complete subtrees on a grid of up to {cfg['grid']} training quantiles "
        f"per numeric variable (rounded down) and all degree partitions, with at least {minimum:,} "
        "cases per leaf. Each leaf chooses a single option observed for every degree in that leaf. "
        "The unrestricted rule uses all baseline predictors and picks the highest predicted probability "
        "among degree-supported actions. Non-participation is available throughout. "
        f"At recommended propensity below {model['floor']:.1%}, or an unsupported degree/action pair, "
        "defer to the existing referral. For scoring trees in training, use the predicted outcome under "
        "the observed option on deferred rows. This support screen is empirical and implies no legal "
        "eligibility condition.",
        "", "Use UNEM_X0 and EARN_X0 measured before 19X1. Apply the support screen after the leaf decision.",
        "", "| Rule | Leaf conditions | Option | Fit n |", "|---|---|---|---:|",
        *[f"| {r['rule']} | {r['conditions']} | {r['programme']} | {r['n_fit']:,} |" for r in paths],
    ]
    write_text(out/"summary.md", "\n".join(lines)+"\n")


def _implementation(test, model, train_values, test_values, out):
    out.mkdir(exist_ok=True)
    name = model["selected"]
    shares = []
    for role, (_, _, old, new, _) in [("Training", train_values), ("Test", test_values)]:
        for k, option in enumerate(OPTIONS):
            n_old, n_new = int((old == k).sum()), int((new == k).sum())
            shares.append(dict(split=role, option=option, observed_n=n_old, proposed_n=n_new,
                               observed_pct=100*n_old/len(new), estimated_pct=100*n_new/len(new),
                               shift_pp=100*(n_new-n_old)/len(new)))
    table = pd.DataFrame(shares)
    table.to_csv(out/"shares.csv", index=False)
    hold = table[table.split == "Test"]
    _plot(hold, hold.option, "Referral shares on the test sample", out, paired=True)
    v, y, observed, assigned, defer = test_values
    groups = {
        "Qualification": np.array(["No degree", "Below university", "University"])[test.voc_deg.to_numpy(int)],
        "Age": np.where(test.age.to_numpy(float) < 40, "Age 30–39", "Age 40–50"),
        "Unemployment": np.where(test.unem_x0.to_numpy(float) < 12, "Under 12 months", "12+ months"),
        "Sex": np.where(test.sex.to_numpy(int) == 1, "Women", "Men"),
    }
    subgroup = []
    for variable, values in groups.items():
        for level in np.unique(values):
            ix = values == level
            if ix.sum() < 2:
                subgroup.append(dict(variable=variable, level=level, rule=name, n=int(ix.sum())))
                continue
            row = _paired(name, *(x[ix] for x in test_values))
            subgroup.append(dict(variable=variable, level=level, **row))
    frame = pd.DataFrame(subgroup)
    frame.to_csv(out/"subgroups.csv", index=False)
    enough = frame[frame.n >= 2]
    _plot(enough, enough.level, "Paired test gains by subgroup", out, name="subgroups")
    reassigned = (observed != assigned).mean()
    losses = ", ".join(enough.loc[enough.gain_pp < 0, "level"]) or "none"
    clear = ", ".join(enough.loc[enough.hi_pp < 0, "level"]) or "none"
    expansions = ", ".join(f"{r.option} ({r.shift_pp:+.1f} pp)" for r in hold.itertuples()
                           if r.option != "None" and r.shift_pp > 0) or "none"
    test_gain = _paired(name, *test_values)
    if test_gain["lo_pp"] > 0:
        decision = "The positive test interval supports testing this referral rule in a controlled Swiss pilot."
    elif test_gain["hi_pp"] < 0:
        decision = "The test interval indicates a loss. Retain existing referrals and redesign the rule."
    else:
        decision = "The test interval includes zero. Retain existing referrals pending stronger evidence."
    write_json(out/"metric.json", dict(metric="Test cases reassigned", point=f"{reassigned:.1%}",
               units="of all test cases", interval="No capacity constraint",
               population=f"{name} · n = {len(test):,}"))
    text = [
        f"**{name}** reassigns {reassigned:.1%} of test cases and defers {defer.sum():,}. "
        f"Programme expansions relative to observed shares — {expansions}.",
        "", "| Split | Option | Observed (%) | Proposed (%) | Shift (pp) |", "|---|---|---:|---:|---:|",
        *[f"| {r.split} | {r.option} | {r.observed_pct:.2f} | {r.estimated_pct:.2f} | "
          f"{r.shift_pp:+.2f} |" for r in table.itertuples()],
        "", f"Negative point estimates occur in these groups — {losses}. Groups with the entire "
        f"pointwise interval below zero — {clear}. These overlapping screens are exploratory. "
        "Small groups and multiple comparisons limit inference. They do not establish unequal gains.",
        "", "| Group | Test n | Gain (pp) | Pointwise 95% CI (pp) | Reassigned (%) |",
        "|---|---:|---:|---:|---:|",
        *[f"| {r.level} | {r.n:,} | {r.gain_pp:+.2f} | [{r.lo_pp:+.2f}, {r.hi_pp:+.2f}] | "
          f"{r.reassigned_pct:.1f} |" if r.n >= 2 else f"| {r.level} | {r.n} | insufficient n | — | — |"
          for r in frame.itertuples()],
        "", f"**Swiss recommendation.** {decision} The source country is unnamed. Referral shares do "
        "not measure available slots. Longer courses can absorb more places even at equal intake. "
        "Before deployment, check Swiss eligibility, programme content, costs, capacity, "
        "permissible inputs and caseworker discretion. Re-optimize under actual limits. "
        "Compare assisted and usual referrals by random assignment, tracking uptake, early lock-in, "
        "long-run employment and earnings, and harm by qualification, age, prior unemployment and sex. "
        "Monitor displacement because expansion can change labour demand, provider quality and the "
        "outcomes of other jobseekers.",
    ]
    write_text(out/"summary.md", "\n".join(text)+"\n")


def evaluate(c, train, valid, test, mu_fit, mu_valid, mu_test, ps_test, rules_dir, out, *, ps_fit, ps_valid):
    """Use the saved winner only. No test-set model or threshold selection."""
    model = read_json(rules_dir/"rules.json")
    name = model["selected"]
    require(model["floor"] == c.seco["propensity_floor"], "Policy support rule changed")
    fit = _value(model, name, train, mu_fit, ps_fit, dr=False)
    validation = _value(model, name, valid, mu_valid, ps_valid, dr=False)
    full = tuple(np.r_[a, b] for a, b in zip(fit, validation, strict=True))
    pv, py, old, new, fallback = full
    inside = dict(rule=name, split="Training", method="Predicted", n=len(py),
                  observed_pct=100*py.mean(), estimated_pct=100*pv.mean(), gain_pp=100*(pv-py).mean(),
                  reassigned_pct=100*(old != new).mean(), deferred_n=int(fallback.sum()))
    held = _value(model, name, test, mu_test, ps_test, dr=True)
    outside = dict(split="Test", method="DR", **_paired(name, *held))
    rows = pd.DataFrame([inside, outside])
    rows.to_csv(out/"policy_comparison.csv", index=False)
    _plot(rows, ["Training · predicted", "Test · doubly robust"],
          "Q4 19X9 employment under each allocation", out, paired=True)
    v, y, observed, alloc, defer = held
    idx = np.arange(len(y)), alloc
    match = (observed == alloc) & ~defer
    propensity = ps_test[idx]
    require((propensity[~defer] >= model["floor"]).all(), "Unsupported assignment")
    weights = 1/propensity[match]
    ess = weights.sum()**2 / np.square(weights).sum() if len(weights) else 0.
    max_weight = weights.max(initial=0.)
    # Hold the decision rule fixed while varying residual weights only.
    sensitivity = []
    for floor in sorted({model["floor"], c.seco["sensitivity_floor"], .05}):
        dr = policy_scores(y, observed, mu_test, ps_test, floor)[idx]
        dr[defer] = y[defer]
        sensitivity.append(dict(propensity_floor=floor, clipped_matches=int((match & (propensity < floor)).sum()),
                                **_paired(name, dr, y, observed, alloc, defer)))
    pd.DataFrame(sensitivity).to_csv(out/"weight_sensitivity.csv", index=False)
    lo, hi, gain = outside["lo_pp"], outside["hi_pp"], outside["gain_pp"]
    write_json(out/"metric.json", dict(metric="Test employment gain", point=f"{gain:+.2f}",
               units="percentage points", interval=f"95% CI [{lo:+.2f}, {hi:+.2f}]",
               population=f"{name} · n = {len(y):,}"))
    lines = [
        f"**In-sample comparison required by SECO.** For the same {len(py):,} training people "
        f"(including validation), {name} predicts {inside['estimated_pct']:.2f}% Q4 19X9 employment "
        f"against {inside['observed_pct']:.2f}% actually employed under observed assignments, a gap of "
        f"{inside['gain_pp']:+.2f} pp. The rule reassigns {inside['reassigned_pct']:.1f}% and defers "
        f"{inside['deferred_n']:,}. Predictions exclude each person's own outcome in the first stage. "
        "Policy optimization and selection still use these data, so this descriptive comparison can "
        "be optimistic and has no confirmatory interval.",
        "", f"**Held-out evaluation.** Among {len(y):,} test people, estimated employment under the "
        f"selected rule is {outside['estimated_pct']:.2f}% versus {outside['observed_pct']:.2f}% observed. "
        f"The paired gain is **{gain:+.2f} pp** (95% CI [{lo:+.2f}, {hi:+.2f}]). "
        "Freeze the selected tree or unrestricted prediction recipe. The nuisance models for test "
        "evaluation use all training cases. For recommendation a, start with predicted employment μₐ(X), "
        "then add (Y − μₐ(X)) / pₐ(X) only for actual participants in a, including non-participation. "
        "Subtract Y person by person. Deferred cases retain observed Y and contribute zero gain. "
        "Use the paired sample standard deviation divided by √n, with a normal 95% interval. "
        "This assumes independent people and sufficiently accurate nuisance fits under overlap and "
        "conditional independence. Uncertainty is conditional on training and excludes external validity.",
        "", f"{match.sum():,} non-deferred assignments match their observed option. The largest "
        f"inverse weight is {max_weight:.1f} and Kish effective size of those weights is {ess:,.0f}. "
        "Residual-weight sensitivity with fixed decisions (propensity floor → gain in pp) — "
        + ", ".join(f"{s['propensity_floor']:.1%} → {s['gain_pp']:+.2f}" for s in sensitivity)
        + ". Clipping can introduce bias. The primary support screen avoids clipping any active correction.",
    ]
    write_text(out/"summary.md", "\n".join(lines)+"\n")
    _implementation(test, model, full, held, out/"q08")
