"""SECO outcome checks, overlap, paired AIPW effects and exploratory heterogeneity."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from exercises.lecture05.scores import policy_scores
from .config import require
from .export import save
from .files import write_json, write_text

ARMS = ["None", "T1", "T2", "E1", "E2"]
DEGREE = ["No degree", "Below university", "University"]
YEARS = [3, 6, 9]
COLORS = ["#9E592F", "#358A94", "#11523E"]


def finish(out, metric, point, units, interval, population, text):
    write_json(out/"metric.json", dict(metric=metric, point=point, units=units,
                                      interval=interval, population=population))
    write_text(out/"summary.md", text.strip()+"\n")


def chart(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.16)
    ax.tick_params(labelsize=11)


def outcomes(c, main, out):
    rows = []
    for y in YEARS:
        for a, part in main.groupby("ptype"):
            status, pay = part[f"emplx{y}_4"], part[f"earnx{y}_4"]
            off = status.ne(1)
            mismatch = off & pay.gt(0)
            rows.append(dict(year=f"19X{y}", option=ARMS[a], n=len(part), employed_pct=100*(~off).mean(),
                             monthly_mean=pay.mean(), nonemployed=off.sum(), mismatch=mismatch.sum(),
                             pct_of_arm=100*mismatch.mean(), pct_of_nonemployed=100*mismatch.sum()/max(off.sum(),1)
                             if off.any() else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(out/"outcomes.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.4,3.8))
    for k,y in enumerate(YEARS):
        ax.bar(np.arange(5)+.25*(k-1), df.pct_of_arm.iloc[5*k:5*k+5], width=.24,
               color=COLORS[k], label=f"Q4 19X{y}")
    ax.set(xticks=np.arange(5), xticklabels=ARMS, ylabel="Share of option group (%)",
           title="Positive earnings with status 2 or 3")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    ax.set_ylim(0,max(1,df.pct_of_arm.max()*1.32))
    chart(ax)
    save(fig,out,"evidence")
    table = ["| Q4 | Option | N | Employed % | Mean pay | Mismatches | % of arm | % of non-employed |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    table += [f"| {r.year} | {r.option} | {r.n:,} | {r.employed_pct:.2f} | {r.monthly_mean:.2f} | "
              f"{r.mismatch:,} | {r.pct_of_arm:.2f} | {r.pct_of_nonemployed:.2f} |" for r in df.itertuples()]
    e2, none = df.iloc[-1], df.iloc[-5]
    finish(out,"E2 mismatch in Q4 19X9",f"{e2.pct_of_arm:.2f}%","of the E2 group",
           "Descriptive share",f"Training · E2 n = {e2.n:,}",
           """Use Q4 19X9 employment as the primary endpoint to allow even long programmes to finish.
Q4 19X3 can capture early lock-in and Q4 19X6 shows the intermediate trajectory. EMPLXy_4 equals 1
for employment, 2 for unemployment and 3 for neither. Count only 1 as employed. EARNXy_4 is
unconditional mean monthly earnings in local currency, including zeros. Conditioning on employment
would select on a possible treatment consequence. Raw group differences can reflect selection.

"""+"\n".join(table)+f"""

In Q4 19X9, {none.pct_of_arm:.2f}% of non-participants and {e2.pct_of_arm:.2f}% of E2 have positive
earnings despite status 2 or 3. Timing or administrative definitions might differ. The cause is unknown.
Keep recorded amounts unchanged and interpret earnings separately from employment. Training data only.""")


def sample(c, fit, valid, test, out):
    data = pd.concat([fit,valid,test])
    counts = pd.DataFrame({k:v.ptype.value_counts().sort_index() for k,v in
                          dict(full=data, development=fit, validation=valid, test=test).items()})
    counts["pct"] = 100*counts.full/len(data)
    counts["option"] = ARMS
    counts.to_csv(out/"partition.csv", index_label="ptype")
    fig, ax = plt.subplots(figsize=(8.4,3.8))
    bars = ax.bar(ARMS, counts.pct,color=[COLORS[0]]+[COLORS[2]]*4,width=.65)
    ax.bar_label(bars,fmt="%.1f%%",padding=4,fontsize=12)
    ax.set(ylabel="Share of eligible people (%)",ylim=(0,counts.pct.max()*1.21),
           title="Observed first-quarter participation in 19X3")
    chart(ax)
    save(fig,out,"evidence")
    table = ["| PTYPE and programme | Full | % | Development | Validation | Test |","|---|---:|---:|---:|---:|---:|"]
    table += [f"| {r.Index} {r.option} — {c.treatment.labels[c.treatment.arms[r.Index]]} | {r.full:,} | "
              f"{r.pct:.2f} | {r.development:,} | {r.validation:,} | {r.test:,} |" for r in counts.itertuples()]
    cancelled = data[[f"c_t{i}" for i in range(1,5)]].eq(1).any(axis=1)
    finish(out,"Eligible jobseekers",f"{len(data):,}","unique people aged 30–50",
           f"Training n = {len(fit)+len(valid):,}", f"Test n = {len(test):,}",
           f"""The codebook describes a random sample in an unnamed country on 2 January 19X3,
eligible and unemployed with no earlier programme in the current spell. One row per PERS.
PTYPE measures Q1 participation. Of {cancelled.sum():,} cases with a cancellation flag,
{(cancelled & data.ptype.eq(0)).sum():,} have PTYPE 0. Retain them as recorded. This estimates
participation contrasts, not randomized offers. Anticipation or cancellation itself could affect outcomes.

"""+"\n".join(table)+f"""

Split people by PTYPE with seed {c.seed}, holding out {c.seco['test_share']:.0%} for testing.
Validation uses {c.seco['validation_share']:.0%} of training (seed {c.seed+1}). Development uses
{c.full.folds} stratified cross-fitting folds (seed {c.seed+2}). Validation predictions use development only.
For effects, pool those out-of-sample predictions across development and validation. For policy learning,
only development determines tree splits. Validation chooses the rule. Test observations never enter fitting.

Use pre-referral histories through 19X2, demographics, education, regional and occupational demand,
caseworker resources and prospects without participation. These can affect both selection and outcomes.
Exclude caseworker shares as potential assignment shifters with unclear incremental confounding value.
Exclude ID, PTYPE, cancellations, duration, undocumented PROF_XL and later outcomes as predictors.
EMPL_X0 and REG_AGRI are redundant given the verified totals. Ordered controls are
{', '.join(c.features.numeric)}. Nominal controls are {', '.join(c.features.categorical)}.

Sources include the SECO task pp. 1–3, ALMP dictionary pp. 1–2 and HSG Lectures 3–5.""")


def common(c, main, ps, strict=False):
    floor = c.seco["sensitivity_floor" if strict else "propensity_floor"]
    return (main.voc_deg.to_numpy()!=2) & (ps.min(axis=1)>=floor)


def support(c, main, ps, out):
    floor = c.seco["propensity_floor"]
    keep = common(c,main,ps)
    a = main.ptype.to_numpy(int)
    counts = pd.crosstab(main.voc_deg,main.ptype)
    counts.columns = ARMS
    counts["retained"] = main[keep].groupby("voc_deg").size().reindex(counts.index,fill_value=0)
    counts.to_csv(out/"degree_cells.csv")
    profiles = main.assign(retained=keep, university=main.voc_deg.eq(2)).groupby(["university","retained"])
    profiles.agg(n=("pers","size"), age=("age","mean"), unemployment=("unem_x0","mean"),
                 earnings=("earn_x0","mean"), prospects=("lmp_cw","mean")).to_csv(out/"profiles.csv")
    fig, ax = plt.subplots(figsize=(8.5,3.9))
    rates = counts[ARMS].to_numpy()
    rates = 100*rates/rates.sum(axis=1,keepdims=True)
    ax.imshow(rates,cmap="BuGn",vmin=0,vmax=85,aspect="auto")
    for (i,j),v in np.ndenumerate(rates):
        ax.text(j,i,f"{v:.1f}%",ha="center",va="center",color="white" if v>48 else "#112D25",fontsize=13)
    ax.set(xticks=range(5),xticklabels=ARMS,yticks=range(3),yticklabels=DEGREE,
           title="Observed referral shares within qualification groups")
    save(fig,out,"evidence")
    rows, balance = [], []
    xx = pd.get_dummies(main[c.features.controls],columns=c.features.categorical,dtype=float).to_numpy(float)[keep]
    avg, sd = xx.mean(0),xx.std(0)
    for k,arm in enumerate(ARMS):
        chosen = a[keep]==k
        require(chosen.sum()>1, "Insufficient common support")
        weights = 1/ps[keep,k][chosen]
        p = ps[:,k]
        rows.append(dict(option=arm,min=p.min(),p01=np.quantile(p,.01),median=np.median(p),
                         below=(p<floor).sum(),retained=chosen.sum(),max_weight=weights.max(),
                         ess=weights.sum()**2/(weights@weights)))
        for label, w in [("raw",None),("weighted",weights)]:
            deviation = np.average(xx[chosen],axis=0,weights=w)-avg
            smd = np.abs(deviation[sd>0]/sd[sd>0])
            balance.append(dict(option=arm,method=label,max_abs_smd=smd.max(),above_010=(smd>.1).sum()))
    pd.DataFrame(rows).to_csv(out/"overlap.csv",index=False)
    b = pd.DataFrame(balance)
    b.to_csv(out/"balance.csv",index=False)
    table = ["| Option | Minimum p | 1st percentile | Median | Below floor | Retained in arm | Max weight | ESS |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    table += [f"| {r['option']} | {r['min']:.4f} | {r['p01']:.4f} | {r['median']:.3f} | {r['below']:,} | "
              f"{r['retained']:,} | {r['max_weight']:.1f} | {r['ess']:,.0f} |" for r in rows]
    remain = main[keep]
    finish(out,"Five-way support",f"{keep.mean():.1%}","of training cases retained",f"Retained n = {keep.sum():,}",
           f"Training n = {len(main):,}",f"""Causal interpretation requires conditional independence of the potential
outcomes and PTYPE given X, common support, unaffected baseline measurements, consistent programme versions
and negligible interference. Small programmes make major spillovers less likely. Motivation, health,
private caseworker knowledge and later programme entry remain concerns. Balance cannot establish independence.

Fit multinomial histogram gradient boosting out of fold. Set probabilities of empty qualification cells to
zero and renormalize. University graduates have {counts.loc[2,'None']:,} non-participants and {counts.loc[2,'T1']:,}
T1 cases but no T2, E1 or E2. This empirical gap need not be a legal restriction. Five-way effects require
all probabilities ≥ {floor:.1%}. Exclude {sum(main.voc_deg==2):,} graduates and
{sum(~keep & main.voc_deg.ne(2)):,} other low-support cases. Retain {keep.sum():,} of {len(main):,},
with {counts.loc[0,'retained']:,} lacking a vocational degree and {counts.loc[1,'retained']:,} below university.
Mean age is {remain.age.mean():.1f}, prior unemployment {remain.unem_x0.mean():.1f} months.
Policy evaluation retains everyone, subject to action-specific safeguards.

"""+"\n".join(table)+f"""

Probability diagnostics cover all training cases. Weights and Kish effective sample sizes use retained cases.
The largest absolute standardized deviation of any arm mean from the common population across controls
(including nominal indicators) is {b.iloc[::2].max_abs_smd.max():.3f} before and
{b.iloc[1::2].max_abs_smd.max():.3f} after inverse weighting. Large remaining gaps warn of residual imbalance.
See profiles.csv for excluded groups and balance.csv for arm-level diagnostics.""")

def estimate(x):
    require(len(x)>1 and np.isfinite(x).all(), "Insufficient data for an interval")
    mean = x.mean()
    se = x.std(ddof=1)/np.sqrt(len(x))
    return dict(n=len(x),estimate=mean,se=se,lo=mean-1.96*se,hi=mean+1.96*se)


def scores(c, main, ps, mu, target):
    spec = c.outcomes[target]
    y = main[spec.columns[0]].to_numpy(float)
    binary = spec.kind=="indicator"
    if binary:
        y = (y == int(spec.event)).astype(float)
    a = main.ptype.to_numpy(int)
    result = policy_scores(y,a,mu,ps,c.seco["propensity_floor"])
    error = mu[np.arange(len(a)),a]-y
    return result*(100 if binary else 1), np.sqrt(np.mean(error**2))


def interval(row):
    return f"{row.estimate:+.2f} [{row.lo:+.2f}, {row.hi:+.2f}]"


def forest(ax, rows, y, color, label):
    ax.errorbar(rows.estimate, y, xerr=1.96*rows.se, fmt="o", ms=5, color=color,
                lw=1.9, capsize=2, label=label)


def average(c, main, ps, means, out):
    keep, strict = common(c,main,ps), common(c,main,ps,True)
    grad = main.voc_deg.eq(2).to_numpy() & (ps[:,:2].min(axis=1)>=c.seco["propensity_floor"])
    rows, levels, diag = [], [], []
    for target, mu in means.items():
        dr, rmse = scores(c,main,ps,mu,target)
        factor = 100 if target.startswith("employment") else 1
        diag.append(dict(outcome=target,observed_arm_rmse=rmse))
        for a in range(5):
            levels.append(dict(outcome=target,option=ARMS[a],**estimate(dr[keep,a])))
        for i,j in c.seco["contrasts"]:
            d = dr[:,i]-dr[:,j]
            rows.append(dict(outcome=target,comparison=f"{ARMS[i]} − {ARMS[j]}",population="common",
                             units="pp" if factor==100 else "local/month",**estimate(d[keep]),
                             plugin=factor*(mu[keep,i]-mu[keep,j]).mean(),
                             strict_n=strict.sum(),strict_estimate=d[strict].mean() if strict.any() else np.nan))
        rows.append(dict(outcome=target,comparison="T1 − None",population="university",
                         units="pp" if factor==100 else "local/month",**estimate((dr[:,1]-dr[:,0])[grad])))
    df = pd.DataFrame(rows)
    df.to_csv(out/"effects.csv",index=False)
    pd.DataFrame(levels).to_csv(out/"potential_outcomes.csv",index=False)
    pd.DataFrame(diag).to_csv(out/"prediction_errors.csv",index=False)
    lines = [f"""Use all five PTYPE options separately on the same overlap population (n = {keep.sum():,}).
The separate graduate T1 contrast requires support for both T1 and no programme (n = {grad.sum():,}).
The lecture exercise pools programmes. Instead use the multi-action version of Lecture 3's
doubly robust score from Lecture 5, which reuses the assignment model and supplies paired inference
for every contrast and subgroup. Fit arm-specific histogram boosting with {c.full.trees} iterations,
up to 15 leaves and minimum leaf size 40. Predict status 1 probabilities and mean recorded pay.

For option a the out-of-fold score is μₐ(X) + 1(D=a)(Y − μₐ(X))/pₐ(X).
Average the within-person score difference for each comparison. This identifies the mean potential
outcome difference under Q03's assumptions if either nuisance component is consistently estimated.
The 95% pointwise intervals use the standard deviation of the paired scores divided by √n.
They assume independent people, adequate overlap and sufficiently fast joint nuisance convergence.
They treat the estimated support set as given. Trimming uncertainty and dependence within offices
may widen uncertainty. The many contrasts are exploratory. Positive values favour the first option.
T2 versus T1 and E2 versus E1 compare packages including duration and content."""]

    for variable,unit in [("employment","Employment (pp)"),("earnings","Earnings (local currency per month)")]:
        plot = [df[df.outcome.eq(f"{variable}{y}")].reset_index(drop=True) for y in YEARS]
        labels = list(plot[0].comparison)
        labels[-1] = "T1 − None (univ.)"
        lines.extend(["",f"**{unit} · estimate [95% CI]**","","| Contrast | Q4 19X3 | Q4 19X6 | Q4 19X9 |",
                      "|---|---:|---:|---:|"])
        lines += [f"| {label} | "+" | ".join(interval(p.iloc[k]) for p in plot)+" |" for k,label in enumerate(labels)]
        fig, ax = plt.subplots(figsize=(9.1,4.4) if variable=="employment" else (10.5,4.2))
        ax.axvline(0,color="#879993",lw=1)
        for k,p in enumerate(plot):
            forest(ax,p,np.arange(len(labels))+.24*(k-1),COLORS[k],f"Q4 19X{YEARS[k]}")
        ax.set(yticks=range(len(labels)),yticklabels=labels,xlabel=unit+" with pointwise 95% intervals")
        ax.invert_yaxis()
        ax.axhline(5.5,color=".75",lw=.8)
        ax.legend(frameon=False,ncol=3,loc="lower center",bbox_to_anchor=(.5,1))
        chart(ax)
        save(fig,out,"evidence" if variable=="employment" else variable)
        last = plot[-1].iloc[:4]
        for tag,part in [("above zero",last[last.lo>0]),("below zero",last[last.hi<0]),
                         ("including zero",last[(last.lo<=0)&(last.hi>=0)])]:
            lines += ["",f"Q4 19X9 intervals {tag} versus non-participation — "
                      +(", ".join(part.comparison.str.split().str[0]) or "none")+"."]
    primary = df[(df.outcome=="employment9") & (df.population=="common")].iloc[:4]
    best = primary.loc[primary.estimate.idxmax()]
    early = df[(df.outcome=="employment3") & (df.population=="common")].iloc[:4]
    drops = ", ".join(early.loc[early.hi<0,"comparison"].str.split().str[0]) or "none"
    gap = (primary.estimate-primary.plugin).abs().max()
    change = (primary.estimate-primary.strict_estimate).abs().max()
    lines += ["",f"""Early employment intervals below zero versus none — {drops}. An early decline is consistent
with time spent in programmes, but does not prove lock-in. The largest long-run employment point estimate
does not establish that one programme dominates. Earnings can change through employment, hours or pay.
For long-run employment against none, the largest absolute gap from outcome regression alone is {gap:.2f} pp.
Requiring {c.seco['sensitivity_floor']:.1%} support in each arm retains {strict.sum():,} and changes these estimates
by at most {change:.2f} pp. Stricter support changes the population. See effects.csv for both checks,
potential_outcomes.csv for adjusted levels and prediction_errors.csv for observed-arm error in original units."""]
    finish(out,"Largest estimate vs none",f"{best.estimate:+.2f}",f"{best.comparison} · pp in Q4 19X9",
           f"95% CI [{best.lo:+.2f}, {best.hi:+.2f}]", f"Five-way n = {keep.sum():,}","\n".join(lines))


def groups(c, main, ps, mu, out):
    keep = common(c,main,ps)
    dr,_ = scores(c,main,ps,mu,"employment9")
    effects = dr[keep,1:]-dr[keep,:1]
    spec = c.seco
    masks = [(main.voc_deg.eq(1),DEGREE[:2]),(main.age.ge(spec["age_cut"]),["Age 30–39","Age 40–50"]),
             (main.unem_x0.ge(spec["unemployment_cut"]),["Under 12 months","12+ months"])]
    gates, tests = [], []
    for variable,(mask,names) in zip(spec["groups"],masks,strict=True):
        ix = mask.to_numpy()[keep]
        for arm,values in zip(ARMS[1:],effects.T,strict=True):
            left,right = estimate(values[~ix]),estimate(values[ix])
            for name,r in zip(names,[left,right],strict=True):
                gates.append(dict(feature=variable,level=name,option=arm,**r))
            delta = right["estimate"]-left["estimate"]
            se = np.hypot(left["se"],right["se"])
            tests.append(dict(feature=variable,contrast=f"{names[1]} minus {names[0]}",option=arm,
                              estimate=delta,se=se,lo=delta-1.96*se,hi=delta+1.96*se,
                              p=2*norm.sf(abs(delta)/se) if se else float(delta==0)))
    df,t = pd.DataFrame(gates),pd.DataFrame(tests)
    t["holm"] = multipletests(t.p,method="holm")[1]
    df.to_csv(out/"gates.csv",index=False)
    t.to_csv(out/"differences.csv",index=False)
    fig, axes = plt.subplots(1,4,figsize=(9.4,4.2),sharex=True,sharey=True)
    labels = df.level.unique()
    for ax,arm in zip(axes,ARMS[1:],strict=True):
        ax.axvline(0,color=".65",lw=1)
        forest(ax,df[df.option.eq(arm)],np.arange(6),COLORS[2],arm)
        ax.set(yticks=np.arange(6),yticklabels=labels,title=arm)
        chart(ax)
    axes[0].invert_yaxis()
    fig.supxlabel("Q4 19X9 employment gain vs none (pp, 95% CI)")
    save(fig,out,"evidence")
    iate = 100*(mu[keep,1:]-mu[keep,:1])
    fig, axes = plt.subplots(1,4,figsize=(11.7,3.9),sharex=True,sharey=True)
    bins = np.linspace(iate.min()-.1,iate.max()+.1,36)
    stats = []
    for ax,arm,x in zip(axes,ARMS[1:],iate.T,strict=True):
        ax.hist(x,bins=bins,weights=np.full(len(x),100/len(x)),color=COLORS[2])
        ax.axvline(0,color=COLORS[0],lw=1.6)
        ax.set_title(arm)
        chart(ax)
        lo,med,hi = np.quantile(x,[.1,.5,.9])
        stats.append(dict(option=arm,p10=lo,median=med,p90=hi,negative_pct=100*(x<0).mean()))
    axes[0].set_ylabel("People per bin (%)")
    fig.supxlabel("Predicted employment difference vs none (pp)")
    save(fig,out,"iate")
    pd.DataFrame(stats).to_csv(out/"iate.csv",index=False)
    table = ["| GATE vs none | N | T1 | T2 | E1 | E2 |","|---|---:|---:|---:|---:|---:|"]
    for label,part in df.groupby("level",sort=False):
        table.append(f"| {label} | {part.n.iloc[0]:,} | "+" | ".join(interval(r) for r in part.itertuples())+" |")
    table += ["","| Difference in GATEs | Programme | Difference (pp) [95% CI] | Holm p |","|---|---|---:|---:|"]
    table += [f"| {r.contrast} | {r.option} | {interval(r)} | {r.holm:.3g} |" for r in t.itertuples()]
    hits = t[t.holm<.05]
    found = ", ".join(f"{r.option} ({r.feature}, {r.estimate:+.2f} pp)" for r in hits.itertuples()) or "none"
    table += ["",f"Direct differences passing the Holm 5% threshold — {found}.",
              "","| Predicted IATE vs none | P10 (pp) | Median | P90 | Negative (%) |","|---|---:|---:|---:|---:|"]
    table += [f"| {r['option']} | {r['p10']:.2f} | {r['median']:.2f} | {r['p90']:.2f} | {r['negative_pct']:.1f} |"
              for r in stats]
    finish(out,"Group differences",f"{len(hits)} / {len(t)}","tests passing Holm at 5%","Direct two-sided tests",
           f"Five-way n = {keep.sum():,}", """Average each paired score within prespecified groups on five-way support
for Q4 19X9 employment (pp, pointwise 95% intervals). UNEM_X0 measures months before 19X1.
For each binary partition subtract the first GATE from the second and add their variances because
the groups are disjoint. Use two-sided normal tests with Holm correction across 12 comparisons.
Different significance within groups alone would not establish a difference. Groups may differ in
composition, so these are not effects of changing the grouping characteristic. See Q04 for graduates.

"""+"\n".join(table)+"""

Individualised average effects use out-of-fold conditional mean differences. They are descriptive
predictions for similar profiles, not observed individual gains. Estimation noise can inflate dispersion,
and regularisation can compress it. Use the group tests for stronger evidence.""")
