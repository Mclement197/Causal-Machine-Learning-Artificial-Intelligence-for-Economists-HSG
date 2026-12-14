"""Validate and report five-treatment heterogeneity without fitting another model."""
from uuid import uuid4
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from exercises.lecture04.solve import interval
from .config import require
from .files import file_hash, read_json, write_json, write_text
from .export import save
from .report import report, valid_export

ARMS = ["None","T1","T2","E1","E2"]
GROUPS = {"ageband":("age","Age 30–39","Age 40–50"),
          "voc_deg":("voc_deg","No degree","Below university"),
          "unemband":("unem_x0","Under 12 months","12+ months")}


def tables(folder):
    info = read_json(folder/"design.json")
    profiles = pd.read_csv(folder/"profiles.csv").set_index("pers")
    raw = pd.read_csv(folder/"predictions.csv").set_index("pers")
    require(profiles.index.is_unique and raw.index.is_unique and len(raw)==info["held_n"] and
            set(raw.index)==set(profiles.index),"Misaligned MCF prediction IDs")
    require(raw.columns.tolist()==info["iate_columns"] and len(raw.columns)==4, "Unexpected IATE columns")
    iate = 100*raw.loc[profiles.index].to_numpy()
    require(np.isfinite(iate).all(), "Nonfinite MCF IATEs")
    with np.load(folder/"effects.npz",allow_pickle=False) as data:
        r = dict(data)
    pairs = [tuple(map(int,p)) for p in r["ate_effect_list"]]
    require(len(pairs)==10 and set(pairs)=={(a,b) for a in range(5) for b in range(a)},
            f"Unexpected MCF pairs {pairs}")
    require(set(info["group_order"])==set(GROUPS),"Unexpected GATE variables")
    def result(key, idx):
        return interval(100*r[key][idx],100*r[key+"_se"][idx])
    ate, gates, diff, dist = [], [], [], []
    for k,(a,b) in enumerate(pairs):
        point = result("ate",(0,0,k))
        ate.append(dict(comparison=f"{ARMS[a]} − {ARMS[b]}",n=len(raw),**point))
        if b:
            continue
        x = iate[:,a-1]
        require(np.isclose(x.mean(),point["estimate"],atol=.02),
                f"Mean IATE misaligned for arm {a}: {x.mean()} vs {point['estimate']}")
        p10,median,p90 = np.percentile(x,[10,50,90])
        dist.append(dict(option=ARMS[a],p10=p10,median=median,p90=p90,negative_pct=100*(x<0).mean()))
        for j,name in enumerate(info["group_order"]):
            feature,low,high = GROUPS[name]
            require(info["levels"][name]==[0,1], "MCF groups must be ordered 0,1")
            points = []
            for i,label in enumerate([low,high]):
                keep = profiles[name].to_numpy()==i
                g = result("gate",(j,i,0,0,k))
                require(keep.any() and np.isclose(g["estimate"],x[keep].mean(),atol=.02),
                        f"Check MCF {name} level {i} arm {a} against IATEs")
                gates.append(dict(feature=feature,level=label,option=ARMS[a],n=keep.sum(),**g))
                points.append(g["estimate"])
            d = result("gate_diff",(j,1,0,0,k))
            require(np.isclose(d["estimate"],points[1]-points[0],atol=.002) and d["se"]>0,
                    "Native forest contrast disagrees with levels or has no SE")
            diff.append(dict(feature=feature,contrast=f"{high} minus {low}",option=ARMS[a],**d,
                             p=2*norm.sf(abs(d["estimate"]/d["se"]))))
    gaps = pd.DataFrame(diff)
    require(len(gaps)==12,"Expected twelve direct comparisons")
    gaps["holm"] = multipletests(gaps.p,method="holm")[1]
    return (info,pd.DataFrame(ate),pd.DataFrame(gates),gaps,pd.DataFrame(dist),iate)


def paired(frame,baseline,keys):
    prior = baseline.rename(columns={k:"baseline_"+k for k in baseline if k not in keys})
    result = frame.merge(prior,how="left",on=keys,validate="one_to_one")
    require(result.baseline_estimate.notna().sum()==len(prior), "Unmatched assessment contrast")
    return result


def plots(folder,gaps,iate,gates):
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(13.2,4.4),sharex=True,sharey=True)
    labels = ["Ages 40–50 vs 30–39","Below university vs no degree","12+ vs <12 months unemployed"]
    for ax,(feature,*_),title in zip(axes,GROUPS.values(),labels,strict=True):
        rows = gaps[gaps.feature==feature].set_index("option").loc[ARMS[1:]]
        ax.axvline(0,color="#909F99",lw=1.3)
        for shift,prefix,color,marker,label in [(.12,"baseline_","#A65C2F","s","AIPW"),(-.12,"","#10553F","o","MCF")]:
            ax.errorbar(rows[prefix+"estimate"],np.arange(4)+shift,
                        xerr=[rows[prefix+"estimate"]-rows[prefix+"lo"],rows[prefix+"hi"]-rows[prefix+"estimate"]],
                        marker=marker,ms=6,linestyle="none",capsize=3,lw=2,color=color,label=label)
        ax.set_yticks(range(4),ARMS[1:])
        ax.set_title(title,fontsize=14,fontweight="bold",pad=10)
        ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=13)
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False,fontsize=11,loc="upper left")
    fig.supxlabel("Difference in employment effects vs no programme (percentage points, 95% intervals)",fontsize=14)
    save(fig,folder,"comparison")
    fig, axes = plt.subplots(1,4,figsize=(12,4),sharex=True,sharey=True)
    bins = np.linspace(iate.min()-1,iate.max()+1,36)
    for ax,arm,x in zip(axes,ARMS[1:],iate.T,strict=True):
        ax.hist(x,bins=bins,weights=np.full(len(x),100/len(x)),color="#10553F")
        ax.axvline(0,lw=1.8,color="#A65C2F")
        ax.set_title(arm,fontsize=15,fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=12)
    axes[0].set_ylabel("Profiles per bin (%)",fontsize=13)
    fig.supxlabel("MCF predicted Q4 19X9 employment gain vs no programme (percentage points)",fontsize=13)
    save(fig,folder,"iate")
    fig,axes = plt.subplots(1,4,figsize=(12,4),sharex=True,sharey=True)
    for ax,arm in zip(axes,ARMS[1:],strict=True):
        rows=gates[gates.option==arm]
        ax.errorbar(rows.estimate,np.arange(6),xerr=rows.hi-rows.estimate,fmt="o",color="#10553F",capsize=3,lw=2)
        ax.axvline(0,color=".6",lw=1)
        ax.set_yticks(range(6),rows.level)
        ax.set_title(arm,fontweight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=12)
    axes[0].invert_yaxis()
    fig.supxlabel("MCF employment effects vs no programme (percentage points, 95% intervals)")
    save(fig,folder,"gates")

def describe(info,ate,gates,diff,dist):
    def ci(row):
        return f"{row.estimate:+.2f} [{row.lo:+.2f}, {row.hi:+.2f}]"
    a = diff.holm<.05
    b = diff.baseline_holm<.05
    lines = [f"""### Q05 supplement · Modified Causal Forest (MCF) · complete

Does a five-treatment forest also find heterogeneity in Q4 19X9 employment?
Both analyses detect **{int((a&b).sum())} of the same 12 subgroup differences** after Holm correction.
MCF detects {a.sum()} in total and AIPW detects {b.sum()}. Each method has its own 12-test family.
All effects below are percentage points with pointwise 95% confidence intervals.

The forest (mcf {info['version']}, {info['trees']} trees) keeps all five PTYPE options distinct.
We reuse the original split and require every estimated assignment probability to reach 1%.
The training pool has {info['training_n']:,} supported people, with {info['arm_counts']} in PTYPE order.
The package reserves a quarter for local centering, leaving {info['forest_n']:,} for honest tree construction
and leaf estimation. The trees use a causal splitting criterion with prognostic-score matching and
separate observations to estimate outcomes in leaves. Splits require 60 cases and five per treatment.
The same baseline variables enter the forest, plus the two prespecified band indicators.
We average predictions over {info['held_n']:,} supported test profiles without giving their outcomes or
programme labels to the forest. The original AIPW estimates average cross-fitted scores on supported
training cases. Differences across methods can reflect target composition, smoothing and model choice.
This robustness analysis shares training data and assumptions with the main estimates. It does not
establish identification or reselect the policy.

**Average effects**

| Contrast | MCF [95% CI] | AIPW |
|---|---:|---:|"""]
    for row in ate.itertuples():
        if pd.notna(row.baseline_estimate):
            lines.append(f"| {row.comparison} | {ci(row)} | {row.baseline_estimate:+.2f} |")
    lines.extend(["","**Group effects relative to no programme**","",
                  "| Group | Profiles | T1 | T2 | E1 | E2 |","|---|---:|---:|---:|---:|---:|"])
    for level,sub in gates.groupby("level",sort=False):
        sub=sub.set_index("option").loc[ARMS[1:]]
        lines.append(f"| {level} | {sub.n.iloc[0]:,} | "+" | ".join(ci(x) for x in sub.itertuples())+" |")
    lines.extend(["","**Direct group comparisons**","",
                  "MCF uses the difference of forest weights for the two groups to account for common training",
                  "observations. Each comparison subtracts the second named group from the first. We use",
                  "two-sided normal tests. The intervals condition on the support screen and assume independent",
                  "people. A change in significance alone does not test equality between estimators.","",
                  "| Difference | Option | MCF [95% CI] | Holm p | AIPW | AIPW Holm p |",
                  "|---|---|---:|---:|---:|---:|"])
    for row in diff.itertuples():
        lines.append(f"| {row.contrast} | {row.option} | {ci(row)} | {row.holm:.3g} | "
                     f"{row.baseline_estimate:+.2f} | {row.baseline_holm:.3g} |")
    for feature,part in diff.groupby("feature",sort=False):
        findings = ", ".join(f"{x.option} ({x.estimate:+.2f})" for x in part.itertuples() if x.holm<.05) or "none"
        lines.extend(["",f"MCF contrasts passing Holm at 5% for {part.contrast.iloc[0]} — {findings}."])
    e1_age = diff[(diff.feature=="age") & (diff.option=="E1")].iloc[0]
    lines += ["","**How the estimates compare**","",
              f"The older-minus-younger gap for E1 is {e1_age.estimate:+.2f} pp with MCF and "
              f"{e1_age.baseline_estimate:+.2f} pp with AIPW. The age gradient and the effect within "
              "each age band answer different questions."]
    for row in gates[(gates.feature=="age") & (gates.option=="E1")].itertuples():
        lines.append(f"- {row.level} — MCF {ci(row)}, AIPW {row.baseline_estimate:+.2f} "
                     f"[{row.baseline_lo:+.2f}, {row.baseline_hi:+.2f}].")
        if row.estimate*row.baseline_estimate<0:
            lines.append("  Even the direction depends on the estimator. Avoid a blanket referral decision here.")
    lines += ["","Treat contrasts detected by only one estimator as tentative, especially when the "
              "absolute difference is small. The policy comparison uses the original frozen rule."]
    lines.extend(["","**Exploratory individualised average effects vs no programme**","",
                  "| Option | P10 | Median | P90 | Negative (%) |","|---|---:|---:|---:|---:|"])
    for row in dist.itertuples():
        lines.append(f"| {row.option} | {row.p10:+.2f} | {row.median:+.2f} | {row.p90:+.2f} | {row.negative_pct:.1f} |")
    lines.extend(["","These are conditional mean differences. Dispersion includes estimation noise and smoothing.",
                  "A negative prediction cannot by itself establish harm to an individual."])
    return "\n".join(lines)+"\n"


def publish(root,m,folder,entry):
    import matplotlib
    matplotlib.use("Agg")
    def baseline(key,name):
        s=m["questions"][key]["export"]
        require(valid_export(root,s),f"Invalid original export for {key}")
        return pd.read_csv(root/s["directory"]/name,float_precision="round_trip")
    info,ate,gates,gaps,dist,iate=tables(folder)
    original=baseline("q04","effects.csv")
    ate=paired(ate,original[(original.outcome=="employment9") & (original.population=="common")],
               ["comparison"])
    gates=paired(gates,baseline("q05","gates.csv"),["feature","level","option"])
    gaps=paired(gaps,baseline("q05","differences.csv"),["feature","contrast","option"])
    require((ate.baseline_n.dropna()==info["training_n"]).all(),"Training support count changed")
    out = root/"mcf"/"exports"/uuid4().hex[:10]
    out.mkdir(parents=True)
    for name,df in [("ate",ate),("gates",gates),("differences",gaps),("iate",dist)]:
        df.to_csv(out/(name+".csv"),index=False)
    with matplotlib.rc_context({"pdf.fonttype":42,"font.size":12}):
        plots(out,gaps,iate,gates)
    write_text(out/"RESULTS.md",describe(info,ate,gates,gaps,dist))
    write_json(out/"source.json",dict(fit=entry,design=info,report_sha256=file_hash(__file__)))
    write_json(root/"mcf"/"export.json",dict(run_id=m["run_id"],analysis_identity=m["analysis_identity"],
               directory=out.relative_to(root).as_posix(),files={p.name:file_hash(p) for p in out.iterdir()}))
    report(root,m,bundle=True)
    print(f"MCF supplement published in {out}")
