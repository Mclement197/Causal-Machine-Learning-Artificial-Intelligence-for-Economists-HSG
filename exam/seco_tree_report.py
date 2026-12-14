"""Fit-free exports for the additional tree comparisons."""
from shutil import copyfile
from uuid import uuid4
import matplotlib
import pandas as pd
from .files import file_hash, read_json, write_json, write_text
from .report import report
from .seco_tree_figures import render


def describe(scores,paths,contrasts,sex,config):
    test=scores[scores.split=="Test"]
    lines=["### Q06–Q08 supplement · Policy trees · complete","",
           "Which referral rules emerge when the tree can split on additional characteristics?",
           "",
           "| Specification | Allowed tree inputs |","|---|---|",
           "| Current | Qualification, prior unemployment and prior earnings |",
           "| Extended | Current plus age and schooling |",
           "| Exploratory | Current plus age and sex |","",
           "The inputs are VOC_DEG, UNEM_X0 and EARN_X0, with AGE and either SCHOOL or SEX in the two extensions. "
           "Schooling uses the recorded code (8 means no degree). The histories precede 19X1. These restrictions "
           "apply to tree splits. All three reuse the original, richer models for employment and referral probabilities, "
           "which include sex. A tree without a sex split is therefore no guarantee of independence from sex.",
           "",
           "For each specification, optimise over the same grid of development-sample cutoffs at maximum depths "
           "two and three. Use out-of-fold predicted Q4 19X9 employment for 51,200 development cases. "
           f"Keep at least {config['minimum']:,} cases per leaf. Five options are available subject to qualification "
           f"support. When the recommended option has propensity below {config['floor']:.0%}, retain the historical "
           "referral. We reproduced the original Current rules and validation gains before comparison.",
           "",
           "Training rates average the predicted outcomes on the original 64,000 cases, including validation. "
           "Validation (12,800) and test (16,000) use paired doubly robust scores against observed employment. "
           "We specified the extensions after viewing the original test results. Treat all follow-up comparisons "
           f"as exploratory. The original {config['original_selection']} rule remains fixed. Intervals are pointwise, "
           "conditional on training and unadjusted for repeated comparisons. The causal assumptions in Q03 still apply.",
           "",f"Observed test employment was {test.observed_pct.iloc[0]:.2f}%. All gains are percentage points.",
           "","| Tree | Depth limit | Training % | Validation gain | Test % | Test gain [95% CI] | Reassigned % | Deferred |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in test.itertuples():
        group=scores[(scores.specification==r.specification)&(scores.depth==r.depth)].set_index("split")
        lines.append(f"| {r.specification} | {r.depth} | {group.loc['Training','estimated_pct']:.2f} | "
                     f"{group.loc['Validation','gain_pp']:+.2f} | {r.estimated_pct:.2f} | "
                     f"{r.gain_pp:+.2f} [{r.lo_pp:+.2f}, {r.hi_pp:+.2f}] | {r.reassigned_pct:.2f} | {r.deferred_n} |")
    lines.extend(["","**Direct differences on the same test people**","",
                  "Subtract each person's second policy score from the first. The standard error uses the "
                  "standard deviation of those paired differences divided by the square root of the test size.",
                  "","| First minus second | Depth limit | Difference (pp) [95% CI] |","|---|---:|---:|"])
    for r in contrasts[contrasts.split=="Test"].itertuples():
        lines.append(f"| {r.first} minus {r.second} | {r.depth} | "
                     f"{r.difference_pp:+.2f} [{r.lo_pp:+.2f}, {r.hi_pp:+.2f}] |")
    lines.extend(["","**Deployment considerations**","",
                  "Extended allows a transparent alternative without directly splitting on sex. The Exploratory "
                  "specification replaces schooling with sex. Its comparison with Extended does not isolate the "
                  "effect of adding sex. Check differences in access, permissible inputs, capacity and outcomes "
                  "in a new Swiss pilot before any adoption. See shares.csv for the complete allocation breakdown.",
                  "","| Exploratory tree | Group | Test gain (pp) | T1 share | E1 share |","|---|---|---:|---:|---:|"])
    for r in sex[sex.specification=="Exploratory"].itertuples():
        lines.append(f"| Depth {r.depth} | {r.sex} | {r.gain_pp:+.2f} | {r.T1:.2f}% | {r.E1:.2f}% |")
    lines.extend(["","**All fitted leaves before the support check**","",
                  "| Specification | Depth limit | Conditions | Option | Development n |","|---|---:|---|---|---:|"])
    for r in paths.itertuples():
        lines.append(f"| {r.specification} | {r.depth} | {r.conditions} | {r.programme} | {r.n_fit:,} |")
    return "\n".join(lines)+"\n"


def publish(root,m,folder,entry):
    matplotlib.use("Agg")
    dest=root/"trees"/"exports"/uuid4().hex[:10]
    dest.mkdir(parents=True)
    for f in entry["files"]:
        copyfile(folder/f,dest/f)
    config=read_json(dest/"frozen.json")
    scores,paths,contrasts,sex=[pd.read_csv(dest/name,keep_default_na=False,na_values=[""])
                                for name in ("values.csv","rules.csv","paired.csv","by_sex.csv")]
    render(dest,config["trees"],scores)
    write_text(dest/"RESULTS.md",describe(scores,paths,contrasts,sex,config))
    write_json(dest/"source.json",dict(fit=entry,report_sha256=file_hash(__file__)))
    write_json(root/"trees"/"export.json",dict(run_id=root.name,analysis_identity=m["analysis_identity"],
               directory=dest.relative_to(root).as_posix(),files={f.name:file_hash(f) for f in dest.iterdir()}))
    report(root,m,bundle=True)
    print("Policy tree comparison published in",dest)
