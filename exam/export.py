"""Render saved estimates. This module has no dependency on the fitting modules."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd

from .config import require
from .files import write_json


def table(frame, out, name, columns=None, caption=None):
    frame.to_csv(out/f"{name}.csv", index=False)
    display = frame if columns is None else frame[columns]
    display.rename(columns=lambda s: s.replace("_", " ")).to_latex(
        out/f"{name}.tex", index=False, escape=True, na_rep="—", float_format="%.3f", caption=caption)


def save(fig, out, name):
    from matplotlib import pyplot as plt
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out/f"{name}.{suffix}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def intervals(rows, labels, title, units, out, name, zero=True):
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(8, max(3, .28*len(rows)+1.3)))
    at = np.arange(len(rows))
    if zero:
        ax.axvline(0, color="0.6", linewidth=1)
    ax.hlines(at, rows.lo, rows.hi, color="#23786d")
    ax.scatter(rows.estimate, at, color="#144c48", zorder=2)
    ax.set_yticks(at, labels=labels)
    ax.invert_yaxis()
    ax.set(xlabel=f"{units} (pointwise 95% CI)", title=title)
    save(fig, out, name)


@matplotlib.rc_context({"font.size": 12, "pdf.fonttype": 42, "axes.labelcolor": "#203934",
                        "text.color": "#203934", "axes.titleweight": "bold", "axes.titlesize": 13})
def ate_figure(result, tables, out):
    """Use the wide evidence panel for overlap or comparative intervals."""
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    title = f"{result['kind'].capitalize()} · "
    if "distribution" in tables:
        df = tables["distribution"]
        edges = np.r_[df.left, df.right.iloc[-1]]
        for arm, label, color in [("control", "Control", "#935420"), ("treated", "Treated", "#146451")]:
            ax.stairs(100*df[arm], edges, color=color, fill=True, alpha=.14)
            ax.stairs(100*df[arm], edges, color=color, label=label, linewidth=2.4)
        ax.set(xlim=(0, 1), xlabel="Out-of-fold participation probability before clipping",
               ylabel="Share within arm (%)", title=title+"Overlap of estimated participation probabilities")
        ax.legend(frameon=False)
    else:
        df = tables["estimate"]
        scale = result["display_multiplier"]
        if "contrast" in tables:
            labels = [*df.group, result["population"]]
            df = pd.concat([df, tables["contrast"]], ignore_index=True)
        else:
            labels = [f"{r.outcome_learner} / logit" if r.propensity_learner == "L2 logistic"
                      else "Forest / forest" for r in df.itertuples()]
        at = np.arange(len(df))
        if df.lo.min() <= 0 <= df.hi.max() or "contrast" in tables:
            ax.axvline(0, color="#869d97", linewidth=1)
        ax.hlines(at, scale*df.lo, scale*df.hi, color="#23786d", linewidth=2.5)
        ax.scatter(scale*df.estimate, at, color="#103e34", zorder=3, s=55)
        ax.set_yticks(at, labels=labels)
        ax.set_ylim(len(at)-.5, -.5)
        ax.set(xlabel=result["display_units"]+" (pointwise 95% CI)",
               title=title+result["selector"]["outcome"].capitalize()+" effects")
        ax.grid(axis="x", alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out, "evidence")


def prediction_tables(src, out, mode):
    from matplotlib import pyplot as plt
    metrics = pd.read_csv(src/"metrics.csv")
    for task, metric in [("classification", "brier"), ("regression", "rmse")]:
        rows = metrics[metrics.task == task].dropna(axis=1, how="all")
        if rows.empty:
            continue
        columns = (["model", "threshold", "accuracy", "balanced_accuracy", "precision", "recall", "roc_auc", "brier"]
                   if task == "classification" else ["model", "rmse", "mae", "r2"])
        # Even an undefined metric for every model deserves a labelled column.
        table(metrics[metrics.task == task], out, task, columns, caption=f"Held-out {task} ({mode})")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(rows.model, rows[metric], color="#23786d")
        unit = "Brier score" if task == "classification" else f"RMSE ({rows.units.iloc[0]})"
        ax.set(xlabel=unit, title=f"Held-out {task}: {rows.outcome.iloc[0]} · {mode}")
        save(fig, out, task)


def effect_tables(src, out, mode):
    stage = src.name
    df = pd.read_csv(src/"estimates.csv")
    columns = ["outcome", *(["group", "method"] if stage == "ate" else []), "n", "estimate", "se", "lo", "hi"]
    table(df, out, stage, columns, caption=f"{stage.upper()} estimates and pointwise 95\\% intervals ({mode})")
    if stage == "ate":
        table(pd.read_csv(src/"overlap.csv"), out, "ate-overlap")
        if (src/"subgroup-differences.csv").exists():
            table(pd.read_csv(src/"subgroup-differences.csv"), out, "ate-subgroup-differences")
        df["label"] = df["group"] + " · " + df.method
    else:
        df["label"] = "MCF · held-out, on support"
        if (src/"dml-comparison.csv").exists():
            other = pd.read_csv(src/"dml-comparison.csv")
            table(other, out, "cate-dml-comparison")
            other = other.loc[other.group == "All"].copy()
            other["label"] = "IRM · untrimmed · " + other.method
            df = pd.concat([df, other], ignore_index=True)
    for target, rows in df.groupby("outcome"):
        intervals(rows, rows.label, f"{target}: {rows.comparison.iloc[0]} · {mode}",
                  rows.units.iloc[0], out, f"{stage}-{target}")
    if stage == "cate":
        heterogeneity(src, out, mode)


def heterogeneity(src, out, mode):
    from matplotlib import pyplot as plt
    report = json.loads((src/"results.json").read_text("utf-8"))
    gates = pd.DataFrame(report["gates"])
    table(gates, out, "gates", ["outcome", "feature", "label", "n", "estimate", "lo", "hi", "difference_p_holm"])
    profiles = pd.json_normalize(report["clusters"])
    if not profiles.empty:
        table(profiles, out, "cluster-profiles")
    for (target, feature), rows in gates.groupby(["outcome", "feature"]):
        intervals(rows, rows.label, f"{target} effect by {feature} · held-out, on support · {mode}",
                  rows.units.iloc[0], out, f"gate-{target}-{feature}")
    for target, dist in report["iates"].items():
        fig, (rank, hist) = plt.subplots(1, 2, figsize=(9, 3.5))
        curve = pd.DataFrame(dist["mcf_sorted"])
        bins = pd.DataFrame(dist["histogram"])
        units = gates.loc[gates.outcome == target, "units"].iloc[0]
        rank.plot(100*curve.p, curve.value, color="#23786d")
        rank.set(xlabel="Percentile", ylabel=units, title="Sorted MCF estimates")
        hist.bar(bins.lo, bins["count"], width=bins.hi-bins.lo, align="edge", color="#23786d")
        hist.set(xlabel=units, ylabel="People", title="Distribution")
        fig.suptitle(f"Estimated individual {target} effects · {mode}")
        save(fig, out, f"individual-{target}")


def policy_tables(src, out, mode):
    from matplotlib import pyplot as plt
    r = json.loads((src/"results.json").read_text("utf-8"))
    values, shares = [], []
    units = r["meta"]["units"]
    for rule in r["baselines"] + r["policies"] + r["support_refits"]:
        for role in ("train", "test"):
            s = rule[role]
            values.append(dict(rule=rule["id"], split=role, units=units, estimate=s["value"], lo=s.get("lo"), hi=s.get("hi"),
                               gain_vs_control=s.get("gain_vs_control", s.get("gain_vs_none")),
                               gain_lo=s.get("gain_lo"), gain_hi=s.get("gain_hi"),
                               unsupported=s.get("unsupported_action_count", s.get("unsupported_degree_action_count"))))
            for arm, fraction in zip(r["meta"]["arm_labels"], s["shares"], strict=True):
                shares.append(dict(rule=rule["id"], split=role, action=arm, share=fraction))
    df, alloc = pd.DataFrame(values), pd.DataFrame(shares)
    table(df, out, "policy-values", ["rule", "split", "estimate", "lo", "hi", "gain_vs_control", "unsupported"])
    table(alloc, out, "policy-allocations")
    table(pd.DataFrame(r["contrasts"]), out, "policy-paired-contrasts")
    test = df[df.split == "test"]
    intervals(test, test.rule, f"Held-out policy values · {mode}", units, out, "policy-values", zero=False)
    wide = alloc[alloc.split == "test"].pivot(index="rule", columns="action", values="share")
    fig, ax = plt.subplots(figsize=(8, max(4, .3*len(wide)+1)))
    (wide*100).plot.barh(ax=ax, stacked=True, width=.75, colormap="Set2")
    ax.set(xlabel="Held-out allocation (%)", ylabel="", title=f"Policy assignments · {mode}")
    ax.legend(title="Assigned action", bbox_to_anchor=(1.01, 1))
    save(fig, out, "policy-allocations")


def export_run(root, *, partial=False):
    root = Path(root).resolve()
    path = root/"manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    if manifest.get("format") == "assessment-v1":
        from .assessment import export_assessment
        return export_assessment(root, partial=partial)
    require(manifest["status"] == "complete" and all(s["status"] == "complete" for s in manifest["stages"].values()),
            "Export requires a completed run")
    start = perf_counter()
    mode = manifest["mode"]
    matplotlib.use("Agg")
    with TemporaryDirectory(dir=root) as directory, matplotlib.rc_context({"font.size": 10, "axes.spines.top": False,
                                                                           "axes.spines.right": False}):
        tmp = Path(directory)
        for s in manifest["stages"]:
            if s == "simulation":
                table(pd.read_csv(root/s/"simulation.csv"), tmp, s)
            elif s == "prediction":
                prediction_tables(root/s, tmp, mode)
            elif s in ("ate", "cate"):
                effect_tables(root/s, tmp, mode)
            elif s == "policy":
                policy_tables(root/s, tmp, mode)
        out = root/"exports"
        out.mkdir(exist_ok=True)
        files = []
        for p in tmp.iterdir():
            files.append(f"exports/{p.name}")
            p.replace(out/p.name)
    manifest["export"] = {"seconds": round(perf_counter()-start, 3), "files": sorted(files),
                          "source_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                          "matplotlib": matplotlib.__version__}
    manifest["files"] = sorted(set(manifest["files"]) | set(files))
    write_json(path, manifest)
    return out
