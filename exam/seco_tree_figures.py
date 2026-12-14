"""Render the fitted policy trees and paired test gains without fitting models."""
import matplotlib
import numpy as np

from .export import save
from .seco_policy import OPTIONS

INK, GREEN, OCHRE = "#203934", "#11523E", "#9E592F"


def _question(node):
    key, cut = node["feature"], node["cut"]
    if key == "voc_deg":
        return ("No vocational\ndegree?", "Degree below\nuniversity?", "University\ndegree?")[cut]
    if key == "sex":
        if cut != 1:
            raise ValueError("Expected SEX ≤ 1 (women) versus SEX > 1 (men)")
        return "Woman?"
    return {
        "unem_x0": f"Unemployed\n≤ {cut} months?",
        "earn_x0": f"Prior earnings\n≤ {cut:,} per month?",
        "age": f"Age ≤ {cut}?",
        "school": f"Schooling code\n≤ {cut}?",
    }[key]


def _shape(node):
    if "action" in node:
        return 1, 0
    left, a = _shape(node["yes"])
    right, b = _shape(node["no"])
    return left + right, 1 + max(a, b)


def _diagram(ax, tree, limit):
    """Space branches according to terminal leaf counts, including unbalanced trees."""
    count, depth = _shape(tree)
    ax.set(xlim=(0, count), ylim=(depth + .38, -.38))
    ax.set_axis_off()
    ax.set_title(f"Depth limit {limit}", loc="left", color=GREEN, fontsize=15, fontweight="bold")
    ax.axhline(-.38, color="#A5BCB2", lw=1)

    def place(node, start, row):
        if "action" in node:
            x = start + .5
            option = OPTIONS[node["action"]]
            action = "No programme" if option == "None" else option
            label = ("Everyone → " if not depth else "") + f"{action}\nn = {node['n']:,}"
            ax.text(x, row, label, ha="center", va="center", color="white", fontweight="bold",
                    bbox=dict(facecolor=GREEN, edgecolor="none", boxstyle="round,pad=.4"))
            return x
        left = place(node["yes"], start, row+1)
        right = place(node["no"], start+_shape(node["yes"])[0], row+1)
        x = (left+right)/2
        for child, branch in [(left, "Yes"), (right, "No")]:
            ax.plot([x, x, child, child], [row, row+.5, row+.5, row+1],
                    zorder=0, color="#739386", lw=1.5)
            ax.text((child+x)/2, row+.5, branch, ha="center", va="center", color=OCHRE,
                    fontsize=11, fontweight="bold", bbox=dict(fc="white", ec="none", pad=2))
        ax.text(x, row, _question(node), ha="center", va="center", fontweight="bold",
                bbox=dict(facecolor="#E8F2EC", edgecolor="none", boxstyle="round,pad=.4"))
        return x

    place(tree, 0, 0)


def _comparison(out, models, scores):
    from matplotlib import pyplot as plt
    rows = scores.loc[scores.split == "Test"].set_index(["specification", "depth"])
    order = [(name, d) for name in models for d in (2, 3)]
    rows = rows.loc[order]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE9E4")
    ax.spines[:].set_visible(False)
    ax.set_ylim(5.6, -.6)
    ax.set_yticks(range(6), [f"{name}   ·   depth {d}" for name, d in order])
    ax.tick_params(length=0, pad=7)
    for y in (1.5, 3.5):
        ax.axhline(y, color="#CFDFD7", lw=1)
    for i, r in enumerate(rows.itertuples()):
        color = GREEN if i % 2 == 0 else OCHRE
        ax.errorbar(r.gain_pp, i, xerr=[[r.gain_pp-r.lo_pp], [r.hi_pp-r.gain_pp]],
                    fmt="o" if i % 2 == 0 else "s", color=color, ms=8, capsize=5, lw=2.5)
        ax.text(1.03, i, f"{r.gain_pp:+.2f}   [{r.lo_pp:+.2f}, {r.hi_pp:+.2f}]",
                transform=ax.get_yaxis_transform(), va="center", fontsize=14, color=color)
    ax.set_xlim(min(0, rows.lo_pp.min())-.5, max(0, rows.hi_pp.max())+.5)
    ax.axvline(0, color="#8AA59B", lw=1.3)
    ax.set_xlabel("Test employment gain vs observed referrals (percentage points)", labelpad=8)
    ax.text(1.03, 1.02, "Gain and 95% CI", transform=ax.transAxes, fontweight="bold")
    save(fig, out, "comparison")


@matplotlib.rc_context({"pdf.fonttype": 42, "font.size": 13, "text.color": INK,
                        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
def render(out, models, scores):
    from matplotlib import pyplot as plt
    _comparison(out, models, scores)
    fig, axes = plt.subplots(1,3,figsize=(17.2,5.3),gridspec_kw={"width_ratios":[.6,1.4,1.2]})
    for ax,(spec,trees) in zip(axes,models.items(),strict=True):
        _diagram(ax, trees["Depth 2"], 2)
        ax.set_title(spec,loc="left",fontsize=18,fontweight="bold",color=GREEN)
    save(fig,out,"depth2")
    for spec, trees in models.items():
        heights = np.array([_shape(trees[f"Depth {d}"])[1]+1 for d in (2, 3)])
        fig, axes = plt.subplots(2, 1, figsize=(15, 1.35*heights.sum()+1.6),
                                 gridspec_kw={"height_ratios": heights})
        fig.suptitle(f"{spec} policy trees  ·  Q4 19X9 employment", fontsize=19, fontweight="bold")
        for ax, d in zip(axes, (2, 3), strict=True):
            _diagram(ax, trees[f"Depth {d}"], d)
        axes[1].text(.5, -.07, "Leaf counts refer to development cases. "
                     "The support check applies after the tree recommends an option.",
                     transform=axes[1].transAxes, ha="center", va="top", fontsize=12)
        save(fig, out, spec.lower())
