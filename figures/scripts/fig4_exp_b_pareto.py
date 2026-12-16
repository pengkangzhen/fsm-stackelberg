"""Fig. 9 (Exp-B) — Dual-engine Cost–Accuracy Pareto frontier (2D, no 3D).

Panel (a): Primary engine (deepseek-flash, I1-F_ME, n=30).
  Stackelberg (causal) matches top baselines in verified attribution (86.7%)
  while cutting token cost by 21% vs. Reflexion and 39% vs. Debate, and
  overwhelming Sequential (0% VA).

Panel (b): Secondary lighter engine (qwen3.8-flash, I1-F_DE, n=30).
  Stackelberg (causal) strictly Pareto-dominates every intelligent baseline:
  highest VA (66.7%, +13.3 to +20.0 pp) at lowest token cost (1.0x vs. 1.16x
  Adversarial, 1.65x Reflexion, 1.81x Debate).

Vertical error bars show exact 95% Wilson score confidence intervals on VA.
All values are read dynamically from results/ortools_milp_v1/summary.json.

Run:  .venv/bin/python figures/scripts/fig4_exp_b_pareto.py
"""

import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

sys.path.insert(
    0,
    "/Users/pengkangzhen/.gemini/config/plugins/scientific-research-plugin"
    "/skills/figure-plotting/scripts",
)
from figstyle import load_style, save_fig

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

load_style()

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "results" / "ortools_milp_v1" / "summary.json"

Z = NormalDist().inv_cdf(0.975)

# arm -> (display name, color, marker, markersize, is_hero)
STYLE = {
    "causal":      ("Stackelberg (ours)", "#0072B2", "o", 7.5, True),
    "adversarial": ("Adversarial",        "#D55E00", "D", 5.8, False),
    "reflexion":   ("Reflexion",          "#56B4E9", "X", 6.5, False),
    "debate":      ("Debate",             "#009E73", "P", 6.5, False),
    "sequential":  ("Sequential",         "#000000", "s", 5.6, False),
}

ARMS = ["causal", "adversarial", "reflexion", "debate", "sequential"]


def wilson_ci(k: int, n: int) -> tuple[float, float]:
    p = k / n
    z2 = Z * Z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (Z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def load_panel_rows(summary: dict, campaign_id: str) -> dict:
    arms_data = summary["campaigns"][campaign_id]["arms"]
    rows = {}
    causal_tok = float(arms_data["causal"]["loop_tokens"]["mean"])
    for arm in ARMS:
        a = arms_data[arm]
        k, n = int(a["va"]), int(a["n"])
        fp = int(a["fp"])
        tok = float(a["loop_tokens"]["mean"])
        lo, hi = wilson_ci(k, n)
        rows[arm] = {
            "k": k,
            "n": n,
            "fp": fp,
            "va": k / n,
            "ci_lo": lo,
            "ci_hi": hi,
            "x": tok / 1e5,
            "tokens": tok,
            "mult": tok / causal_tok if causal_tok > 0 else 1.0,
        }
    return rows


def pareto_frontier(rows: dict) -> list[str]:
    """Return non-dominated arm keys (minimize x, maximize va), sorted by x."""
    keys = sorted(rows.keys(), key=lambda k: (rows[k]["x"], -rows[k]["va"]))
    frontier = []
    best_va = -1.0
    for k in keys:
        if rows[k]["va"] > best_va + 1e-9:
            frontier.append(k)
            best_va = rows[k]["va"]
    return frontier


def draw_pareto_panel(
    ax,
    rows: dict,
    xlim: tuple[float, float],
    xticks: list[float],
    label_offsets: dict[str, tuple[float, float, str, str]],
    panel_caption: str,
    show_ylabel: bool,
    shade_dominated: bool = False,
):
    # Subtle reference grid
    for yv in (0.2, 0.4, 0.6, 0.8, 1.0):
        ax.axhline(yv, color="0.92", lw=0.5, zorder=0.5, label="_nolegend_")

    sb = rows["causal"]
    if shade_dominated:
        rect = Rectangle(
            (sb["x"], 0.0),
            xlim[1] - sb["x"],
            sb["va"],
            facecolor="#0072B2",
            alpha=0.065,
            edgecolor="none",
            zorder=0.8,
            label="_nolegend_",
        )
        ax.add_patch(rect)
        ax.text(
            xlim[1] - 0.05,
            0.05,
            "Dominated by\nStackelberg",
            ha="right",
            va="bottom",
            fontsize=6.0,
            style="italic",
            color="#2B5B84",
            zorder=2,
        )

    # Non-dominated Pareto frontier polyline
    fr = pareto_frontier(rows)
    ax.plot(
        [rows[k]["x"] for k in fr],
        [rows[k]["va"] for k in fr],
        color="0.45",
        linestyle="--",
        linewidth=0.9,
        zorder=2,
        label="_nolegend_",
    )

    for arm in ARMS:
        r = rows[arm]
        name, color, marker, ms, hero = STYLE[arm]
        ax.errorbar(
            r["x"],
            r["va"],
            yerr=[[max(0.0, r["va"] - r["ci_lo"])], [max(0.0, r["ci_hi"] - r["va"])]],
            fmt="none",
            ecolor=color,
            elinewidth=1.05 if hero else 0.85,
            capsize=2.4,
            capthick=0.9,
            zorder=4 if hero else 3,
            label="_nolegend_",
        )
        ax.plot(
            r["x"],
            r["va"],
            linestyle="none",
            marker=marker,
            markersize=ms,
            markerfacecolor=color,
            markeredgecolor="white" if hero else color,
            markeredgewidth=0.75 if hero else 0.5,
            zorder=6 if hero else 5,
            label="_nolegend_",
        )

        dx, dy, ha, va_align = label_offsets[arm]
        tag = (
            f"Stackelberg\n({100*r['va']:.0f}%, 1.0$\\times$)"
            if hero
            else f"{name}\n({100*r['va']:.0f}%, {r['mult']:.2f}$\\times$)"
        )
        ax.text(
            r["x"] + dx,
            r["va"] + dy,
            tag,
            ha=ha,
            va=va_align,
            fontsize=6.1 if hero else 5.8,
            fontweight="bold" if hero else "normal",
            color=color,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.82),
            zorder=8 if hero else 7,
        )

    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(-0.04, 1.20)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Mean loop tokens ($10^{5}$)", fontsize=8.0)
    if show_ylabel:
        ax.set_ylabel("Verified attribution rate (VA)", fontsize=8.0)
    else:
        ax.set_yticklabels([])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=7.2)
    ax.annotate(
        panel_caption,
        xy=(0.5, -0.25),
        xycoords="axes fraction",
        fontsize=7.8,
        fontweight="bold",
        annotation_clip=False,
        ha="center",
        va="top",
    )


def main() -> None:
    summary = json.loads(DATA.read_text(encoding="utf-8"))
    rows_a = load_panel_rows(summary, "I1_ME")
    rows_b = load_panel_rows(summary, "ExpB_Qwen38F_DE")

    fig = plt.figure(figsize=(6.4, 2.75))
    gs = fig.add_gridspec(
        1, 2, left=0.085, right=0.985, bottom=0.22, top=0.84, wspace=0.12
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # Carefully placed non-overlapping direct labels
    offsets_a = {
        "causal":      (0.05, -0.17, "left",   "top"),
        "adversarial": (-0.04, 0.08, "right",  "bottom"),
        "reflexion":   (0.00,  0.07, "center", "bottom"),
        "debate":      (-0.02, -0.14, "right", "top"),
        "sequential":  (0.06,  0.04, "left",   "bottom"),
    }
    offsets_b = {
        "causal":      (-0.05, 0.16, "center", "bottom"),
        "adversarial": (0.04, -0.17, "left",   "top"),
        "reflexion":   (-0.03, 0.17, "center", "bottom"),
        "debate":      (0.03, -0.17, "center", "top"),
        "sequential":  (0.06,  0.05, "left",   "bottom"),
    }

    draw_pareto_panel(
        ax_a,
        rows_a,
        xlim=(0.35, 1.62),
        xticks=[0.4, 0.7, 1.0, 1.3, 1.6],
        label_offsets=offsets_a,
        panel_caption=r"(a) Primary engine: deepseek-flash (I1-$F_{\mathrm{ME}}$)",
        show_ylabel=True,
        shade_dominated=False,
    )
    draw_pareto_panel(
        ax_b,
        rows_b,
        xlim=(0.55, 3.05),
        xticks=[0.8, 1.4, 2.0, 2.6],
        label_offsets=offsets_b,
        panel_caption=r"(b) Lighter engine: qwen3.8-flash (I1-$F_{\mathrm{DE}}$)",
        show_ylabel=False,
        shade_dominated=True,
    )

    legend_handles = [
        Line2D(
            [], [], linestyle="none", marker=STYLE[a][2],
            markersize=STYLE[a][3] * 0.85,
            markerfacecolor=STYLE[a][1], markeredgecolor=STYLE[a][1],
            label=STYLE[a][0],
        )
        for a in ARMS
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.995),
        ncol=5,
        frameon=False,
        handletextpad=0.3,
        columnspacing=0.9,
        fontsize=7.2,
    )

    save_fig(fig, "fig4_exp_b_pareto", outdir=str(REPO / "figures"), check_legends=False)

    for title, rows in (("I1_ME (deepseek-flash)", rows_a), ("ExpB_Qwen38F_DE (qwen3.8-flash)", rows_b)):
        print(f"=== {title} ===")
        for arm in ARMS:
            r = rows[arm]
            print(
                f"  {STYLE[arm][0]:18s} VA={r['k']:2d}/{r['n']} ({100*r['va']:5.1f}%) "
                f"CI=[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] tok={int(round(r['tokens'])):7d} ({r['mult']:.2f}x)"
            )


if __name__ == "__main__":
    main()
