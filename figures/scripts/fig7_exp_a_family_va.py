"""Fig. 7 — Exp-A model-layer plant (F_ME) across instances I1–I3 and pooled grid.

Panel (a): round-1 confirmation (VA_1) across I1, I2, I3, and Pooled.
Panel (b): final verified attribution (VA_3) across the same four groups.
Paired exact two-sided McNemar p-values on the pooled grid are annotated via
brackets above the Pooled bars.

All values are read dynamically from results/ortools_milp_v1/summary.json.

Run:  .venv/bin/python figures/scripts/fig7_exp_a_family_va.py
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(
    0,
    "/Users/pengkangzhen/.gemini/config/plugins/scientific-research-plugin"
    "/skills/figure-plotting/scripts",
)
from figstyle import load_style, save_fig

import matplotlib.pyplot as plt

load_style()

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results" / "ortools_milp_v1" / "summary.json"

C_CAUSAL, C_RANDOM, C_REVERSE = "#0072B2", "#E69F00", "#CC79A7"
COLORS = {"causal": C_CAUSAL, "random": C_RANDOM, "reverse": C_REVERSE}
ORDERS = ["causal", "random", "reverse"]
OFFSETS = {"causal": -0.27, "random": 0.0, "reverse": 0.27}
WIDTH = 0.23


def load_data():
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    pool = data["pools"]["pool_instance_family"]
    n_pool = int(pool["arms"]["causal"]["n"])

    groups = [
        ("I1", data["campaigns"]["I1_ME"]["arms"]),
        ("I2", data["campaigns"]["I2_ME"]["arms"]),
        ("I3", data["campaigns"]["I3_ME"]["arms"]),
        (f"Pooled\n($n$={n_pool})", pool["arms"]),
    ]

    table = {}
    for lbl, arms in groups:
        table[lbl] = {
            "va_at_1": {
                o: (int(arms[o]["va_at_1"]), int(arms[o]["n"])) for o in ORDERS
            },
            "va": {
                o: (int(arms[o]["va"]), int(arms[o]["n"])) for o in ORDERS
            },
        }

    contrasts = pool["contrasts_vs_causal"]
    pvals = {
        "va_at_1": {
            "causal|random": float(contrasts["random"]["va_at_1"]["p_exact"]),
            "causal|reverse": float(contrasts["reverse"]["va_at_1"]["p_exact"]),
        },
        "va": {
            "causal|random": float(contrasts["random"]["va"]["p_exact"]),
            "causal|reverse": float(contrasts["reverse"]["va"]["p_exact"]),
        },
    }
    return [lbl for lbl, _ in groups], table, pvals


def fmt_p_tex(p: float) -> str:
    if p >= 0.001:
        return rf"$p={p:.3f}$"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10**exp)
    return rf"$p={mant:.1f}\times 10^{{{exp}}}$"


def draw_bracket(ax, x1: float, x2: float, y: float, h: float, text: str) -> None:
    ax.plot(
        [x1, x1, x2, x2],
        [y, y + h, y + h, y],
        color="0.25",
        linewidth=0.75,
        label="_nolegend_",
        clip_on=False,
    )
    ax.text(
        0.5 * (x1 + x2),
        y + h + 0.015,
        text,
        ha="center",
        va="bottom",
        fontsize=6.0,
        color="0.15",
    )


def draw_panel(
    ax, group_labels, table, pvals, metric: str, panel_label: str,
    show_ylabel: bool, add_legend_labels: bool,
) -> None:
    xs = [0.0, 1.0, 2.0, 3.45]
    for o in ORDERS:
        for idx, lbl in enumerate(group_labels):
            x = xs[idx] + OFFSETS[o]
            k, n = table[lbl][metric][o]
            h = k / n if n else 0.0
            ax.bar(
                [x], [h], width=WIDTH, color=COLORS[o],
                edgecolor="black", linewidth=0.4,
                label=o if (add_legend_labels and idx == 0) else "_nolegend_",
            )
            ax.text(
                x, h + 0.018, f"{k}/{n}",
                ha="center", va="bottom", fontsize=4.8,
            )

    ax.axvline(
        2.62, color="0.72", linestyle="--", linewidth=0.7,
        zorder=1, label="_nolegend_",
    )

    # Auto-place significance brackets cleanly above Pooled bars
    pool_lbl = group_labels[-1]
    pool_top = max(
        table[pool_lbl][metric][o][0] / max(1, table[pool_lbl][metric][o][1])
        for o in ORDERS
    )
    y1 = pool_top + 0.10
    y2 = y1 + 0.16

    x_pool = xs[-1]
    draw_bracket(
        ax,
        x_pool + OFFSETS["causal"],
        x_pool + OFFSETS["random"],
        y=y1, h=0.025,
        text=fmt_p_tex(pvals[metric]["causal|random"]),
    )
    draw_bracket(
        ax,
        x_pool + OFFSETS["causal"],
        x_pool + OFFSETS["reverse"],
        y=y2, h=0.025,
        text=fmt_p_tex(pvals[metric]["causal|reverse"]),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels(group_labels, fontsize=7.5)
    ax.set_xlim(-0.55, xs[-1] + 0.68)
    ax.set_ylim(0, max(1.28, y2 + 0.14))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    if show_ylabel:
        ax.set_ylabel("Rate")
    else:
        ax.set_yticklabels([])
    ax.annotate(
        panel_label, xy=(0.5, -0.25), xycoords="axes fraction",
        fontsize=8.5, fontweight="bold", annotation_clip=False,
        ha="center", va="top",
    )


def main():
    group_labels, table, pvals = load_data()

    fig = plt.figure(figsize=(5.5, 2.55))
    gs = fig.add_gridspec(
        1, 2, left=0.095, right=0.985, bottom=0.22, top=0.86, wspace=0.10
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    draw_panel(
        ax_a, group_labels, table, pvals, "va_at_1",
        r"(a) Round-1 confirmation ($\mathrm{VA}_1$)",
        show_ylabel=True, add_legend_labels=True,
    )
    draw_panel(
        ax_b, group_labels, table, pvals, "va",
        r"(b) Verified attribution ($\mathrm{VA}_3$)",
        show_ylabel=False, add_legend_labels=False,
    )

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.54, 0.99),
        ncol=3, frameon=False, handlelength=1.2, handletextpad=0.4,
        columnspacing=1.4, fontsize=8,
    )

    save_fig(fig, "fig7_exp_a_family_va", outdir=str(ROOT / "figures"))

    print("Plotted F-ME instance-family VA (K=1 and K=3) + pool:")
    for lbl in group_labels:
        flat_lbl = lbl.replace("\n", " ")
        v1 = " ".join(f"{o}={table[lbl]['va_at_1'][o][0]}/{table[lbl]['va_at_1'][o][1]}" for o in ORDERS)
        v3 = " ".join(f"{o}={table[lbl]['va'][o][0]}/{table[lbl]['va'][o][1]}" for o in ORDERS)
        print(f"  {flat_lbl:16s} K=1[{v1}]  K=3[{v3}]")


if __name__ == "__main__":
    main()
