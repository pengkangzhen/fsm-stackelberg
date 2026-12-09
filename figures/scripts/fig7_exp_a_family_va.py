"""Fig. 7 — Exp-A model-layer plant (F-ME) across instances I1–I3 and n=90 pool.

Panel (a): round-1 confirmation (VA at K=1) across I1, I2, I3, and Pooled (n=90).
Panel (b): final verified attribution (VA at K=3) across the same four groups.
Paired exact McNemar two-sided p-values on the n=90 pool are shown via brackets
above the Pooled bars.

All values are read from results/p4_grid/summary.json; nothing is hardcoded
except the display mapping and the contract self-check.

Run:  uv run --no-sync python figures/scripts/fig7_exp_a_family_va.py
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(
    0,
    "/Users/pengkangzhen/.gemini/config/plugins/scientific-research-plugin/skills/figure-plotting/scripts",
)
from figstyle import load_style, save_fig

import matplotlib.pyplot as plt

load_style()

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results" / "p4_grid" / "summary.json"

C_CAUSAL, C_RANDOM, C_REVERSE = "#0072B2", "#E69F00", "#CC79A7"
COLORS = {"causal": C_CAUSAL, "random": C_RANDOM, "reverse": C_REVERSE}
ORDERS = ["causal", "random", "reverse"]
OFFSETS = {"causal": -0.27, "random": 0.0, "reverse": 0.27}
WIDTH = 0.23

GROUPS = [
    ("I1", "plants", "meforcezero"),
    ("I2", "instances", "famH4O10_mefz"),
    ("I3", "instances", "famH6O5_mefz"),
    ("Pooled\n($n$=90)", "instances", "_all_mefz_pooled"),
]

# Contract self-check: (section, key) -> metric -> order -> (k, n)
EXPECTED = {
    ("plants", "meforcezero"): {
        "verified_at_1": {"causal": (14, 30), "random": (9, 30), "reverse": (0, 30)},
        "verified":      {"causal": (14, 30), "random": (13, 30), "reverse": (7, 30)},
    },
    ("instances", "famH4O10_mefz"): {
        "verified_at_1": {"causal": (21, 30), "random": (5, 30), "reverse": (0, 30)},
        "verified":      {"causal": (21, 30), "random": (13, 30), "reverse": (8, 30)},
    },
    ("instances", "famH6O5_mefz"): {
        "verified_at_1": {"causal": (11, 30), "random": (3, 30), "reverse": (0, 30)},
        "verified":      {"causal": (11, 30), "random": (8, 30), "reverse": (7, 30)},
    },
    ("instances", "_all_mefz_pooled"): {
        "verified_at_1": {"causal": (46, 90), "random": (17, 90), "reverse": (0, 90)},
        "verified":      {"causal": (46, 90), "random": (34, 90), "reverse": (22, 90)},
    },
}


def load_data():
    data = json.loads(SUMMARY.read_text())
    table = {}
    for _, sec, key in GROUPS:
        blk = data[sec][key]
        agg = blk["agg"]
        table[(sec, key)] = {}
        for metric in ("verified_at_1", "verified"):
            table[(sec, key)][metric] = {}
            for o in ORDERS:
                got = (int(agg[o][metric]), int(agg[o]["n"]))
                exp = EXPECTED[(sec, key)][metric][o]
                if got != exp:
                    raise ValueError(
                        f"data drift: {sec}.{key}.{metric}.{o} = {got}, expected {exp}"
                    )
                table[(sec, key)][metric][o] = got
    pooled = data["instances"]["_all_mefz_pooled"]
    pvals = {
        "verified_at_1": {
            "causal|random": float(pooled["mcnemar_verified_at_1"]["causal|random"]["p"]),
            "causal|reverse": float(pooled["mcnemar_verified_at_1"]["causal|reverse"]["p"]),
        },
        "verified": {
            "causal|random": float(pooled["mcnemar_verified"]["causal|random"]["p"]),
            "causal|reverse": float(pooled["mcnemar_verified"]["causal|reverse"]["p"]),
        },
    }
    return table, pvals


def fmt_p_tex(p: float) -> str:
    if p >= 0.001:
        return rf"$p={p:.3f}$"
    exp = int(math.floor(math.log10(p)))
    mant = p / (10 ** exp)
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
        fontsize=6,
        color="0.15",
    )


def draw_panel(ax, table, pvals, metric: str, panel_label: str,
               show_ylabel: bool, add_legend_labels: bool) -> None:
    xs = [0.0, 1.0, 2.0, 3.25]
    for o in ORDERS:
        for idx, (_, sec, key) in enumerate(GROUPS):
            x = xs[idx] + OFFSETS[o]
            k, n = table[(sec, key)][metric][o]
            h = k / n
            ax.bar(
                [x], [h], width=WIDTH, color=COLORS[o],
                edgecolor="black", linewidth=0.4,
                label=o if (add_legend_labels and idx == 0) else "_nolegend_",
            )
            ax.text(
                x, h + 0.018, f"{k}/{n}",
                ha="center", va="bottom", fontsize=4.8,
            )

    ax.axvline(2.625, color="0.72", linestyle="--", linewidth=0.7,
               zorder=1, label="_nolegend_")

    # Significance brackets above Pooled (x = 3.25)
    x_pool = xs[-1]
    draw_bracket(
        ax,
        x_pool + OFFSETS["causal"],
        x_pool + OFFSETS["random"],
        y=0.66, h=0.025,
        text=fmt_p_tex(pvals[metric]["causal|random"]),
    )
    draw_bracket(
        ax,
        x_pool + OFFSETS["causal"],
        x_pool + OFFSETS["reverse"],
        y=0.85, h=0.025,
        text=fmt_p_tex(pvals[metric]["causal|reverse"]),
    )

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for lbl, _, _ in GROUPS], fontsize=7.5)
    ax.set_xlim(-0.55, xs[-1] + 0.62)
    ax.set_ylim(0, 1.08)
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
    table, pvals = load_data()

    fig = plt.figure(figsize=(5.5, 2.45))
    gs = fig.add_gridspec(
        1, 2, left=0.095, right=0.985, bottom=0.22, top=0.85, wspace=0.10
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    draw_panel(
        ax_a, table, pvals, "verified_at_1",
        r"(a) Round-1 confirmation ($\mathrm{VA}_1$)",
        show_ylabel=True, add_legend_labels=True,
    )
    draw_panel(
        ax_b, table, pvals, "verified",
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

    save_fig(fig, "fig7_exp_a_family_va", outdir="figures")

    print("Plotted F-ME instance-family VA (K=1 and K=3) + n=90 pool:")
    for lbl, sec, key in GROUPS:
        flat_lbl = lbl.replace("\n", " ")
        v1 = " ".join(f"{o}={table[(sec, key)]['verified_at_1'][o][0]}/{table[(sec, key)]['verified_at_1'][o][1]}" for o in ORDERS)
        v3 = " ".join(f"{o}={table[(sec, key)]['verified'][o][0]}/{table[(sec, key)]['verified'][o][1]}" for o in ORDERS)
        print(f"  {flat_lbl:15s} K=1[{v1}]  K=3[{v3}]")


if __name__ == "__main__":
    main()
