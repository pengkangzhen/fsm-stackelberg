"""Fig. 10 (Exp-C): inspection diagnostics —
(a) Episode outcome breakdown by confirmation round (VA at K=1/2/3) plus
    hatched blind absorption (SSR - VA) across all 7 protocols on I1-F_ME
    (deepseek-flash, n=30).
(b) Comply overturn rate decomposed by refutation type (oracle-free Runtime
    Error & Ill-Posed Model vs. oracle-dependent Spurious Optimal) across all
    5 Exp-B protocols on the lighter engine (qwen3.8-flash, I1-F_DE, n=30).

All values are read dynamically from results/ortools_milp_v1/summary.json.

Run:  .venv/bin/python figures/scripts/fig3_exp_c_steps.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(
    0,
    "/Users/pengkangzhen/.gemini/config/plugins/scientific-research-plugin"
    "/skills/figure-plotting/scripts",
)
from figstyle import load_style, save_fig

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

load_style()
plt.rcParams["hatch.linewidth"] = 0.55

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "ortools_milp_v1" / "summary.json"

DISPLAY_A = {
    "causal":      "sb_causal",
    "random":      "sb_random",
    "reverse":     "sb_reverse",
    "adversarial": "adversarial",
    "reflexion":   "reflexion",
    "debate":      "debate",
    "sequential":  "sequential",
}

DISPLAY_B = {
    "causal":      "sb_causal",
    "adversarial": "adversarial",
    "reflexion":   "reflexion",
    "debate":      "debate",
    "sequential":  "sequential",
}

# Colorblind-safe muted palette
C_R1, C_R2, C_R3 = "#214E78", "#6EA0C8", "#CFE1F2"
C_BA = "#EFEFEF"
C_CRASH, C_INFEAS, C_SPUR = "#B85A4A", "#4A8B8C", "#D8D8D8"


def main():
    raw = json.loads(DATA.read_text(encoding="utf-8"))
    arms_a = raw["campaigns"]["I1_ME"]["arms"]
    arms_b = raw["campaigns"]["ExpB_Qwen38F_DE"]["arms"]

    # Order Panel (a) by descending VA@3 (sb_causal prioritized on tie)
    order_a = sorted(
        DISPLAY_A.keys(),
        key=lambda m: (-arms_a[m]["va_at_3"] / arms_a[m]["n"], m != "causal", m),
    )
    # Order Panel (b) with sb_causal first, then by ascending overturn rate
    order_b = ["causal", "debate", "reflexion", "sequential", "adversarial"]

    fig = plt.figure(figsize=(6.6, 2.85))
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.12, 1.0], wspace=0.33,
        left=0.125, right=0.985, top=0.77, bottom=0.17,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    # ------------------------------------------------------------ Panel (a)
    y_a = np.arange(len(order_a))
    h_a = 0.60

    r1 = np.array([arms_a[m]["va_at_1"] / arms_a[m]["n"] for m in order_a])
    r2 = np.array([(arms_a[m]["va_at_2"] - arms_a[m]["va_at_1"]) / arms_a[m]["n"] for m in order_a])
    r3 = np.array([(arms_a[m]["va_at_3"] - arms_a[m]["va_at_2"]) / arms_a[m]["n"] for m in order_a])
    ba = np.array([arms_a[m]["blind_absorption"] / arms_a[m]["n"] for m in order_a])

    for xv in (0.25, 0.5, 0.75, 1.0):
        ax_a.axvline(xv, color="0.91", lw=0.5, zorder=0.5, label="_nolegend_")

    ax_a.barh(y_a, r1, height=h_a, color=C_R1, edgecolor="white", lw=0.5, zorder=3, label=r"$K{=}1$")
    ax_a.barh(y_a, r2, left=r1, height=h_a, color=C_R2, edgecolor="white", lw=0.5, hatch="///", zorder=3, label=r"$+K{=}2$")
    ax_a.barh(y_a, r3, left=r1 + r2, height=h_a, color=C_R3, edgecolor="#4A769E", lw=0.5, hatch="xxx", zorder=3, label=r"$+K{=}3$")
    ax_a.barh(y_a, ba, left=r1 + r2 + r3, height=h_a, color=C_BA, edgecolor="#777777", lw=0.5, hatch="////", zorder=3, label="Blind abs.")

    for yi, m in enumerate(order_a):
        d = arms_a[m]
        tot = (d["va_at_3"] + d["blind_absorption"]) / d["n"]
        fw = "bold" if m == "causal" else "normal"
        ax_a.text(
            tot + 0.018, yi, f"VA {d['va_at_3']}/{d['n']}",
            va="center", ha="left", fontsize=5.8, fontweight=fw, color="0.15",
        )

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([DISPLAY_A[m] for m in order_a], fontsize=7.0)
    for tick, m in zip(ax_a.get_yticklabels(), order_a):
        if m == "causal":
            tick.set_fontweight("bold")
    ax_a.set_ylim(len(order_a) - 0.45, -0.75)
    ax_a.set_xlim(0.0, 1.28)
    ax_a.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_a.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0"])
    ax_a.set_xlabel("Episode rate (VA + blind absorption)", fontsize=7.5)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.tick_params(labelsize=6.8)
    ax_a.annotate(
        r"(a) Confirmation & blind absorption (I1-$F_{\mathrm{ME}}$)",
        xy=(0.0, 1.18), xycoords="axes fraction",
        fontsize=7.6, fontweight="bold", annotation_clip=False,
    )
    ax_a.legend(
        ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.01),
        frameon=False, handlelength=0.90, handletextpad=0.22,
        columnspacing=0.40, fontsize=5.7,
    )

    # ------------------------------------------------------------ Panel (b)
    y_b = np.arange(len(order_b))
    h_b = 0.54

    p_crash, p_infeas, p_spur, rates = [], [], [], []
    tot_comply, tot_ovt = 0, 0
    for m in order_b:
        ec = arms_b[m]["exp_c"]
        nc = max(1, ec["n_comply_resolved"])
        ot = ec["overturn_by_type"]
        p_crash.append(ot["runtime_error"] / nc)
        p_infeas.append(ot["ill_posed"] / nc)
        p_spur.append(ot["spurious_optimal"] / nc)
        rates.append(ec["n_comply_overturned"] / nc)
        tot_comply += ec["n_comply_resolved"]
        tot_ovt += ec["n_comply_overturned"]

    p_crash = np.array(p_crash)
    p_infeas = np.array(p_infeas)
    p_spur = np.array(p_spur)
    pooled = tot_ovt / max(1, tot_comply)

    for xv in (0.2, 0.4, 0.6):
        ax_b.axvline(xv, color="0.91", lw=0.5, zorder=0.5, label="_nolegend_")
    ax_b.axvline(pooled, color="0.40", lw=0.8, ls="--", zorder=1.5, label="_nolegend_")
    ax_b.text(
        pooled, -0.58, f"Pooled {100*pooled:.0f}%",
        va="bottom", ha="center", fontsize=5.8, color="0.30", style="italic",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.4, alpha=0.9),
        zorder=4,
    )

    ax_b.barh(y_b, p_crash, height=h_b, color=C_CRASH, edgecolor="white", lw=0.5, zorder=3, label="Runtime Err.")
    ax_b.barh(y_b, p_infeas, left=p_crash, height=h_b, color=C_INFEAS, edgecolor="white", lw=0.5, hatch="///", zorder=3, label="Ill-Posed")
    ax_b.barh(y_b, p_spur, left=p_crash + p_infeas, height=h_b, color=C_SPUR, edgecolor="#8F8F8F", lw=0.45, zorder=3, label="Spurious Opt.")

    for yi, (m, rate) in enumerate(zip(order_b, rates)):
        fw = "bold" if m == "causal" else "normal"
        ax_b.text(
            rate + 0.018, yi, f"{100*rate:.0f}%",
            va="center", ha="left", fontsize=6.2, fontweight=fw, color="0.15",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.35, alpha=0.85),
            zorder=4,
        )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([DISPLAY_B[m] for m in order_b], fontsize=7.0)
    for tick, m in zip(ax_b.get_yticklabels(), order_b):
        if m == "causal":
            tick.set_fontweight("bold")
    ax_b.set_ylim(len(order_b) - 0.45, -0.78)
    ax_b.set_xlim(0.0, 0.68)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_b.set_xticklabels(["0%", "20%", "40%", "60%"])
    ax_b.set_xlabel("Comply overturn rate (qwen3.8-flash)", fontsize=7.5)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.tick_params(labelsize=6.8)
    ax_b.annotate(
        r"(b) Comply overturns by refutation (I1-$F_{\mathrm{DE}}$)",
        xy=(0.0, 1.18), xycoords="axes fraction",
        fontsize=7.6, fontweight="bold", annotation_clip=False,
    )
    ax_b.legend(
        ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.01),
        frameon=False, handlelength=0.90, handletextpad=0.22,
        columnspacing=0.42, fontsize=5.7,
    )

    fig.canvas.draw()
    for name, ax in (("panel_a", ax_a), ("panel_b", ax_b)):
        lb = ax.get_legend().get_window_extent()
        ab = ax.get_window_extent()
        print(f"[legend gate {name}] left slack={lb.x0 - ab.x0:.1f}px, right slack={ab.x1 - lb.x1:.1f}px")

    save_fig(fig, "fig3_exp_c_steps", outdir=str(ROOT / "figures"))


if __name__ == "__main__":
    main()
