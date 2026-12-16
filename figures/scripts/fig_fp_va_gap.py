"""VARIANT B (for user decision): FP-to-VA dumbbell chart.

One row per method: open gray circle = first-probe hit FP (Eq. 30, right-hand
companion), filled circle in the family color = verified attribution at
K=3 (VA). The connecting segment is the repair-verification loss. FP is
computed from the cells' run_manifest.json (single source of truth), VA from
results/exp_c/summary.json.

If adopted, this becomes a numbered figure next to the baselines table;
otherwise delete.

Run: cd <repo root> && uv run --no-sync python figures/scripts/fig_fp_va_gap.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".agents/skills/figure-plot/scripts"))
from figstyle import load_style, save_fig

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

load_style()

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results" / "exp_c" / "summary.json"
CELLS = (ROOT / "results" / "mako" / "DeepSeek_deepseek-flash"
         / "prob_tslp_ecr_demand_k3" / "smoke_H4_Omega5")

# Cross-figure family standard: method -> (color, marker, cell prefix).
ARMS = {
    "sb_causal":   ("#0072B2", "o", "ds41_ea_causal"),
    "sb_random":   ("#E69F00", "s", "ds41_ea_random"),
    "sb_reverse":  ("#CC79A7", "^", "ds41_ea_reverse"),
    "adversarial": ("#D55E00", "D", "ds41_eb_adversarial"),
    "sequential":  ("#000000", "v", "ds41_eb_sequential"),
    "debate":      ("#009E73", "P", "ds41_ebext_debate"),
    "reflexion":   ("#56B4E9", "X", "ds41_ebext_reflexion"),
}

FIG_W, FIG_H = 3.5, 2.6
X_LO, X_HI = -0.06, 1.10
ROW_DY = 0.26                     # label offset from the row line


def first_probe_hits(prefix: str) -> tuple[int, int]:
    hits = cells = 0
    for d in CELLS.glob(f"{prefix}_s*"):
        mf = d / "run_manifest.json"
        if not mf.exists():
            continue
        ins = json.loads(mf.read_text())["inspection"]
        cells += 1
        hits += bool(ins.get("first_probe_hit"))
    return hits, cells


def main():
    data = json.loads(SUMMARY.read_text())["methods"]

    order = sorted(data, key=lambda m: (-data[m]["verified_at_3"] / data[m]["n"],
                                        m != "sb_causal", m))
    rows = []
    print(f"{'method':<12} {'FP':>6} {'VA@3':>6}")
    for m in order:
        n = data[m]["n"]
        hits, cells = first_probe_hits(ARMS[m][2])
        if cells != n:
            raise RuntimeError(f"{m}: manifest cells {cells} != summary n {n}")
        va = data[m]["verified_at_3"]
        print(f"{m:<12} {hits:>4}/{n} {va:>4}/{n}")
        rows.append((m, hits / n, va / n, hits, va, n))

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(left=0.185, right=0.98, top=0.94, bottom=0.145)

    for i, (m, fp_r, va_r, fp, va, n) in enumerate(rows):
        y = len(rows) - 1 - i
        color = ARMS[m][0]
        ax.plot([fp_r, va_r], [y, y], color="0.62", lw=1.0, zorder=2.0,
                label="_nolegend_")
        ax.plot(fp_r, y, marker="o", ms=4.6, markerfacecolor="none",
                markeredgecolor="0.35", markeredgewidth=0.8,
                linestyle="none", zorder=4.0, label="_nolegend_")
        ax.plot(va_r, y, marker="o", ms=4.6, markerfacecolor=color,
                markeredgecolor="white", markeredgewidth=0.5,
                linestyle="none", zorder=5.0, label="_nolegend_")
        if fp == va:
            # Coincident FP and VA: label both to the right of the point,
            # straddling the row line (keeps the bottom row clear of the
            # x-axis spine and tick).
            ax.text(fp_r + 0.10, y - 0.17, f"{fp}/{n}", color="0.35",
                    fontsize=6, ha="left", va="center", zorder=6.0)
            ax.text(va_r + 0.10, y + 0.17, f"{va}/{n}", color=color,
                    fontsize=6, ha="left", va="center", zorder=6.0)
        else:
            ax.text(fp_r, y - ROW_DY, f"{fp}/{n}", color="0.35",
                    fontsize=6, ha="center", va="top", zorder=6.0)
            ax.text(va_r, y + ROW_DY, f"{va}/{n}", color=color,
                    fontsize=6, ha="center", va="bottom", zorder=6.0)

    handles = [
        Line2D([], [], marker="o", linestyle="none", ms=4.6,
               markerfacecolor="none", markeredgecolor="0.35",
               markeredgewidth=0.8, label="first-probe hit (FP)"),
        Line2D([], [], marker="o", linestyle="none", ms=4.6,
               markerfacecolor="black", markeredgecolor="black",
               label="verified attribution at $K{=}3$ (VA)"),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.02),
              handletextpad=0.4, labelspacing=0.35)

    ax.set_xlim(X_LO, X_HI)
    ax.set_ylim(-0.55, len(rows) - 0.15)
    ax.set_yticks([len(rows) - 1 - i for i in range(len(rows))])
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Rate (per 30 boards)")
    ax.tick_params(axis="both", which="both", top=False, right=False)

    fig.canvas.draw()
    leg = ax.get_legend()
    lb = leg.get_window_extent()
    ab = ax.get_window_extent()
    slack_l, slack_r = lb.x0 - ab.x0, ab.x1 - lb.x1
    print(f"[legend gate] slack left {slack_l:.1f}px, right {slack_r:.1f}px")
    if slack_l < 0 or slack_r < 0:
        raise RuntimeError(
            f"legend overflows its axes "
            f"(left slack {slack_l:.1f}px, right slack {slack_r:.1f}px)")

    save_fig(fig, "fig_fp_va_gap", outdir=str(ROOT / "figures"))


if __name__ == "__main__":
    main()
