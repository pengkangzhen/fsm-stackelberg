"""Fig. 3 (Exp-C): verified attribution rate vs. probe budget K (step curves).

Each curve is a step function (steps-post): its jump position equals the rank
of the true root-cause layer in the committed probe order rho. Sequential
stays at 0; sb_reverse jumps only at K>=2; K=2->3 gains are zero for every arm.
Methods are identified by an in-axes legend (family style shared with Fig. 5),
ordered by descending final rate; each entry carries its final verified count
k/N at K=3, replacing the former right-gutter direct labels.

Data source: results/exp_c/summary.json (single source of truth).
Run: cd <repo root> && uv run --no-sync python figures/scripts/fig3_exp_c_steps.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/Users/pengkangzhen/.gemini/config/plugins/scientific-research-plugin/skills/figure-plotting/scripts")
from figstyle import load_style, save_fig

import matplotlib.pyplot as plt

load_style()

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "exp_c" / "summary.json"

K = (1, 2, 3)

# Cross-figure family standard: method -> (color, marker, linestyle, lw, ms).
ARMS = {
    "sb_causal":   ("#0072B2", "o", "-",  1.8, 4.6),
    "sb_random":   ("#E69F00", "s", "--", 1.3, 3.4),
    "sb_reverse":  ("#CC79A7", "^", ":",  1.3, 3.6),
    "adversarial": ("#D55E00", "D", "-.", 1.3, 3.2),
    "sequential":  ("#000000", "p", "-",  1.0, 3.8),
    "debate":      ("#009E73", "P", "--", 1.3, 3.4),
    "reflexion":   ("#56B4E9", "X", ":",  1.3, 3.8),
}
ZORDER = {  # sb_causal (proposed) always on top of coincident points
    "sb_causal": 6.0, "reflexion": 5.0, "adversarial": 4.6, "debate": 4.5,
    "sb_random": 4.4, "sb_reverse": 4.3, "sequential": 4.2,
}

# Layout (89 mm single column).
FIG_W, FIG_H = 3.5, 2.6
X_LO, X_HI = 0.72, 3.28          # curve region = full axes width
Y_LO, Y_HI = -0.02, 1.03


def main():
    data = json.loads(DATA.read_text())["methods"]

    print(f"{'method':<12} {'n':>3} {'v@1':>4} {'v@2':>4} {'v@3':>4}   "
          "rates @K=1/2/3")
    for m, d in data.items():
        n = d["n"]
        v = (d["verified_at_1"], d["verified_at_2"], d["verified_at_3"])
        if not (v[0] <= v[1] <= v[2]):
            print(f"  [warn] {m}: non-monotone counts {v}")
        if v[1] != v[2]:
            print(f"  [warn] {m}: K=2->3 gain nonzero ({v[1]} -> {v[2]})")
        r = [vi / n for vi in v]
        print(f"{m:<12} {n:>3} {v[0]:>4} {v[1]:>4} {v[2]:>4}   "
              f"{r[0]:.3f} / {r[1]:.3f} / {r[2]:.3f}")

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(left=0.135, right=0.99, top=0.965, bottom=0.16)

    # Light y-grid across the full axes width.
    for yv in (0.2, 0.4, 0.6, 0.8, 1.0):
        ax.axhline(yv, color="0.88", lw=0.5, zorder=0.5)

    # Legend order: top-to-bottom by final rate; ties keep sb_causal on top.
    order = sorted(data, key=lambda m: (-data[m]["verified_at_3"] / data[m]["n"],
                                        m != "sb_causal", m))
    for m in order:
        color, marker, ls, lw, ms = ARMS[m]
        d = data[m]
        n = d["n"]
        rate = [d[f"verified_at_{k}"] / n for k in K]
        ax.plot(K, rate, drawstyle="steps-post", color=color, ls=ls, lw=lw,
                marker=marker, ms=ms, markerfacecolor=color,
                markeredgecolor="white", markeredgewidth=0.5,
                zorder=ZORDER[m], clip_on=False,
                label=f"{m} ({d['verified_at_3']}/{n})")

    ax.legend(ncol=2, loc="upper right", bbox_to_anchor=(1.0, 0.95),
              handlelength=1.6, handletextpad=0.4, columnspacing=0.9)
    # Uniform legend glyphs (family style, fig. 6): neutralize the hero's
    # larger on-plot marker; one strict legend scale, no per-shape
    # compensation.
    for handle in ax.get_legend().legend_handles:
        handle.set_markersize(4.2)

    ax.set_xlim(X_LO, X_HI)
    ax.set_ylim(Y_LO, Y_HI)
    ax.set_xticks(K)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels([f"{v:g}" for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)])
    ax.spines["bottom"].set_bounds(X_LO, X_HI)
    ax.set_xlabel("Probe budget $K$")
    ax.set_ylabel("Verified attribution rate (VA)")
    ax.tick_params(axis="both", which="both", top=False, right=False)

    # hard gate: legend must sit fully inside its axes (family style, fig5)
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

    save_fig(fig, "fig3_exp_c_steps", outdir=str(ROOT / "figures"))


if __name__ == "__main__":
    main()
