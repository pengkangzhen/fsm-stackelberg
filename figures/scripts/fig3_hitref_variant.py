"""VARIANT A (for user decision, not yet the canonical Fig): fig3 step curves
plus a gray dashed reference line at y=1.0 marking the causal arm's
first-probe hit (30/30, FP of Eq. 30). The vertical gap between the line and
the causal curve is the repair-verification loss.

If adopted, fold these additions into fig3_exp_c_steps.py and delete this
variant (no compatibility leftovers).

Run: cd <repo root> && uv run --no-sync python figures/scripts/fig3_hitref_variant.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".agents/skills/figure-plot/scripts"))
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
    "sequential":  ("#000000", "v", "-",  1.0, 3.4),
    "debate":      ("#009E73", "P", "--", 1.3, 3.4),
    "reflexion":   ("#56B4E9", "X", ":",  1.3, 3.8),
}
ZORDER = {  # sb_causal (proposed) always on top of coincident points
    "sb_causal": 6.0, "reflexion": 5.0, "adversarial": 4.6, "debate": 4.5,
    "sb_random": 4.4, "sb_reverse": 4.3, "sequential": 4.2,
}

FIG_W, FIG_H = 3.5, 2.6
X_LO, X_HI = 0.72, 3.28
Y_LO, Y_HI = -0.02, 1.08          # extra headroom for the FP annotation


def main():
    data = json.loads(DATA.read_text())["methods"]

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(left=0.135, right=0.99, top=0.965, bottom=0.16)

    for yv in (0.2, 0.4, 0.6, 0.8, 1.0):
        ax.axhline(yv, color="0.88", lw=0.5, zorder=0.5)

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

    # FP reference: causal arm's first-probe hit, read from the manifests.
    fp_dir = (ROOT / "results" / "mako" / "DeepSeek_deepseek-flash"
              / "prob_tslp_ecr_demand_k3" / "smoke_H4_Omega5")
    hits = cells = 0
    for d in fp_dir.glob("ds41_ea_causal_s*"):
        mf = d / "run_manifest.json"
        if not mf.exists():
            continue
        ins = json.loads(mf.read_text())["inspection"]
        cells += 1
        hits += bool(ins.get("first_probe_hit"))
    print(f"[fp check] causal first-probe hit {hits}/{cells}")
    if (hits, cells) != (30, 30):
        raise RuntimeError(f"unexpected FP counts ({hits}/{cells})")
    ax.axhline(1.0, color="0.45", lw=0.9, ls=(0, (4, 3)), zorder=2.0,
               label="_nolegend_")
    ax.text(X_LO + 0.06, 1.012, f"first-probe hit (causal): {hits}/{cells}",
            color="0.35", fontsize=6.5, style="italic",
            ha="left", va="bottom", zorder=6.0)

    ax.legend(ncol=2, loc="upper right", bbox_to_anchor=(1.0, 0.95),
              handlelength=1.6, handletextpad=0.4, columnspacing=0.9)

    ax.set_xlim(X_LO, X_HI)
    ax.set_ylim(Y_LO, Y_HI)
    ax.set_xticks(K)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels([f"{v:g}" for v in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)])
    ax.spines["bottom"].set_bounds(X_LO, X_HI)
    ax.set_xlabel("Probe budget $K$")
    ax.set_ylabel("Verified attribution rate (VA)")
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

    save_fig(fig, "fig3_hitref_variant", outdir=str(ROOT / "figures"))


if __name__ == "__main__":
    main()
