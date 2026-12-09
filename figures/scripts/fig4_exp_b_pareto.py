"""Fig. 9 (Exp-B) — 3D three-axis Pareto view: (Mean loop tokens, FP, VA).

Plots all five Exp-B diagnosis protocols in 3D space over mean loop-token cost
(x), first-probe hit rate FP (y), and verified attribution rate VA (z) with
vertical Wilson 95% confidence intervals and floor drop lines.

Story: Stackelberg (sb_causal) occupies the non-dominated high-FP, low-cost
corner (FP=1.00, VA=0.47, 1.0x tokens), strictly dominating Adversarial and
Debate on all three axes. Reflexion (0.50 VA) overlaps Stackelberg's VA CI at
2.9x token cost and lower FP (0.63); Sequential is slightly cheaper (0.8x) but
verifies zero attributions (FP=0, VA=0).

All values are read from results/exp_b_external/summary.json (key "agg");
nothing is hardcoded except the display mapping and the contract self-check.

Run:  uv run --no-sync python figures/scripts/fig4_exp_b_pareto.py
"""

import json
import math
import sys
from pathlib import Path
from statistics import NormalDist

sys.path.insert(
    0,
    "/Users/pengkangzhen/.gemini/config/plugins/scientific-research-plugin/skills/figure-plotting/scripts",
)
from figstyle import load_style, save_fig

import matplotlib.pyplot as plt

load_style()

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "results" / "exp_b_external" / "summary.json"

Z = NormalDist().inv_cdf(0.975)  # 1.9599639..., Wilson 95%

# key -> (display name, color, marker, markersize, is_hero)
STYLE = {
    "sb_causal":   ("Stackelberg (ours)", "#0072B2", "o", 8.5, True),
    "sequential":  ("Sequential",         "#000000", "p", 6.5, False),
    "adversarial": ("Adversarial",        "#D55E00", "D", 6.0, False),
    "reflexion":   ("Reflexion",          "#56B4E9", "X", 6.5, False),
    "debate":      ("Debate",             "#009E73", "P", 6.5, False),
}

# Figure-contract self-check: key -> (first_probe, verified, n, mean_loop_tokens).
EXPECTED = {
    "sb_causal":   (30, 14, 30, 63768),
    "adversarial": (19, 10, 30, 136010),
    "sequential":  (0,  0,  30, 51301),
    "debate":      (19, 7,  30, 257924),
    "reflexion":   (19, 15, 30, 184469),
}


def wilson_ci(k: int, n: int) -> tuple[float, float]:
    """Wilson score interval for k successes out of n (no continuity corr.)."""
    p = k / n
    z2 = Z * Z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (Z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def load_aggregates() -> dict:
    """Read per-method aggregates; verify against the figure contract."""
    with open(DATA) as f:
        agg = json.load(f)["agg"]
    rows = {}
    for key, (fp, verified, n, tokens) in EXPECTED.items():
        a = agg[key]
        got = (
            int(a["first_probe"]),
            int(a["verified"]),
            int(a["n"]),
            int(a["mean_loop_tokens"]),
        )
        if got != (fp, verified, n, tokens):
            raise ValueError(
                f"data drift: {key} = {got}, expected {(fp, verified, n, tokens)}"
            )
        ci_lo, ci_hi = wilson_ci(verified, n)
        rows[key] = {
            "fp": fp,
            "k": verified,
            "n": n,
            "fp_rate": fp / n,
            "va_rate": verified / n,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "x": tokens / 1e5,
            "tokens": tokens,
        }
    return rows


def main() -> None:
    rows = load_aggregates()
    sb = rows["sb_causal"]

    fig = plt.figure(figsize=(4.4, 3.35))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.01, right=0.90, bottom=0.09, top=1.02)

    ax.view_init(elev=22, azim=-72)
    ax.set_box_aspect((1.30, 1.05, 0.85))

    # Subtle 3D panes & gridlines
    for axis, bg in (
        (ax.xaxis, (0.97, 0.97, 0.985, 0.9)),
        (ax.yaxis, (0.97, 0.97, 0.985, 0.9)),
        (ax.zaxis, (0.945, 0.955, 0.975, 0.9)),
    ):
        axis.pane.set_facecolor(bg)
        axis.pane.set_edgecolor("0.82")
        axis._axinfo["grid"]["color"] = (0.84, 0.84, 0.86, 0.8)
        axis._axinfo["grid"]["linewidth"] = 0.45

    # Non-dominated Pareto frontier polyline: sequential -> sb_causal -> reflexion
    frontier_keys = ("sequential", "sb_causal", "reflexion")
    ax.plot(
        [rows[k]["x"] for k in frontier_keys],
        [rows[k]["fp_rate"] for k in frontier_keys],
        [rows[k]["va_rate"] for k in frontier_keys],
        color="0.35", linestyle="--", linewidth=0.95, alpha=0.8, zorder=2,
        label="_nolegend_",
    )

    cap_dx = 0.045
    for key, r in rows.items():
        name, color, marker, ms, hero = STYLE[key]
        x, y, z = r["x"], r["fp_rate"], r["va_rate"]

        # Floor projection dot + dotted drop line to (x, y, 0)
        ax.plot(
            [x], [y], [0.0],
            linestyle="none", marker="o", markersize=3.2,
            color=color, alpha=0.50, zorder=1,
        )
        if z > 0.0:
            ax.plot(
                [x, x], [y, y], [0.0, z],
                color=color, linestyle=":", linewidth=0.9, alpha=0.55, zorder=2,
            )

        # Vertical Wilson 95% CI bar along z + small x-caps
        ax.plot(
            [x, x], [y, y], [r["ci_lo"], r["ci_hi"]],
            color=color, linestyle="-", linewidth=1.1,
            zorder=4 if hero else 3,
        )
        for z_cap in (r["ci_lo"], r["ci_hi"]):
            ax.plot(
                [x - cap_dx, x + cap_dx], [y, y], [z_cap, z_cap],
                color=color, linestyle="-", linewidth=1.0,
                zorder=4 if hero else 3,
            )

        # Method marker
        ax.plot(
            [x], [y], [z],
            linestyle="none", marker=marker, markersize=ms,
            markerfacecolor=color,
            markeredgecolor="white" if hero else color,
            markeredgewidth=0.7,
            zorder=8 if hero else 5,
        )

    # Direct labels placed cleanly beside markers / CI tops
    mult = {k: r["tokens"] / sb["tokens"] for k, r in rows.items()}

    # Stackelberg (ours)
    r = rows["sb_causal"]
    ax.text(
        r["x"] - 0.04, r["fp_rate"], r["ci_hi"] + 0.04,
        "Stackelberg (ours)\n(FP=1.00, 1.0$\\times$)",
        ha="center", va="bottom", fontsize=7.5, fontweight="bold",
        color=STYLE["sb_causal"][1], zorder=10,
    )

    # Reflexion
    r = rows["reflexion"]
    ax.text(
        r["x"] + 0.02, r["fp_rate"] + 0.02, r["ci_hi"] + 0.04,
        f"Reflexion ({mult['reflexion']:.1f}$\\times$)",
        ha="center", va="bottom", fontsize=7.0,
        color=STYLE["reflexion"][1], zorder=9,
    )

    # Adversarial
    r = rows["adversarial"]
    ax.text(
        r["x"] + 0.04, r["fp_rate"], r["ci_hi"] + 0.065,
        f"Adversarial\n({mult['adversarial']:.1f}$\\times$)",
        ha="center", va="bottom", fontsize=7.0,
        color=STYLE["adversarial"][1], zorder=9,
    )

    # Debate
    r = rows["debate"]
    ax.text(
        r["x"] + 0.02, r["fp_rate"] + 0.02, r["ci_hi"] + 0.04,
        f"Debate ({mult['debate']:.1f}$\\times$)",
        ha="center", va="bottom", fontsize=7.0,
        color=STYLE["debate"][1], zorder=9,
    )

    # Sequential
    r = rows["sequential"]
    ax.text(
        r["x"] + 0.05, r["fp_rate"] + 0.02, r["ci_hi"] + 0.04,
        f"Sequential ({mult['sequential']:.1f}$\\times$)",
        ha="left", va="bottom", fontsize=7.0,
        color=STYLE["sequential"][1], zorder=9,
    )

    ax.set_xlim(0.25, 2.85)
    ax.set_ylim(-0.05, 1.08)
    ax.set_zlim(-0.02, 0.85)

    ax.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_zticks([0.0, 0.2, 0.4, 0.6, 0.8])

    ax.set_xlabel("Mean loop tokens ($10^{5}$)", fontsize=8.5, labelpad=6)
    ax.set_ylabel("First-probe hit rate (FP)", fontsize=8.5, labelpad=7)
    ax.set_zlabel("Verified attribution rate (VA)", fontsize=8.5, labelpad=6)
    ax.tick_params(axis="both", which="major", labelsize=7.5, pad=2)
    ax.tick_params(axis="z", which="major", labelsize=7.5, pad=3)

    save_fig(fig, "fig4_exp_b_pareto", outdir="figures", check_legends=False)

    print("Plotted 3D Exp-B Pareto (FP, VA, Wilson 95% CI, tokens, cost multiple):")
    for key, r in rows.items():
        print(
            f"  {STYLE[key][0]:20s} FP={r['fp']}/{r['n']} ({r['fp_rate']:.2f})  "
            f"VA={r['k']}/{r['n']} ({r['va_rate']:.2f})  "
            f"CI=[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  "
            f"tokens={r['tokens']}  mult={mult[key]:.2f}x"
        )


if __name__ == "__main__":
    main()
