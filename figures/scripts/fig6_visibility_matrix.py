"""Fig. 6 — Commitment-order effect across all three pipeline layers & instances.

Annotated heatmap of FIRST-PROBE hit rates (FP) for three probe orders
(causal / random / reverse) across five experimental settings spanning all
three causal layers (F_ME across I1–I3, F_PD on I1, and F_DE on I1).

Story: With parameter-to-source provenance surfaced on the shared blackboard
and zero plant-specific smell rules, causal commitment achieves 90%–100%
first-probe accuracy across all five settings (including I1-F_DE), whereas
reverse order hits only the downstream code layer (I1-F_PD) and random hovers
near the uniform 1/3 baseline.

All values are read dynamically from results/ortools_milp_v1/summary.json.

Run:  .venv/bin/python figures/scripts/fig6_visibility_matrix.py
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

import matplotlib.pyplot as plt
import numpy as np

load_style()

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "results" / "ortools_milp_v1" / "summary.json"

# (row label, campaign_id) -- rows: ME block first, then PD, then DE.
ROWS = [
    (r"I1-$F_{\mathrm{ME}}$", "I1_ME"),
    (r"I2-$F_{\mathrm{ME}}$", "I2_ME"),
    (r"I3-$F_{\mathrm{ME}}$", "I3_ME"),
    (r"I1-$F_{\mathrm{PD}}$", "I1_PD"),
    (r"I1-$F_{\mathrm{DE}}$", "I1_DE"),
]
ORDERS = ["causal", "random", "reverse"]


def load_matrix():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    rates = np.zeros((len(ROWS), len(ORDERS)))
    counts = []
    for i, (label, cid) in enumerate(ROWS):
        arms = data["campaigns"][cid]["arms"]
        row_counts = []
        for j, order in enumerate(ORDERS):
            hits = int(arms[order]["fp"])
            n = int(arms[order]["n"])
            rates[i, j] = hits / n if n else 0.0
            row_counts.append((hits, n))
            if n < 30:
                print(f"[note] {cid}/{order} currently at n={n} (<30)")
        counts.append(row_counts)
    return rates, counts


def main():
    rates, counts = load_matrix()

    # Designed at final print size (0.52\linewidth ≈ 3.38 in)
    fig, ax = plt.subplots(figsize=(3.38, 2.35), constrained_layout=True)
    im = ax.imshow(rates, cmap="cividis", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(np.arange(-0.5, len(ORDERS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ROWS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", length=0)
    for y in (2.5, 3.5):
        ax.axhline(y, color="white", linewidth=2.0)

    for i in range(len(ROWS)):
        for j in range(len(ORDERS)):
            hits, n = counts[i][j]
            r, g, b, _ = im.cmap(im.norm(rates[i, j]))
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(
                j, i, f"{hits}/{n}", ha="center", va="center",
                fontsize=9, fontweight="bold",
                color="black" if lum > 0.55 else "white",
            )

    ax.set_xticks(range(len(ORDERS)))
    ax.set_xticklabels([o.capitalize() for o in ORDERS])
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([label for label, _ in ROWS])
    ax.set_xlabel("Probe order", fontsize=9, labelpad=2)
    ax.tick_params(length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(
        im, ax=ax, fraction=0.05, pad=0.03, ticks=[0, 0.5, 1.0]
    )
    cbar.set_label("First-probe hit rate (FP)", fontsize=8.5)
    cbar.outline.set_visible(False)
    cbar.ax.set_yticklabels(["0", "0.5", "1"])
    cbar.ax.tick_params(labelsize=7.5, length=2, width=0.6)

    save_fig(fig, "fig6_visibility_matrix", outdir=str(REPO / "figures"))

    print("Plotted first-probe hit matrix (hits/n, rate):")
    for (label, _), row in zip(ROWS, counts):
        cells = "  ".join(
            f"{o}={h}/{n} ({h / n:.2f})" for o, (h, n) in zip(ORDERS, row)
        )
        print(f"  {label:20s} {cells}")


if __name__ == "__main__":
    main()
