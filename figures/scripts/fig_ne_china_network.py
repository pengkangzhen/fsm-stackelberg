"""Geographic network topology figure for the 9-node Northeast China ECR benchmark.

Reads exact node sets and admissible arcs from the exported benchmark instance
(``dataset/prob_tslp_ecr_demand/instances/smoke_H4_Omega5/sample.json``) together
with canonical node coordinates and the self-contained Northeast China basemap
(``figures/data/ne_china_basemap.json``, including prefecture-level city
administrative boundaries for all six dry-port hinterlands), and renders a
publication-grade vector PDF at ``figures/fig_ne_china_network.pdf``.

Run:
    uv run --no-sync python figures/scripts/fig_ne_china_network.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(
    0,
    "/Users/pengkangzhen/.gemini/config/plugins/scientific-research-plugin/skills/figure-plotting/scripts",
)
from figstyle import load_style, save_fig  # noqa: E402

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch, Polygon  # noqa: E402

load_style()
plt.rcParams["hatch.linewidth"] = 0.55

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_JSON = ROOT / "dataset" / "prob_tslp_ecr_demand" / "instances" / "smoke_H4_Omega5" / "sample.json"
BASEMAP_JSON = ROOT / "figures" / "data" / "ne_china_basemap.json"

# Canonical (lat, lon) coordinates matching ecr_shared_data / tslp_ecr_demand.
NODE_COORDS: dict[str, tuple[float, float]] = {
    "dalian": (38.9156, 121.6338),
    "yingkou": (40.6628, 122.2327),
    "dandong": (39.9703, 123.7345),
    "shenyang": (41.68, 123.46),
    "anshan": (41.11, 122.99),
    "changchun": (43.81, 125.32),
    "jilin": (43.91, 126.56),
    "tonghua": (41.73, 125.93),
    "harbin": (45.80, 126.53),
}

DISPLAY_NAMES: dict[str, str] = {
    "dalian": "Dalian",
    "yingkou": "Yingkou",
    "dandong": "Dandong",
    "shenyang": "Shenyang",
    "anshan": "Anshan",
    "changchun": "Changchun",
    "jilin": "Jilin",
    "tonghua": "Tonghua",
    "harbin": "Harbin",
}

# Label offsets (dx, dy) in points and text alignment.
LABEL_OFFSETS: dict[str, tuple[float, float, str, str]] = {
    "dalian": (-9, -11, "right", "top"),
    "yingkou": (-11, 1, "right", "center"),
    "dandong": (11, -6, "left", "top"),
    "shenyang": (-10, 8, "right", "bottom"),
    "anshan": (10, -4, "left", "center"),
    "changchun": (-10, 5, "right", "bottom"),
    "jilin": (10, 4, "left", "bottom"),
    "tonghua": (10, -4, "left", "top"),
    "harbin": (10, 5, "left", "bottom"),
}

# Gentle curvatures (rad) for sea-dry links so stacked corridors separate cleanly.
HUB_CURVATURES: dict[str, float] = {
    "anshan": -0.14,
    "shenyang": -0.22,
    "changchun": -0.18,
    "jilin": -0.12,
    "tonghua": 0.14,
    "harbin": -0.26,
}

SPOKE_CURVATURES: dict[tuple[str, str], float] = {
    ("yingkou", "anshan"): 0.14,
    ("yingkou", "shenyang"): -0.14,
    ("dandong", "tonghua"): 0.14,
    ("dandong", "jilin"): 0.10,
    ("dandong", "changchun"): -0.10,
    ("dandong", "harbin"): -0.08,
}


def _iter_rings(geom: dict):
    gtype = geom["type"]
    coords = geom["coordinates"]
    if gtype == "Polygon":
        if coords:
            yield coords[0]
    elif gtype == "MultiPolygon":
        for poly in coords:
            if poly:
                yield poly[0]


def _draw_basemap(ax, basemap: dict) -> None:
    for feat in basemap["neighbor_countries"]:
        for ring in _iter_rings(feat["geometry"]):
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    facecolor="#EAECEF",
                    edgecolor="#CBD5E1",
                    linewidth=0.45,
                    zorder=1.0,
                    label="_nolegend_",
                )
            )

    for feat in basemap["surrounding_provinces"]:
        for ring in _iter_rings(feat["geometry"]):
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    facecolor="#F2F3F5",
                    edgecolor="#CBD5E1",
                    linewidth=0.50,
                    zorder=1.2,
                    label="_nolegend_",
                )
            )

    for feat in basemap["study_provinces"]:
        for ring in _iter_rings(feat["geometry"]):
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    facecolor="#FAFAF7",
                    edgecolor="none",
                    zorder=1.5,
                    label="_nolegend_",
                )
            )

    # Subtle prefecture-level boundaries across Northeast China.
    for city in basemap.get("ne_cities", []):
        for ring in city["rings"]:
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    facecolor="none",
                    edgecolor="#CBD5E1",
                    linewidth=0.35,
                    zorder=1.7,
                    label="_nolegend_",
                )
            )

    # Crisp provincial outlines above prefecture borders.
    for feat in basemap["study_provinces"]:
        for ring in _iter_rings(feat["geometry"]):
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    facecolor="none",
                    edgecolor="#94A3B8",
                    linewidth=0.75,
                    zorder=1.85,
                    label="_nolegend_",
                )
            )


def _draw_hinterlands(
    ax,
    hinterland: dict[str, list[str]],
    city_polys: dict[str, list[list[list[float]]]],
) -> None:
    """Hatch real administrative prefecture polygons in monochrome for all 3 port hinterlands."""
    yingkou_set = set(hinterland["yingkou"])
    dandong_set = set(hinterland["dandong"])
    dalian_set = set(hinterland["dalian"])

    # 1) Dalian global hub hinterland across all 6 dry-port prefectures ('//').
    for nid in dalian_set:
        for ring in city_polys.get(nid, []):
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    facecolor="none",
                    edgecolor="#475569",
                    hatch="//",
                    linewidth=0.0,
                    alpha=0.55,
                    zorder=2.2,
                    label="_nolegend_",
                )
            )

    # 2) Yingkou spoke hinterland ('--').
    for nid in yingkou_set:
        for ring in city_polys.get(nid, []):
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    facecolor="none",
                    edgecolor="#475569",
                    hatch="--",
                    linewidth=0.0,
                    alpha=0.55,
                    zorder=2.3,
                    label="_nolegend_",
                )
            )

    # 3) Dandong spoke hinterland ('||').
    for nid in dandong_set:
        for ring in city_polys.get(nid, []):
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    facecolor="none",
                    edgecolor="#475569",
                    hatch="||",
                    linewidth=0.0,
                    alpha=0.55,
                    zorder=2.3,
                    label="_nolegend_",
                )
            )

    # Crisp administrative border around the 6 hinterland dry-port prefectures.
    for nid in dalian_set | yingkou_set | dandong_set:
        for ring in city_polys.get(nid, []):
            ax.add_patch(
                Polygon(
                    ring,
                    closed=True,
                    facecolor="none",
                    edgecolor="#475569",
                    linewidth=0.70,
                    zorder=2.45,
                    label="_nolegend_",
                )
            )


def _draw_curved_edge(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    rad: float,
    color: str,
    linestyle: str,
    linewidth: float,
    alpha: float,
    zorder: float,
) -> None:
    patch = FancyArrowPatch(
        posA=p1,
        posB=p2,
        arrowstyle="-",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        alpha=alpha,
        zorder=zorder,
        label="_nolegend_",
    )
    ax.add_patch(patch)


def _add_scale_bar(ax, lon0: float, lat0: float, km: float = 200.0) -> None:
    deg_per_km = 1.0 / (111.32 * math.cos(math.radians(lat0)))
    dlon = km * deg_per_km
    ax.plot(
        [lon0, lon0 + dlon],
        [lat0, lat0],
        color="#1E293B",
        linewidth=1.5,
        solid_capstyle="butt",
        zorder=8,
        label="_nolegend_",
    )
    tick_h = 0.09
    for x in (lon0, lon0 + dlon / 2.0, lon0 + dlon):
        ax.plot(
            [x, x],
            [lat0 - tick_h * 0.4, lat0 + tick_h],
            color="#1E293B",
            linewidth=1.1,
            zorder=8,
            label="_nolegend_",
        )
    ax.text(lon0, lat0 + 0.14, "0", fontsize=7.0, ha="center", va="bottom", color="#1E293B", zorder=8)
    ax.text(
        lon0 + dlon / 2.0,
        lat0 + 0.14,
        "100",
        fontsize=7.0,
        ha="center",
        va="bottom",
        color="#1E293B",
        zorder=8,
    )
    ax.text(
        lon0 + dlon,
        lat0 + 0.14,
        f"{int(km)} km",
        fontsize=7.0,
        ha="center",
        va="bottom",
        color="#1E293B",
        zorder=8,
    )


def _add_north_arrow(ax, lon: float, lat: float) -> None:
    ax.annotate(
        "N",
        xy=(lon, lat + 0.42),
        xytext=(lon, lat),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#1E293B",
        arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#1E293B", mutation_scale=10),
        zorder=8,
    )


def main() -> None:
    sample = json.loads(SAMPLE_JSON.read_text(encoding="utf-8"))
    basemap = json.loads(BASEMAP_JSON.read_text(encoding="utf-8"))

    hubs = set(sample["sets"]["hubs"])
    spokes = set(sample["sets"]["spokes"])
    dry_ports = set(sample["sets"]["dry_ports"])
    seas = hubs | spokes

    # Build hinterland membership from sample.json lambda_hl.
    hinterland: dict[str, list[str]] = {s: [] for s in seas}
    for rec in sample["topology"]["lambda_hl"]:
        if rec.get("linked"):
            hinterland[rec["sea"]].append(rec["dry"])

    # Deduplicate 108 directed (road+rail) arcs to 27 undirected node pairs.
    undirected_pairs: set[tuple[str, str]] = set()
    for a in sample["topology"]["arcs"]:
        u, v = a["from"], a["to"]
        pair = (u, v) if u < v else (v, u)
        undirected_pairs.add(pair)

    hub_pairs: list[tuple[str, str]] = []
    spoke_pairs: list[tuple[str, str]] = []
    dry_pairs: list[tuple[str, str]] = []
    for u, v in sorted(undirected_pairs):
        if u in hubs or v in hubs:
            sea = u if u in hubs else v
            dry = v if u in hubs else u
            hub_pairs.append((sea, dry))
        elif u in spokes or v in spokes:
            sea = u if u in spokes else v
            dry = v if u in spokes else u
            spoke_pairs.append((sea, dry))
        else:
            dry_pairs.append((u, v))

    fig, ax = plt.subplots(figsize=(6.0, 5.1))
    ax.set_facecolor("#EAF2F8")

    xlim = (118.2, 131.5)
    ylim = (38.0, 47.2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect(1.0 / math.cos(math.radians(42.6)))

    _draw_basemap(ax, basemap)
    _draw_hinterlands(ax, hinterland, basemap["hinterland_cities"])

    # Subtle graticule + 4-side map neatline.
    xticks = [120, 122, 124, 126, 128, 130]
    yticks = [39, 41, 43, 45, 47]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{x}°E" for x in xticks], fontsize=7.5)
    ax.set_yticklabels([f"{y}°N" for y in yticks], fontsize=7.5)
    ax.grid(True, linestyle=":", linewidth=0.45, color="#CBD5E1", alpha=0.65, zorder=1.9)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("#64748B")
        ax.spines[side].set_linewidth(0.65)
    ax.tick_params(direction="out", length=3, width=0.6, colors="#334155")

    def lonlat(nid: str) -> tuple[float, float]:
        lat, lon = NODE_COORDS[nid]
        return (lon, lat)

    # Corridors: dry-dry lateral (15 pairs), hub sea-dry (6 pairs), spoke sea-dry (6 pairs).
    for u, v in dry_pairs:
        p1, p2 = lonlat(u), lonlat(v)
        ax.plot(
            [p1[0], p2[0]],
            [p1[1], p2[1]],
            color="#009E73",
            linestyle=":",
            linewidth=0.95,
            alpha=0.58,
            zorder=3.0,
            label="_nolegend_",
        )

    for sea, dry in hub_pairs:
        _draw_curved_edge(
            ax,
            lonlat(sea),
            lonlat(dry),
            rad=HUB_CURVATURES.get(dry, -0.15),
            color="#0072B2",
            linestyle="-",
            linewidth=1.25,
            alpha=0.78,
            zorder=3.6,
        )

    for sea, dry in spoke_pairs:
        _draw_curved_edge(
            ax,
            lonlat(sea),
            lonlat(dry),
            rad=SPOKE_CURVATURES.get((sea, dry), 0.12),
            color="#D55E00",
            linestyle="--",
            linewidth=1.25,
            alpha=0.86,
            zorder=4.0,
        )

    # Nodes (match schematic shape language: hexagons for sea ports, diamonds for dry ports).
    hub_xy = [lonlat(n) for n in sorted(hubs)]
    spoke_xy = [lonlat(n) for n in sorted(spokes)]
    dry_xy = [lonlat(n) for n in sorted(dry_ports)]

    ax.scatter(
        [p[0] for p in hub_xy],
        [p[1] for p in hub_xy],
        marker="h",
        s=155,
        facecolor="#0072B2",
        edgecolor="white",
        linewidth=1.1,
        zorder=6.0,
        label=r"Global hub ($\mathcal{H}^{\mathrm{hub}}$)",
    )
    ax.scatter(
        [p[0] for p in spoke_xy],
        [p[1] for p in spoke_xy],
        marker="h",
        s=115,
        facecolor="#56B4E9",
        edgecolor="#004C77",
        linewidth=1.0,
        zorder=6.0,
        label=r"Regional spoke ($\mathcal{H}^{\mathrm{spoke}}$)",
    )
    ax.scatter(
        [p[0] for p in dry_xy],
        [p[1] for p in dry_xy],
        marker="D",
        s=64,
        facecolor="#009E73",
        edgecolor="white",
        linewidth=0.9,
        zorder=6.0,
        label=r"Dry port ($\mathcal{L}$)",
    )

    # Node labels with white stroke halo.
    halo = [pe.withStroke(linewidth=2.3, foreground="white")]
    for nid in list(hubs) + list(spokes) + list(dry_ports):
        x, y = lonlat(nid)
        dx, dy, ha, va = LABEL_OFFSETS[nid]
        ax.annotate(
            DISPLAY_NAMES[nid],
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.0,
            fontweight="bold" if nid in seas else "normal",
            color="#0F172A",
            path_effects=halo,
            zorder=7.0,
        )

    # Subtle geographic context labels in open space (with light halo over borders).
    ctx_halo = [pe.withStroke(linewidth=2.0, foreground="white")]
    geo_labels = [
        (120.15, 41.35, "Liaoning", 7.5, "#64748B"),
        (123.55, 44.35, "Jilin", 7.5, "#64748B"),
        (129.65, 45.95, "Heilongjiang", 7.5, "#64748B"),
        (119.85, 39.45, "Bohai Sea", 7.2, "#477899"),
        (124.20, 38.48, "Yellow Sea", 7.2, "#477899"),
    ]
    for gx, gy, gtxt, gfs, gcol in geo_labels:
        ax.text(
            gx,
            gy,
            gtxt,
            fontsize=gfs,
            fontstyle="italic",
            color=gcol,
            ha="center",
            va="center",
            path_effects=ctx_halo,
            zorder=2.6,
        )

    _add_scale_bar(ax, lon0=127.0, lat0=38.45, km=200.0)
    _add_north_arrow(ax, lon=130.70, lat=46.35)

    # Complete legend explaining all node types, corridor types, and all 3 port hinterlands.
    legend_handles = [
        Line2D([0], [0], marker="h", color="none", markerfacecolor="#0072B2", markeredgecolor="white", markeredgewidth=0.8, markersize=8.5, label=r"Global hub ($\mathcal{H}^{\mathrm{hub}}$)"),
        Line2D([0], [0], marker="h", color="none", markerfacecolor="#56B4E9", markeredgecolor="#004C77", markeredgewidth=0.8, markersize=7.8, label=r"Regional spoke ($\mathcal{H}^{\mathrm{spoke}}$)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#009E73", markeredgecolor="white", markeredgewidth=0.7, markersize=6.2, label=r"Dry port ($\mathcal{L}$)"),
        Line2D([0], [0], color="#0072B2", linestyle="-", linewidth=1.35, label="Hub sea–dry links (road/rail)"),
        Line2D([0], [0], color="#D55E00", linestyle="--", linewidth=1.35, label="Spoke sea–dry links (road/rail)"),
        Line2D([0], [0], color="#009E73", linestyle=":", linewidth=1.25, label="Dry–dry lateral links (road/rail)"),
        Patch(facecolor="#FAFAF7", edgecolor="#475569", hatch="//", linewidth=0.6, label="Dalian hub hinterland"),
        Patch(facecolor="#FAFAF7", edgecolor="#475569", hatch="--", linewidth=0.6, label="Yingkou spoke hinterland"),
        Patch(facecolor="#FAFAF7", edgecolor="#475569", hatch="||", linewidth=0.6, label="Dandong spoke hinterland"),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#CBD5E1",
        fontsize=7.0,
        borderpad=0.5,
        handlelength=2.2,
        labelspacing=0.33,
    )
    leg.set_zorder(9.0)

    fig.tight_layout(pad=0.35)
    fig.canvas.draw()
    leg_box = leg.get_window_extent()
    ax_box = ax.get_window_extent()
    slacks = (
        leg_box.x0 - ax_box.x0,
        ax_box.x1 - leg_box.x1,
        leg_box.y0 - ax_box.y0,
        ax_box.y1 - leg_box.y1,
    )
    if min(slacks) <= 0:
        raise RuntimeError(f"Legend clips axes bounds (slacks={slacks})")

    save_fig(
        fig,
        "fig_ne_china_network",
        outdir=str(ROOT / "figures"),
        check_fonts=True,
        check_legends=True,
    )


if __name__ == "__main__":
    main()
