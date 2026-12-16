"""Unified summary & Exp-C diagnostics builder for the OR-Tools HiGHS MILP grid.

Reads authoritative campaign states under ``results/ortools_milp_v1/`` and their
corresponding per-cell ``run_manifest.json`` + ``events.jsonl`` under
``results/mako/`` (never touching legacy Gurobi grids in ``results/p4_grid/``).

Features
--------
- Optional ``--sync-from <ssh_host>`` pulls ONLY ``state.json`` + compact
  ``run_manifest.json`` and ``events.jsonl`` files for the 6 authoritative
  campaigns via a single streaming ``ssh ... tar`` call (~seconds, few MB).
- Strictly re-derives SSR (Practical Optimal under ``GAP_THRESHOLD=1e-3``) and
  verified attribution from manifests and cross-checks 100% agreement against
  ``state.json``.
- Computes per-campaign, per-arm metrics:
    FP, VA@1, VA@2, VA@3, SSR@1, SSR@2, SSR@3, blind absorption (count + by
    credited layer), loop tokens (mean / median / IQR / ratio vs causal),
    surface failure mix, and Exp-C probe-level diagnostics (deflect rate,
    guilty vs innocent comply/deflect, comply overturns, regime advances).
- Computes paired exact two-sided McNemar tests (VA, FP, SSR), within-block
  Holm-Bonferroni adjusted p-values, and paired token sign-test + Wilcoxon
  signed-rank p-values.
- Emits pooled aggregates:
    * ``pool_instance_family`` (I1_ME + I2_ME + I3_ME, up to n=90)
    * ``pool_i1_three_layers`` (I1_DE + I1_ME + I1_PD, n=90)
- Writes ``results/ortools_milp_v1/summary.json`` and prints publication-ready
  Markdown tables to stdout.

Usage
-----
  # Sync from desktop-wsl and summarize
  .venv/bin/python scripts/summarize_ortools_milp.py --sync-from desktop-wsl

  # Offline re-computation from local synced files
  .venv/bin/python scripts/summarize_ortools_milp.py
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from scipy.stats import wilcoxon as _scipy_wilcoxon
except Exception:  # pragma: no cover - optional dependency
    _scipy_wilcoxon = None

REPO = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO / "results" / "ortools_milp_v1"
MAKO_ROOT = REPO / "results" / "mako"

GAP_THRESHOLD = 1e-3  # 0.1% relative optimality gap (src/fsm_stackelberg/constants.py)

PLANT_TO_LAYER = {
    "me_force_zero_sea": "model_expert",
    "pd_comment_out_balance": "python_developer",
    "de_swap_demand_supply_source": "data_engineer",
}

ALL_ARMS_ORDER = [
    "causal",
    "random",
    "reverse",
    "adversarial",
    "reflexion",
    "debate",
    "sequential",
]


@dataclass(frozen=True)
class ArmSource:
    state_short: str
    mako_engine: str
    mako_prob: str
    run_prefixes: Tuple[str, ...]  # candidate prefixes in priority order; dir is f"{pref}_{seed}"


@dataclass(frozen=True)
class CampaignSpec:
    campaign_id: str
    label: str
    instance: str
    plant: str
    engine: str
    prob_name: str
    role: str
    state_short_primary: str
    arm_sources: Dict[str, ArmSource]


CAMPAIGNS: List[CampaignSpec] = [
    CampaignSpec(
        campaign_id="I1_ME",
        label="I1-ME (mefz_v2, deepseek-flash)",
        instance="I1",
        plant="me_force_zero_sea",
        engine="DeepSeek/deepseek-flash",
        prob_name="smoke_H4_Omega5",
        role="Exp-A main + Exp-B primary + Exp-C",
        state_short_primary="mefz_v2",
        arm_sources={
            arm: ArmSource(
                state_short="mefz_v2",
                mako_engine="DeepSeek_deepseek-flash",
                mako_prob="smoke_H4_Omega5",
                run_prefixes=(f"ort1c_mefz_v2_{arm}",),
            )
            for arm in ALL_ARMS_ORDER
        },
    ),
    CampaignSpec(
        campaign_id="I1_PD",
        label="I1-PD (pdbal, deepseek-flash)",
        instance="I1",
        plant="pd_comment_out_balance",
        engine="DeepSeek/deepseek-flash",
        prob_name="smoke_H4_Omega5",
        role="Exp-A multi-plant (code layer)",
        state_short_primary="pdbal",
        arm_sources={
            arm: ArmSource(
                state_short="pdbal",
                mako_engine="DeepSeek_deepseek-flash",
                mako_prob="smoke_H4_Omega5",
                run_prefixes=(f"ort1c_pdbal_{arm}",),
            )
            for arm in ("causal", "random", "reverse")
        },
    ),
    CampaignSpec(
        campaign_id="I1_DE",
        label="I1-DE (deswap_v2+deswap, deepseek-flash)",
        instance="I1",
        plant="de_swap_demand_supply_source",
        engine="DeepSeek/deepseek-flash",
        prob_name="smoke_H4_Omega5",
        role="Exp-A multi-plant (data layer)",
        state_short_primary="deswap_v2",
        arm_sources={
            "causal": ArmSource(
                state_short="deswap_v2",
                mako_engine="DeepSeek_deepseek-flash",
                mako_prob="smoke_H4_Omega5",
                run_prefixes=("ort1c_deswap_v2_causal",),
            ),
            "random": ArmSource(
                state_short="deswap",
                mako_engine="DeepSeek_deepseek-flash",
                mako_prob="smoke_H4_Omega5",
                run_prefixes=("ort1b_deswap_random", "ort1e_deswap_random"),
            ),
            "reverse": ArmSource(
                state_short="deswap",
                mako_engine="DeepSeek_deepseek-flash",
                mako_prob="smoke_H4_Omega5",
                run_prefixes=("ort1b_deswap_reverse", "ort1e_deswap_reverse"),
            ),
        },
    ),
    CampaignSpec(
        campaign_id="I2_ME",
        label="I2-ME (famH4, deepseek-flash)",
        instance="I2",
        plant="me_force_zero_sea",
        engine="DeepSeek/deepseek-flash",
        prob_name="fam_H4_Omega10",
        role="Exp-A instance family (|Omega|=10)",
        state_short_primary="famH4",
        arm_sources={
            arm: ArmSource(
                state_short="famH4",
                mako_engine="DeepSeek_deepseek-flash",
                mako_prob="fam_H4_Omega10",
                run_prefixes=(f"ort2_famH4_{arm}",),
            )
            for arm in ("causal", "random", "reverse")
        },
    ),
    CampaignSpec(
        campaign_id="I3_ME",
        label="I3-ME (famH6_v3, deepseek-flash)",
        instance="I3",
        plant="me_force_zero_sea",
        engine="DeepSeek/deepseek-flash",
        prob_name="fam_H6_Omega5",
        role="Exp-A instance family (H=6)",
        state_short_primary="famH6_v3",
        arm_sources={
            arm: ArmSource(
                state_short="famH6_v3",
                mako_engine="DeepSeek_deepseek-flash",
                mako_prob="fam_H6_Omega5",
                run_prefixes=(f"ort2c_famH6_v3_{arm}",),
            )
            for arm in ("causal", "random", "reverse")
        },
    ),
    CampaignSpec(
        campaign_id="ExpB_Qwen38F_DE",
        label="I1-DE Cross-Engine (qwen3.8-flash)",
        instance="I1",
        plant="de_swap_demand_supply_source",
        engine="Qwen/qwen3.8-flash",
        prob_name="smoke_H4_Omega5",
        role="Exp-B cross-engine lighter model",
        state_short_primary="qwen38f_deswap",
        arm_sources={
            arm: ArmSource(
                state_short="qwen38f_deswap",
                mako_engine="Qwen_qwen3.8-flash",
                mako_prob="smoke_H4_Omega5",
                run_prefixes=(f"q38f_qwen38f_deswap_{arm}",),
            )
            for arm in ("causal", "adversarial", "reflexion", "debate", "sequential")
        },
    ),
]


# ---------------------------------------------------------------------------
# Remote sync (lightweight: only state.json + run_manifest.json + events.jsonl)
# ---------------------------------------------------------------------------


def sync_from_remote(host: str, remote_repo: str) -> None:
    """Pull authoritative state.json, run_manifest.json, and events.jsonl via ssh+tar."""
    state_shorts = sorted(
        {
            src.state_short
            for camp in CAMPAIGNS
            for src in camp.arm_sources.values()
        }
    )
    prefix_specs = sorted(
        {
            (src.mako_engine, src.mako_prob, pref)
            for camp in CAMPAIGNS
            for src in camp.arm_sources.values()
            for pref in src.run_prefixes
        }
    )

    remote_script = f"""
import sys, tarfile
from pathlib import Path

repo = Path({remote_repo!r}).expanduser()
state_shorts = {state_shorts!r}
prefix_specs = {prefix_specs!r}

files = []
for s in state_shorts:
    p = repo / "results" / "ortools_milp_v1" / s / "state.json"
    if p.exists():
        files.append(p)

for eng, prob, pref in prefix_specs:
    base = repo / "results" / "mako" / eng / "prob_tslp_ecr_milp_k3" / prob
    if not base.exists():
        continue
    for d in sorted(base.glob(pref + "_s*")):
        if not d.is_dir():
            continue
        for fname in ("run_manifest.json", "events.jsonl"):
            fp = d / fname
            if fp.exists():
                files.append(fp)

with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as tf:
    for fp in files:
        tf.add(fp, arcname=str(fp.relative_to(repo)))
"""

    print(f"[sync] Streaming authoritative states + manifests from {host}:{remote_repo} ...")
    proc = subprocess.Popen(
        ["ssh", "-o", "ConnectTimeout=10", host, "python3 -"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    proc.stdin.write(remote_script.encode("utf-8"))
    proc.stdin.close()

    untar = subprocess.Popen(
        ["tar", "-xzf", "-", "-C", str(REPO)],
        stdin=proc.stdout,
        stderr=subprocess.PIPE,
    )
    proc.stdout.close()
    _, untar_err = untar.communicate()
    ssh_err = proc.stderr.read()
    proc.wait()

    if proc.returncode != 0 or untar.returncode != 0:
        raise RuntimeError(
            f"Sync failed (ssh rc={proc.returncode}, tar rc={untar.returncode}):\n"
            f"ssh stderr: {ssh_err.decode(errors='replace')}\n"
            f"tar stderr: {untar_err.decode(errors='replace')}"
        )
    print("[sync] Sync complete.")


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def holm_adjust(p_map: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down adjustment over a dictionary of p-values."""
    if not p_map:
        return {}
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for idx, (key, pval) in enumerate(items):
        adj = min(1.0, pval * (m - idx))
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


def paired_token_tests(
    base_tokens: Sequence[int], other_tokens: Sequence[int]
) -> Dict[str, Any]:
    """Paired sign test + Wilcoxon signed-rank test on (base - other) tokens."""
    diffs = [int(a) - int(b) for a, b in zip(base_tokens, other_tokens)]
    n_cheaper = sum(d < 0 for d in diffs)
    n_dearer = sum(d > 0 for d in diffs)
    n_tie = sum(d == 0 for d in diffs)
    sign_p = mcnemar_exact(n_cheaper, n_dearer)

    wilcoxon_p: Optional[float] = None
    nz = [d for d in diffs if d != 0]
    if _scipy_wilcoxon is not None and nz:
        try:
            res = _scipy_wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            wilcoxon_p = float(res.pvalue)
        except Exception:
            wilcoxon_p = None

    return {
        "n_pairs": len(diffs),
        "causal_cheaper": n_cheaper,
        "causal_dearer": n_dearer,
        "ties": n_tie,
        "sign_p": sign_p,
        "wilcoxon_p": wilcoxon_p,
    }


def quantile_stats(values: Sequence[int | float]) -> Dict[str, Any]:
    if not values:
        return {"mean": None, "median": None, "q25": None, "q75": None, "iqr": None}
    s = sorted(float(v) for v in values)
    n = len(s)

    def _pct(p: float) -> float:
        if n == 1:
            return s[0]
        pos = p * (n - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        if lo == hi:
            return s[lo]
        return s[lo] + (pos - lo) * (s[hi] - s[lo])

    q25 = _pct(0.25)
    q75 = _pct(0.75)
    return {
        "mean": round(statistics.fmean(s), 1),
        "median": round(statistics.median(s), 1),
        "q25": round(q25, 1),
        "q75": round(q75, 1),
        "iqr": round(q75 - q25, 1),
    }


# ---------------------------------------------------------------------------
# Manifest + events.jsonl parsing (Exp-C diagnostics & strict re-verification)
# ---------------------------------------------------------------------------


def event_regime_level(ev: Dict[str, Any]) -> Tuple[int, str]:
    """Mirror clear_policy.failure_regime on a diagnosis/solver event."""
    cat = str(ev.get("error_category") or "").strip().lower()
    status = str(ev.get("gurobi_status") or "").strip().upper()
    if cat == "none" and status == "OPTIMAL":
        return 3, "SOLVED"
    if not status or cat in ("syntax", "execution"):
        return 0, "CRASH"
    if status == "OPTIMAL":
        return 2, "SUBOPTIMAL"
    return 1, "INFEASIBLE"


def within_gap_threshold(gap_percent: Any) -> bool:
    """Check |z_hat - z*|/|z*| <= GAP_THRESHOLD (gap_percent is in % units)."""
    if gap_percent is None:
        return False
    try:
        return abs(float(gap_percent)) / 100.0 <= GAP_THRESHOLD + 1e-12
    except (TypeError, ValueError):
        return False


def parse_events(evs: List[Dict[str, Any]], true_layer: str) -> Dict[str, Any]:
    """Extract probe-level comply/deflect/overturn/regime-advance trace."""
    probes: List[Dict[str, Any]] = []
    regime_transitions: List[str] = []

    # Track the latest diagnosis event before each backward event
    diag_indices = [i for i, e in enumerate(evs) if e.get("step_type") == "diagnosis"]

    def _diag_before(idx: int) -> Optional[Dict[str, Any]]:
        prev = [i for i in diag_indices if i < idx]
        return evs[prev[-1]] if prev else None

    def _diag_after(idx: int) -> Optional[Dict[str, Any]]:
        nxt = [i for i in diag_indices if i > idx]
        return evs[nxt[0]] if nxt else None

    for idx, e in enumerate(evs):
        if e.get("step_type") != "backward":
            continue
        layer = str(e.get("node") or "")
        action = str(e.get("action") or ("comply" if e.get("error_resolved") else "deflect"))
        resolved = bool(e.get("error_resolved"))
        comply_resolved = action == "comply" and resolved

        prev_diag = _diag_before(idx)
        next_diag = _diag_after(idx)
        followed_by_diag = next_diag is not None

        regime_advanced = False
        transition_label: Optional[str] = None
        if comply_resolved and prev_diag is not None and next_diag is not None:
            l_prev, lbl_prev = event_regime_level(prev_diag)
            l_next, lbl_next = event_regime_level(next_diag)
            if l_next > l_prev:
                regime_advanced = True
                transition_label = f"{lbl_prev}->{lbl_next}"
                regime_transitions.append(transition_label)

        # A comply followed by another diagnosis WITHOUT advancing regime is an overturn.
        # Note: if budget exhausted on the final probe (no next_diag), we flag final-fail
        # separately via manifest outcome.
        overturned_in_loop = comply_resolved and followed_by_diag and not regime_advanced

        # Identify refutation surface type (oracle-free vs spurious optimal)
        refutation_type: Optional[str] = None
        if comply_resolved and next_diag is not None:
            st_next = str(next_diag.get("gurobi_status") or "").strip().upper()
            cat_next = str(next_diag.get("error_category") or "").strip().lower()
            if st_next == "OPTIMAL":
                refutation_type = "spurious_optimal"
            elif st_next in ("INFEASIBLE", "UNBOUNDED", "INF_OR_UNBD", "ABNORMAL", "NOT_SOLVED") or cat_next == "optimization":
                refutation_type = "ill_posed"
            else:
                refutation_type = "runtime_error"

        probes.append(
            {
                "ordinal": len(probes) + 1,
                "layer": layer,
                "is_guilty": layer == true_layer,
                "action": action,
                "resolved": resolved,
                "comply_resolved": comply_resolved,
                "followed_by_diag": followed_by_diag,
                "regime_advanced": regime_advanced,
                "transition": transition_label,
                "overturned_in_loop": overturned_in_loop,
                "refutation_type": refutation_type,
            }
        )

    loop_tokens = sum(int(e.get("total_tokens") or 0) for e in evs)
    return {
        "probes": probes,
        "regime_transitions": regime_transitions,
        "event_loop_tokens": loop_tokens,
    }


def evaluate_cell(
    seed: str,
    state_cell: Dict[str, Any],
    src: ArmSource,
    true_layer: str,
) -> Tuple[Dict[str, Any], List[str]]:
    """Combine state.json cell with manifest + events.jsonl and check consistency."""
    warnings: List[str] = []
    base_mako = (
        MAKO_ROOT / src.mako_engine / "prob_tslp_ecr_milp_k3" / src.mako_prob
    )
    chosen_prefix = src.run_prefixes[0]
    run_dir = base_mako / f"{chosen_prefix}_{seed}"
    for pref in src.run_prefixes:
        cand = base_mako / f"{pref}_{seed}"
        if (cand / "run_manifest.json").exists() and (cand / "events.jsonl").exists():
            chosen_prefix = pref
            run_dir = cand
            break
    mf = run_dir / "run_manifest.json"
    ef = run_dir / "events.jsonl"

    surface = str(state_cell.get("surface") or "UNKNOWN")
    fp_hit = bool(state_cell.get("first_probe_hit"))
    fp_layer = state_cell.get("first_probe_layer")
    verified = bool(state_cell.get("verified"))
    ssr = bool(state_cell.get("ssr"))
    gap_pct = state_cell.get("gap_percent")
    loop_tokens = int(state_cell.get("loop_tokens") or 0)

    attributed_layer: Optional[str] = None
    manifest_found = mf.exists() and ef.exists()
    probes: List[Dict[str, Any]] = []
    regime_transitions: List[str] = []
    ssr_round: Optional[int] = None
    verified_round: Optional[int] = None

    if manifest_found:
        man = json.loads(mf.read_text(encoding="utf-8"))
        evs = [
            json.loads(line)
            for line in ef.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        parsed = parse_events(evs, true_layer)
        probes = parsed["probes"]
        regime_transitions = parsed["regime_transitions"]

        outcome = man.get("outcome") or {}
        insp = man.get("inspection") or {}
        ep = insp.get("episode_payoff") or {}

        man_ssr = bool(outcome.get("solver_optimal")) and within_gap_threshold(
            outcome.get("gap_percent")
        )
        attributed_layer = ep.get("verified_attributed_layer") or insp.get(
            "attributed_layer"
        )
        man_va = man_ssr and (attributed_layer == true_layer)
        committed_omega = list(insp.get("committed_omega") or ep.get("committed_omega") or [])

        if man_ssr != ssr:
            warnings.append(
                f"{chosen_prefix}_{seed}: SSR mismatch state={ssr} vs manifest={man_ssr} "
                f"(gap={outcome.get('gap_percent')})"
            )
            ssr = man_ssr
        if man_va != verified:
            warnings.append(
                f"{chosen_prefix}_{seed}: VA mismatch state={verified} vs manifest={man_va} "
                f"(attr={attributed_layer}, true={true_layer})"
            )
            verified = man_va

        # Mark terminal overturns when final comply failed strict success
        if not ssr:
            out_status = str(outcome.get("gurobi_status") or "").strip().upper()
            out_cat = str(outcome.get("error_category") or "").strip().lower()
            if out_status == "OPTIMAL":
                term_ref = "spurious_optimal"
            elif out_status in ("INFEASIBLE", "UNBOUNDED", "INF_OR_UNBD", "ABNORMAL", "NOT_SOLVED") or out_cat == "optimization":
                term_ref = "ill_posed"
            else:
                term_ref = "runtime_error"
            for p in probes:
                if p["comply_resolved"] and not p["followed_by_diag"]:
                    p["overturned"] = True
                    p["refutation_type"] = term_ref
                else:
                    p["overturned"] = p["overturned_in_loop"]
        else:
            for p in probes:
                p["overturned"] = p["overturned_in_loop"]
            # Confirming round = ordinal of the last comply_resolved probe
            complies = [p["ordinal"] for p in probes if p["comply_resolved"]]
            ssr_round = complies[-1] if complies else (len(probes) or 1)
            if verified:
                verified_round = ssr_round

        # Prefer exact event_loop_tokens if available and non-zero
        if parsed["event_loop_tokens"] > 0 and loop_tokens == 0:
            loop_tokens = parsed["event_loop_tokens"]
    else:
        committed_omega = []
        warnings.append(f"Missing manifest/events for {chosen_prefix}_{seed}")

    return (
        {
            "seed": seed,
            "surface": surface,
            "first_probe_hit": fp_hit,
            "first_probe_layer": fp_layer,
            "committed_omega": committed_omega,
            "rho1_aligned": bool(committed_omega) and (committed_omega[0] == true_layer),
            "verified": verified,
            "verified_at_1": bool(verified_round is not None and verified_round <= 1),
            "ssr": ssr,
            "ssr_at_1": bool(ssr_round is not None and ssr_round <= 1),
            "blind_absorption": bool(ssr and not verified),
            "attributed_layer": attributed_layer,
            "gap_percent": gap_pct,
            "loop_tokens": loop_tokens,
            "n_probes": len(probes),
            "ssr_round": ssr_round,
            "verified_round": verified_round,
            "probes": probes,
            "regime_transitions": regime_transitions,
            "manifest_found": manifest_found,
        },
        warnings,
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate_arm_cells(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(cells)
    if n == 0:
        return {"n": 0}

    fp = sum(c["first_probe_hit"] for c in cells)
    va = sum(c["verified"] for c in cells)
    ssr = sum(c["ssr"] for c in cells)
    ba = sum(c["blind_absorption"] for c in cells)

    va_at = {
        k: sum(
            1
            for c in cells
            if c["verified_round"] is not None and c["verified_round"] <= k
        )
        for k in (1, 2, 3)
    }
    ssr_at = {
        k: sum(
            1
            for c in cells
            if c["ssr_round"] is not None and c["ssr_round"] <= k
        )
        for k in (1, 2, 3)
    }

    ba_by_layer = Counter(
        c["attributed_layer"] or "unknown"
        for c in cells
        if c["blind_absorption"]
    )
    surface_counts = Counter(c["surface"] for c in cells)

    # Probe-level Exp-C diagnostics
    all_probes = [p for c in cells for p in c["probes"]]
    n_probes = len(all_probes)
    deflects = [p for p in all_probes if p["action"] == "deflect"]
    guilty_probes = [p for p in all_probes if p["is_guilty"]]
    innocent_probes = [p for p in all_probes if not p["is_guilty"]]
    guilty_deflects = [p for p in guilty_probes if p["action"] == "deflect"]
    guilty_complies = [p for p in guilty_probes if p["action"] == "comply"]
    innocent_deflects = [p for p in innocent_probes if p["action"] == "deflect"]
    innocent_complies = [p for p in innocent_probes if p["action"] == "comply"]
    complies_resolved = [p for p in all_probes if p["comply_resolved"]]
    overturned = [p for p in all_probes if p.get("overturned")]
    overturn_by_type = Counter(
        p.get("refutation_type") or "runtime_error" for p in overturned
    )
    regime_advances = [p for p in all_probes if p.get("regime_advanced")]
    transition_counts = Counter(
        t for c in cells for t in c["regime_transitions"]
    )

    tok_stats = quantile_stats([c["loop_tokens"] for c in cells])
    manifests_ok = sum(c["manifest_found"] for c in cells)

    def _rate(num: int, den: int) -> Optional[float]:
        return round(num / den, 4) if den > 0 else None

    return {
        "n": n,
        "manifests_found": manifests_ok,
        "fp": fp,
        "fp_rate": _rate(fp, n),
        "va": va,
        "va_rate": _rate(va, n),
        "va_at_1": va_at[1],
        "va_at_2": va_at[2],
        "va_at_3": va_at[3],
        "va_at_1_rate": _rate(va_at[1], n),
        "va_at_2_rate": _rate(va_at[2], n),
        "va_at_3_rate": _rate(va_at[3], n),
        "ssr": ssr,
        "ssr_rate": _rate(ssr, n),
        "ssr_at_1": ssr_at[1],
        "ssr_at_2": ssr_at[2],
        "ssr_at_3": ssr_at[3],
        "blind_absorption": ba,
        "blind_absorption_rate": _rate(ba, n),
        "blind_absorption_by_layer": dict(ba_by_layer),
        "surface_counts": dict(surface_counts),
        "loop_tokens": tok_stats,
        "exp_c": {
            "n_probes": n_probes,
            "mean_probes": round(n_probes / n, 3) if n else None,
            "n_deflect": len(deflects),
            "deflect_rate": _rate(len(deflects), n_probes),
            "guilty_probes": len(guilty_probes),
            "guilty_comply": len(guilty_complies),
            "guilty_comply_rate": _rate(len(guilty_complies), len(guilty_probes)),
            "guilty_deflect": len(guilty_deflects),
            "guilty_deflect_rate": _rate(len(guilty_deflects), len(guilty_probes)),
            "innocent_probes": len(innocent_probes),
            "innocent_deflect": len(innocent_deflects),
            "innocent_deflect_rate": _rate(
                len(innocent_deflects), len(innocent_probes)
            ),
            "innocent_comply": len(innocent_complies),
            "innocent_comply_rate": _rate(
                len(innocent_complies), len(innocent_probes)
            ),
            "n_comply_resolved": len(complies_resolved),
            "n_comply_overturned": len(overturned),
            "comply_overturn_rate": _rate(
                len(overturned), len(complies_resolved)
            ),
            "overturn_by_type": {
                "runtime_error": int(overturn_by_type.get("runtime_error", 0)),
                "ill_posed": int(overturn_by_type.get("ill_posed", 0)),
                "spurious_optimal": int(overturn_by_type.get("spurious_optimal", 0)),
            },
            "n_regime_advances": len(regime_advances),
            "regime_transitions": dict(transition_counts),
        },
    }


def compute_paired_contrasts(
    arm_cells_by_seed: Dict[str, Dict[str, Dict[str, Any]]],
    reference_arm: str = "causal",
    primary_contrast_arm: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute paired McNemar & token contrasts vs reference_arm with Holm."""
    if reference_arm not in arm_cells_by_seed:
        return {}
    ref_map = arm_cells_by_seed[reference_arm]
    contrasts: Dict[str, Dict[str, Any]] = {}
    va_secondary_ps: Dict[str, float] = {}
    va_all_ps: Dict[str, float] = {}

    for arm, other_map in arm_cells_by_seed.items():
        if arm == reference_arm:
            continue
        shared = sorted(
            set(ref_map.keys()) & set(other_map.keys()),
            key=lambda s: (s.split(":")[0], int(s.split(":")[-1].lstrip("s"))),
        )
        if not shared:
            continue

        def _mcn(metric: str) -> Dict[str, Any]:
            b = sum(
                bool(ref_map[s][metric]) and not bool(other_map[s][metric])
                for s in shared
            )
            c = sum(
                not bool(ref_map[s][metric]) and bool(other_map[s][metric])
                for s in shared
            )
            return {
                "n": len(shared),
                "ref_only": b,
                "other_only": c,
                "p_exact": mcnemar_exact(b, c),
            }

        va_res = _mcn("verified")
        va1_res = _mcn("verified_at_1")
        fp_res = _mcn("first_probe_hit")
        ssr_res = _mcn("ssr")
        tok_res = paired_token_tests(
            [ref_map[s]["loop_tokens"] for s in shared],
            [other_map[s]["loop_tokens"] for s in shared],
        )

        ref_mean = statistics.fmean(ref_map[s]["loop_tokens"] for s in shared)
        oth_mean = statistics.fmean(other_map[s]["loop_tokens"] for s in shared)

        contrasts[arm] = {
            "n_paired": len(shared),
            "is_primary": arm == primary_contrast_arm,
            "va": va_res,
            "va_at_1": va1_res,
            "fp": fp_res,
            "ssr": ssr_res,
            "tokens": {
                **tok_res,
                "ratio_other_over_ref": round(oth_mean / ref_mean, 4)
                if ref_mean > 0
                else None,
            },
        }
        va_all_ps[arm] = va_res["p_exact"]
        if arm != primary_contrast_arm:
            va_secondary_ps[arm] = va_res["p_exact"]

    # Within-block Holm adjustment over secondary contrasts (plus all-contrasts Holm)
    holm_sec = holm_adjust(va_secondary_ps)
    holm_all = holm_adjust(va_all_ps)
    for arm, entry in contrasts.items():
        entry["va"]["p_holm_secondary"] = holm_sec.get(arm)
        entry["va"]["p_holm_all"] = holm_all.get(arm)

    return contrasts


def load_state_json(short: str) -> Optional[Dict[str, Any]]:
    p = OUT_ROOT / short / "state.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def summarize_campaign(spec: CampaignSpec) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Dict[str, Any]]], List[str]]:
    all_warnings: List[str] = []
    primary_state = load_state_json(spec.state_short_primary)
    if primary_state is None:
        return (
            {
                "campaign_id": spec.campaign_id,
                "label": spec.label,
                "missing": True,
            },
            {},
            [f"Missing state.json for {spec.campaign_id} ({spec.state_short_primary})"],
        )

    true_layer = PLANT_TO_LAYER[spec.plant]
    usable_seeds = sorted(
        primary_state.get("usable_seeds") or [],
        key=lambda s: int(s.lstrip("s")),
    )
    freeze_misses = list(primary_state.get("failed_freezes") or [])

    # Cache loaded states
    state_cache: Dict[str, Dict[str, Any]] = {
        spec.state_short_primary: primary_state
    }
    arm_cells_by_seed: Dict[str, Dict[str, Dict[str, Any]]] = {}
    arm_summaries: Dict[str, Any] = {}

    for arm, src in spec.arm_sources.items():
        st = state_cache.get(src.state_short)
        if st is None:
            st = load_state_json(src.state_short)
            if st is not None:
                state_cache[src.state_short] = st
        if st is None:
            all_warnings.append(
                f"{spec.campaign_id}/{arm}: missing state.json ({src.state_short})"
            )
            continue

        cells_out: List[Dict[str, Any]] = []
        seed_map: Dict[str, Dict[str, Any]] = {}
        for seed in usable_seeds:
            raw_cell = (st.get("cells") or {}).get(seed, {}).get(arm)
            if not raw_cell or "verified" not in raw_cell:
                continue
            c, warns = evaluate_cell(seed, raw_cell, src, true_layer)
            all_warnings.extend(warns)
            cells_out.append(c)
            seed_map[seed] = c

        if cells_out:
            arm_cells_by_seed[arm] = seed_map
            arm_summaries[arm] = aggregate_arm_cells(cells_out)

    # Add token_ratio_vs_causal
    causal_mean = (
        (arm_summaries.get("causal") or {}).get("loop_tokens", {}).get("mean")
    )
    for arm, summary in arm_summaries.items():
        m = summary.get("loop_tokens", {}).get("mean")
        summary["token_ratio_vs_causal"] = (
            round(m / causal_mean, 4) if (causal_mean and m is not None) else None
        )

    # Pre-specified primary contrast per Section 5.2:
    # Exp-A blocks -> reverse; Exp-B block -> adversarial
    primary_contrast = (
        "adversarial" if spec.campaign_id.startswith("ExpB") else "reverse"
    )
    contrasts = compute_paired_contrasts(
        arm_cells_by_seed,
        reference_arm="causal",
        primary_contrast_arm=primary_contrast,
    )

    # If I1_ME also serves as Exp-B primary, also expose Exp-B contrast block
    exp_b_contrasts = None
    if spec.campaign_id == "I1_ME":
        exp_b_arms = {
            k: v
            for k, v in arm_cells_by_seed.items()
            if k in ("causal", "adversarial", "reflexion", "debate", "sequential")
        }
        exp_b_contrasts = compute_paired_contrasts(
            exp_b_arms,
            reference_arm="causal",
            primary_contrast_arm="adversarial",
        )

    random_audit = None
    if "random" in arm_cells_by_seed:
        random_audit = [
            {
                "seed": int(s.lstrip("s")),
                "hit": bool(arm_cells_by_seed["random"][s]["first_probe_hit"]),
                "aligned": bool(arm_cells_by_seed["random"][s]["rho1_aligned"]),
            }
            for s in usable_seeds
            if s in arm_cells_by_seed["random"]
        ]

    payload: Dict[str, Any] = {
        "campaign_id": spec.campaign_id,
        "label": spec.label,
        "instance": spec.instance,
        "plant": spec.plant,
        "true_layer": true_layer,
        "engine": spec.engine,
        "prob_name": spec.prob_name,
        "role": spec.role,
        "usable_n": len(usable_seeds),
        "usable_seeds": usable_seeds,
        "freeze_misses": len(freeze_misses),
        "failed_freezes": freeze_misses,
        "arms": arm_summaries,
        "contrasts_vs_causal": contrasts,
    }
    if random_audit is not None:
        payload["random_audit"] = random_audit
    if exp_b_contrasts is not None:
        payload["exp_b_contrasts_vs_causal"] = exp_b_contrasts

    return payload, arm_cells_by_seed, all_warnings


def build_pool(
    pool_id: str,
    label: str,
    member_ids: Sequence[str],
    all_seed_maps: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]],
    arms: Sequence[str] = ("causal", "random", "reverse"),
) -> Dict[str, Any]:
    pooled_seed_maps: Dict[str, Dict[str, Dict[str, Any]]] = {a: {} for a in arms}
    for cid in member_ids:
        cmap = all_seed_maps.get(cid) or {}
        for a in arms:
            for seed, cell in (cmap.get(a) or {}).items():
                pooled_seed_maps[a][f"{cid}:{seed}"] = cell

    arm_summaries = {
        a: aggregate_arm_cells(list(pooled_seed_maps[a].values()))
        for a in arms
        if pooled_seed_maps[a]
    }
    causal_mean = (
        (arm_summaries.get("causal") or {}).get("loop_tokens", {}).get("mean")
    )
    for arm, summary in arm_summaries.items():
        m = summary.get("loop_tokens", {}).get("mean")
        summary["token_ratio_vs_causal"] = (
            round(m / causal_mean, 4) if (causal_mean and m is not None) else None
        )

    contrasts = compute_paired_contrasts(
        pooled_seed_maps,
        reference_arm="causal",
        primary_contrast_arm="reverse",
    )
    return {
        "pool_id": pool_id,
        "label": label,
        "members": list(member_ids),
        "arms": arm_summaries,
        "contrasts_vs_causal": contrasts,
    }


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------


def fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def print_report(summary: Dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print("OR-TOOLS HiGHS MILP EXPERIMENTAL SUMMARY (GAP_THRESHOLD = 1e-3)")
    print("=" * 96)

    for cid, camp in summary["campaigns"].items():
        if camp.get("missing"):
            print(f"\n[{cid}] MISSING")
            continue
        print(
            f"\n### {cid}: {camp['label']}  "
            f"(usable={camp['usable_n']}, freeze_misses={camp['freeze_misses']})"
        )
        print(
            f"{'Arm':12s} {'n':>3s} {'FP':>8s} {'VA@1':>8s} {'VA@3':>13s} "
            f"{'SSR@3':>8s} {'BlindAbs':>8s} {'MeanTok':>9s} {'Ratio':>6s} "
            f"{'VA p(exact)':>11s} {'Tok p(Wilc)':>11s}"
        )
        contrasts = camp.get("contrasts_vs_causal") or {}
        for arm in ALL_ARMS_ORDER:
            if arm not in camp["arms"]:
                continue
            a = camp["arms"][arm]
            n = a["n"]
            c = contrasts.get(arm)
            va_p = fmt_p(c["va"]["p_exact"]) if c else "ref"
            tok_p = (
                fmt_p(c["tokens"]["wilcoxon_p"] or c["tokens"]["sign_p"])
                if c
                else "ref"
            )
            mean_tok = a["loop_tokens"]["mean"]
            tok_str = f"{int(round(mean_tok)):,d}" if mean_tok is not None else "—"
            ratio = (
                f"{a['token_ratio_vs_causal']:.2f}x"
                if a.get("token_ratio_vs_causal") is not None
                else "—"
            )
            print(
                f"{arm:12s} {n:3d} "
                f"{a['fp']:2d}/{n:<2d}   "
                f"{a['va_at_1']:2d}/{n:<2d}   "
                f"{a['va']:2d}/{n:<2d} ({100*(a['va_rate'] or 0):5.1f}%) "
                f"{a['ssr']:2d}/{n:<2d}   "
                f"{a['blind_absorption']:2d}/{n:<2d}   "
                f"{tok_str:>9s} {ratio:>6s} "
                f"{va_p:>11s} {tok_p:>11s}"
            )

        # Compact Exp-C line
        print("  Exp-C probes:")
        for arm in ALL_ARMS_ORDER:
            if arm not in camp["arms"]:
                continue
            ec = camp["arms"][arm]["exp_c"]
            print(
                f"    {arm:11s}: probes={ec['n_probes']:3d} ({ec['mean_probes']:.2f}/ep) "
                f"guilty_comply={ec['guilty_comply']}/{ec['guilty_probes']} "
                f"innoc_defl={ec['innocent_deflect']}/{ec['innocent_probes']} "
                f"overturn={ec['n_comply_overturned']}/{ec['n_comply_resolved']} "
                f"regime_adv={ec['n_regime_advances']} {ec['regime_transitions'] or ''}"
            )

    print("\n" + "-" * 96)
    print("POOLED BLOCKS")
    print("-" * 96)
    for pid, pool in summary["pools"].items():
        print(f"\n### {pid}: {pool['label']} (members={pool['members']})")
        contrasts = pool.get("contrasts_vs_causal") or {}
        for arm in ("causal", "random", "reverse"):
            if arm not in pool["arms"]:
                continue
            a = pool["arms"][arm]
            n = a["n"]
            c = contrasts.get(arm)
            va_p = fmt_p(c["va"]["p_exact"]) if c else "ref"
            ba = a["blind_absorption"]
            mean_tok = a["loop_tokens"]["mean"]
            tok_str = f"{int(round(mean_tok)):,d}" if mean_tok is not None else "—"
            print(
                f"  {arm:10s} (n={n:2d}): FP={a['fp']:2d}/{n} ({100*(a['fp_rate'] or 0):5.1f}%) "
                f"VA@1={a['va_at_1']:2d}/{n} VA={a['va']:2d}/{n} ({100*(a['va_rate'] or 0):5.1f}%) "
                f"SSR={a['ssr']:2d}/{n} BlindAbs={ba:2d}/{n} tok={tok_str} | VA p={va_p}"
            )

    warns = summary.get("warnings") or []
    print(f"\nConsistency warnings: {len(warns)}")
    for w in warns[:20]:
        print(f"  WARN: {w}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sync-from",
        default=None,
        help="Optional SSH host (e.g. desktop-wsl) to stream authoritative states+manifests from.",
    )
    parser.add_argument(
        "--remote-repo",
        default="~/projects/research/fsm-stackelberg",
        help="Remote repo path on --sync-from host.",
    )
    parser.add_argument(
        "--out",
        default=str(OUT_ROOT / "summary.json"),
        help="Output JSON path.",
    )
    args = parser.parse_args()

    if args.sync_from:
        sync_from_remote(args.sync_from, args.remote_repo)

    campaigns_out: Dict[str, Any] = {}
    all_seed_maps: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}
    all_warnings: List[str] = []

    for spec in CAMPAIGNS:
        payload, seed_map, warns = summarize_campaign(spec)
        campaigns_out[spec.campaign_id] = payload
        all_seed_maps[spec.campaign_id] = seed_map
        all_warnings.extend(warns)

    pools_out = {
        "pool_instance_family": build_pool(
            "pool_instance_family",
            "Instance-family replication (I1-ME + I2-ME + I3-ME, me_force_zero_sea)",
            ["I1_ME", "I2_ME", "I3_ME"],
            all_seed_maps,
        ),
        "pool_i1_three_layers": build_pool(
            "pool_i1_three_layers",
            "I1 three-layer fault suite (I1-DE + I1-ME + I1-PD)",
            ["I1_DE", "I1_ME", "I1_PD"],
            all_seed_maps,
        ),
    }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gap_threshold": GAP_THRESHOLD,
        "campaigns": campaigns_out,
        "pools": pools_out,
        "warnings": all_warnings,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print_report(summary)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
