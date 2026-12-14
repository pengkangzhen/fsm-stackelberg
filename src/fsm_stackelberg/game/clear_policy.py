"""Principled, plant-agnostic regime-stratified clear / reopen policy (Stackelberg ν).

Two orthogonal, domain-general rules govern layer clearing without ever
inspecting plant names or fault-specific smells:

1. **Regime-stratified progression (monotone high-water mark):**
   Failure surfaces are partially ordered by solver progress:
     ``0: CRASH`` (syntax/execution failure before solver completion)
     ``< 1: INFEASIBLE`` (model built, solver returned non-optimal status)
     ``< 2: SUBOPTIMAL`` (solver returned OPTIMAL, objective gap > tolerance)
     ``< 3: SOLVED`` (Practical Optimal).
   When a ``comply`` repair strictly raises the episode's regime high-water
   mark (e.g., ``CRASH → INFEASIBLE`` or ``INFEASIBLE → SUBOPTIMAL``), the
   prior failure regime is resolved rather than overturned: ``cleared_layers``
   resets for the new regime and causal evidence ranking may re-commit ω on
   the new evidence. Because the high-water mark can increase at most twice
   (``0→1→2``) and ``|cleared_layers|`` strictly increases within any fixed
   high-water mark, termination without blame loops is guaranteed.

2. **Symptom-scoped deflect reopening (within a fixed high-water mark):**
   - On ``deflect``, the layer is cleared for the current surface failure so ω
     advances without re-probe loops on the same symptom.
   - When a subsequent repair changes ``symptom_fingerprint`` without raising
     the regime high-water mark, previously *deflected* layers reopen while
     overturned ``comply`` clears stay cleared.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Sequence, Tuple

logger = logging.getLogger(__name__)

REGIME_CRASH = 0
REGIME_INFEASIBLE = 1
REGIME_SUBOPTIMAL = 2
REGIME_SOLVED = 3


def failure_regime(state: Dict[str, Any]) -> Tuple[int, str]:
    """Classify the current failure state into an ordered solver-progress regime.

    Returns ``(level, label)`` where strictly higher ``level`` indicates
    strictly further progress down the execution-to-optimality pipeline.
    """
    exec_res = state.get("execution_result") or {}
    if exec_res and exec_res.get("diagnosis_required") is False:
        return REGIME_SOLVED, "SOLVED"

    category = str(state.get("error_category") or "").strip().lower()
    status = str(state.get("gurobi_status") or "").strip().upper()

    if not status or category in ("syntax", "execution"):
        return REGIME_CRASH, "CRASH"
    if status == "OPTIMAL":
        return REGIME_SUBOPTIMAL, "SUBOPTIMAL"
    return REGIME_INFEASIBLE, "INFEASIBLE"


def is_regime_progression(
    highest_regime_level: int | None,
    state: Dict[str, Any],
) -> Tuple[bool, int, str]:
    """Return ``(advanced, curr_level, curr_label)`` against the high-water mark."""
    curr_level, curr_label = failure_regime(state)
    if highest_regime_level is None:
        return False, curr_level, curr_label
    return curr_level > int(highest_regime_level), curr_level, curr_label


def symptom_fingerprint(state: Dict[str, Any]) -> str:
    """Compact id of the current surface failure (category × status × type)."""
    category = str(state.get("error_category") or "").strip()
    status = str(state.get("gurobi_status") or "").strip().upper()
    err_type = ""
    raw = state.get("error_info")
    if isinstance(raw, dict):
        err_type = str(raw.get("error_type") or raw.get("error_message") or "")[:120]
    elif isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                err_type = str(
                    parsed.get("error_type") or parsed.get("error_message") or ""
                )[:120]
            else:
                err_type = raw.strip()[:120]
        except json.JSONDecodeError:
            err_type = raw.strip()[:120]
    return f"{category}|{status}|{err_type}"


def reopen_symptom_scoped_deflects(
    cleared_layers: Sequence[str],
    refutation_log: Sequence[Dict[str, Any]],
    state: Dict[str, Any],
) -> List[str]:
    """Drop cleared layers whose deflect no longer matches the current symptom.

    Comply/overturn clears stay. Deflect clears reopen whenever:
      1. last settlement for the layer is ``deflect``, and
      2. recorded ``symptom_fingerprint`` ≠ current fingerprint.
    """
    cleared = list(cleared_layers or [])
    if not cleared:
        return cleared

    fp_now = symptom_fingerprint(state)
    last_by_layer: Dict[str, Dict[str, Any]] = {}
    for entry in refutation_log or []:
        layer = entry.get("layer")
        if layer:
            last_by_layer[str(layer)] = entry

    kept: List[str] = []
    for layer in cleared:
        last = last_by_layer.get(layer)
        fp_then = (last or {}).get("symptom_fingerprint")
        if (
            last
            and last.get("action") == "deflect"
            and fp_then
            and fp_then != fp_now
        ):
            logger.info(
                "Inspection clear policy: reopen layer=%s "
                "(deflect under symptom %r; now %r)",
                layer,
                fp_then,
                fp_now,
            )
            continue
        kept.append(layer)
    return kept
