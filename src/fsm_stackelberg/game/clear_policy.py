"""Principled, plant-agnostic symptom-scoped clear / reopen policy (Stackelberg ν).

Deflection is **symptom-scoped**, not a permanent exoneration:

- On deflect, the layer is cleared for the current surface failure so ω
  advances without re-probe loops on the same symptom.
- When a subsequent repair changes the surface ``symptom_fingerprint``
  (e.g., from a downstream CRASH to INFEASIBLE or OPTIMAL-with-gap), any
  previously *deflected* layer is reopened so it can be judged under the
  new failure evidence.
- Layers cleared via an overturned ``comply`` remain cleared.

This rule is completely plant-agnostic: it inspects no plant names or
fault-specific smells.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Sequence

logger = logging.getLogger(__name__)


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
