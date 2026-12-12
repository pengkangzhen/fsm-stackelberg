"""Evidence-informed layer ranking for Stackelberg commitment.

Leader forms a layer ranking from failure evidence (stack + agent history),
then commits ω. Ranking is an ordered list — never calibrated LLM
probabilities (ignore confidence / probability fields if emitted).
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any, List, Literal, Optional

from langchain_community.callbacks import get_openai_callback

from ..prompts import DIAGNOSIS_ROLE, LAYER_RANK_PROMPT, get_diagnosis_prompt
from ..schemas import LayerRankOutput
from ..utils.llm_config import DEFAULT_MODEL, DEFAULT_PROVIDER, get_llm
from ..utils.llm_invoke import invoke_structured

logger = logging.getLogger(__name__)

Layer = Literal["data_engineer", "model_expert", "python_developer"]
# Local copy avoids circular import via game.inspection → diagnosis_agent.
LAYERS: tuple[str, ...] = (
    "data_engineer",
    "model_expert",
    "python_developer",
)


@dataclass
class RankResult:
    """Best-first layer ranking at commit time."""

    rank: list[str]  # best-first permutation of three layers
    method: str  # "llm_rank" | "heuristic" | "hybrid"
    rationale: str  # short text for logs (not a probability)
    raw: dict = field(default_factory=dict)  # debug only; never treat as P(·)
    tokens: int = 0
    duration_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def repair_rank(rank: Optional[List[Any]]) -> list[str]:
    """Force a permutation of the three layers; append missing in causal order."""
    seen: list[str] = []
    for item in rank or []:
        name = str(item).strip()
        if name in LAYERS and name not in seen:
            seen.append(name)
    for layer in LAYERS:
        if layer not in seen:
            seen.append(layer)
    return seen


def align_omega(
    *,
    probe_order: str,
    rank: Optional[List[str]] = None,
    gurobi_status: str = "",
    omega_source: str = "evidence_rank",
    probe_seed: int | None = None,
) -> list[str]:
    """Align ranking with ablation mode and produce committed ω.

    Exp-A freeze (SPEC §4.1):
      - causal + evidence_rank: rotate causal cycle so rank[0] is first
      - reverse: fixed PD→ME→DE (ignore rank)
      - random: seeded shuffle of {DE,ME,PD} (ignore rank)
      - status_prior: legacy Prior(status) rotate (causal only)
    """
    # Lazy imports: diagnosis_agent owns legacy Prior(status) helpers.
    from ..agents.diagnosis_agent import build_probe_order, get_candidate_agents

    if omega_source == "status_prior":
        return build_probe_order(
            gurobi_status,
            probe_order,
            probe_seed=probe_seed,
        )

    # evidence_rank (default)
    if probe_order == "reverse":
        return list(reversed(LAYERS))

    if probe_order == "random":
        omega = list(LAYERS)
        rng = random.Random(probe_seed) if probe_seed is not None else random.Random()
        rng.shuffle(omega)
        return omega

    # causal: rotate so tip = rank[0] (fallback: status prior tip)
    tip = None
    repaired = repair_rank(rank)
    if repaired:
        tip = repaired[0]
    if tip not in LAYERS:
        tip = get_candidate_agents(gurobi_status)[0]
    omega = list(LAYERS)
    i = omega.index(tip)
    return omega[i:] + omega[:i]


def rank_layers(state: dict, *, method: str = "llm_rank") -> RankResult:
    """Produce a best-first layer ranking from the failure blackboard."""
    method = (method or "llm_rank").strip().lower()
    if method == "heuristic":
        return _heuristic_rank(state)
    if method == "hybrid":
        # Evidence-informed LLM ranking over the shared blackboard (no plant-
        # specific heuristic bypass); falls back to generic _heuristic_rank
        # only if the LLM or structured parser fails.
        return _llm_rank(state, method_label="hybrid")
    return _llm_rank(state, method_label="llm_rank")


def _heuristic_rank(state: dict) -> RankResult:
    """Cheap generic feature scores; ties broken by causal order. No LLM tokens."""
    from ..agents.diagnosis_agent import get_candidate_agents

    scores = {layer: 0.0 for layer in LAYERS}
    gurobi_status = (state.get("gurobi_status") or "").strip().upper()
    stack = (state.get("stack_trace") or "") + "\n" + (state.get("error_info") or "")
    stack_l = stack.lower()

    # Status prior: tip gets +3, second +2, third +1.
    prior = get_candidate_agents(gurobi_status)
    for i, layer in enumerate(prior):
        scores[layer] = scores.get(layer, 0.0) + max(0.0, 3.0 - i)

    # Generic traceback / error surface mentions
    mention_map = {
        "python_developer": (
            "traceback", "syntaxerror", "nameerror", "typeerror", "keyerror",
            "attributeerror", "python_developer", "pywraplp", "ortools", "gurobipy", "line ",
        ),
        "model_expert": (
            "model_expert", "constraint", "infeasible", "unbounded",
            "objective", "formulation", "variable",
        ),
        "data_engineer": (
            "data_engineer", "data_access", "sample.json", "keyerror",
            "missing key", "parameter",
        ),
    }
    for layer, keys in mention_map.items():
        for key in keys:
            if key in stack_l:
                scores[layer] += 1.0

    # Empty / missing stage outputs
    if not state.get("python_code"):
        scores["python_developer"] += 2.0
    if not state.get("model_expert_output"):
        scores["model_expert"] += 2.0
    if not state.get("data_engineer_output") and not state.get("data_access_guide"):
        scores["data_engineer"] += 2.0

    # Stable sort: higher score first; ties → causal order
    causal_index = {layer: i for i, layer in enumerate(LAYERS)}
    ranked = sorted(
        LAYERS,
        key=lambda layer: (-scores[layer], causal_index[layer]),
    )
    rationale = (
        "heuristic scores="
        + json.dumps({k: round(v, 2) for k, v in scores.items()}, ensure_ascii=False)
    )
    return RankResult(
        rank=list(ranked),
        method="heuristic",
        rationale=rationale,
        raw={"scores": scores, "prior": prior},
    )


def _llm_rank(state: dict, *, method_label: str = "llm_rank") -> RankResult:
    """One LLM call → ordered list only (exact same evidence budget as baselines)."""
    start = time.time()
    tokens = 0
    # Lazy import to avoid circular imports at module load.
    from ..agents.diagnosis_agent import (
        _build_diagnosis_context,
        _evidence_format_kwargs,
    )

    context = _build_diagnosis_context(state)
    gurobi_status = state.get("gurobi_status", "")
    candidate_agents = list(LAYERS)

    task = LAYER_RANK_PROMPT.format(
        **_evidence_format_kwargs(state, context, gurobi_status, candidate_agents)
    )

    provider = state.get("provider") or DEFAULT_PROVIDER
    model = state.get("model") or DEFAULT_MODEL
    llm = get_llm(provider=provider, model=model, temperature=0)
    prompt = get_diagnosis_prompt()
    chain = prompt | llm.with_structured_output(LayerRankOutput, method="json_mode")

    raw: dict[str, Any] = {}
    try:
        with get_openai_callback() as cb:
            out: LayerRankOutput = invoke_structured(chain, {
                "role": DIAGNOSIS_ROLE,
                "task": task,
            }, node="rank")
        tokens = int(cb.total_tokens or 0)
        raw = out.model_dump() if hasattr(out, "model_dump") else dict(out)
        # Ignore any probability / confidence fields if present in raw dump.
        raw.pop("confidence", None)
        raw.pop("probability", None)
        raw.pop("probabilities", None)
        rank = repair_rank(getattr(out, "rank", None))
        rationale = (getattr(out, "rationale", None) or "").strip() or "llm_rank"
    except Exception as exc:
        logger.error("rank_layers(llm_rank) failed: %s; falling back to heuristic", exc)
        fallback = _heuristic_rank(state)
        fallback.method = method_label
        fallback.rationale = f"llm_rank failed ({exc}); {fallback.rationale}"
        fallback.raw = {**fallback.raw, "error": str(exc)}
        fallback.tokens = tokens
        fallback.duration_s = time.time() - start
        return fallback

    return RankResult(
        rank=rank,
        method=method_label,
        rationale=rationale,
        raw=raw,
        tokens=tokens,
        duration_s=time.time() - start,
    )
