"""Tests for plant-agnostic symptom-scoped clear / reopen policy."""

from fsm_stackelberg.game.clear_policy import (
    REGIME_CRASH,
    REGIME_INFEASIBLE,
    REGIME_SOLVED,
    REGIME_SUBOPTIMAL,
    failure_regime,
    is_regime_progression,
    reopen_symptom_scoped_deflects,
    symptom_fingerprint,
)
from fsm_stackelberg.agents.diagnosis_agent import _stackelberg_diagnosis
from fsm_stackelberg.game.verified import make_refutation_entry


def _state(**kwargs):
    base = {
        "error_category": "execution",
        "gurobi_status": "",
        "error_info": '{"error_type": "KeyError", "error_message": "vessel_calls"}',
        "model_expert_output": {
            "constraints": [
                {
                    "name": "Sea_Repositioning_Zero_Limit",
                    "expression": "(= y_in 0)",
                }
            ]
        },
        "python_code": "model = gp.Model('x')\n",
    }
    base.update(kwargs)
    return base


def test_symptom_fingerprint_changes_with_status():
    s1 = _state(
        error_category="execution",
        gurobi_status="",
        error_info='{"error_type": "KeyError"}',
    )
    s2 = _state(
        error_category="optimization",
        gurobi_status="INFEASIBLE",
        error_info='{"error_type": "OptimizationError"}',
    )
    assert symptom_fingerprint(s1) != symptom_fingerprint(s2)


def test_same_symptom_does_not_reopen_deflected_layer():
    """Deflect under KeyError stays cleared while symptom fingerprint is unchanged."""
    state = _state()
    fp = symptom_fingerprint(state)
    log = [
        make_refutation_entry(
            layer="model_expert",
            action="deflect",
            error_resolved=False,
            re_solve_strict_success=False,
            retry_index=1,
            symptom_fingerprint=fp,
        )
    ]
    cleared = reopen_symptom_scoped_deflects(["model_expert"], log, state)
    assert cleared == ["model_expert"]


def test_symptom_change_reopens_deflect_but_keeps_overturned_comply():
    """KeyError deflect → PD fix → INFEASIBLE: reopen deflected layer, keep comply clear."""
    keyerror_state = _state()
    fp_key = symptom_fingerprint(keyerror_state)
    log = [
        make_refutation_entry(
            layer="model_expert",
            action="deflect",
            error_resolved=False,
            re_solve_strict_success=False,
            retry_index=1,
            symptom_fingerprint=fp_key,
        ),
        make_refutation_entry(
            layer="python_developer",
            action="comply",
            error_resolved=True,
            re_solve_strict_success=False,
            retry_index=2,
            overturn=True,
            symptom_fingerprint=symptom_fingerprint(
                _state(
                    error_category="optimization",
                    gurobi_status="INFEASIBLE",
                    error_info='{"error_type": "OptimizationError"}',
                )
            ),
        ),
    ]
    infeas_state = _state(
        error_category="optimization",
        gurobi_status="INFEASIBLE",
        error_info='{"error_type": "OptimizationError", "error_message": "INFEASIBLE"}',
    )
    cleared = reopen_symptom_scoped_deflects(
        ["model_expert", "python_developer"], log, infeas_state
    )
    assert "model_expert" not in cleared
    assert "python_developer" in cleared  # comply overturn stays cleared


def test_reopen_is_plant_agnostic_across_all_layers():
    """Deflected data_engineer also reopens when failure surface changes."""
    key_fp = symptom_fingerprint(_state())
    log = [
        make_refutation_entry(
            layer="data_engineer",
            action="deflect",
            error_resolved=False,
            re_solve_strict_success=False,
            retry_index=1,
            symptom_fingerprint=key_fp,
        )
    ]
    opt_gap_state = _state(
        error_category="optimization",
        gurobi_status="OPTIMAL",
        error_info='{"error_type": "GapError"}',
        model_expert_output={"constraints": [{"name": "balance"}]},
        python_code="model.optimize()",
    )
    cleared = reopen_symptom_scoped_deflects(["data_engineer"], log, opt_gap_state)
    assert cleared == []


def test_failure_regime_ordering():
    assert failure_regime({"error_category": "execution", "gurobi_status": ""}) == (
        REGIME_CRASH,
        "CRASH",
    )
    assert failure_regime({"error_category": "optimization", "gurobi_status": "INFEASIBLE"}) == (
        REGIME_INFEASIBLE,
        "INFEASIBLE",
    )
    assert failure_regime({"error_category": "optimization", "gurobi_status": "OPTIMAL"}) == (
        REGIME_SUBOPTIMAL,
        "SUBOPTIMAL",
    )
    assert failure_regime(
        {"execution_result": {"diagnosis_required": False}, "gurobi_status": "OPTIMAL"}
    ) == (REGIME_SOLVED, "SOLVED")


def test_is_regime_progression_monotone_high_water_mark():
    infeas = {"error_category": "optimization", "gurobi_status": "INFEASIBLE"}
    subopt = {"error_category": "optimization", "gurobi_status": "OPTIMAL"}
    crash = {"error_category": "execution", "gurobi_status": ""}

    assert is_regime_progression(REGIME_CRASH, infeas) == (True, REGIME_INFEASIBLE, "INFEASIBLE")
    assert is_regime_progression(REGIME_INFEASIBLE, subopt) == (
        True,
        REGIME_SUBOPTIMAL,
        "SUBOPTIMAL",
    )
    assert is_regime_progression(REGIME_INFEASIBLE, infeas) == (
        False,
        REGIME_INFEASIBLE,
        "INFEASIBLE",
    )
    assert is_regime_progression(REGIME_INFEASIBLE, crash) == (False, REGIME_CRASH, "CRASH")
    assert is_regime_progression(REGIME_SUBOPTIMAL, subopt) == (
        False,
        REGIME_SUBOPTIMAL,
        "SUBOPTIMAL",
    )


def test_stackelberg_regime_progression_crash_to_infeasible_reranks():
    """CRASH -> PD comply -> INFEASIBLE must advance regime & re-rank to ME (not DE)."""
    state = {
        "probe_order": "causal",
        "omega_source": "evidence_rank",
        "rank_method": "heuristic",
        "current_round": 2,
        "retry_count": 1,
        "error_category": "optimization",
        "gurobi_status": "INFEASIBLE",
        "error_info": "Solver returned INFEASIBLE",
        "error_agent": "python_developer",
        "error_resolved": True,
        "probe_queue": ["python_developer", "data_engineer", "model_expert"],
        "cleared_layers": [],
        "refutation_log": [],
        "inspection_policy": {
            "omega": ["python_developer", "data_engineer", "model_expert"],
            "regime_level": REGIME_CRASH,
            "regime_label": "CRASH",
            "highest_regime_level": REGIME_CRASH,
            "regime_transitions": [],
        },
    }
    agent, conf, _, _, policy, queue, cleared, log = _stackelberg_diagnosis(
        state, "optimization", "INFEASIBLE", "Solver returned INFEASIBLE"
    )
    assert agent == "model_expert"
    assert queue[0] == "model_expert"
    assert cleared == []
    assert policy["highest_regime_level"] == REGIME_INFEASIBLE
    assert log[-1]["overturn"] is False
    assert log[-1]["regime_advanced"] is True


def test_stackelberg_regime_progression_infeasible_to_suboptimal_resets_clears():
    """INFEASIBLE -> ME comply -> OPTIMAL(suboptimal) advances high-water mark to 2."""
    state = {
        "probe_order": "causal",
        "omega_source": "evidence_rank",
        "rank_method": "heuristic",
        "current_round": 2,
        "retry_count": 1,
        "error_category": "optimization",
        "gurobi_status": "OPTIMAL",
        "error_info": "OPTIMAL but gap=7.53%",
        "error_agent": "model_expert",
        "error_resolved": True,
        "probe_queue": ["model_expert", "python_developer", "data_engineer"],
        "cleared_layers": [],
        "refutation_log": [],
        "inspection_policy": {
            "omega": ["model_expert", "python_developer", "data_engineer"],
            "regime_level": REGIME_INFEASIBLE,
            "regime_label": "INFEASIBLE",
            "highest_regime_level": REGIME_INFEASIBLE,
            "regime_transitions": [],
        },
    }
    agent, _, _, _, policy, queue, cleared, log = _stackelberg_diagnosis(
        state, "optimization", "OPTIMAL", "OPTIMAL but gap=7.53%"
    )
    assert policy["highest_regime_level"] == REGIME_SUBOPTIMAL
    assert cleared == []
    assert log[-1]["overturn"] is False
    assert log[-1]["regime_advanced"] is True
    assert agent == queue[0]


def test_stackelberg_same_or_regressed_regime_does_not_loop():
    """Once at SUBOPTIMAL (2), another SUBOPTIMAL overturns and permanently clears."""
    state = {
        "probe_order": "causal",
        "omega_source": "evidence_rank",
        "rank_method": "heuristic",
        "current_round": 3,
        "retry_count": 2,
        "error_category": "optimization",
        "gurobi_status": "OPTIMAL",
        "error_info": "OPTIMAL but gap=5.0%",
        "error_agent": "model_expert",
        "error_resolved": True,
        "probe_queue": ["model_expert", "python_developer", "data_engineer"],
        "cleared_layers": [],
        "refutation_log": [],
        "inspection_policy": {
            "omega": ["model_expert", "python_developer", "data_engineer"],
            "regime_level": REGIME_SUBOPTIMAL,
            "regime_label": "SUBOPTIMAL",
            "highest_regime_level": REGIME_SUBOPTIMAL,
            "regime_transitions": [],
        },
    }
    agent, _, _, _, policy, queue, cleared, log = _stackelberg_diagnosis(
        state, "optimization", "OPTIMAL", "OPTIMAL but gap=5.0%"
    )
    assert "model_expert" in cleared
    assert log[-1]["overturn"] is True
    assert agent == "python_developer"


def test_stackelberg_reverse_ablation_keeps_fixed_order_on_regime_advance():
    """Reverse ablation arm must stay pure and never re-rank on regime progression."""
    state = {
        "probe_order": "reverse",
        "omega_source": "evidence_rank",
        "rank_method": "heuristic",
        "current_round": 2,
        "retry_count": 1,
        "error_category": "optimization",
        "gurobi_status": "INFEASIBLE",
        "error_info": "Solver returned INFEASIBLE",
        "error_agent": "python_developer",
        "error_resolved": True,
        "probe_queue": ["python_developer", "model_expert", "data_engineer"],
        "cleared_layers": [],
        "refutation_log": [],
        "inspection_policy": {
            "omega": ["python_developer", "model_expert", "data_engineer"],
            "regime_level": REGIME_CRASH,
            "regime_label": "CRASH",
            "highest_regime_level": REGIME_CRASH,
            "regime_transitions": [],
        },
    }
    agent, _, _, metrics, policy, queue, cleared, log = _stackelberg_diagnosis(
        state, "optimization", "INFEASIBLE", "Solver returned INFEASIBLE"
    )
    assert metrics["total_tokens"] == 0
    assert queue == ["python_developer", "model_expert", "data_engineer"]
    assert agent == "model_expert"
    assert "python_developer" in cleared


def test_me_backward_prompt_renders_braces_in_domain_knowledge():
    from fsm_stackelberg.prompts import MODEL_EXPERT_BACKWARD_STEP

    rendered = (
        MODEL_EXPERT_BACKWARD_STEP
        .replace("{{", "{")
        .replace("}}", "}")
        .replace("{problem_description}", "desc")
        .replace("{domain_knowledge}", "dict_lit = {'a': 1}\ny_out >= D_ext_eff * V")
        .replace("{data_engineer_output}", "{}")
        .replace("{error_info}", "INFEASIBLE")
        .replace("{previous_output}", "{}")
    )
    assert "y_out >= D_ext_eff * V" in rendered
    assert "dict_lit = {'a': 1}" in rendered
    assert "{domain_knowledge}" not in rendered
