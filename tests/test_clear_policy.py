"""Tests for plant-agnostic symptom-scoped clear / reopen policy."""

from fsm_stackelberg.game.clear_policy import (
    reopen_symptom_scoped_deflects,
    symptom_fingerprint,
)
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
