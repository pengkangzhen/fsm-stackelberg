"""Unit tests for the me_omit_terminal_floor subtle ME omission plant."""

from __future__ import annotations

import unittest

from fsm_stackelberg.injection.plants import apply_plant, get_plant
from fsm_stackelberg.schemas import (
    Constraint,
    DecisionVariable,
    ModelComponents,
    ModelExpertOutput,
    ObjectiveFunction,
)


def _sample_me(constraints):
    return ModelExpertOutput(
        knowledge_requests=[],
        model_components=ModelComponents(
            decision_variables=[
                DecisionVariable(
                    symbol="I[w,i,t]",
                    indices=["w", "i", "t"],
                    shape=["scenarios", "nodes", "periods"],
                    type="Continuous",
                    description="Inventory",
                )
            ],
            objective_function=ObjectiveFunction(
                direction="minimize",
                expression="(sum w I[w,i,t])",
                description="Total cost",
            ),
            constraints=constraints,
        ),
        assumptions_made=[],
        ambiguous_points=[],
    )


class TestMeOmitTerminalFloor(unittest.TestCase):
    def test_drops_terminal_floor_and_strips_recovery_context(self):
        me = _sample_me(
            [
                Constraint(
                    name="Inventory_Balance",
                    expression="(= I[w,i,t] (+ I[w,i,t-1] xi[i,t]))",
                    description="Flow conservation",
                ),
                Constraint(
                    name="Terminal_Safety_Inventory",
                    expression="(forall w Omega (forall i N (>= I[w,i,H] I_min[i])))",
                    description="End-of-horizon safety stock floor",
                ),
            ]
        )
        state = {
            "model_expert_output": me,
            "loaded_knowledge": "stage2_inventory: I[w,i,H] >= I_min[i]",
        }
        out = apply_plant(state, "me_omit_terminal_floor")
        self.assertEqual(out["true_root_cause"], "model_expert")
        self.assertEqual(out["fault_plant_id"], "me_omit_terminal_floor")
        self.assertTrue(out["fault_injected"])
        self.assertEqual(out["loaded_knowledge"], "")
        names = [c.name for c in out["model_expert_output"].model_components.constraints]
        self.assertEqual(names, ["Inventory_Balance"])

    def test_raises_when_no_terminal_floor_found(self):
        me = _sample_me(
            [
                Constraint(
                    name="Inventory_Balance",
                    expression="(= I[w,i,t] (+ I[w,i,t-1] xi[i,t]))",
                    description="Flow conservation",
                )
            ]
        )
        with self.assertRaises(ValueError):
            apply_plant({"model_expert_output": me}, "me_omit_terminal_floor")

    def test_plant_registered_on_model_expert(self):
        spec = get_plant("me_omit_terminal_floor")
        self.assertEqual(spec.true_root_cause, "model_expert")
        self.assertEqual(spec.target_layer, "model_expert")


if __name__ == "__main__":
    unittest.main()
