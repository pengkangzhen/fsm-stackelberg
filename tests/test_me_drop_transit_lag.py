"""Unit tests for the me_drop_transit_lag subtle ME indexing plant."""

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
                    symbol="x[w,i,j,m,t]",
                    indices=["w", "i", "j", "m", "t"],
                    shape=["scenarios", "nodes", "nodes", "modes", "periods"],
                    type="Continuous",
                    description="Inland flow",
                )
            ],
            objective_function=ObjectiveFunction(
                direction="minimize",
                expression="(sum w x[w,i,j,m,t])",
                description="Total cost",
            ),
            constraints=constraints,
        ),
        assumptions_made=["Inflows arrive at lagged period t - tau[i,n,k]."],
        ambiguous_points=[],
    )


class TestMeDropTransitLag(unittest.TestCase):
    def test_replaces_sexpr_and_infix_lags_but_keeps_window_and_t_minus_1(self):
        me = _sample_me(
            [
                Constraint(
                    name="Hub_Inventory_Balance",
                    expression=(
                        "(= I[w,h,t] (+ I[w,h,(- t 1)] "
                        "(sum (i,h,k) (in (- t tau[i,h,k]) T) x[w,i,h,k,(- t tau[i,h,k])]) "
                        "(- (sum (h,j,k) (<= (+ t tau[h,j,k]) H) x[w,h,j,k,t]))))"
                    ),
                    description="Hub balance with lagged arrivals at t - tau[i,h,k]",
                ),
                Constraint(
                    name="Dry_Inventory_Balance",
                    expression="(= I[w,d,t] (+ I[w,d,t-1] (sum (i,d,k) x[w,i,d,k,t - transit_time[i,d,k]])))",
                    description="Dry port balance",
                ),
                Constraint(
                    name="Rail_Capacity_Link",
                    expression="(forall (i,j) (<= (+ t tau[i,j,rail]) H) (<= x[w,i,j,rail,t] (* cap z[i,j,t])))",
                    description="Keep departure window untouched",
                ),
            ]
        )
        state = {
            "model_expert_output": me,
            "loaded_knowledge": "stage2_inland: t - tau",
        }
        out = apply_plant(state, "me_drop_transit_lag")
        self.assertEqual(out["true_root_cause"], "model_expert")
        self.assertEqual(out["fault_plant_id"], "me_drop_transit_lag")
        self.assertEqual(out["loaded_knowledge"], "")

        cs = {c.name: c for c in out["model_expert_output"].model_components.constraints}
        hub_expr = cs["Hub_Inventory_Balance"].expression
        self.assertIn("x[w,i,h,k,t]", hub_expr)
        self.assertIn("(- t 1)", hub_expr)
        self.assertIn("(+ t tau[h,j,k])", hub_expr)
        self.assertNotIn("(- t tau", hub_expr)
        self.assertIn("same-period", cs["Hub_Inventory_Balance"].description)

        dry_expr = cs["Dry_Inventory_Balance"].expression
        self.assertIn("x[w,i,d,k,t]", dry_expr)
        self.assertIn("t-1", dry_expr)

        # Non-balance constraint untouched
        self.assertIn("(+ t tau[i,j,rail])", cs["Rail_Capacity_Link"].expression)
        self.assertNotIn("t - tau", out["model_expert_output"].assumptions_made[0])

    def test_raises_when_no_lag_found(self):
        me = _sample_me(
            [
                Constraint(
                    name="Hub_Inventory_Balance",
                    expression="(= I[w,h,t] (+ I[w,h,(- t 1)] x[w,i,h,k,t]))",
                    description="Already instantaneous",
                )
            ]
        )
        with self.assertRaises(ValueError):
            apply_plant({"model_expert_output": me}, "me_drop_transit_lag")

    def test_registered_on_model_expert(self):
        spec = get_plant("me_drop_transit_lag")
        self.assertEqual(spec.true_root_cause, "model_expert")
        self.assertEqual(spec.target_layer, "model_expert")


if __name__ == "__main__":
    unittest.main()
