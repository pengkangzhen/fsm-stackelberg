"""Unit tests for genuine LLM-driven ModelExpert backward repair (no plant auto-strip)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from fsm_stackelberg.agents.model_expert import model_expert_backward_step
from fsm_stackelberg.schemas import (
    BackwardStepOutput,
    Constraint,
    DecisionVariable,
    ModelComponents,
    ModelExpertOutput,
    ObjectiveFunction,
)


def _me_with_sea_limit() -> ModelExpertOutput:
    return ModelExpertOutput(
        knowledge_requests=[],
        model_components=ModelComponents(
            decision_variables=[
                DecisionVariable(
                    symbol="y_in",
                    indices=["h", "t"],
                    shape=["hubs", "periods"],
                    type="Continuous",
                    description="in",
                ),
            ],
            objective_function=ObjectiveFunction(
                direction="min",
                expression="(+ cost)",
                description="min cost",
            ),
            constraints=[
                Constraint(
                    name="Sea_Repositioning_Zero_Limit",
                    expression=(
                        "(forall h hubs (forall t periods "
                        "(and (= y_in[h,t] 0) (= y_out[h,t] 0))))"
                    ),
                    description=(
                        "Restrict stage-1 sea repositioning arrivals and "
                        "departures to zero for every hub and period."
                    ),
                ),
                Constraint(
                    name="hub_inventory_balance",
                    expression="(= I[h,t,k] I0)",
                    description="balance",
                ),
            ],
        ),
    )


class TestMEBackwardGenuineRepair(unittest.TestCase):
    @patch("fsm_stackelberg.agents.model_expert.get_openai_callback")
    @patch("fsm_stackelberg.agents.model_expert.get_llm")
    def test_comply_uses_llm_refined_result_without_regex_bypass(self, mock_get_llm, mock_cb):
        """ModelExpert backward_step must apply the LLM's own refined_result."""
        llm_refined = _me_with_sea_limit().model_dump()
        llm_refined["model_components"]["constraints"] = [
            {
                "name": "hub_inventory_balance",
                "expression": "(= I[h,t,k] I0)",
                "description": "kept balance only",
            }
        ]
        llm_out = BackwardStepOutput(
            is_caused_by_you=True,
            reason="Removed contradictory sea zero-limit constraint",
            refined_result=llm_refined,
        )

        chain = MagicMock()
        chain.invoke.return_value = llm_out
        llm = MagicMock()
        llm.with_structured_output.return_value = MagicMock()
        mock_get_llm.return_value = llm

        with patch(
            "fsm_stackelberg.agents.model_expert.ChatPromptTemplate"
        ) as mock_pt:
            mock_pt.from_messages.return_value = MagicMock(
                __or__=MagicMock(return_value=chain)
            )
            cb = MagicMock()
            cb.total_tokens = 10
            cb.prompt_tokens = 5
            cb.completion_tokens = 5
            mock_cb.return_value.__enter__.return_value = cb
            mock_cb.return_value.__exit__.return_value = False

            state = {
                "error_info": "INFEASIBLE",
                "gurobi_status": "INFEASIBLE",
                "problem_description": "tslp",
                "data_engineer_output": None,
                "model_expert_output": _me_with_sea_limit(),
                "output_history": [],
                "step_metrics": [],
                "node_metrics": {},
                "agent_metrics": {},
                "total_tokens": 0,
                "total_duration_s": 0.0,
                "current_round": 1,
                "provider": "DeepSeek",
                "model": "deepseek-flash",
            }
            out = model_expert_backward_step(state)

        self.assertTrue(out["error_resolved"])
        me = out["model_expert_output"]
        names = [c.name for c in me.model_components.constraints]
        self.assertEqual(names, ["hub_inventory_balance"])
        self.assertNotIn("minimal_strip", out["backward_reason"])

    @patch("fsm_stackelberg.agents.model_expert.get_openai_callback")
    @patch("fsm_stackelberg.agents.model_expert.get_llm")
    def test_comply_without_refined_result_fails_honestly(self, mock_get_llm, mock_cb):
        """Admitting fault without refined_result must NOT auto-strip in Python."""
        llm_out = BackwardStepOutput(
            is_caused_by_you=True,
            reason="I think it is my fault but gave no fix",
            refined_result=None,
        )
        chain = MagicMock()
        chain.invoke.return_value = llm_out
        llm = MagicMock()
        llm.with_structured_output.return_value = MagicMock()
        mock_get_llm.return_value = llm

        with patch(
            "fsm_stackelberg.agents.model_expert.ChatPromptTemplate"
        ) as mock_pt:
            mock_pt.from_messages.return_value = MagicMock(
                __or__=MagicMock(return_value=chain)
            )
            cb = MagicMock()
            cb.total_tokens = 10
            cb.prompt_tokens = 5
            cb.completion_tokens = 5
            mock_cb.return_value.__enter__.return_value = cb
            mock_cb.return_value.__exit__.return_value = False

            state = {
                "error_info": "INFEASIBLE",
                "gurobi_status": "INFEASIBLE",
                "problem_description": "tslp",
                "data_engineer_output": None,
                "model_expert_output": _me_with_sea_limit(),
                "output_history": [],
                "step_metrics": [],
                "node_metrics": {},
                "agent_metrics": {},
                "total_tokens": 0,
                "total_duration_s": 0.0,
                "current_round": 1,
                "provider": "DeepSeek",
                "model": "deepseek-flash",
            }
            out = model_expert_backward_step(state)

        self.assertFalse(out["error_resolved"])


if __name__ == "__main__":
    unittest.main()
