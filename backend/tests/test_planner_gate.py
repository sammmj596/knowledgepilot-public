"""Offline checks for the planner gate (no model, no network):
    cd backend && SQS_QUEUE_URL=x OPENAI_API_KEY=x python -m unittest tests.test_planner_gate -v
"""
from __future__ import annotations

import hashlib
import importlib.util
import unittest
from pathlib import Path
from unittest import mock

from langchain_core.messages import AIMessage, HumanMessage

from app import graph, planner_gate

FROZEN_RULE = Path(__file__).resolve().parents[1] / "evaluation/openrag/experiments/20261127-free-followups-v1/planner-rule/rule.py"
FROZEN_SHA = "23db621f5225e038da98a79f228ff4ad91e3e49415222318e7c09db4f448140a"

SINGLE = [
    "What is the main contribution of the paper?",
    "How does the proposed method handle long documents?",
    "Which dataset was used for the experiments in section 4?",
    "What learning rate was used when training the model, and why was it chosen?".replace(", and why was it chosen", ""),
]
MULTI = [
    "Compare the accuracy of method A and method B.",
    "What is the difference between BM25 and dense retrieval?",
    "How does X differ from Y in terms of memory use?",
    "What is the dataset, and what metric does it use?",
    "What is the first result? What is the second result?",
]


class GateRuleTests(unittest.TestCase):
    def test_single_fact_questions_get_one_search(self) -> None:
        for question in SINGLE:
            self.assertEqual(planner_gate.should_plan(question), [], question)

    def test_clearly_multi_part_questions_reach_the_planner(self) -> None:
        for question in MULTI:
            self.assertTrue(planner_gate.should_plan(question), question)

    def test_patterns_are_the_frozen_original(self) -> None:
        if not FROZEN_RULE.exists():                       # the experiment folders are not in git
            self.skipTest("frozen rule file not present")
        self.assertEqual(hashlib.sha256(FROZEN_RULE.read_bytes()).hexdigest(), FROZEN_SHA)
        spec = importlib.util.spec_from_file_location("frozen_rule", FROZEN_RULE)
        frozen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(frozen)
        self.assertEqual(planner_gate.PATTERNS, frozen.PATTERNS)
        for question in SINGLE + MULTI:
            self.assertEqual(planner_gate.should_plan(question), frozen.should_plan(question))


class _Recorder:
    """Stands in for the model and counts planner calls."""
    calls = 0

    def bind(self, **kwargs):
        return self

    def invoke(self, messages):
        _Recorder.calls += 1
        return AIMessage(content='{"complexity": "complex", "plan": "split", "sub_questions": ["a?", "b?"]}')


class PlanNodeTests(unittest.TestCase):
    def setUp(self) -> None:
        _Recorder.calls = 0

    def run_plan(self, question: str, gate: str, skip: bool = False) -> dict:
        with mock.patch.object(graph, "PLANNER_GATE", gate), mock.patch.object(graph, "SKIP_PLANNER", skip), \
                mock.patch.object(graph, "_llm", return_value=_Recorder()):
            return graph.plan({"messages": [HumanMessage(content=question)]})

    def test_default_gate_is_on(self) -> None:
        from app import config
        self.assertEqual(config.PLANNER_GATE, "rule")

    def test_rule_gate_skips_the_model_for_a_single_question(self) -> None:
        result = self.run_plan(SINGLE[0], "rule")
        self.assertEqual(result, {"is_complex": False, "plan": "", "sub_questions": []})
        self.assertEqual(_Recorder.calls, 0)

    def test_rule_gate_lets_a_comparison_through_to_the_planner(self) -> None:
        result = self.run_plan(MULTI[0], "rule")
        self.assertTrue(result["is_complex"])
        self.assertEqual(result["sub_questions"], ["a?", "b?"])
        self.assertEqual(_Recorder.calls, 1)

    def test_gate_off_runs_the_planner_on_every_question(self) -> None:
        result = self.run_plan(SINGLE[0], "off")
        self.assertTrue(result["is_complex"])
        self.assertEqual(_Recorder.calls, 1)

    def test_skip_planner_still_wins_over_everything(self) -> None:
        result = self.run_plan(MULTI[0], "off", skip=True)
        self.assertFalse(result["is_complex"])
        self.assertEqual(_Recorder.calls, 0)

    def test_empty_question_never_calls_the_model(self) -> None:
        self.assertFalse(self.run_plan("   ", "off")["is_complex"])
        self.assertEqual(_Recorder.calls, 0)


if __name__ == "__main__":
    unittest.main()
