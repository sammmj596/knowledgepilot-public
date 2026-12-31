"""Offline checks for the reranker and planner switches (stand-in reranker, no OpenSearch, no network):
    cd backend && SQS_QUEUE_URL=x OPENAI_API_KEY=x python -m unittest tests.test_rerank_switch -v
"""
from __future__ import annotations

import unittest
from unittest import mock

from langchain_core.documents import Document

from app import graph, reranker, vector_store


def docs(n):
    return [Document(page_content=f"passage {i}", metadata={"owner_id": "u"}) for i in range(n)]


class RerankTests(unittest.TestCase):
    def test_off_by_default(self) -> None:
        from app import config
        self.assertFalse(config.RERANK_ENABLED)
        self.assertFalse(config.SKIP_PLANNER)

    def test_off_returns_search_order_without_loading_model(self) -> None:
        with mock.patch.object(vector_store, "RERANK_ENABLED", False), \
                mock.patch.object(vector_store, "_hybrid_pool", return_value=docs(4)) as pool, \
                mock.patch.object(reranker, "order", side_effect=AssertionError("must not run")):
            self.assertEqual(len(vector_store.hybrid_search("q", k=4, owner_id="u")), 4)
            pool.assert_called_once_with("q", 4, None, owner_id="u")

    def test_on_fetches_pool_and_keeps_best_four(self) -> None:
        with mock.patch.object(vector_store, "RERANK_ENABLED", True), \
                mock.patch.object(vector_store, "RERANK_POOL", 20), \
                mock.patch.object(vector_store, "_hybrid_pool", return_value=docs(20)) as pool, \
                mock.patch.object(reranker, "order", return_value=[7, 3, 19, 0] + list(range(1, 3))):
            got = vector_store.hybrid_search("q", k=4, owner_id="u")
            pool.assert_called_once_with("q", 20, None, owner_id="u")
            self.assertEqual([d.page_content for d in got], ["passage 7", "passage 3", "passage 19", "passage 0"])

    def test_failure_falls_back_to_search_order(self) -> None:
        with mock.patch.object(vector_store, "RERANK_ENABLED", True), \
                mock.patch.object(vector_store, "_hybrid_pool", return_value=docs(20)), \
                mock.patch.object(reranker, "order", side_effect=RuntimeError("no torch")):
            got = vector_store.hybrid_search("q", k=4, owner_id="u")
            self.assertEqual([d.page_content for d in got], [f"passage {i}" for i in range(4)])

    def test_explicit_pool_call_is_not_reranked_again(self) -> None:
        with mock.patch.object(vector_store, "RERANK_ENABLED", True), \
                mock.patch.object(vector_store, "_hybrid_pool", return_value=docs(20)), \
                mock.patch.object(reranker, "order", side_effect=AssertionError("must not run")):
            self.assertEqual(len(vector_store.hybrid_search("q", k=20, owner_id="u")), 20)

    def test_tie_rule_keeps_original_order(self) -> None:
        with mock.patch.object(reranker, "scores", return_value=[0.5, 0.9, 0.5]):
            self.assertEqual(reranker.order("q", ["a", "b", "c"]), [1, 0, 2])


class PlannerSwitchTests(unittest.TestCase):
    def test_skip_returns_simple_without_model_call(self) -> None:
        state = {"messages": [("user", "Compare A in paper X with B in paper Y and explain why.")]}
        with mock.patch.object(graph, "SKIP_PLANNER", True), \
                mock.patch.object(graph, "_last_user_text", return_value="Compare A and B and explain."), \
                mock.patch.object(graph, "_llm", side_effect=AssertionError("planner must not call the model")):
            self.assertEqual(graph.plan(state), {"is_complex": False, "plan": "", "sub_questions": []})


if __name__ == "__main__":
    unittest.main()
