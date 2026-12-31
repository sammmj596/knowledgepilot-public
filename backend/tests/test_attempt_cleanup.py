"""Checks that a re-indexed job removes chunks from earlier attempts, within one owner's data.

Stores and jobs are faked, so this runs offline:
    cd backend && SQS_QUEUE_URL=x OPENAI_API_KEY=x python -m unittest tests.test_attempt_cleanup -v
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

from app import ingestion
from app.auth import owner_filter

JOB = {
    "id": "job-1",
    "owner_id": "user-a",
    "status": "uploaded",
    "file_path": "job-1/doc.txt",
    "source": "doc.txt",
    "metadata": {"filename": "doc.txt", "source": "doc.txt", "owner_id": "user-a"},
}


class DeleteQueryTests(unittest.TestCase):
    def test_delete_is_owner_scoped_and_excludes_current_attempt(self) -> None:
        client = mock.MagicMock()
        client.delete_by_query.return_value = {"deleted": 3}
        store = mock.MagicMock(client=client, index_name="production_rag_docs")

        with mock.patch.object(ingestion, "get_vector_store", return_value=store):
            deleted = ingestion.delete_other_attempts("job-1", "user-a", "attempt-new")

        self.assertEqual(deleted, 3)
        bool_query = client.delete_by_query.call_args.kwargs["body"]["query"]["bool"]
        self.assertIn(owner_filter("user-a"), bool_query["filter"])
        self.assertIn({"match_phrase": {"metadata.job_id": "job-1"}}, bool_query["must"])
        self.assertIn({"match_phrase": {"metadata.attempt_id": "attempt-new"}}, bool_query["must_not"])


class IngestOrderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.calls: list[str] = []
        self.ingest_meta: dict = {}
        self.fail_ingest = False

        def fake_ingest(text, metadata=None):
            self.calls.append("ingest")
            self.ingest_meta = dict(metadata or {})
            if self.fail_ingest:
                raise RuntimeError("write failed")
            return 2

        def recorder(name):
            def fake(*args, **kwargs):
                self.calls.append(name)
                return 0
            return fake

        patches = [
            mock.patch.object(ingestion, "get_ingestion_job", return_value=dict(JOB)),
            mock.patch.object(ingestion, "download_bytes", return_value=b"data"),
            mock.patch.object(ingestion, "extract_document",
                              return_value=SimpleNamespace(text="hello", warnings=[])),
            mock.patch.object(ingestion, "update_ingestion_job",
                              side_effect=lambda job_id, **f: {"id": job_id, **f}),
            mock.patch.object(ingestion, "ingest_text", side_effect=fake_ingest),
            mock.patch.object(ingestion, "refresh_documents", side_effect=recorder("refresh")),
            mock.patch.object(ingestion, "delete_other_attempts", side_effect=recorder("delete")),
            mock.patch("app.semantic_cache.clear_cache", side_effect=recorder("answer_cache")),
            mock.patch("app.retrieval_cache.clear_retrieval_cache", side_effect=recorder("retrieval_cache")),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.delete_mock = ingestion.delete_other_attempts

    def test_cleanup_runs_after_write_with_the_same_attempt_id(self) -> None:
        result = ingestion.run_vector_ingest("job-1")

        self.assertEqual(
            self.calls,
            ["ingest", "refresh", "delete", "refresh", "answer_cache", "retrieval_cache"],
        )
        attempt_id = self.ingest_meta["attempt_id"]
        self.assertTrue(attempt_id)
        self.delete_mock.assert_called_once_with("job-1", "user-a", attempt_id)
        self.assertEqual(result["status"], "chunked")

    def test_each_run_gets_a_new_attempt_id(self) -> None:
        ingestion.run_vector_ingest("job-1")
        first = self.ingest_meta["attempt_id"]
        ingestion.run_vector_ingest("job-1")
        self.assertNotEqual(first, self.ingest_meta["attempt_id"])

    def test_failed_write_keeps_old_chunks(self) -> None:
        self.fail_ingest = True
        with self.assertRaises(RuntimeError):
            ingestion.run_vector_ingest("job-1")
        self.assertNotIn("delete", self.calls)


if __name__ == "__main__":
    unittest.main()
