"""Checks the dead-letter sweep marks jobs failed without deleting messages.

SQS and the job table are replaced with fakes, so this runs offline:
    cd backend && SQS_QUEUE_URL=x OPENAI_API_KEY=x .venv/bin/python -m unittest tests.test_dlq_sweep -v
"""
from __future__ import annotations

import json
import unittest
from unittest import mock

import app.dlq_sweep as sweep


class FakeDLQ:
    """Hands out queued messages once each, like SQS does while they are invisible.

    It has no delete_message method, so any attempt to delete fails the test.
    """

    def __init__(self, bodies: list[str]) -> None:
        self._pending = [{"Body": body, "ReceiptHandle": str(i)} for i, body in enumerate(bodies)]

    def receive_message(self, *, MaxNumberOfMessages: int, **_kwargs) -> dict:
        batch = self._pending[:MaxNumberOfMessages]
        self._pending = self._pending[MaxNumberOfMessages:]
        return {"Messages": batch} if batch else {}


def body(job_id: str) -> str:
    return json.dumps({"job_id": job_id})


class SweepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.jobs: dict[str, dict] = {}
        self.updates: list[tuple[str, dict]] = []

        def fake_get(job_id):
            return self.jobs.get(job_id)

        def fake_update(job_id, error_message):
            job = self.jobs.get(job_id)
            if job is None or job["status"] in {"chunked", "failed"}:
                return False
            fields = {"status": "failed", "error_message": error_message}
            self.updates.append((job_id, fields))
            job.update(fields)
            return True

        for name, fake in (("get_ingestion_job", fake_get), ("mark_ingestion_job_failed", fake_update)):
            patcher = mock.patch.object(sweep, name, side_effect=fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_uploaded_job_is_marked_failed(self) -> None:
        self.jobs["job-1"] = {"id": "job-1", "status": "uploaded", "error_message": "no text extracted"}

        counts = sweep.sweep_dead_letters(FakeDLQ([body("job-1")]), "dlq-url")

        self.assertEqual(self.updates, [("job-1", {"status": "failed", "error_message": "no text extracted"})])
        self.assertEqual(counts, {"received": 1, "marked_failed": 1, "skipped": 0})

    def test_job_without_error_gets_default_reason(self) -> None:
        self.jobs["job-1"] = {"id": "job-1", "status": "chunking", "error_message": None}

        sweep.sweep_dead_letters(FakeDLQ([body("job-1")]), "dlq-url")

        self.assertEqual(self.updates[0][1]["error_message"], "Gave up after repeated attempts")

    def test_chunked_and_failed_jobs_are_left_alone(self) -> None:
        self.jobs["done"] = {"id": "done", "status": "chunked", "error_message": None}
        self.jobs["gone"] = {"id": "gone", "status": "failed", "error_message": "x"}

        counts = sweep.sweep_dead_letters(FakeDLQ([body("done"), body("gone")]), "dlq-url")

        self.assertEqual(self.updates, [])
        self.assertEqual(counts["skipped"], 2)

    def test_unknown_job_is_skipped(self) -> None:
        counts = sweep.sweep_dead_letters(FakeDLQ([body("missing")]), "dlq-url")

        self.assertEqual(self.updates, [])
        self.assertEqual(counts["skipped"], 1)

    def test_malformed_message_is_skipped_and_does_not_stop_the_sweep(self) -> None:
        self.jobs["job-2"] = {"id": "job-2", "status": "uploaded", "error_message": None}

        counts = sweep.sweep_dead_letters(FakeDLQ(["not json", body("job-2")]), "dlq-url")

        self.assertEqual([job_id for job_id, _ in self.updates], ["job-2"])
        self.assertEqual(counts["skipped"], 1)

    def test_more_messages_than_one_batch_are_all_processed(self) -> None:
        for i in range(12):
            self.jobs[f"job-{i}"] = {"id": f"job-{i}", "status": "uploaded", "error_message": None}
        bodies = [body(f"job-{i}") for i in range(12)]

        counts = sweep.sweep_dead_letters(FakeDLQ(bodies), "dlq-url")

        self.assertEqual(counts["marked_failed"], 12)
        self.assertEqual(len(self.updates), 12)

    def test_concurrent_completion_is_preserved_and_counted_as_skipped(self):
        self.jobs["job-1"] = {"id": "job-1", "status": "uploaded", "error_message": "old error"}

        def read_then_complete(job_id):
            snapshot = dict(self.jobs[job_id])
            self.jobs[job_id]["status"] = "chunked"
            return snapshot

        with mock.patch.object(sweep, "get_ingestion_job", side_effect=read_then_complete):
            counts = sweep.sweep_dead_letters(FakeDLQ([body("job-1")]), "dlq-url")

        self.assertEqual(self.jobs["job-1"]["status"], "chunked")
        self.assertEqual(self.updates, [])
        self.assertEqual(counts, {"received": 1, "marked_failed": 0, "skipped": 1})


if __name__ == "__main__":
    unittest.main()
