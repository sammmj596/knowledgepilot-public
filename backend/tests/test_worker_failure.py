"""Checks the worker marks a job failed only on the final delivery attempt.

SQS, MySQL, and the ingest pipeline are replaced with fakes, so this runs offline:
    cd backend && SQS_QUEUE_URL=x OPENAI_API_KEY=x .venv/bin/python -m unittest tests.test_worker_failure -v
"""
from __future__ import annotations

import json
import unittest
from unittest import mock

import worker


def make_message(job_id: str = "job-1", receive_count: int | None = None) -> dict:
    message = {"Body": json.dumps({"job_id": job_id}), "ReceiptHandle": "handle"}
    if receive_count is not None:
        message["Attributes"] = {"ApproximateReceiveCount": str(receive_count)}
    return message


class MarkFailedTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(worker, "mark_ingestion_job_failed")
        self.update = patcher.start()
        self.addCleanup(patcher.stop)
        self.error = RuntimeError("no text extracted from PDF")

    def test_marks_failed_on_final_attempt(self) -> None:
        worker.mark_failed_if_last_attempt(
            make_message(receive_count=worker.MAX_RECEIVES), self.error
        )
        self.update.assert_called_once_with(
            "job-1", str(self.error)
        )

    def test_earlier_attempts_leave_job_alone(self) -> None:
        for count in range(1, worker.MAX_RECEIVES):
            worker.mark_failed_if_last_attempt(make_message(receive_count=count), self.error)
        self.update.assert_not_called()

    def test_missing_attribute_is_treated_as_first_attempt(self) -> None:
        worker.mark_failed_if_last_attempt(make_message(), self.error)
        self.update.assert_not_called()

    def test_malformed_body_is_logged_not_raised(self) -> None:
        message = {"Body": "not json", "ReceiptHandle": "h",
                   "Attributes": {"ApproximateReceiveCount": str(worker.MAX_RECEIVES)}}
        with self.assertLogs(worker.logger, level="ERROR"):
            worker.mark_failed_if_last_attempt(message, self.error)
        self.update.assert_not_called()


class WorkerLoopTests(unittest.TestCase):
    def run_delivery(self, *, ingest_error=None, ack_error=None):
        message = make_message(receive_count=worker.MAX_RECEIVES)

        def receive(**kwargs):
            worker._shutdown = True
            return {"Messages": [message]}

        with mock.patch.object(worker, "_shutdown", False), \
             mock.patch.object(worker.sqs, "receive_message", side_effect=receive), \
             mock.patch.object(worker, "process_message", side_effect=ingest_error), \
             mock.patch.object(worker.sqs, "delete_message", side_effect=ack_error) as delete, \
             mock.patch.object(worker, "mark_failed_if_last_attempt") as mark:
            worker.main()
        return message, delete, mark

    def test_ack_failure_does_not_mark_completed_ingestion_failed(self):
        with self.assertLogs(worker.logger, level="ERROR"):
            _, delete, mark = self.run_delivery(ack_error=RuntimeError("ack failed"))
        delete.assert_called_once()
        mark.assert_not_called()

    def test_ingestion_failure_is_marked_and_not_acknowledged(self):
        error = RuntimeError("ingest failed")
        message, delete, mark = self.run_delivery(ingest_error=error)
        delete.assert_not_called()
        mark.assert_called_once_with(message, error)

    def test_successful_ingestion_is_acknowledged(self):
        _, delete, mark = self.run_delivery()
        delete.assert_called_once()
        mark.assert_not_called()


if __name__ == "__main__":
    unittest.main()
