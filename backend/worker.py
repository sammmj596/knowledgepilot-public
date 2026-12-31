"""Standalone SQS worker: polls rag-ingestion-queue and runs vectorization jobs."""
from __future__ import annotations

import json
import logging
import os
import signal
import time

import boto3

from app.ingestion import run_vector_ingest
from app.ingestion_jobs import get_ingestion_job, mark_ingestion_job_failed
from app import tracing, evaluation_budget

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [worker] %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

QUEUE_URL = os.environ["SQS_QUEUE_URL"]
# Must match the queue's dead-letter maxReceiveCount (set in the SQS console).
MAX_RECEIVES = int(os.environ.get("INGEST_MAX_RECEIVES", "5"))
REGION = os.environ.get("SQS_REGION", "us-west-1")

sqs = boto3.client("sqs", region_name=REGION)

_shutdown = False


def _handle_signal(signum, frame):
    global _shutdown
    logger.info("Received signal %s, shutting down after current poll...", signum)
    _shutdown = True


signal.signal(signal.SIGTERM, _handle_signal)
signal.signal(signal.SIGINT, _handle_signal)


def process_message(message: dict) -> dict | None:
    body = json.loads(message["Body"])
    job_id = body["job_id"]

    job = get_ingestion_job(job_id)
    if job is None:
        logger.warning("Job %s not found, skipping", job_id)
        return
    with tracing.request_scope(job.get("owner_id"), job_id=job_id, sqs_message_id=message.get("MessageId")):
        tracing.record("worker.received", job_id=job_id,
                       receive_count=int(message.get("Attributes", {}).get("ApproximateReceiveCount", 1)))
        if job["status"] == "chunked":
            tracing.record("worker.duplicate_skipped", job_id=job_id)
            logger.info("Job %s already completed, skipping duplicate", job_id)
            return tracing.current()
        logger.info("Processing job %s", job_id)
        try:
            run_vector_ingest(job_id)
            tracing.record("worker.completed", job_id=job_id)
            logger.info("Job %s completed", job_id)
            return tracing.current()
        except Exception as exc:
            tracing.record("worker.error", job_id=job_id, error=tracing.error_info(exc))
            logger.exception("Job %s failed: %s", job_id, exc)
            raise


def mark_failed_if_last_attempt(message: dict, exc: Exception) -> None:
    """On the final delivery attempt, mark the job failed so the UI stops showing it as waiting.

    SQS moves the message to the dead-letter queue after this attempt, so no
    further retries happen. The error message stays on the job.
    """
    receive_count = int(message.get("Attributes", {}).get("ApproximateReceiveCount", 1))
    if receive_count < MAX_RECEIVES:
        return
    try:
        job_id = json.loads(message["Body"])["job_id"]
        if mark_ingestion_job_failed(job_id, str(exc)):
            logger.warning("Job %s failed after %s attempts", job_id, receive_count)
    except Exception:
        logger.exception("Could not mark job failed after %s attempts", receive_count)


def main() -> None:
    tracing.settings()  # Fail invalid opt-in trace configuration before polling.
    evaluation_budget.validate_execution_mode(worker=True)
    logger.info("Worker started, polling %s", QUEUE_URL)
    while not _shutdown:
        try:
            response = sqs.receive_message(
                QueueUrl=QUEUE_URL,
                MaxNumberOfMessages=1,
                WaitTimeSeconds=20,
                VisibilityTimeout=300,
                AttributeNames=["ApproximateReceiveCount"],
            )
        except Exception as exc:
            logger.exception("Failed to poll SQS: %s", exc)
            time.sleep(5)
            continue
        messages = response.get("Messages", [])
        if not messages:
            continue

        for message in messages:
            try:
                trace_state = process_message(message)
            except (tracing.TraceWriteError, evaluation_budget.BudgetStop):
                # Incomplete evidence must halt an evaluation worker, not become
                # a provider retry or a false ingestion-failure classification.
                raise
            except Exception as exc:
                if evaluation_budget.configured():
                    evaluation_budget.pause_runtime("Guarded ingestion failed; no automatic redelivery spending")
                    raise
                # Ingestion failed; leave this delivery for retry or DLQ routing.
                mark_failed_if_last_attempt(message, exc)
                continue

            try:
                sqs.delete_message(
                    QueueUrl=QUEUE_URL,
                    ReceiptHandle=message["ReceiptHandle"],
                )
                with tracing.restore(trace_state if isinstance(trace_state, dict) else None):
                    tracing.record("worker.acknowledged", sqs_message_id=message.get("MessageId"))
            except Exception as exc:
                if isinstance(exc, tracing.TraceWriteError):
                    raise
                with tracing.restore(trace_state if isinstance(trace_state, dict) else None):
                    tracing.record("worker.ack_error", sqs_message_id=message.get("MessageId"), error=tracing.error_info(exc))
                # Successful ingestion remains successful even if acknowledging
                # the message fails. A redelivery will skip the completed job.
                logger.exception("Failed to acknowledge SQS message: %s", exc)

    logger.info("Worker stopped.")


if __name__ == "__main__":
    main()
