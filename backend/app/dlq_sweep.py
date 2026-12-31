"""Marks ingestion jobs failed when their message reaches the dead-letter queue.

A job killed mid-run never reaches the exception path in worker.py, so its status
would stay "uploaded". SQS moves such a message to the dead-letter queue after the
last allowed attempt, and this sweep turns that into a failed job.

Messages are received but not deleted, so they can still be replayed. Running the
sweep again is harmless.

Run on a schedule, for example from cron every few minutes:
    python -m app.dlq_sweep
"""
from __future__ import annotations

import json
import logging
import os

import boto3

from app.ingestion_jobs import get_ingestion_job, mark_ingestion_job_failed

logger = logging.getLogger(__name__)

DLQ_URL = os.environ.get("SQS_DLQ_URL", "")
REGION = os.environ.get("SQS_REGION", "us-west-1")

# A job in either state is final, so the sweep leaves it alone.
FINAL_STATUSES = {"chunked", "failed"}
MAX_ROUNDS = 1000  # safety limit on receive calls per run


def sweep_dead_letters(sqs, dlq_url: str) -> dict[str, int]:
    counts = {"received": 0, "marked_failed": 0, "skipped": 0}

    for _ in range(MAX_ROUNDS):
        response = sqs.receive_message(
            QueueUrl=dlq_url,
            MaxNumberOfMessages=10,
            WaitTimeSeconds=0,
            VisibilityTimeout=60,
        )
        messages = response.get("Messages", [])
        if not messages:
            break

        for message in messages:
            counts["received"] += 1
            try:
                job_id = json.loads(message["Body"])["job_id"]
            except (KeyError, TypeError, ValueError):
                logger.error("Skipping malformed DLQ message: %r", message.get("Body"))
                counts["skipped"] += 1
                continue

            job = get_ingestion_job(job_id)
            if job is None:
                logger.warning("DLQ message for unknown job %s, skipping", job_id)
                counts["skipped"] += 1
                continue
            if job["status"] in FINAL_STATUSES:
                counts["skipped"] += 1
                continue

            changed = mark_ingestion_job_failed(
                job_id,
                job.get("error_message") or "Gave up after repeated attempts",
            )
            if changed:
                logger.info("Job %s marked failed from dead-letter queue", job_id)
                counts["marked_failed"] += 1
            else:
                # A worker may have completed since the read above.
                counts["skipped"] += 1

    return counts


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [dlq-sweep] %(levelname)s %(message)s",
    )
    if not DLQ_URL:
        raise SystemExit("SQS_DLQ_URL is not set")

    sqs = boto3.client("sqs", region_name=REGION)
    counts = sweep_dead_letters(sqs, DLQ_URL)
    logger.info("Sweep done: %s", counts)


if __name__ == "__main__":
    main()
