"""Exercise conditional failure SQL offline with SQLite's compatible UPDATE syntax."""
from __future__ import annotations

from contextlib import contextmanager
import sqlite3
import unittest
from unittest import mock

from app.ingestion_jobs import mark_ingestion_job_failed


class ConditionalFailureTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute(
            "CREATE TABLE ingestion_jobs (id TEXT PRIMARY KEY, status TEXT, error_message TEXT)"
        )

        class CursorAdapter:
            # Translate DB-API parameter markers; execute the production SQL.
            def __init__(self, db):
                self.cursor = db.cursor()

            def execute(self, sql, params):
                self.cursor.execute(sql.replace("%s", "?"), params)

            @property
            def rowcount(self):
                return self.cursor.rowcount

        @contextmanager
        def cursor():
            yield CursorAdapter(self.db)
            self.db.commit()

        patcher = mock.patch("app.ingestion_jobs.db_cursor", cursor)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_nonterminal_jobs_can_be_marked_failed(self):
        for status in ("uploading", "uploaded", "chunking"):
            with self.subTest(status=status):
                self.db.execute("INSERT INTO ingestion_jobs VALUES (?, ?, NULL)", (status, status))
                self.assertTrue(mark_ingestion_job_failed(status, "ingestion failed"))
                self.assertEqual(
                    self.db.execute(
                        "SELECT status, error_message FROM ingestion_jobs WHERE id = ?", (status,)
                    ).fetchone(),
                    ("failed", "ingestion failed"),
                )

    def test_completed_job_cannot_be_overwritten_by_stale_failure(self):
        self.db.execute("INSERT INTO ingestion_jobs VALUES ('job', 'uploaded', NULL)")
        # Completion occurs after the caller's stale read, before its failure write.
        self.db.execute("UPDATE ingestion_jobs SET status = 'chunked' WHERE id = 'job'")
        self.assertFalse(mark_ingestion_job_failed("job", "stale failure"))
        self.assertEqual(
            self.db.execute("SELECT status, error_message FROM ingestion_jobs").fetchone(),
            ("chunked", None),
        )

    def test_existing_terminal_failure_keeps_original_reason(self):
        self.db.execute("INSERT INTO ingestion_jobs VALUES ('job', 'failed', 'original failure')")
        self.assertFalse(mark_ingestion_job_failed("job", "later failure"))
        self.assertEqual(
            self.db.execute("SELECT status, error_message FROM ingestion_jobs").fetchone(),
            ("failed", "original failure"),
        )

    def test_missing_job_is_not_reported_as_changed(self):
        self.assertFalse(mark_ingestion_job_failed("missing", "failure"))


if __name__ == "__main__":
    unittest.main()
