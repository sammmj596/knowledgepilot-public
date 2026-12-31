"""Day 6 item 6: cross-user job attempts, end to end through the Flask routes.

Real code from route to storage: main routes -> ingestion.upload_document_file ->
file_extract.save_uploaded_file -> object_store -> ingestion_jobs (real SQL against
in-memory SQLite). Only the edges are faked: S3 is an in-memory fake client, SQS is
a mock, and the local ingest directory is a temp directory. No AWS, no network,
no model call. (Moto is not installed in the project venv, so a Moto-backed variant
is not included.)

Names, ids and file contents are invented.
"""
from __future__ import annotations

import io
import sqlite3
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

from botocore.exceptions import ClientError

from app import file_extract, ingestion_jobs, main, object_store

TOKENS = {'tok-a': 'user-a', 'tok-b': 'user-b'}
A = {'Authorization': 'Bearer tok-a'}
B = {'Authorization': 'Bearer tok-b'}
SECRET = b'user A private notes, invented for this test'


class FakeS3:
    def __init__(self):
        self.objects, self.gets, self.puts, self.deletes = {}, [], [], []

    def put_object(self, *, Bucket, Key, Body):
        self.puts.append(Key)
        self.objects[Key] = Body

    def get_object(self, *, Bucket, Key):
        self.gets.append(Key)
        if Key not in self.objects:
            raise ClientError({'Error': {'Code': 'NoSuchKey', 'Message': 'missing'}}, 'GetObject')
        return {'Body': io.BytesIO(self.objects[Key])}

    def delete_object(self, *, Bucket, Key):
        self.deletes.append(Key)
        self.objects.pop(Key, None)


class CrossUserJobTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:', check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute('''CREATE TABLE ingestion_jobs (
            id TEXT PRIMARY KEY, owner_id TEXT, status TEXT, source TEXT, file_path TEXT,
            content TEXT, chunk_count INTEGER, error_message TEXT, metadata TEXT,
            created_at TEXT, updated_at TEXT, completed_at TEXT)''')
        db = self.db

        class Cursor:
            def execute(self, sql, params=()):
                self.cursor = db.execute(sql.replace('%s', '?'), tuple(params))
            def fetchone(self):
                row = self.cursor.fetchone()
                return dict(row) if row else None
            def fetchall(self):
                return [dict(r) for r in self.cursor.fetchall()]

        @contextmanager
        def cursor():
            yield Cursor()
            db.commit()

        self.s3 = FakeS3()
        self.sqs = Mock()
        self.sqs.send_message.return_value = {'MessageId': 'm-1'}
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for p in (patch.object(ingestion_jobs, 'db_cursor', cursor),
                  patch.object(object_store, '_s3', self.s3),
                  patch.object(main, 'sqs', self.sqs),
                  patch.object(file_extract, 'INGEST_DATA_DIR', tmp.name)):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.db.close)
        self.tmp = Path(tmp.name)
        self.client = main.create_app(token_verifier=lambda t: TOKENS[t]).test_client()

    def upload_as_a(self, name='notes.txt', data=SECRET):
        response = self.client.post('/api/ingest/file', headers=A, data={'file': (io.BytesIO(data), name)})
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        return response.json['job_id']

    # ------------------------------------------------------------------

    def test_a_upload_is_stored_under_a_and_visible_to_a(self):
        job_id = self.upload_as_a()
        row = self.db.execute('SELECT owner_id, status, file_path FROM ingestion_jobs WHERE id=?', (job_id,)).fetchone()
        self.assertEqual((row['owner_id'], row['status']), ('user-a', 'uploaded'))
        self.assertEqual(self.s3.objects[row['file_path']], SECRET)
        listing = self.client.get('/api/ingest/jobs', headers=A).json['jobs']
        self.assertEqual([j['id'] for j in listing], [job_id])

    def test_b_cannot_list_a_job(self):
        self.upload_as_a()
        for query in ('', '?owner_id=user-a', '?status=uploaded', '?limit=200'):
            with self.subTest(query=query):
                response = self.client.get('/api/ingest/jobs' + query, headers=B)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json, {'jobs': []})

    def test_b_cannot_queue_a_job_and_nothing_is_sent(self):
        job_id = self.upload_as_a()
        response = self.client.post(f'/api/ingest/jobs/{job_id}/vectorize?owner_id=user-a', headers=B,
                                    data={'owner_id': 'user-a'})
        self.assertEqual(response.status_code, 404)
        self.sqs.send_message.assert_not_called()

    def test_b_cannot_download_a_file_and_storage_is_not_read(self):
        job_id = self.upload_as_a()
        self.s3.gets.clear()
        for suffix in ('', '?owner_id=user-a', '?key=' + self.stored_key(job_id)):
            with self.subTest(suffix=suffix):
                response = self.client.get(f'/api/ingest/jobs/{job_id}/file{suffix}', headers=B)
                self.assertEqual(response.status_code, 404)
                self.assertNotIn(SECRET, response.get_data())
        self.assertEqual(self.s3.gets, [], 'a refused download must not even read the object')

    def test_b_cannot_download_by_guessing_the_storage_key_as_a_job_id(self):
        job_id = self.upload_as_a()
        key = self.stored_key(job_id)
        self.s3.gets.clear()
        for guess in (key, key.replace('/', '%2F'), '../' + key, job_id + '/../' + job_id):
            with self.subTest(guess=guess):
                response = self.client.get(f'/api/ingest/jobs/{guess}/file', headers=B)
                self.assertIn(response.status_code, (404, 308, 301))
                self.assertNotIn(SECRET, response.get_data())
        self.assertEqual(self.s3.gets, [])

    def test_foreign_and_nonexistent_jobs_are_indistinguishable(self):
        job_id = self.upload_as_a()
        missing = '00000000-0000-0000-0000-000000000000'
        for path in ('/api/ingest/jobs/{}/vectorize', '/api/ingest/jobs/{}/file'):
            method = self.client.post if path.endswith('vectorize') else self.client.get
            foreign = method(path.format(job_id), headers=B)
            absent = method(path.format(missing), headers=B)
            with self.subTest(path=path):
                self.assertEqual(foreign.status_code, absent.status_code)
                self.assertEqual(foreign.get_data(as_text=True).replace(job_id, 'ID'),
                                 absent.get_data(as_text=True).replace(missing, 'ID'))

    def test_b_same_filename_upload_gets_its_own_job_and_object(self):
        a_id = self.upload_as_a('shared-name.txt')
        response = self.client.post('/api/ingest/file', headers=B,
                                    data={'file': (io.BytesIO(b'user B own content'), 'shared-name.txt')})
        self.assertEqual(response.status_code, 201)
        b_id = response.json['job_id']
        self.assertNotEqual(a_id, b_id)
        self.assertNotEqual(self.stored_key(a_id), self.stored_key(b_id))
        self.assertEqual(self.s3.objects[self.stored_key(a_id)], SECRET)
        self.assertEqual(self.client.get(f'/api/ingest/jobs/{a_id}/file', headers=A).data, SECRET)
        self.assertEqual(self.client.get(f'/api/ingest/jobs/{b_id}/file', headers=B).data, b'user B own content')
        self.assertEqual([j['id'] for j in self.client.get('/api/ingest/jobs', headers=B).json['jobs']], [b_id])

    def test_upload_form_owner_field_cannot_assign_a_job_to_someone_else(self):
        response = self.client.post('/api/ingest/file', headers=B,
                                    data={'file': (io.BytesIO(b'x'), 'x.txt'), 'owner_id': 'user-a'})
        self.assertEqual(response.status_code, 201)
        row = self.db.execute('SELECT owner_id, metadata FROM ingestion_jobs WHERE id=?', (response.json['job_id'],)).fetchone()
        self.assertEqual(row['owner_id'], 'user-b')
        self.assertEqual(self.client.get('/api/ingest/jobs', headers=A).json, {'jobs': []})

    def test_legacy_job_without_an_owner_is_invisible_to_everyone(self):
        self.db.execute("INSERT INTO ingestion_jobs (id, owner_id, status, file_path) VALUES ('legacy-1', NULL, 'uploaded', 'legacy-1/old.txt')")
        self.s3.objects['legacy-1/old.txt'] = b'legacy bytes'
        for headers in (A, B):
            self.assertEqual(self.client.get('/api/ingest/jobs', headers=headers).json, {'jobs': []})
            self.assertEqual(self.client.get('/api/ingest/jobs/legacy-1/file', headers=headers).status_code, 404)
            self.assertEqual(self.client.post('/api/ingest/jobs/legacy-1/vectorize', headers=headers).status_code, 404)
        self.sqs.send_message.assert_not_called()
        self.assertEqual(self.s3.gets, [])

    def test_owner_a_can_still_queue_and_download_own_job(self):
        """Control: the refusals above are about ownership, not a route that always fails."""
        job_id = self.upload_as_a()
        queued = self.client.post(f'/api/ingest/jobs/{job_id}/vectorize', headers=A)
        self.assertEqual(queued.status_code, 202)
        self.sqs.send_message.assert_called_once()
        self.assertIn(job_id, self.sqs.send_message.call_args.kwargs['MessageBody'])
        self.assertEqual(self.client.get(f'/api/ingest/jobs/{job_id}/file', headers=A).data, SECRET)

    def test_refused_requests_change_no_state(self):
        job_id = self.upload_as_a()
        before = [tuple(r) for r in self.db.execute('SELECT * FROM ingestion_jobs ORDER BY id')]
        puts, deletes = list(self.s3.puts), list(self.s3.deletes)
        self.client.post(f'/api/ingest/jobs/{job_id}/vectorize', headers=B)
        self.client.get(f'/api/ingest/jobs/{job_id}/file', headers=B)
        self.client.get('/api/ingest/jobs', headers=B)
        self.assertEqual([tuple(r) for r in self.db.execute('SELECT * FROM ingestion_jobs ORDER BY id')], before)
        self.assertEqual((self.s3.puts, self.s3.deletes), (puts, deletes))

    def stored_key(self, job_id):
        return self.db.execute('SELECT file_path FROM ingestion_jobs WHERE id=?', (job_id,)).fetchone()['file_path']


if __name__ == '__main__':
    unittest.main()
