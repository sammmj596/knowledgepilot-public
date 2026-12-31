from __future__ import annotations

from contextlib import contextmanager
import sqlite3
import unittest
from unittest.mock import Mock, patch

from app import ingestion, ingestion_jobs, semantic_cache, retrieval_cache


class OwnerStorageTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.db.row_factory = sqlite3.Row
        self.db.execute('''CREATE TABLE ingestion_jobs (
            id TEXT PRIMARY KEY, owner_id TEXT, status TEXT, source TEXT, file_path TEXT,
            content TEXT, metadata TEXT, created_at TEXT)''')
        self.db.executemany('INSERT INTO ingestion_jobs (id,owner_id,status) VALUES (?,?,?)',
                            [('a','user-a','uploaded'),('b','user-b','chunked'),('legacy',None,'uploaded')])
        db = self.db

        class Cursor:
            def execute(self, sql, params):
                self.cursor = db.execute(sql.replace('%s', '?'), params)
            def fetchone(self):
                row = self.cursor.fetchone()
                return dict(row) if row else None
            def fetchall(self):
                return [dict(row) for row in self.cursor.fetchall()]

        @contextmanager
        def cursor():
            yield Cursor()
            db.commit()

        self.patcher = patch.object(ingestion_jobs, 'db_cursor', cursor)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.addCleanup(self.db.close)

    def test_each_owner_sees_only_their_rows(self):
        for owner, expected in [('user-a','a'),('user-b','b')]:
            self.assertEqual([j['id'] for j in ingestion_jobs.list_ingestion_jobs(owner_id=owner)], [expected])

    def test_foreign_and_legacy_lookup_are_hidden(self):
        self.assertIsNone(ingestion_jobs.get_owned_ingestion_job('a', owner_id='user-b'))
        self.assertIsNone(ingestion_jobs.get_owned_ingestion_job('legacy', owner_id='user-a'))
        self.assertEqual(ingestion_jobs.get_owned_ingestion_job('a', owner_id='user-a')['id'], 'a')

    def test_status_filter_retains_owner_scope(self):
        self.assertEqual(ingestion_jobs.list_ingestion_jobs(owner_id='user-a', status='chunked'), [])

    def test_create_persists_owner(self):
        row = ingestion_jobs.create_ingestion_job(owner_id='user-a', source='test')
        self.assertEqual(row['owner_id'], 'user-a')
        self.assertEqual(ingestion_jobs.get_owned_ingestion_job(row['id'], owner_id='user-a')['id'], row['id'])

    def test_owner_required_before_storage(self):
        with self.assertRaises(ValueError):
            ingestion_jobs.create_ingestion_job(owner_id='')

    def test_unowned_worker_job_rejected_before_file_access(self):
        with patch.object(ingestion, 'get_ingestion_job', return_value={'id':'legacy','owner_id':None}), \
             patch.object(ingestion, 'download_bytes') as download:
            with self.assertRaises(ValueError):
                ingestion.run_vector_ingest('legacy')
            download.assert_not_called()

    def test_ingestion_metadata_uses_database_owner(self):
        job = {'id':'a','owner_id':'user-a','status':'uploaded','file_path':'a/test.txt',
               'metadata':{'owner_id':'user-b','filename':'test.txt'}}
        with patch.object(ingestion, 'get_ingestion_job', return_value=job), \
             patch.object(ingestion, 'download_bytes', return_value=b'data'), \
             patch.object(ingestion, 'extract_document', return_value=Mock(text='private',metadata={})), \
             patch.object(ingestion, 'update_ingestion_job', return_value=job), \
             patch.object(ingestion, 'ingest_text', return_value=1) as ingest, \
             patch.object(ingestion, 'get_vector_store'), \
             patch.object(semantic_cache, 'clear_cache') as clear, \
             patch.object(retrieval_cache, 'clear_retrieval_cache') as clear_retrieval:
            ingestion.run_vector_ingest('a')
            self.assertEqual(ingest.call_args.kwargs['metadata']['owner_id'], 'user-a')
            clear.assert_called_once_with(owner_id='user-a')
            clear_retrieval.assert_called_once_with(owner_id='user-a')

    def test_cache_deletion_is_owner_scoped(self):
        for module, factory, clear in (
            (semantic_cache,'get_cache_store',semantic_cache.clear_cache),
            (retrieval_cache,'get_retrieval_cache_store',retrieval_cache.clear_retrieval_cache),
        ):
            store = Mock()
            with self.subTest(module=module.__name__), patch.object(module, factory, return_value=store):
                clear(owner_id='user-a')
                self.assertEqual(store.client.delete_by_query.call_args.kwargs['body'],
                                 {'query':{'term':{'metadata.owner_id.keyword':'user-a'}}})
