"""Checks that a document longer than the search library's 500-chunk default can be indexed.

Embeddings and OpenSearch are faked, so this runs offline:
    cd backend && SQS_QUEUE_URL=x OPENAI_API_KEY=x python -m unittest tests.test_long_document -v
"""
from __future__ import annotations

import unittest
from unittest import mock

from langchain_core.embeddings import DeterministicFakeEmbedding

from app import ingestion, vector_store


class LongDocumentTests(unittest.TestCase):
    def test_every_chunk_of_a_long_document_is_written(self) -> None:
        written: list[dict] = []

        def fake_bulk(client, requests, **kwargs):
            written.extend(requests)
            return len(written), []

        with mock.patch.object(vector_store, "_store", None), \
                mock.patch.object(vector_store, "OPENSEARCH_URL", "http://localhost:9200"), \
                mock.patch.object(vector_store, "get_embeddings", return_value=DeterministicFakeEmbedding(size=8)), \
                mock.patch("opensearchpy.helpers.bulk", fake_bulk):
            store = vector_store.get_vector_store()
            store.client = mock.MagicMock()
            text = "\n\n".join(f"Paragraph {i}. " + "word " * 180 for i in range(600))
            count = ingestion.ingest_text(text, metadata={"source": "long.txt", "owner_id": "user-a"})

        self.assertGreater(count, 500)
        self.assertEqual(len(written), count)


if __name__ == "__main__":
    unittest.main()
