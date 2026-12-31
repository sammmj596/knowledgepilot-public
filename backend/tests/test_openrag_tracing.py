"""Offline instrumentation tests. All external services are fake."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app import config, tracing, vector_store, graph, ingestion, file_extract, main
import worker
from trace_verify import verify_trace
from test_pdf_ocr import build_pdf, FakeTextract


class FixtureModel(BaseChatModel):
    complex_mode: bool = False
    always_fail: bool = False

    @property
    def _llm_type(self):
        return "offline-fixture"

    @property
    def _identifying_params(self):
        return {"model_name": "fixture-mini"}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        system = messages[0].content
        if system.startswith("You analyze"):
            text = json.dumps({"complexity": "complex" if self.complex_mode else "simple", "plan": "Find both facts" if self.complex_mode else "",
                               "sub_questions": ["How many participants?", "What was the response rate?"] if self.complex_mode else []})
        elif system.startswith("You validate"):
            text = "PASS\nSupported" if not self.always_fail and "85%" in messages[-1].content.split("Answer:\n")[-1] else "FAIL\nInclude the response rate."
        elif system.startswith("You are revising") or system.startswith("You synthesize"):
            text = "The study included 240 participants; Treatment A had an 85% response rate."
        elif "sub-question" in system:
            text = "85% response rate." if "rate" in messages[-1].content else "240 participants."
        else:
            text = "The study included 240 participants."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text, usage_metadata={"input_tokens": 12, "output_tokens": 6, "total_tokens": 18}),
                                                      generation_info={"finish_reason": "stop"})],
                          llm_output={"model_name": "fixture-mini", "token_usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18}})

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        result = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        yield ChatGenerationChunk(message=AIMessageChunk(content=result.generations[0].message.content,
                                                        usage_metadata={"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
                                                        response_metadata={"model_name": "fixture-mini", "finish_reason": "stop"}),
                                  generation_info={"finish_reason": "stop"})


class FakeStore:
    index_name = "openrag-offline-fixture"

    def __init__(self):
        self.docs = []
        self.client = Mock()
        self.client.search.side_effect = AssertionError("BM25 must not execute in dense mode")
        self.embedding_client = tracing.EmbeddingClientTrace(SimpleNamespace(create=lambda **kw: {
            "usage": {"prompt_tokens": 10, "total_tokens": 10}, "model": "fixture-embedding", "data": []}))

    def add_documents(self, documents):
        self.embedding_client.create(model="fixture-embedding", input=[d.page_content for d in documents])
        self.docs = [Document(id=f"fixture-id-{i}", page_content=d.page_content, metadata=d.metadata) for i, d in enumerate(documents)]
        return [d.id for d in self.docs]

    def similarity_search_with_score(self, query, k, efficient_filter):
        self.embedding_client.create(model="fixture-embedding", input=[query])
        return [(d, 1.0 / (i + 1)) for i, d in enumerate(self.docs[:k])]

    def similarity_search(self, query, k, efficient_filter):
        return [d for d, _ in self.similarity_search_with_score(query, k, efficient_filter)]


class TracingTests(unittest.TestCase):
    def setUp(self):
        tracing.TRACE_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tracing.TRACE_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.env = patch.dict(os.environ, {"RAG_TRACE_DIR": str(self.directory), "RAG_TRACE_RUN_ID": "fixture",
                                          "RAG_TRACE_OWNER_IDS": '["owner-a", "owner-b"]'})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.run = self.directory / "fixture"

    def events(self):
        return [json.loads(line) for p in self.run.glob("events.*.jsonl") for line in p.read_text().splitlines()]

    def test_disabled_and_non_allowlisted_do_not_write(self):
        with patch.dict(os.environ, {"RAG_TRACE_DIR": "", "RAG_TRACE_RUN_ID": "", "RAG_TRACE_OWNER_IDS": ""}):
            with tracing.request_scope("owner-a"):
                tracing.record("not_written")
        with tracing.request_scope("another-owner"):
            tracing.record("not_written")
        self.assertFalse(self.run.exists())

    def test_invalid_configuration_and_case_ids(self):
        for key, value in [("RAG_TRACE_RUN_ID", "../escape"), ("RAG_TRACE_OWNER_IDS", "[]"), ("RAG_TRACE_DIR", "/private/tmp")]:
            with patch.dict(os.environ, {key: value}), self.assertRaises(ValueError):
                tracing.settings()
        with self.assertRaises(ValueError):
            with tracing.request_scope("owner-a", case_id="../case"):
                pass

    def test_parallel_context_and_secrets(self):
        def task(label):
            time.sleep(0.01 if label == "first" else 0)
            with tracing.span("parallel", label=label):
                tracing.record("fixture", label=label, authorization="must-not-leak")
        with tracing.request_scope("owner-a", case_id="case-a"), ThreadPoolExecutor(max_workers=2) as pool:
            futures = [tracing.submit(pool, task, label) for label in ("first", "second")]
            for f in futures:
                f.result()
        events = self.events()
        self.assertEqual(len({e["trace_id"] for e in events}), 1)
        self.assertEqual({e["case_id"] for e in events}, {"case-a"})
        self.assertNotIn("must-not-leak", json.dumps(events))
        self.assertEqual(verify_trace(self.run)["issues"], [])

    def test_concurrent_requests_keep_owner_and_case_separate(self):
        def request(owner):
            with tracing.request_scope(owner, case_id=owner), ThreadPoolExecutor(max_workers=1) as nested:
                tracing.submit(nested, lambda: tracing.record("fixture.owner", owner=owner)).result()
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(request, ["owner-a", "owner-b"]))
        events = [e for e in self.events() if e["event"] == "fixture.owner"]
        self.assertEqual(len({e["trace_id"] for e in events}), 2)
        self.assertTrue(all(e["owner_id"] == e["case_id"] == e["data"]["owner"] for e in events))
        self.assertIsNone(tracing.current())

    def test_recorder_failure_prevents_embedding_call(self):
        provider = Mock()
        client = tracing.EmbeddingClientTrace(provider)
        with tracing.request_scope("owner-a"):
            with patch.object(tracing, "_write", side_effect=OSError("disk full")):
                with self.assertRaises(tracing.TraceWriteError):
                    client.create(model="test", input=["text"])
        provider.create.assert_not_called()

    def test_mixed_page_preserves_existing_ocr_policy_and_offsets(self):
        pdf = build_pdf([{"text": "Dose: 10 mg", "pictures": [(80, 80, "content")]}, {"text": "Second page."}])
        baseline = file_extract._extract_pdf(pdf, ocr_client=FakeTextract(lines=["Dose: IO mg"]))
        with tracing.request_scope("owner-a"), patch.object(file_extract, "_textract_client", return_value=FakeTextract(lines=["Dose: IO mg"])):
            result = file_extract.extract_document(pdf, filename="mixed.pdf")
        self.assertEqual(result.text, baseline.text)
        self.assertEqual(result.warnings, baseline.warnings)
        self.assertEqual(result.page_ranges[0]["method"], "ocr")
        for entry in result.page_ranges:
            self.assertEqual(tracing.digest(result.text[entry["start"]:entry["end"]]), entry["text_sha256"])
        selected = [e["data"] for e in self.events() if e["event"] == "pdf.page.selected"]
        self.assertEqual(selected[0]["pypdf_text"], "Dose: 10 mg")
        self.assertEqual(selected[0]["ocr_text"], "Dose: IO mg")
        self.assertEqual(verify_trace(self.run)["issues"], [])

    def test_dense_never_calls_bm25_and_filters_foreign_owner(self):
        store = FakeStore()
        store.docs = [Document(page_content="mine", metadata={"owner_id": "owner-a"}),
                      Document(page_content="foreign", metadata={"owner_id": "owner-b"})]
        with patch.object(vector_store, "RETRIEVAL_MODE", "dense"), patch.object(vector_store, "get_vector_store", return_value=store):
            with tracing.request_scope("owner-a"):
                docs = vector_store.hybrid_search("question", k=4, owner_id="owner-a")
        self.assertEqual([d.page_content for d in docs], ["mine"])
        store.client.search.assert_not_called()
        result = next(e["data"] for e in self.events() if e["event"] == "retrieval.results")
        self.assertEqual((result["method"], result["bm25"], result["reranker"]), ("dense", "disabled", "disabled"))

    def test_dense_cache_names_are_separate_in_a_fresh_process(self):
        env = {**os.environ, "RAG_RETRIEVAL_MODE": "dense"}
        output = subprocess.check_output([sys.executable, "-c", "from app.semantic_cache import CACHE_INDEX_NAME; from app.retrieval_cache import RETRIEVAL_CACHE_INDEX_NAME; print(CACHE_INDEX_NAME, RETRIEVAL_CACHE_INDEX_NAME)"], env=env, text=True)
        self.assertEqual(output.strip(), "semantic_response_cache_dense_validated_v1 retrieval_result_cache_dense")

    def test_embedding_cache_hits_do_not_call_underlying_again(self):
        from langchain_core.embeddings import Embeddings
        from langchain_core.stores import InMemoryByteStore
        from langchain_classic.embeddings import CacheBackedEmbeddings
        class FakeEmbeddings(Embeddings):
            calls = 0
            def embed_documents(self, texts):
                self.calls += 1
                return [[1.0, 2.0] for _ in texts]
            def embed_query(self, text):
                return [1.0, 2.0]
        underlying = FakeEmbeddings()
        cached = CacheBackedEmbeddings.from_bytes_store(underlying, tracing.EmbeddingStoreTrace(InMemoryByteStore()), namespace="fixture")
        with tracing.request_scope("owner-a"):
            first = cached.embed_documents(["a", "b"])
            second = cached.embed_documents(["a", "b"])
        self.assertEqual(first, second)
        self.assertEqual(underlying.calls, 1)
        reads = [e["data"] for e in self.events() if e["event"] == "cache.embedding.read"]
        self.assertEqual([x["hits"] for x in reads], [0, 2])

    def test_hybrid_default_scored_observation_does_not_change_ranking(self):
        from app.auth import owner_filter
        a = Document(page_content="A", metadata={"owner_id": "owner-a"})
        b = Document(page_content="B", metadata={"owner_id": "owner-a"})
        store = Mock()
        store.similarity_search.return_value = [a, b]
        store.similarity_search_with_score.return_value = [(a, 1.0), (b, 0.5)]
        store.client.search.return_value = {"hits": {"hits": [
            {"_source": {"text": "B", "metadata": b.metadata}, "_id": "B", "_score": 2.0},
            {"_source": {"text": "A", "metadata": a.metadata}, "_id": "A", "_score": 1.0}]}}
        with patch.object(vector_store, "RETRIEVAL_MODE", "hybrid"), patch.object(vector_store, "get_vector_store", return_value=store):
            baseline = vector_store.hybrid_search("query", k=2, owner_id="owner-a")
            with tracing.request_scope("owner-a"):
                observed = vector_store.hybrid_search("query", k=2, owner_id="owner-a")
        self.assertEqual([d.page_content for d in baseline], [d.page_content for d in observed])
        store.similarity_search_with_score.assert_called_once_with("query", k=6, efficient_filter=owner_filter("owner-a"))

    def test_ambiguous_chunk_alignment_is_not_invented(self):
        store = FakeStore()
        with tracing.request_scope("owner-a"), patch.object(ingestion, "get_vector_store", return_value=store), \
             patch.object(ingestion, "CHUNK_SIZE", 4), patch.object(ingestion, "CHUNK_OVERLAP", 0):
            ingestion.ingest_text("same same", {"owner_id": "owner-a", "job_id": "job", "attempt_id": "attempt"})
        chunks = next(e["data"]["chunks"] for e in self.events() if e["event"] == "chunks.prepared")
        self.assertTrue(all(c["alignment"] == "ambiguous" and c["source_start"] is None for c in chunks))

    def test_model_truncation_missing_usage_and_error(self):
        from uuid import uuid4
        from langchain_core.outputs import LLMResult
        callback = tracing.ChatTraceCallback()
        with tracing.request_scope("owner-a"):
            call = uuid4()
            callback.on_chat_model_start({}, [[HumanMessage(content="question")]], run_id=call,
                                         invocation_params={"model": "fixture", "api_key": "not-to-log"})
            callback.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessage(content="cut"), generation_info={"finish_reason": "length"})]]), run_id=call)
            call = uuid4()
            callback.on_chat_model_start({}, [[HumanMessage(content="question")]], run_id=call)
            callback.on_llm_error(RuntimeError("timeout"), run_id=call)
        end = next(e["data"] for e in self.events() if e["event"] == "model.end")
        self.assertTrue(end["truncated"])
        self.assertEqual(end["usage_status"], "unknown")
        self.assertNotIn("not-to-log", json.dumps(self.events()))
        self.assertEqual(verify_trace(self.run)["issues"], [])

    def test_http_upload_worker_stream_refinement_fixture(self):
        run_application_fixture(self.directory)
        result = verify_trace(self.run)
        self.assertEqual(result["issues"], [])
        events = self.events()
        kinds = {e["event"] for e in events}
        self.assertTrue({"ingestion.job_created", "queue.submitted", "worker.received", "pdf.page.selected", "chunks.prepared", "index.receipt", "retrieval.evidence", "model.end", "stream.event"} <= kinds)
        self.assertTrue(any(e["event"] == "graph.result" and e["data"]["node"] == "refine" for e in events))
        final = [e["data"]["sse"] for e in events if e["event"] == "stream.event" and e["data"]["sse"]["type"] == "done"]
        self.assertIn("85%", final[-1]["text"])
        self.assertTrue(result["linked_retrieved_chunk_count"] > 0)
        self.assertNotIn("Bearer fixture-token", json.dumps(events))
        self.assertIsNone(tracing.current())

    def test_complex_subquestions_and_retry_cap_are_traced(self):
        run_application_fixture(self.directory, complex_mode=True)
        self.assertEqual(verify_trace(self.run)["issues"], [])
        starts = [e for e in self.events() if e["event"] == "span.start" and e["stage"] == "subquestion"]
        self.assertEqual(len(starts), 2)
        self.assertEqual(len({e["span_id"] for e in starts}), 2)
        self.assertEqual(len({e["trace_id"] for e in starts}), 1)
        # A separate run exercises repeated failed validation without editing the policy.
        with patch.dict(os.environ, {"RAG_TRACE_RUN_ID": "fixture-retry"}):
            run_application_fixture(self.directory, always_fail=True)
        result = verify_trace(self.directory / "fixture-retry")
        self.assertEqual(result["issues"], [])
        retry_events = [json.loads(line) for p in (self.directory / "fixture-retry").glob("events.*.jsonl") for line in p.read_text().splitlines()]
        refinements = [e for e in retry_events if e["event"] == "graph.result" and e["data"]["node"] == "refine"]
        self.assertEqual(len(refinements), graph.RAG_MAX_RETRIES)
        self.assertTrue(any(e["event"] == "validation.route" and e["data"]["reason"] == "retry_limit" for e in retry_events))

    def test_http_cached_answer_and_disconnect(self):
        app = main.create_app(token_verifier=lambda _: "owner-a")
        with patch.object(main, "get_cached_response", return_value="cached answer"):
            response = app.test_client().post("/api/chat/stream", json={"messages": [{"role": "user", "content": "q"}]}, headers={"Authorization": "Bearer fixture"})
            self.assertIn("cached answer", response.get_data(as_text=True))
            response.close()
        self.assertEqual(verify_trace(self.run)["issues"], [])
        with patch.object(main, "get_cached_response", return_value=None):
            response = app.test_client().post("/api/chat/stream", json={"messages": [{"role": "user", "content": "q"}]}, headers={"Authorization": "Bearer fixture"}, buffered=False)
            response.close()
        result = verify_trace(self.run)
        self.assertTrue(any("incomplete" in issue for issue in result["issues"]))

    def test_verifier_rejects_incomplete_and_truncated_traces(self):
        with tracing.request_scope("owner-a"):
            tracing.record("fixture")
        path = next(self.run.glob("events.*.jsonl"))
        original = path.read_text()
        path.write_text("\n".join(original.splitlines()[:-1]) + "\n")
        self.assertTrue(any("terminal" in x for x in verify_trace(self.run)["issues"]))
        path.write_text(original + "{broken")
        self.assertTrue(any("JSON" in x for x in verify_trace(self.run)["issues"]))


def run_application_fixture(directory, *, complex_mode=False, always_fail=False, mixed_page=False):
    """Reusable offline demonstration; external APIs, SQL and queue are fake."""
    page = {"text": "Study included 240 participants; response rate 85%."}
    if mixed_page:
        page["pictures"] = [(80, 80, "fixture-image")]
    file_bytes = build_pdf([page])
    job = {}
    store = FakeStore()
    def create_job(**kwargs):
        job.update(id="fixture-job-1", chunk_count=0, **kwargs)
        return dict(job)
    def update_job(job_id, **kwargs):
        job.update({k: v for k, v in kwargs.items() if k != "clear_error"})
        return dict(job)
    with ExitStack() as stack:
        for module, name, value in [
            (config, "RETRIEVAL_MODE", "dense"), (vector_store, "RETRIEVAL_MODE", "dense"), (graph, "RETRIEVAL_MODE", "dense"),
            (config, "COLLECTION_NAME", store.index_name), (vector_store, "COLLECTION_NAME", store.index_name), (graph, "COLLECTION_NAME", store.index_name),
            (main, "ANSWER_CACHE_INDEX", "semantic_response_cache_dense"), (graph, "RETRIEVAL_CACHE_INDEX_NAME", "retrieval_result_cache_dense"),
            (graph, "_rag_app", None), (graph, "_generate_llm", None)]:
            stack.enter_context(patch.object(module, name, value))
        model = FixtureModel(callbacks=tracing.chat_callbacks(), complex_mode=complex_mode, always_fail=always_fail)
        from app.evaluation_budget import configured
        if configured():
            model = model.bind(max_tokens=1024)
        replacements = [
            (ingestion, "create_ingestion_job", create_job), (ingestion, "update_ingestion_job", update_job),
            (ingestion, "save_uploaded_file", lambda *a, **k: "fixture-job-1/source.pdf"),
            (ingestion, "download_bytes", lambda _: file_bytes), (ingestion, "get_ingestion_job", lambda _: dict(job)),
            (ingestion, "get_vector_store", lambda: store), (ingestion, "refresh_documents", lambda: None),
            (ingestion, "delete_other_attempts", lambda *a: 0), (vector_store, "get_vector_store", lambda: store),
            (worker, "get_ingestion_job", lambda _: dict(job)),
            (main, "get_owned_ingestion_job", lambda jid, owner_id: dict(job) if job.get("owner_id") == owner_id else None),
            (main, "get_cached_response", lambda *a, **k: None), (main, "cache_response", lambda *a, **k: None),
            (graph, "get_cached_retrieval", lambda *a, **k: None), (graph, "cache_retrieval", lambda *a, **k: None),
            (graph, "get_mcp_tools", lambda: []), (graph, "mcp_tools_available", lambda: False),
            (graph, "_llm", lambda: model),
        ]
        for module, name, function in replacements:
            stack.enter_context(patch.object(module, name, function))
        stack.enter_context(patch("app.semantic_cache.clear_cache"))
        stack.enter_context(patch("app.retrieval_cache.clear_retrieval_cache"))
        if mixed_page:
            stack.enter_context(patch.object(file_extract, "_textract_client", return_value=FakeTextract(
                lines=["Study included 240 participants; response rate 85%.", "Figure label: Treatment A"])))
        stack.enter_context(patch.object(main.sqs, "send_message", return_value={"MessageId": "fixture-sqs-1"}))
        app = main.create_app(token_verifier=lambda _: "owner-a")
        client = app.test_client()
        headers = {"Authorization": "Bearer fixture-token", "X-RAG-Eval-Case-ID": "offline-case-1"}
        response = client.post("/api/ingest/file", data={"file": (BytesIO(file_bytes), "source.pdf")}, headers=headers)
        assert response.status_code == 201
        response = client.post("/api/ingest/jobs/fixture-job-1/vectorize", headers=headers)
        assert response.status_code == 202
        worker.process_message({"MessageId": "fixture-sqs-1", "Body": json.dumps({"job_id": "fixture-job-1"}), "Attributes": {"ApproximateReceiveCount": "1"}})
        response = client.post("/api/chat/stream", json={"messages": [{"role": "user", "content": "How many participants and what response rate?"}]}, headers=headers)
        assert response.status_code == 200
        public_events = [json.loads(part.removeprefix("data: "))
                         for part in response.get_data(as_text=True).strip().split("\n\n")]
        expected = main._VALIDATION_FALLBACK if always_fail else "The study included 240 participants; Treatment A had an 85% response rate."
        assert public_events[-1]["text"] == expected
        assert "".join(e["text"] for e in public_events if e["type"] == "token") == expected
        assert public_events[-1]["fallback"] == always_fail
        response.close()


class TraceErrorRedaction(unittest.TestCase):
    def test_configured_secrets_are_removed_from_error_messages(self):
        secrets = {"TAVILY_API_KEY": "tvly-SYNTHETIC-NOT-A-KEY",
                   "REDIS_URL": "redis://:synthetic-redis-password@127.0.0.1:1/0"}
        with patch.dict(os.environ, secrets):
            info = tracing.error_info(RuntimeError("failed: " + " and ".join(secrets.values())))
        self.assertEqual(info, {"type": "RuntimeError", "message": "failed: [REDACTED] and [REDACTED]"})


if __name__ == "__main__":
    unittest.main()
