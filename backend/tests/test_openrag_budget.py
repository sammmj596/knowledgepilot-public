"""Offline budget tests: no network or paid service calls."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app import config, evaluation_budget as budget, file_extract, graph, tracing, vector_store
from app.evaluation_budget import Ledger, BudgetStop
from langchain_core.messages import HumanMessage
from langchain_core.outputs import LLMResult
from test_openrag_tracing import FixtureModel, run_application_fixture
from test_pdf_ocr import build_pdf
from io import BytesIO
from pypdf import PdfReader


def fixture_config(run='budget-fixture', cap=100_000_000):
    return {'schema_version': 1, 'run_id': run, 'cap_nusd': cap, 'prices_status': 'fixture',
            'prices_checked_on': 'offline-only', 'price_sources': ['synthetic fixture; not execution approval'],
            'chat_models': {'fixture-mini': {'input_nusd_per_token': 1, 'output_nusd_per_token': 2},
                            'gpt-4o-mini': {'input_nusd_per_token': 1, 'output_nusd_per_token': 2}},
            'embedding_models': {'fixture-embedding': {'input_nusd_per_token': 1},
                                 'text-embedding-3-small': {'input_nusd_per_token': 1}},
            'ocr': {'us-west-1:DetectDocumentText': 100},
            'profile': {**budget.expected_profile(), 'retrieval_mode': 'dense'}}


def compete(path, settings, barrier, output):
    with patch.object(socket.socket, 'connect', side_effect=AssertionError('Network prohibited')):
        ledger = Ledger(path, settings)
        barrier.wait()
        try:
            ledger.reserve('embedding', 'fixture-embedding', 10)
            output.put('reserved')
        except BudgetStop:
            output.put('blocked')


class BudgetTests(unittest.TestCase):
    def setUp(self):
        tracing.TRACE_ROOT.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=tracing.TRACE_ROOT)
        self.root = Path(self.temp.name)
        self.settings = fixture_config()
        self.ledger = Ledger.initialize(self.root / 'budget.sqlite', self.settings)
        self.config_file = self.root / 'budget-config.json'
        self.config_file.write_text(json.dumps(self.settings))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.addCleanup(self.temp.cleanup)
        self.stack.enter_context(patch.dict(os.environ, {
            'RAG_RETRIEVAL_MODE': 'dense', 'RAG_TRACE_DIR': str(self.root), 'RAG_TRACE_RUN_ID': self.settings['run_id'],
            'RAG_TRACE_OWNER_IDS': '["owner-a","owner-b"]',
            'RAG_EVAL_BUDGET_CONFIG': str(self.config_file),
            'RAG_EVAL_BUDGET_LEDGER': str(self.ledger.path)}))
        self.stack.enter_context(patch.object(config, 'RETRIEVAL_MODE', 'dense'))
        self.stack.enter_context(patch.object(socket.socket, 'connect', side_effect=AssertionError('Network prohibited')))

    def scope(self):
        return tracing.request_scope('owner-a', case_id='fixture')

    def test_two_processes_cannot_spend_same_allowance(self):
        settings = fixture_config('concurrency', 10)
        path = self.root / 'concurrent.sqlite'
        Ledger.initialize(path, settings)
        ctx = multiprocessing.get_context('spawn')
        barrier, output = ctx.Barrier(2), ctx.Queue()
        processes = [ctx.Process(target=compete, args=(path, settings, barrier, output)) for _ in range(2)]
        for process in processes: process.start()
        for process in processes:
            process.join(20)
            self.assertEqual(process.exitcode, 0)
        self.assertEqual(sorted([output.get(timeout=2), output.get(timeout=2)]), ['blocked', 'reserved'])
        self.assertEqual(Ledger(path, settings).report()['held_nusd'], 10)

    def test_threads_exact_cap_and_settlement_while_paused(self):
        settings = fixture_config('threads', 10)
        ledger = Ledger.initialize(self.root / 'threads.sqlite', settings)
        with ThreadPoolExecutor(2) as pool:
            keys = list(pool.map(lambda _: ledger.reserve('embedding', 'fixture-embedding', 5), range(2)))
        self.assertEqual(ledger.report()['remaining_nusd'], 0)
        with self.assertRaises(BudgetStop): ledger.reserve('embedding', 'fixture-embedding', 1)
        for key in keys: ledger.settle(key, 3)
        self.assertEqual(ledger.report()['spent_nusd'], 6)
        self.assertTrue(ledger.report()['paused'])
        ledger.resume('Mock reconciliation complete')
        self.assertFalse(ledger.report()['paused'])

    def test_uncertain_restart_reconcile_and_resume(self):
        key = self.ledger.reserve('chat', 'fixture-mini', 10, 1024)
        self.ledger.uncertain(key, 'fixture timeout')
        restarted = Ledger(self.ledger.path, self.settings)
        self.assertEqual(restarted.report()['held_nusd'], 2058)
        with self.assertRaises(BudgetStop): restarted.reserve('embedding', 'fixture-embedding', 1)
        with self.assertRaises(BudgetStop): restarted.resume('too early')
        restarted.reconcile(key, 6, 'Synthetic billing receipt')
        self.assertTrue(restarted.report()['paused'])
        restarted.resume('All charges resolved')
        self.assertEqual(restarted.report()['spent_nusd'], 6)
        self.assertTrue(any(e['action'] == 'reconciled' for e in restarted.report()['audit']))

    def test_crashed_process_reservation_retained(self):
        code = "from app.evaluation_budget import Ledger; import json,sys; Ledger(sys.argv[1],json.loads(sys.argv[2])).reserve('embedding','fixture-embedding',11)"
        result = subprocess.run([sys.executable, '-c', code, str(self.ledger.path), json.dumps(self.settings)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = self.ledger.report()
        self.assertEqual(report['held_nusd'], 11)
        self.assertTrue(report['paused'])
        self.assertEqual(report['calls'][0]['status'], 'unknown')

    def test_overrun_and_config_mismatch_fail_closed(self):
        key = self.ledger.reserve('embedding', 'fixture-embedding', 1)
        with self.assertRaises(BudgetStop): self.ledger.settle(key, 2)
        self.assertEqual(self.ledger.report()['spent_nusd'], 2)
        changed = {**self.settings, 'cap_nusd': self.settings['cap_nusd'] + 1}
        with self.assertRaises(BudgetStop): Ledger(self.ledger.path, changed).report()
        with self.assertRaises(BudgetStop): self.ledger.reserve('embedding', 'unknown', 1)

    def test_missing_ledger_or_trace_blocks_dispatch(self):
        client = Mock()
        with self.assertRaises(BudgetStop): budget.embedding_call(client, {'model': 'fixture-embedding', 'input': 'a'})
        client.create.assert_not_called()
        with self.scope(), patch.dict(os.environ, {'RAG_EVAL_BUDGET_LEDGER': str(self.root / 'missing.sqlite')}):
            with self.assertRaises(BudgetStop): budget.embedding_call(client, {'model': 'fixture-embedding', 'input': 'a'})
        self.assertFalse((self.root / 'missing.sqlite').exists())

    def test_embedding_batches_settle_and_unknown_usage_pauses(self):
        client = Mock()
        def response(**kw):
            self.assertEqual(self.ledger.report()['calls'][-1]['status'], 'reserved')
            return {'usage': {'prompt_tokens': 3}, 'data': []}
        client.create.side_effect = response
        with self.scope():
            for values in ('abc', ['abc', 'def'], [[1, 2], [3]], [1, 2, 3]):
                tracing.EmbeddingClientTrace(client).create(model='fixture-embedding', input=values)
            client.create.side_effect = None
            client.create.return_value = {'data': []}
            with self.assertRaises(BudgetStop): budget.embedding_call(client, {'model': 'fixture-embedding', 'input': 'abc'})
        self.assertEqual(self.ledger.report()['spent_nusd'], 12)
        self.assertTrue(self.ledger.report()['paused'])
        self.assertEqual(client.create.call_count, 5)

    def test_insufficient_budget_blocks_embedding_before_provider(self):
        self.ledger.pause('fixture stop')
        client = Mock()
        with self.scope(), self.assertRaises(BudgetStop): budget.embedding_call(client, {'model': 'fixture-embedding', 'input': 'abc'})
        client.create.assert_not_called()

    def test_ocr_success_and_failure_are_not_optional_warnings(self):
        pdf = build_pdf([{'text': 'text', 'pictures': [(80, 80, 'image')]}])
        client = Mock()
        client.detect_document_text.return_value = {'Blocks': [{'BlockType': 'LINE', 'Text': 'OCR text'}]}
        with self.scope():
            file_extract._ocr_page(PdfReader(BytesIO(pdf)), 0, client)
            client.detect_document_text.side_effect = TimeoutError('fixture timeout')
            with self.assertRaises(BudgetStop): file_extract._extract_pdf(pdf, ocr_client=client)
        report = self.ledger.report()
        self.assertEqual(report['spent_nusd'], 100)
        self.assertEqual(report['held_nusd'], 100)
        self.assertTrue(report['paused'])
        self.assertEqual(client.detect_document_text.call_count, 2)

    def test_chat_callback_precedes_provider_and_streams_settle(self):
        class GuardedFixture(FixtureModel):
            @property
            def _identifying_params(self):
                return {'model_name': 'fixture-mini', 'max_tokens': 1024}
            def _generate(inner, *args, **kwargs):
                self.assertEqual(self.ledger.report()['calls'][-1]['status'], 'reserved')
                return super()._generate(*args, **kwargs)
        model = GuardedFixture(callbacks=tracing.chat_callbacks())
        with self.scope():
            model.invoke([HumanMessage('fixture')])
            list(model.stream([HumanMessage('fixture')]))
        self.assertEqual(self.ledger.report()['spent_nusd'], 48)
        self.assertEqual(len(self.ledger.report()['calls']), 2)
        self.ledger.pause('stop')
        with self.scope(), self.assertRaises(BudgetStop): model.invoke([HumanMessage('fixture')])
        self.assertEqual(len(self.ledger.report()['calls']), 2)

    def test_chat_missing_usage_and_interruption_hold_reservations(self):
        callback = budget.BudgetChatCallback()
        params = {'model': 'fixture-mini', 'max_tokens': 1024}
        with self.scope():
            callback.on_chat_model_start({}, [[HumanMessage('fixture')]], run_id='one', invocation_params=params)
            with self.assertRaises(BudgetStop): callback.on_llm_end(LLMResult(generations=[]), run_id='one')
        key = self.ledger.report()['calls'][0]['id']
        self.ledger.reconcile(key, 0, 'Synthetic no-charge confirmation')
        self.ledger.resume('fixture next attempt')
        with self.scope():
            callback.on_chat_model_start({}, [[HumanMessage('fixture')]], run_id='two', invocation_params=params)
            callback.on_llm_error(GeneratorExit(), run_id='two')
        self.assertEqual(len(self.ledger.report()['calls']), 2)
        self.assertTrue(all(c['status'] != 'reserved' for c in self.ledger.report()['calls']))
        self.assertGreater(self.ledger.report()['held_nusd'], 0)

    def test_real_client_controls_and_disabled_defaults(self):
        with patch.object(graph, 'ChatOpenAI') as chat:
            graph._llm()
            options = chat.call_args.kwargs
            self.assertEqual((options['max_tokens'], options['max_retries'], options['timeout'], options['stream_usage']), (1024, 0, 60, True))
        with patch('boto3.client') as client:
            file_extract._textract_client()
            settings = client.call_args.kwargs['config']
            self.assertEqual(settings.retries['total_max_attempts'], 1)
            self.assertEqual((settings.connect_timeout, settings.read_timeout), (30, 30))
        with patch.dict(os.environ, {'RAG_EVAL_BUDGET_CONFIG': '', 'RAG_EVAL_BUDGET_LEDGER': ''}), patch.object(graph, 'ChatOpenAI') as chat:
            graph._llm()
            self.assertNotIn('max_tokens', chat.call_args.kwargs)
            self.assertNotIn('max_retries', chat.call_args.kwargs)

    def test_embedding_constructor_disables_sdk_retries(self):
        with patch.object(vector_store, 'OpenAIEmbeddings') as model, patch.object(vector_store, 'RedisStore'), patch.object(vector_store.CacheBackedEmbeddings, 'from_bytes_store'):
            vector_store.get_embeddings()
            self.assertEqual(model.call_args.kwargs['max_retries'], 0)
            self.assertEqual(model.call_args.kwargs['request_timeout'], 30)

    def test_complete_graph_fixture_all_calls_reserved_and_no_gold_in_chunks(self):
        from trace_verify import verify_trace
        run_application_fixture(self.root, complex_mode=True, always_fail=True, mixed_page=True)
        report = self.ledger.report()
        self.assertFalse(report['paused'])
        self.assertTrue(all(c['status'] == 'completed' for c in report['calls']))
        self.assertEqual({c['kind'] for c in report['calls']}, {'ocr', 'embedding', 'chat'})
        directory = self.root / self.settings['run_id']
        result = verify_trace(directory)
        self.assertEqual(result['status'], 'verified', result['issues'])
        self.assertEqual(result['warnings'], [])
        events = [json.loads(line) for path in directory.glob('events.*.jsonl') for line in path.read_text().splitlines()]
        starts = [e for e in events if e['event'] == 'model.start']
        self.assertEqual(len(starts), sum(c['kind'] == 'chat' for c in report['calls']))
        nodes = {e['data'].get('node') for e in events if e['event'] == 'graph.result'}
        self.assertTrue({'plan', 'execute', 'merge', 'validate', 'refine'} <= nodes)
        for chunk in [c for e in events if e['event'] == 'chunks.prepared' for c in e['data']['chunks']]:
            self.assertNotIn('How many participants', chunk['text'])
            self.assertNotIn('reference_answer', chunk['metadata'])
        for event in starts:
            reserved = [e for e in events if e['event'] == 'budget.reserved' and e['trace_id'] == event['trace_id'] and e['data']['kind'] == 'chat' and e['sequence'] < event['sequence']]
            self.assertTrue(reserved)
        self.assertEqual({e['data'].get('reason') for e in events if e['event'] == 'validation.route'}, {'fail', 'retry_limit'})

    def test_stream_budget_error_after_headers_and_disconnect(self):
        from app import main
        from langchain_core.messages import HumanMessage
        self.ledger.pause('fixture insufficient allowance')
        with self.scope(), patch.object(main, 'get_cached_response', return_value=None), patch.object(main, 'get_rag_app') as app:
            app.return_value.stream.side_effect = BudgetStop('fixture blocked')
            events = list(main._stream_answer('fixture', [HumanMessage('fixture')], 'owner-a'))
        self.assertTrue(any('"type": "error"' in e for e in events))
        self.assertFalse(any('"type": "done"' in e for e in events))
        # Verify the HTTP stream wrapper pauses even when the inner generator is
        # closed before an SDK model completion callback can run.
        application = main.create_app(token_verifier=lambda _: 'owner-a')
        def slow(*args):
            yield main._sse({'type': 'token', 'text': 'draft'})
            yield main._sse({'type': 'done', 'text': 'final'})
        self.ledger.resume('fixture disconnect check')
        with patch.object(main, '_stream_answer', side_effect=slow):
            response = application.test_client().post('/api/chat/stream', json={'messages': [{'role': 'user', 'content': 'fixture'}]}, headers={'Authorization': 'Bearer fixture'}, buffered=False)
            next(iter(response.response))
            response.close()
        self.assertTrue(self.ledger.report()['paused'])

    def test_runtime_profile_mismatch_and_mcp_disabled(self):
        from app.mcp_tools import get_mcp_tools
        self.assertEqual(get_mcp_tools(), [])
        with patch.object(config, 'CHUNK_SIZE', config.CHUNK_SIZE + 1):
            with self.assertRaises(BudgetStop): budget.runtime()

    def test_worker_budget_stop_is_not_retried_or_acknowledged(self):
        import worker
        message = {'Body': '{"job_id":"fixture"}', 'ReceiptHandle': 'receipt'}
        with patch.object(worker.sqs, 'receive_message', return_value={'Messages': [message]}), patch.object(worker, 'process_message', side_effect=BudgetStop('fixture stop')), patch.object(worker, 'mark_failed_if_last_attempt') as failed, patch.object(worker.sqs, 'delete_message') as ack, patch.object(worker, '_shutdown', False):
            with self.assertRaises(BudgetStop): worker.main()
            failed.assert_not_called(); ack.assert_not_called()

    def test_cached_pricing_reserved_without_discount_and_bad_chat_inputs_blocked(self):
        settings = fixture_config('cache-pricing')
        settings['chat_models']['fixture-mini']['cached_input_nusd_per_token'] = 0
        ledger = Ledger.initialize(self.root / 'cache.sqlite', settings)
        key = ledger.reserve('chat', 'fixture-mini', 10, 1024)
        self.assertEqual(ledger.report()['held_nusd'], 2058)
        ledger.settle(key, 10, 2, cached_input_tokens=5)
        self.assertEqual(ledger.report()['spent_nusd'], 9)
        callback = budget.BudgetChatCallback()
        with self.scope(), self.assertRaises(BudgetStop):
            callback.on_chat_model_start({}, [[HumanMessage('fixture')]], run_id='bad', invocation_params={'model': 'fixture-mini'})
        self.assertEqual(self.ledger.report()['calls'], [])
        self.assertTrue(self.ledger.report()['paused'])

    def test_pause_between_reservation_and_dispatch_blocks_provider_admission(self):
        key = self.ledger.reserve('embedding', 'fixture-embedding', 5)
        self.ledger.pause('fixture other process stopped the run')
        with self.assertRaises(BudgetStop): self.ledger.dispatch(key)
        report = self.ledger.report()
        self.assertEqual(report['held_nusd'], 0)
        self.assertEqual(report['spent_nusd'], 0)
        self.assertEqual(report['calls'][0]['status'], 'completed')
        self.assertTrue(any(e['action'] == 'cancelled_before_dispatch' for e in report['audit']))

    def test_embedding_cache_hit_is_not_a_provider_charge(self):
        from langchain_classic.embeddings import CacheBackedEmbeddings
        from langchain_core.embeddings import Embeddings
        from langchain_core.stores import InMemoryByteStore
        class FakeEmbeddings(Embeddings):
            def embed_documents(inner, texts):
                with self.scope():
                    budget.embedding_call(SimpleNamespace(create=lambda **kw: {'usage': {'prompt_tokens': 2}}), {'model': 'fixture-embedding', 'input': texts})
                return [[1., 0.] for _ in texts]
            def embed_query(inner, text):
                return inner.embed_documents([text])[0]
        store = tracing.EmbeddingStoreTrace(InMemoryByteStore())
        cached = CacheBackedEmbeddings.from_bytes_store(FakeEmbeddings(), store, namespace='fixture')
        with self.scope():
            cached.embed_documents(['repeated text'])
            cached.embed_documents(['repeated text'])
        self.assertEqual(len(self.ledger.report()['calls']), 1)


if __name__ == '__main__':
    unittest.main()
