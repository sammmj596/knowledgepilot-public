"""Offline tests for withholding drafts and failing closed at the API boundary."""
import json
import socket
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from app import main, semantic_cache


class ValidatedDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(socket.socket, 'connect', side_effect=AssertionError('Offline test')))
        self.stack.enter_context(patch.object(main, 'get_cached_response', return_value=None))
        self.cache_write = self.stack.enter_context(patch.object(main, 'cache_response'))
        self.trace = self.stack.enter_context(patch.object(main.tracing, 'record'))
        self.stack.enter_context(patch.object(main.evaluation_budget, 'pause_runtime'))
        self.graph = Mock()
        self.stack.enter_context(patch.object(main, 'get_rag_app', return_value=self.graph))

    def stream(self):
        return main._stream_answer('question', [HumanMessage(content='question')], 'owner-a')

    def parse(self, event):
        return json.loads(event.removeprefix('data: '))

    def update(self, node, **update):
        return 'updates', {node: update}

    def test_no_answer_tokens_until_final_validation_and_graph_completion(self):
        phase = {'value': 'running'}
        answer = 'Verified answer. ' * 40

        def run(*args, **kwargs):
            yield self.update('retrieve', context='private passage')
            yield 'messages', (AIMessageChunk(content='SECRET RAW DRAFT'), {'langgraph_node': 'generate'})
            yield self.update('generate', messages=[AIMessage(content='SECRET RAW DRAFT')])
            yield self.update('validate', validation='fail')
            yield 'messages', (AIMessageChunk(content='SECRET REVISION'), {'langgraph_node': 'refine'})
            yield self.update('refine', messages=[AIMessage(content=answer)], retry_count=1)
            yield self.update('validate', validation='pass')
            phase['value'] = 'completed'

        self.graph.stream.side_effect = run
        events = []
        for raw in self.stream():
            event = self.parse(raw)
            if phase['value'] != 'completed':
                self.assertEqual(event['type'], 'status')
            events.append(event)
        self.assertEqual(''.join(e['text'] for e in events if e['type'] == 'token'), answer)
        self.assertEqual(events[-1], {'type': 'done', 'text': answer, 'validation': 'pass', 'fallback': False})
        self.assertGreater(sum(e['type'] == 'token' for e in events), 1)
        self.assertNotIn('SECRET', json.dumps(events))
        self.assertNotIn('replace', [e['type'] for e in events])
        self.cache_write.assert_called_once_with('question', answer, owner_id='owner-a')

    def test_retry_exhaustion_returns_only_fallback_and_traces_rejected_draft(self):
        updates = []
        for node, count in [('merge', 0), ('refine', 1), ('refine', 2)]:
            updates.extend([self.update(node, messages=[AIMessage(content='rejected draft')], retry_count=count),
                            self.update('validate', validation='fail')])
        self.graph.stream.return_value = updates
        events = [self.parse(raw) for raw in self.stream()]
        self.assertEqual(events[-1]['text'], main._VALIDATION_FALLBACK)
        self.assertTrue(events[-1]['fallback'])
        self.assertNotIn('rejected draft', json.dumps(events))
        self.cache_write.assert_not_called()
        delivery = [call.kwargs for call in self.trace.call_args_list if call.args == ('chat.delivery',)]
        self.assertEqual(delivery[0]['rejected_draft'], 'rejected draft')
        self.assertEqual(delivery[0]['retry_count'], 2)

    def test_missing_validation_empty_answer_and_stale_pass_fail_closed(self):
        sequences = [
            [self.update('generate', messages=[AIMessage(content='unvalidated')])],
            [self.update('validate', validation='pass')],
            [self.update('generate', messages=[AIMessage(content='earlier')]),
             self.update('validate', validation='pass'),
             self.update('refine', messages=[AIMessage(content='later unchecked')])],
            [self.update('generate', messages=[AIMessage(content='  ')]),
             self.update('validate', validation='pass')],
        ]
        for updates in sequences:
            with self.subTest(updates=updates):
                self.graph.stream.return_value = updates
                events = [self.parse(raw) for raw in self.stream()]
                self.assertEqual(events[-1]['text'], main._VALIDATION_FALLBACK)
                self.assertTrue(events[-1]['fallback'])
        self.cache_write.assert_not_called()

    def test_tool_preamble_and_internal_tokens_never_escape(self):
        self.graph.stream.return_value = [
            ('messages', (AIMessageChunk(content='tool preamble'), {'langgraph_node': 'generate'})),
            self.update('generate', messages=[AIMessage(content='tool preamble', tool_calls=[
                {'name': 'search', 'args': {}, 'id': 'tool-1'}])]),
            self.update('mcp_tools', messages=[]),
            ('messages', (AIMessageChunk(content='private validation'), {'langgraph_node': 'validate'})),
            self.update('generate', messages=[AIMessage(content='accepted')]),
            self.update('validate', validation='pass'),
        ]
        events = [self.parse(raw) for raw in self.stream()]
        self.assertNotIn('preamble', json.dumps(events))
        self.assertNotIn('private validation', json.dumps(events))
        self.assertEqual(events[-1]['text'], 'accepted')

    def test_error_after_draft_never_emits_draft_or_caches_it(self):
        def run(*args, **kwargs):
            yield self.update('generate', messages=[AIMessage(content='private draft')])
            raise RuntimeError('fixture unavailable')
        self.graph.stream.side_effect = run
        events = [self.parse(raw) for raw in self.stream()]
        self.assertEqual(events[-1]['type'], 'error')
        self.assertTrue(all(e['type'] in {'status', 'error'} for e in events))
        self.assertNotIn('private draft', json.dumps(events))
        self.cache_write.assert_not_called()

    def test_plain_chat_has_same_delivery_gate(self):
        app = main.create_app(token_verifier=lambda _: 'owner-a')
        for validation in ['pass', 'fail', '']:
            with self.subTest(validation=validation):
                self.cache_write.reset_mock()
                self.graph.invoke.return_value = {'messages': [AIMessage(content='candidate')],
                                                  'validation': validation, 'retry_count': 2}
                response = app.test_client().post('/api/chat', headers={'Authorization': 'Bearer fixture'},
                                                  json={'messages': [{'role': 'user', 'content': 'question'}]})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json['message']['content'],
                                 'candidate' if validation == 'pass' else main._VALIDATION_FALLBACK)
                self.assertEqual(response.json['fallback'], validation != 'pass')
                self.assertEqual(self.cache_write.called, validation == 'pass')

    def test_validated_cache_hit_does_not_run_graph(self):
        with patch.object(main, 'get_cached_response', return_value='previously accepted'):
            events = [self.parse(raw) for raw in self.stream()]
        self.assertEqual(events, [{'type': 'done', 'text': 'previously accepted', 'cached': True,
                                   'validation': 'pass', 'fallback': False}])
        self.graph.stream.assert_not_called()
        self.cache_write.assert_not_called()
        self.assertTrue(semantic_cache.CACHE_INDEX_NAME.endswith('_validated_v1'))


if __name__ == '__main__':
    unittest.main()
