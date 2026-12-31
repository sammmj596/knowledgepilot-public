"""A 500 must not carry exception text, a stack trace or file paths; it carries a generic message and a request id that matches the server log.
The public health route and the job list must not carry stored error text either.

Offline: Flask's test client, fake token verifier, fake graph/queue/upload failures that raise messages full of internal detail.
    cd backend && SQS_QUEUE_URL=x OPENAI_API_KEY=x AWS_ACCESS_KEY_ID=offline AWS_SECRET_ACCESS_KEY=offline AWS_EC2_METADATA_DISABLED=true .venv/bin/python -m unittest tests.test_error_responses -v
"""
from __future__ import annotations

import asyncio
import contextlib
import http.server
import io
import json
import logging
import re
import socket
import threading
import unittest
from unittest.mock import Mock, patch

from app import graph, main, mcp_tools

SECRET = "OpenSearchConnectionError host=10.0.3.7:9200 index=secret_idx at /Users/someone/app/vector_store.py line 42 Traceback (most recent call last)"
LEAK = re.compile(r"Traceback|/Users/|\.py\b|10\.0\.3\.7|secret_idx|OpenSearchConnectionError|File \"|line \d+", re.I)
HEADERS = {"Authorization": "Bearer t"}
CHAT = {"messages": [{"role": "user", "content": "hello"}]}


class Base(unittest.TestCase):
    def setUp(self):
        self.app = main.create_app(token_verifier=lambda token: "owner-a")
        self.client = self.app.test_client()
        for p in (patch.object(main, "get_cached_response", return_value=None), patch.object(main.evaluation_budget, "pause_runtime"), patch.object(main.tracing, "record")):
            p.start()
            self.addCleanup(p.stop)

    def assert_clean_500(self, response, logs):
        self.assertEqual(response.status_code, 500)
        body = response.get_data(as_text=True)
        self.assertNotRegex(body, LEAK)
        data = json.loads(body)
        self.assertEqual(set(data), {"error", "request_id"})
        self.assertEqual(data["error"], "Internal server error")
        self.assertRegex(data["request_id"], r"^[0-9a-f]{12}$")
        entries = [r for r in logs.records if f"request_id={data['request_id']}" in r.getMessage()]
        self.assertEqual(len(entries), 1, "exactly one server log entry carries the request id")
        self.assertIn("error_type=RuntimeError", entries[0].getMessage())             # type and code locations are logged
        self.assertNotIn("10.0.3.7", entries[0].getMessage())                          # exception text is not
        self.assertIsNone(entries[0].exc_info)
        return data["request_id"]


class FiveHundreds(Base):
    def test_chat_500_has_no_exception_text_and_the_id_matches_the_log(self):
        graph = Mock()
        graph.invoke.side_effect = RuntimeError(SECRET)
        with patch.object(main, "get_rag_app", return_value=graph), self.assertLogs("knowledgepilot.errors", level="ERROR") as logs:
            r = self.client.post("/api/chat", json=CHAT, headers=HEADERS)
        self.assert_clean_500(r, logs)

    def test_upload_500(self):
        with patch.object(main, "upload_document_file", side_effect=RuntimeError(SECRET)), self.assertLogs("knowledgepilot.errors", level="ERROR") as logs:
            r = self.client.post("/api/ingest/file", data={"file": (io.BytesIO(b"x"), "a.pdf")}, headers=HEADERS, content_type="multipart/form-data")
        self.assert_clean_500(r, logs)

    def test_vectorize_500(self):
        with patch.object(main, "get_owned_ingestion_job", return_value={"id": "j1"}), patch.object(main.sqs, "send_message", side_effect=RuntimeError(SECRET)), \
                self.assertLogs("knowledgepilot.errors", level="ERROR") as logs:
            r = self.client.post("/api/ingest/jobs/j1/vectorize", headers=HEADERS)
        self.assert_clean_500(r, logs)

    def test_two_failures_get_different_ids(self):
        graph = Mock()
        graph.invoke.side_effect = RuntimeError(SECRET)
        with patch.object(main, "get_rag_app", return_value=graph), self.assertLogs("knowledgepilot.errors", level="ERROR"):
            a = self.client.post("/api/chat", json=CHAT, headers=HEADERS).get_json()["request_id"]
            b = self.client.post("/api/chat", json=CHAT, headers=HEADERS).get_json()["request_id"]
        self.assertNotEqual(a, b)

    def test_stream_error_event_has_no_exception_text_and_the_id_matches_the_log(self):
        graph = Mock()
        graph.stream.side_effect = RuntimeError(SECRET)
        with patch.object(main, "get_rag_app", return_value=graph), self.assertLogs("knowledgepilot.errors", level="ERROR") as logs:
            r = self.client.post("/api/chat/stream", json=CHAT, headers=HEADERS)
            body = r.get_data(as_text=True)
        self.assertNotRegex(body, LEAK)
        events = [json.loads(l.removeprefix("data: ")) for l in body.split("\n\n") if l.startswith("data: ")]
        err = [e for e in events if e["type"] == "error"]
        self.assertEqual(len(err), 1)
        self.assertEqual(err[0]["text"], "Internal server error")
        self.assertTrue(any(f"request_id={err[0]['request_id']}" in rec.getMessage() for rec in logs.records))


class OtherResponsesHideStoredErrorText(Base):
    def test_health_reports_an_mcp_failure_without_its_text(self):
        with patch.object(main, "mcp_tools_available", return_value=False), patch.object(main, "mcp_load_error", return_value=SECRET):
            r = self.client.get("/api/health")
        self.assertNotRegex(r.get_data(as_text=True), LEAK)
        self.assertEqual(r.get_json()["mcp_load_error"], "unavailable")

    def test_health_reports_no_mcp_failure_as_null(self):
        with patch.object(main, "mcp_tools_available", return_value=False), patch.object(main, "mcp_load_error", return_value=None):
            r = self.client.get("/api/health")
        self.assertIsNone(r.get_json()["mcp_load_error"])

    def test_job_list_hides_stored_error_text(self):
        jobs = [{"id": "j1", "error_message": SECRET}, {"id": "j2", "error_message": None}]
        with patch.object(main, "list_ingestion_jobs", return_value=jobs):
            r = self.client.get("/api/ingest/jobs", headers=HEADERS)
        self.assertNotRegex(r.get_data(as_text=True), LEAK)
        self.assertEqual([j["error_message"] for j in r.get_json()["jobs"]], ["Indexing failed. See the server logs.", None])


class HandledResponsesAreUnchanged(Base):
    def test_validation_and_not_found_and_auth_responses(self):
        r = self.client.post("/api/chat", json={"messages": []}, headers=HEADERS)
        self.assertEqual((r.status_code, r.get_json()), (400, {"error": "messages must be a non-empty list"}))
        r = self.client.post("/api/chat", json={"messages": [{"role": "assistant", "content": "x"}]}, headers=HEADERS)
        self.assertEqual((r.status_code, r.get_json()), (400, {"error": "last message must be from user"}))
        r = self.client.post("/api/ingest/file", data={}, headers=HEADERS, content_type="multipart/form-data")
        self.assertEqual((r.status_code, r.get_json()), (400, {"error": "file is required"}))
        with patch.object(main, "get_owned_ingestion_job", return_value=None):
            r = self.client.post("/api/ingest/jobs/zzz/vectorize", headers=HEADERS)
        self.assertEqual((r.status_code, r.get_json()), (404, {"error": "Ingestion job not found: zzz"}))
        r = self.client.post("/api/chat", json=CHAT)
        self.assertEqual(r.status_code, 401)
        self.assertEqual(r.get_json(), {"error": "Sign in to continue"})

    def test_a_value_error_on_upload_is_still_a_400_with_its_message(self):
        with patch.object(main, "upload_document_file", side_effect=ValueError("file is empty")):
            r = self.client.post("/api/ingest/file", data={"file": (io.BytesIO(b"x"), "a.pdf")}, headers=HEADERS, content_type="multipart/form-data")
        self.assertEqual((r.status_code, r.get_json()), (400, {"error": "file is empty"}))

    def test_no_error_log_is_written_for_handled_4xx(self):
        with self.assertNoLogs("knowledgepilot.errors", level="ERROR"):
            self.client.post("/api/chat", json={"messages": []}, headers=HEADERS)
            self.client.post("/api/ingest/file", data={}, headers=HEADERS, content_type="multipart/form-data")


class FakeMcpServer(http.server.BaseHTTPRequestHandler):
    """A localhost stand-in for the web-search MCP server. `mode` picks which step fails."""
    mode = "ok"
    seen: list = []

    def log_message(self, *args):
        pass

    def _reply(self, status, payload=None):
        body = json.dumps(payload).encode() if payload is not None else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reply(405)

    def do_DELETE(self):
        self._reply(200)

    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        method = message.get("method", "")
        type(self).seen.append(method)
        if self.mode == "forbidden":
            return self._reply(403)
        if "id" not in message:
            return self._reply(202)
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "initialize":
            if self.mode == "init_error":
                return self._reply(200, {**reply, "error": {"code": -32603, "message": "synthetic failure"}})
            reply["result"] = {"protocolVersion": message["params"]["protocolVersion"], "capabilities": {"tools": {}},
                               "serverInfo": {"name": "fake", "version": "1"}}
        elif method == "tools/list":
            reply["result"] = {"tools": [{"name": "fake_search", "inputSchema": {"type": "object", "properties": {}}}]}
        elif self.mode == "call_fails":
            return self._reply(500)
        else:
            reply["result"] = {"content": [{"type": "text", "text": "ok"}]}
        return self._reply(200, reply)


class McpCredentialIsNeverLogged(unittest.TestCase):
    """Helper-level checks of the disabled web-search loader, switched on only inside these tests.

    The web-search URL carries the API key; it must not reach application logs, output or the health route.
    """

    KEY = "tvly-SYNTHETIC-NOT-A-KEY"

    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeMcpServer)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        FakeMcpServer.mode, FakeMcpServer.seen = "ok", []
        enabled = patch.object(mcp_tools, "WEB_SEARCH_ENABLED", True)
        enabled.start()
        self.addCleanup(enabled.stop)
        self.use_port(self.server.server_port)
        for name in ("_mcp_tools", "_mcp_load_error"):
            p = patch.object(mcp_tools, name, None)
            p.start()
            self.addCleanup(p.stop)
        self.captured = io.StringIO()
        handler = logging.StreamHandler(self.captured)
        root = logging.getLogger()
        level = root.level
        root.addHandler(handler)
        root.setLevel(logging.INFO)  # the level the API runs at
        self.addCleanup(root.setLevel, level)
        self.addCleanup(root.removeHandler, handler)
        for redirect in (contextlib.redirect_stdout(self.captured), contextlib.redirect_stderr(self.captured)):
            redirect.__enter__()
            self.addCleanup(redirect.__exit__, None, None, None)

    def use_port(self, port):
        config = {"tavily": {"transport": "http", "url": f"http://127.0.0.1:{port}/mcp/?tavilyApiKey={self.KEY}"}}
        p = patch.object(mcp_tools, "_mcp_client_config", return_value=config)
        allow_all = patch.object(mcp_tools, "MCP_ENABLED_TOOLS", "")
        allow_all.start()
        self.addCleanup(allow_all.stop)
        p.start()
        self.addCleanup(p.stop)

    def assert_key_absent(self, expected_error):
        health = main.create_app(token_verifier=lambda token: "owner-a").test_client().get("/api/health")
        self.assertNotIn(self.KEY, health.get_data(as_text=True))
        self.assertEqual(health.get_json()["mcp_load_error"], expected_error)
        self.assertNotIn(self.KEY, self.captured.getvalue())

    def test_successful_connection_and_tool_call(self):
        tools = mcp_tools.get_mcp_tools()
        self.assertEqual([tool.name for tool in tools], ["fake_search"])
        asyncio.run(tools[0].ainvoke({}))
        self.assertIn("tools/call", FakeMcpServer.seen)
        self.assert_key_absent(None)

    def test_rejected_connection(self):
        FakeMcpServer.mode = "forbidden"
        self.assertEqual(mcp_tools.get_mcp_tools(), [])
        self.assertTrue(FakeMcpServer.seen)
        self.assert_key_absent("unavailable")

    def test_initialization_error(self):
        FakeMcpServer.mode = "init_error"
        self.assertEqual(mcp_tools.get_mcp_tools(), [])
        self.assertIn("initialize", FakeMcpServer.seen)
        self.assert_key_absent("unavailable")

    def test_unreachable_server(self):
        closed = socket.socket()
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
        closed.close()
        self.use_port(port)
        self.assertEqual(mcp_tools.get_mcp_tools(), [])
        self.assert_key_absent("unavailable")

    def test_failed_tool_call(self):
        FakeMcpServer.mode = "call_fails"
        tools = mcp_tools.get_mcp_tools()
        with self.assertRaises(Exception):
            asyncio.run(tools[0].ainvoke({}))
        self.assertIn("tools/call", FakeMcpServer.seen)
        self.assert_key_absent(None)


class WebSearchIsDisabled(unittest.TestCase):
    """This release ships without web search: no key or setting may register, call or contact it."""

    KEY = "tvly-SYNTHETIC-NOT-A-KEY"

    def setUp(self):
        for name in ("_mcp_tools", "_mcp_load_error"):
            self.start(patch.object(mcp_tools, name, None))
        self.attempts = []

        def refuse(*args, **kwargs):
            self.attempts.append("network")
            raise OSError("no network in this test")

        self.start(patch.object(socket, "getaddrinfo", refuse))
        self.start(patch.object(socket.socket, "connect", refuse))
        self.captured = io.StringIO()
        handler = logging.StreamHandler(self.captured)
        root = logging.getLogger()
        level = root.level
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        self.addCleanup(root.setLevel, level)
        self.addCleanup(root.removeHandler, handler)

    def start(self, patcher):
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def assert_disabled(self):
        self.assertEqual(mcp_tools.get_mcp_tools(), [])
        self.assertFalse(mcp_tools.mcp_tools_available())
        self.assertIsNone(mcp_tools.mcp_load_error())
        nodes = set(graph.build_rag_graph().get_graph().nodes)
        self.assertLessEqual({"plan", "execute", "merge", "retrieve", "generate", "validate", "refine"}, nodes)
        self.assertNotIn("mcp_tools", nodes)
        model = Mock()
        with patch.object(graph, "_generate_llm", None), patch.object(graph, "_llm", return_value=model):
            self.assertIs(graph._get_generate_llm(), model)
        model.bind_tools.assert_not_called()
        health = main.create_app(token_verifier=lambda token: "owner-a").test_client().get("/api/health")
        self.assertFalse(health.get_json()["mcp_web_search_enabled"])
        self.assertIsNone(health.get_json()["mcp_load_error"])
        self.assertEqual(self.attempts, [])
        for text in (health.get_data(as_text=True), self.captured.getvalue()):
            self.assertNotIn(self.KEY, text)

    def test_unavailable_without_a_key(self):
        self.start(patch.object(mcp_tools, "TAVILY_API_KEY", ""))
        self.assert_disabled()

    def test_a_key_does_not_enable_it(self):
        self.start(patch.object(mcp_tools, "TAVILY_API_KEY", self.KEY))
        for allowed in ("tavily_search", ""):
            with patch.object(mcp_tools, "MCP_ENABLED_TOOLS", allowed):
                self.assert_disabled()


if __name__ == "__main__":
    unittest.main()
