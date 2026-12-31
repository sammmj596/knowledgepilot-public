from __future__ import annotations

import boto3
import json
import os

import logging
import time
import traceback
import uuid
from pathlib import Path
from io import BytesIO

from flask import Flask, Response, g, jsonify, request, send_file
from langchain_core.messages import AIMessage, HumanMessage

from app.config import OPENAI_API_KEY
from app.graph import get_rag_app, initial_rag_state
from app.ingestion import upload_document_file
from app.ingestion_jobs import list_ingestion_jobs, get_owned_ingestion_job
from app.object_store import download_bytes
from app.auth import AuthenticationError, AuthConfigurationError, require_owner, verify_access_token
from app.mcp_tools import mcp_load_error, mcp_tools_available
from app.semantic_cache import get_cached_response, cache_response, CACHE_INDEX_NAME as ANSWER_CACHE_INDEX
from app import tracing, evaluation_budget

# --- Logging setup -----------------------------------------------------
# Writes to backend/knowledgepilot.log, one line per request, in a fixed
# positional format so it's easy to `parse` in CloudWatch Logs Insights:
#   <ISO timestamp> METHOD /path STATUS LATENCYms
LOG_PATH = Path(__file__).resolve().parent.parent / "knowledgepilot.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(),  # keep console output too, for local dev
    ],
)
request_logger = logging.getLogger("knowledgepilot.requests")
error_logger = logging.getLogger("knowledgepilot.errors")


def _internal_error_id(where: str, exc: Exception) -> str:
    """Log an unexpected failure on the server and return a short id for the client to quote.

    Exception messages can carry credentials or request contents, so only the type and the code locations are logged.
    """
    request_id = uuid.uuid4().hex[:12]
    frames = " <- ".join(f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in reversed(traceback.extract_tb(exc.__traceback__)))
    error_logger.error("request_id=%s where=%s error_type=%s frames=%s", request_id, where, type(exc).__name__, frames)
    return request_id


def _internal_error_response(where: str, exc: Exception):
    request_id = _internal_error_id(where, exc)
    return jsonify({"error": "Internal server error", "request_id": request_id}), 500
# ------------------------------------------------------------------------

# --- Streaming helpers -------------------------------------------------
# These nodes produce candidate answers. Their text stays private until the
# final validation result is known, including every refinement attempt.
_ANSWER_NODES = {"generate", "merge", "refine"}
_VALIDATION_FALLBACK = (
    "I couldn't confidently verify an answer from the available documents. "
    "Try narrowing or rephrasing your question."
)

# Status line shown after a node finishes (describes what happens next).
_NEXT_STATUS = {
    "plan": "Searching documents\u2026",
    "execute": "Combining results\u2026",
    "retrieve": "Writing answer\u2026",
    "mcp_tools": "Writing answer\u2026",
    "merge": "Checking answer\u2026",
    "generate": "Checking answer\u2026",
    "refine": "Checking answer\u2026",
    "validate": "Finishing checks\u2026",
}


def _sse(event: dict) -> str:
    """Format one Server-Sent Event."""
    tracing.record("stream.event", sse=event)
    return f"data: {json.dumps(event)}\n\n"


def _answer_for_delivery(text: str, validation: str, retry_count: int) -> dict:
    """Fail closed at the public boundary; keep rejected drafts in private traces."""
    accepted = validation == "pass" and bool(text.strip())
    result = {
        "text": text if accepted else _VALIDATION_FALLBACK,
        "validation": validation or "unavailable",
        "fallback": not accepted,
    }
    tracing.record("chat.delivery", **result, retry_count=retry_count,
                   rejected_draft=text if not accepted else None)
    return result


def _to_lc_messages(messages_in: list) -> list:
    out = []
    for m in messages_in:
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), m.get("content")
        if role == "user" and isinstance(content, str):
            out.append(HumanMessage(content=content))
        elif role == "assistant" and isinstance(content, str):
            out.append(AIMessage(content=content))
    return out


def _stream_answer(question: str, lc_messages: list, owner_id: str):
    """Yield SSE events for one chat request."""
    try:
        cached_answer = get_cached_response(question, owner_id=owner_id)
        tracing.record("cache.answer.read", hit=cached_answer is not None, index=ANSWER_CACHE_INDEX)
        if cached_answer is not None:
            yield _sse({"type": "done", "text": cached_answer, "cached": True,
                        "validation": "pass", "fallback": False})
            return

        yield _sse({"type": "status", "text": "Planning\u2026"})
        final_text = ""
        validation = ""
        retry_count = 0

        for mode, data in get_rag_app().stream(
            initial_rag_state(lc_messages, owner_id=owner_id), stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                # Consume provider streaming internally (including usage callbacks),
                # but never expose generation, tool preambles, or revision tokens.
                continue
            elif mode == "updates":
                for node, update in (data or {}).items():
                    msgs = update.get("messages") if isinstance(update, dict) else None
                    if node in _ANSWER_NODES:
                        # Every new candidate must earn its own validation PASS.
                        final_text = ""
                        validation = ""
                        if msgs:
                            last = msgs[-1]
                            if isinstance(last, AIMessage) and not last.tool_calls:
                                final_text = (
                                    last.content if isinstance(last.content, str) else str(last.content)
                                )
                    if isinstance(update, dict):
                        retry_count = update.get("retry_count", retry_count)
                        if node == "validate":
                            validation = update.get("validation", "")
                    if node in _NEXT_STATUS:
                        yield _sse({"type": "status", "text": _NEXT_STATUS[node]})

        delivery = _answer_for_delivery(final_text, validation, retry_count)
        if not delivery["fallback"]:
            cache_response(question, delivery["text"], owner_id=owner_id)
            tracing.record("cache.answer.write", characters=len(delivery["text"]), index=ANSWER_CACHE_INDEX)
        # Stream only the completed, accepted answer (or fixed fallback), after
        # the graph finishes. No extra generation call or artificial delay.
        for offset in range(0, len(delivery["text"]), 256):
            yield _sse({"type": "token", "text": delivery["text"][offset:offset + 256]})
        yield _sse({"type": "done", **delivery})
    except Exception as e:  # headers are already sent, so report in-band
        evaluation_budget.pause_runtime("Chat stream failed; inspect trace and outstanding reservations")
        if isinstance(e, tracing.TraceWriteError):
            raise
        tracing.record("stream.error", error=tracing.error_info(e))
        request_id = _internal_error_id("chat.stream", e)
        yield _sse({"type": "error", "text": "Internal server error", "request_id": request_id})

# ------------------------------------------------------------------------

SQS_QUEUE_URL = os.environ["SQS_QUEUE_URL"]
sqs = boto3.client("sqs", region_name=os.environ.get("SQS_REGION", "us-west-1"))

def create_app(*, token_verifier=None) -> Flask:
    tracing.settings()  # Validate opt-in configuration without creating artifacts.
    evaluation_budget.validate_execution_mode()
    app = Flask(__name__)
    verifier = token_verifier or verify_access_token

    @app.before_request
    def _preflight_read_only():
        if os.environ.get("RAG_EVAL_PREFLIGHT_ONLY") == "1" and request.method not in {"GET", "HEAD", "OPTIONS"}:
            return jsonify({"error": "Preflight-only API: execution cap not approved"}), 403

    @app.before_request
    def _authenticate():
        if not (request.path == '/api' or request.path.startswith('/api/')) or request.path == '/api/health':
            return None
        parts = request.headers.get('Authorization', '').split()
        if len(parts) != 2 or parts[0].lower() != 'bearer':
            return jsonify({'error': 'Sign in to continue'}), 401, {'WWW-Authenticate': 'Bearer'}
        try:
            g.owner_id = require_owner(verifier(parts[1]))
        except AuthConfigurationError:
            return jsonify({'error': 'Sign-in is not configured'}), 503
        except (AuthenticationError, ValueError, KeyError):
            return jsonify({'error': 'Invalid or expired access token'}), 401, {'WWW-Authenticate': 'Bearer'}
        return None

    @app.before_request
    def _start_timer():
        request.start_time = time.time()
        g.trace_started_ns = time.perf_counter_ns()
        owner = getattr(g, "owner_id", None)
        if owner:
            try:
                state = tracing.begin_http(owner, request.headers.get("X-RAG-Eval-Case-ID"), request.method, request.path)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
            if state is not None:
                g.trace_state = state
                g.trace_restore = tracing.restore(state)
                g.trace_restore.__enter__()

    @app.after_request
    def _log_request(response):
        latency_ms = round((time.time() - getattr(request, "start_time", time.time())) * 1000, 2)
        request_logger.info(
            "%s %s %s %sms",
            request.method,
            request.path,
            response.status_code,
            latency_ms,
        )
        if request.path.startswith('/api/'):
            response.headers['Cache-Control'] = 'no-store'
        state = tracing.current() if getattr(g, "trace_state", None) else None
        if state is not None:
            started = g.trace_started_ns
            response.headers["X-RAG-Trace-ID"] = state["trace_id"]
            try:
                tracing.record("http.headers", status=response.status_code,
                               elapsed_ns=time.perf_counter_ns() - started, streamed=response.is_streamed)
                if response.is_streamed:
                    original = response.response
                    is_sse = response.mimetype == "text/event-stream"
                    status = response.status_code
                    finished = False

                    def finish(**data):
                        nonlocal finished
                        if not finished:
                            finished = True
                            tracing.finish_http(state, started, status=status, **data)

                    def stream():
                        done = False
                        error = False
                        first_answer = False
                        exhausted = False
                        with tracing.restore(state):
                            try:
                                for part in original:
                                    if is_sse:
                                        data = part.decode() if isinstance(part, bytes) else part
                                        event = json.loads(data.strip().removeprefix("data: "))
                                        if event.get("type") == "done":
                                            done = True
                                        if event.get("type") == "error":
                                            error = True
                                        if not first_answer and event.get("type") in {"token", "done"} and event.get("text"):
                                            first_answer = True
                                            tracing.record("stream.first_answer", event_type=event["type"],
                                                           elapsed_ns=time.perf_counter_ns() - started)
                                    yield part
                                exhausted = True
                            except GeneratorExit:
                                if is_sse and not done:
                                    evaluation_budget.pause_runtime("Answer stream disconnected before completion")
                                tracing.record("stream.disconnect")
                                raise
                            except BaseException as exc:
                                error = True
                                tracing.record("stream.transport_error", error=tracing.error_info(exc))
                                raise
                            finally:
                                try:
                                    if hasattr(original, "close"):
                                        original.close()
                                finally:
                                    finish(stream_complete=done if is_sse else exhausted,
                                           execution_error=error, disconnected=not (done if is_sse else exhausted) and not error)

                    response.response = stream()
                    response.call_on_close(lambda: finish(stream_complete=False, disconnected=True))
                else:
                    body = response.get_json(silent=True) if response.is_json else None
                    tracing.record("http.response", response=body)
                    tracing.finish_http(state, started, status=response.status_code, execution_error=response.status_code >= 400)
            finally:
                g.trace_restore.__exit__(None, None, None)
                g.trace_restore = None
        return response

    @app.teardown_request
    def _reset_trace(exc):
        restore = getattr(g, "trace_restore", None)
        if restore is not None:
            try:
                tracing.finish_http(tracing.current(), g.trace_started_ns, status=500,
                                    execution_error=True, error=tracing.error_info(exc) if exc else None)
            finally:
                restore.__exit__(None, None, None)
                g.trace_restore = None

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "openai_configured": bool(OPENAI_API_KEY),
                "mcp_web_search_enabled": mcp_tools_available(),
                "mcp_load_error": "unavailable" if mcp_load_error() else None,
            }
        )

    @app.get("/api/me")
    def current_user():
        return jsonify({"owner_id": g.owner_id})

    @app.post("/api/chat")
    def chat():
        payload = request.get_json(silent=True) or {}
        messages_in = payload.get("messages")
        if not isinstance(messages_in, list) or not messages_in:
            return jsonify({"error": "messages must be a non-empty list"}), 400
        lc_messages = []
        for m in messages_in:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            content = m.get("content")
            if role == "user" and isinstance(content, str):
                lc_messages.append(HumanMessage(content=content))
            elif role == "assistant" and isinstance(content, str):
                lc_messages.append(AIMessage(content=content))
        if not lc_messages or not isinstance(lc_messages[-1], HumanMessage):
            return jsonify({"error": "last message must be from user"}), 400

        owner_id = g.owner_id
        question = lc_messages[-1].content
        tracing.record("chat.input", messages=lc_messages)

        cached_answer = get_cached_response(question, owner_id=owner_id)
        tracing.record("cache.answer.read", hit=cached_answer is not None, index=ANSWER_CACHE_INDEX)
        if cached_answer is not None:
            return jsonify({
                "message": {"role": "assistant", "content": cached_answer},
                "cached": True, "validation": "pass", "fallback": False,
            })

        try:
            result = get_rag_app().invoke(initial_rag_state(lc_messages, owner_id=owner_id))
        except Exception as e:
            evaluation_budget.pause_runtime("Chat request failed; inspect reservations")
            return _internal_error_response("chat", e)
        out_msgs = result.get("messages") or []
        last = out_msgs[-1] if out_msgs else None
        if isinstance(last, AIMessage):
            text = last.content if isinstance(last.content, str) else str(last.content)
        else:
            text = ""

        delivery = _answer_for_delivery(text, result.get("validation", ""), result.get("retry_count", 0))
        if not delivery["fallback"]:
            cache_response(question, delivery["text"], owner_id=owner_id)
            tracing.record("cache.answer.write", characters=len(delivery["text"]), index=ANSWER_CACHE_INDEX)
            
        return jsonify({"message": {"role": "assistant", "content": delivery["text"]},
                        "validation": delivery["validation"], "fallback": delivery["fallback"]})

    @app.post("/api/chat/stream")
    def chat_stream():
        """Same pipeline as /api/chat, but streamed as Server-Sent Events."""
        payload = request.get_json(silent=True) or {}
        messages_in = payload.get("messages")
        if not isinstance(messages_in, list) or not messages_in:
            return jsonify({"error": "messages must be a non-empty list"}), 400
        lc_messages = _to_lc_messages(messages_in)
        if not lc_messages or not isinstance(lc_messages[-1], HumanMessage):
            return jsonify({"error": "last message must be from user"}), 400

        tracing.record("chat.input", messages=lc_messages)
        return Response(
            _stream_answer(lc_messages[-1].content, lc_messages, g.owner_id),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # tell Nginx not to buffer this response
            },
        )

    @app.post("/api/ingest/file")
    def upload_file_route():
        """Save uploaded file to disk and create an ingestion job (no vector ingest)."""
        upload = request.files.get("file")
        if not upload or not upload.filename:
            return jsonify({"error": "file is required"}), 400
        source = request.form.get("source")
        source = source if isinstance(source, str) and source.strip() else None
        try:
            job = upload_document_file(
                upload.read(),
                filename=upload.filename,
                source=source,
                owner_id=g.owner_id,
            )
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        except Exception as e:
            evaluation_budget.pause_runtime("Chat request failed; inspect reservations")
            return _internal_error_response("ingest.upload", e)
        return jsonify(_job_upload_response(job, filename=upload.filename)), 201

    @app.post("/api/ingest/jobs/<job_id>/vectorize")
    def vectorize_job_route(job_id: str):
        """Queue a job for async vectorization via SQS."""
        job = get_owned_ingestion_job(job_id, owner_id=g.owner_id)
        if job is None:
            return jsonify({"error": f"Ingestion job not found: {job_id}"}), 404

        try:
            receipt = sqs.send_message(
                QueueUrl=SQS_QUEUE_URL,
                MessageBody=json.dumps({"job_id": job_id}),
            )
            tracing.link(job_id=job_id, sqs_message_id=receipt.get("MessageId"))
            tracing.record("queue.submitted", job_id=job_id, sqs_message_id=receipt.get("MessageId"))
        except Exception as e:
            evaluation_budget.pause_runtime("Chat request failed; inspect reservations")
            return _internal_error_response("ingest.vectorize", e)

        return jsonify(
            {
                "job_id": job["id"],
                "status": "queued",
                "source": job.get("source"),
                "file_path": job.get("file_path"),
            }
        ), 202

    @app.get("/api/ingest/jobs")
    def list_jobs_route():
        status = request.args.get("status")
        if status is not None and not isinstance(status, str):
            return jsonify({"error": "status must be a string"}), 400
        try:
            limit = int(request.args.get("limit", "50"))
        except ValueError:
            return jsonify({"error": "limit must be an integer"}), 400
        jobs = list_ingestion_jobs(owner_id=g.owner_id, status=status, limit=max(1, min(limit, 200)))
        # Stored error text is raw exception output; keep it on the server.
        jobs = [{**job, "error_message": "Indexing failed. See the server logs." if job.get("error_message") else None}
                for job in jobs]
        return jsonify({"jobs": jobs})

    @app.get('/api/ingest/jobs/<job_id>/file')
    def download_file_route(job_id: str):
        job = get_owned_ingestion_job(job_id, owner_id=g.owner_id)
        if job is None or not job.get('file_path'):
            return jsonify({'error': 'File not found'}), 404
        try:
            data = download_bytes(job['file_path'])
        except FileNotFoundError:
            return jsonify({'error': 'File not found'}), 404
        filename = Path((job.get('metadata') or {}).get('filename') or job['file_path']).name
        return send_file(BytesIO(data), download_name=filename, as_attachment=True,
                         mimetype='application/octet-stream', max_age=0)

    return app


def _job_upload_response(job: dict, *, filename: str | None = None) -> dict:
    return {
        "job_id": job["id"],
        "status": job["status"],
        "source": job.get("source"),
        "file_path": job.get("file_path"),
        "filename": filename,
    }


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
