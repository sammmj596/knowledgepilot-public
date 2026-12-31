"""Opt-in local evaluation tracing; no model, network, or scoring side effects."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.stores import BaseStore

TRACE_ROOT = Path(__file__).resolve().parents[1] / "evaluation" / "openrag"
_current = ContextVar("rag_trace", default=None)
_lock = threading.RLock()
_sequences = {}
_initialized = set()
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_SECRET_KEYS = {"authorization", "api_key", "openai_api_key", "password", "secret", "token",
                "access_token", "refresh_token", "aws_secret_access_key", "aws_session_token"}


class TraceWriteError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    directory: Path
    run_id: str
    owners: frozenset[str]


def settings():
    values = [os.environ.get(k, "") for k in ("RAG_TRACE_DIR", "RAG_TRACE_RUN_ID", "RAG_TRACE_OWNER_IDS")]
    if not any(values):
        return None
    if not all(values) or not _ID.fullmatch(values[1]):
        raise ValueError("Tracing requires a directory, valid run ID, and owner allowlist")
    directory = Path(values[0]).resolve()
    if not directory.is_relative_to(TRACE_ROOT.resolve()):
        raise ValueError("Trace directory must be inside backend/evaluation/openrag")
    owners = json.loads(values[2])
    if not isinstance(owners, list) or not owners or any(not isinstance(o, str) or not _ID.fullmatch(o) for o in owners):
        raise ValueError("RAG_TRACE_OWNER_IDS must be a nonempty JSON array of owner IDs")
    return Settings(directory, values[1], frozenset(owners))


def active():
    return _current.get() is not None


def current():
    return _current.get()


def digest(value):
    return hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()


def error_info(exc):
    text = str(exc)
    for key in ("OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "MYSQL_PASSWORD", "OPENSEARCH_PASSWORD",
                "TAVILY_API_KEY", "REDIS_URL"):
        secret = os.environ.get(key)
        if secret:
            text = text.replace(secret, "[REDACTED]")
    return {"type": type(exc).__name__, "message": text}


def serial(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): "[REDACTED]" if str(k).lower() in _SECRET_KEYS else
                error_info(RuntimeError(v))["message"] if str(k).lower() == "error" and isinstance(v, str) else serial(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if hasattr(value, "content") and hasattr(value, "type"):
        return {"role": value.type, "content": serial(value.content),
                "tool_calls": serial(getattr(value, "tool_calls", None))}
    raise TypeError(f"Unsupported trace value type: {type(value).__name__}")


def _write(path, data, append=False):
    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if append else os.O_EXCL)
    fd = os.open(path, flags, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "a" if append else "w", encoding="utf-8") as handle:
        handle.write(json.dumps(serial(data), ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def _initialize(config):
    directory = config.directory / config.run_id
    key = (str(directory), os.getpid())
    if key in _initialized:
        return directory
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(directory, 0o700)
    manifest = {"schema_version": 1, "run_id": config.run_id,
                "purpose": "Evaluation observation only; no permission to spend or benchmark scores",
                "format": "Per-process append-only JSONL; join requests/worker attempts by job_id and sqs_message_id"}
    path = directory / "trace_manifest.json"
    try:
        _write(path, manifest)
    except FileExistsError:
        if json.loads(path.read_text()) != manifest:
            raise TraceWriteError("Trace manifest is incompatible with this run")
    from app import config as runtime
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
                                  capture_output=True, text=True, check=False)
    except OSError:
        revision = None  # Source hashes still identify container installs without git.
    source_paths = list(Path(__file__).parent.glob("*.py")) + [Path(__file__).resolve().parents[1] / "worker.py"]
    process = {"schema_version": 1, "run_id": config.run_id, "process_id": os.getpid(),
               "git_revision": revision.stdout.strip() if revision is not None and revision.returncode == 0 else None,
               "settings": {name: getattr(runtime, name) for name in
                            ("CHUNK_SIZE", "CHUNK_OVERLAP", "RETRIEVAL_K", "RAG_MAX_RETRIES", "MAX_SUB_QUESTIONS", "COLLECTION_NAME", "RETRIEVAL_MODE")},
               "model": "gpt-4o-mini", "embedding_model": "text-embedding-3-small",
               "reranker": "disabled", "bm25": "disabled" if runtime.RETRIEVAL_MODE == "dense" else "enabled",
               "versions": {name: importlib.metadata.version(name) for name in ("langchain-core", "langchain-openai", "pypdf", "openai")},
               "source_hashes": {str(p.relative_to(Path(__file__).resolve().parents[1])): digest(p.read_bytes()) for p in source_paths}}
    from app import evaluation_budget
    budget = evaluation_budget.runtime()
    if budget is not None:
        process["evaluation_budget"] = {"config_hash": budget.hash,
            "cap_nusd": budget.config["cap_nusd"], "prices_status": budget.config["prices_status"],
            "profile": budget.config["profile"]}
    try:
        _write(directory / f"process.{os.getpid()}.json", process)
    except FileExistsError:
        existing = json.loads((directory / f"process.{os.getpid()}.json").read_text())
        if existing != process:
            raise TraceWriteError("Process settings/source changed; use a new trace run")
    _initialized.add(key)
    return directory


def record(event, **payload):
    state = current()
    if state is None:
        return
    try:
        with _lock:
            directory = _initialize(state["settings"])
            key = (str(directory), os.getpid())
            _sequences[key] = _sequences.get(key, 0) + 1
            item = {"schema_version": 1, "event": event, "run_id": state["settings"].run_id,
                    "trace_id": state["trace_id"], "span_id": state.get("span_id"),
                    "parent_span_id": state.get("parent_span_id"), "stage": state.get("stage"),
                    "owner_id": state["owner_id"], "case_id": state.get("case_id"),
                    "job_id": state.get("job_id"), "sqs_message_id": state.get("sqs_message_id"),
                    "process_id": os.getpid(), "thread_id": threading.get_ident(), "sequence": _sequences[key],
                    "utc": datetime.now(timezone.utc).isoformat(), "monotonic_ns": time.perf_counter_ns(),
                    "data": payload}
            _write(directory / f"events.{os.getpid()}.jsonl", item, append=True)
    except TraceWriteError:
        raise
    except Exception as exc:
        raise TraceWriteError(f"Could not persist trace event {event}: {type(exc).__name__}") from exc


@contextmanager
def request_scope(owner_id, *, case_id=None, job_id=None, sqs_message_id=None):
    config = settings()
    if config is None or owner_id not in config.owners:
        yield None
        return
    if case_id is not None and (not isinstance(case_id, str) or not _ID.fullmatch(case_id)):
        raise ValueError("Invalid evaluation case ID")
    state = {"settings": config, "owner_id": owner_id, "trace_id": uuid4().hex,
             "case_id": case_id, "job_id": job_id, "sqs_message_id": sqs_message_id}
    token = _current.set(state)
    try:
        with span("request"):
            yield current()
    finally:
        _current.reset(token)


@contextmanager
def restore(state):
    token = _current.set(state)
    try:
        yield
    finally:
        _current.reset(token)


def link(**fields):
    if active():
        _current.set({**current(), **fields})


def begin_http(owner_id, case_id, method, path):
    config = settings()
    if config is None or owner_id not in config.owners:
        return None
    if case_id is not None and not _ID.fullmatch(case_id):
        raise ValueError("Invalid evaluation case ID")
    state = {"settings": config, "owner_id": owner_id, "trace_id": uuid4().hex,
             "span_id": uuid4().hex, "parent_span_id": None, "stage": "http",
             "case_id": case_id, "job_id": None, "sqs_message_id": None}
    with restore(state):
        record("span.start", attributes={"method": method, "path": path})
    return state


def finish_http(state, started_ns, **result):
    with restore(state):
        record("http.end", elapsed_ns=time.perf_counter_ns() - started_ns, **result)
        record("span.end", elapsed_ns=time.perf_counter_ns() - started_ns)


@contextmanager
def span(stage, **attributes):
    if not active():
        yield
        return
    parent = current()
    token = _current.set({**parent, "stage": stage, "span_id": uuid4().hex,
                          "parent_span_id": parent.get("span_id")})
    started = time.perf_counter_ns()
    try:
        record("span.start", attributes=attributes)
        try:
            yield
        except BaseException as exc:
            record("span.error", error=error_info(exc), elapsed_ns=time.perf_counter_ns() - started)
            raise
        else:
            record("span.end", elapsed_ns=time.perf_counter_ns() - started)
    finally:
        _current.reset(token)


def submit(pool, function, *args):
    # Copy separately for each submission: one Context cannot run concurrently.
    return pool.submit(copy_context().run, function, *args)


def graph_node(name, function):
    def wrapped(state):
        with span("graph." + name, retry_count=state.get("retry_count"), is_complex=state.get("is_complex")):
            result = function.invoke(state) if hasattr(function, "invoke") else function(state)
            record("graph.result", node=name, update=result)
            return result
    wrapped.__name__ = name
    return wrapped


def document_record(document, *, index):
    meta = dict(document.metadata)
    reference = {"index": index, "owner_id": meta.get("owner_id"), "job_id": meta.get("job_id"),
                 "attempt_id": meta.get("attempt_id"), "chunk_index": meta.get("chunk_index"),
                 "text_sha256": digest(document.page_content)}
    return {"chunk_ref": digest(json.dumps(reference, sort_keys=True)), **reference,
            "opensearch_id": getattr(document, "id", None), "text": document.page_content, "metadata": meta}


class ChatTraceCallback(BaseCallbackHandler):
    raise_error = True
    run_inline = True

    def __init__(self):
        self.calls = {}
        self.lock = threading.Lock()

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        if not active():
            return
        params = kwargs.get("invocation_params") or {}
        allowed = {k: params[k] for k in ("model", "model_name", "temperature", "top_p", "max_tokens", "max_completion_tokens",
                   "stop", "response_format", "tools", "tool_choice", "stream", "seed", "service_tier") if k in params}
        record("model.start", call_id=str(run_id), messages=messages, parameters=allowed)
        with self.lock:
            self.calls[run_id] = (current(), time.perf_counter_ns())

    def on_llm_end(self, response, *, run_id, **kwargs):
        with self.lock:
            call = self.calls.pop(run_id, None)
        if call is None:
            return
        state, started = call
        generations = [g for batch in response.generations for g in batch]
        outputs = []
        for gen in generations:
            message = getattr(gen, "message", None)
            outputs.append({"message": message if message is not None else getattr(gen, "text", ""),
                            "usage": getattr(message, "usage_metadata", None),
                            "generation_info": getattr(gen, "generation_info", None),
                            "response_metadata": {k: v for k, v in (getattr(message, "response_metadata", None) or {}).items()
                                                  if k in ("model_name", "model", "finish_reason", "token_usage", "system_fingerprint")}})
        llm = response.llm_output or {}
        with restore(state):
            resolved = llm.get("model_name") or next((x["response_metadata"].get("model_name") or x["response_metadata"].get("model")
                                                      for x in outputs if x["response_metadata"].get("model_name") or x["response_metadata"].get("model")), None)
            record("model.end", call_id=str(run_id), outputs=outputs,
                   usage=llm.get("token_usage"), resolved_model=resolved,
                   usage_status="reported" if llm.get("token_usage") or any(x["usage"] for x in outputs) else "unknown",
                   truncated=any((x["generation_info"] or {}).get("finish_reason") == "length" or x["response_metadata"].get("finish_reason") == "length" for x in outputs),
                   elapsed_ns=time.perf_counter_ns() - started)

    def on_llm_error(self, error, *, run_id, **kwargs):
        with self.lock:
            call = self.calls.pop(run_id, None)
        if call is not None:
            with restore(call[0]):
                record("model.error", call_id=str(run_id), error=error_info(error), usage_status="unknown",
                       elapsed_ns=time.perf_counter_ns() - call[1])


def chat_callbacks():
    from app import evaluation_budget
    callbacks = [ChatTraceCallback()] if settings() is not None else []
    if evaluation_budget.configured():
        # Gate first: failed reservations must not reach the model provider.
        callbacks.insert(0, evaluation_budget.BudgetChatCallback())
    return callbacks


class EmbeddingClientTrace:
    def _create(self, **kwargs):
        from app.evaluation_budget import embedding_call
        return embedding_call(self.client, kwargs)

    def __init__(self, client):
        self.client = client

    def create(self, **kwargs):
        if not active():
            return self._create(**kwargs)
        with span("embedding.provider", model=kwargs.get("model")):
            record("embedding.start", request={k: kwargs[k] for k in ("model", "input", "dimensions", "encoding_format") if k in kwargs},
                   network_attempt_count="unknown; SDK retry policy unchanged")
            try:
                response = self._create(**kwargs)
            except Exception as exc:
                record("embedding.error", error=error_info(exc), usage_status="unknown")
                raise
            usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
            model = response.get("model") if isinstance(response, dict) else getattr(response, "model", None)
            if usage is not None and hasattr(usage, "model_dump"):
                usage = usage.model_dump()
            record("embedding.end", usage=usage, resolved_model=model,
                   usage_status="reported" if usage else "unknown")
            return response


class EmbeddingStoreTrace(BaseStore[str, bytes]):
    def __init__(self, store):
        self.store = store

    def mget(self, keys):
        values = self.store.mget(keys)
        record("cache.embedding.read", requested=len(keys), hits=sum(v is not None for v in values),
               misses=sum(v is None for v in values))
        return values

    def mset(self, pairs):
        pairs = list(pairs)
        result = self.store.mset(pairs)
        record("cache.embedding.write", count=len(pairs))
        return result

    def mdelete(self, keys):
        return self.store.mdelete(keys)

    def yield_keys(self, prefix=None):
        return self.store.yield_keys(prefix=prefix)
