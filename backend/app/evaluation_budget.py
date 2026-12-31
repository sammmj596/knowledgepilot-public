"""Opt-in cross-process evaluation spending gate. No historical budget is imported."""
from __future__ import annotations

from contextlib import contextmanager, closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import fcntl
import threading
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler

NANO_USD = 1_000_000_000
OUTPUT_LIMIT = 1024


class BudgetStop(RuntimeError):
    """Stop evaluation without retrying a paid operation."""


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


_sessions = {}
_session_lock = threading.Lock()


def process_session(path):
    # OS-held advisory locks survive threads and release only on process exit.
    # No PID inspection, expiry-based release, or container PID assumptions.
    key = (str(path.resolve()), os.getpid())
    with _session_lock:
        if key not in _sessions:
            identity = uuid4().hex
            directory = path.parent / (path.name + '.sessions')
            directory.mkdir(mode=0o700, exist_ok=True)
            fd = os.open(directory / identity, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _sessions[key] = (identity, fd)
        return _sessions[key][0]


def session_alive(path, identity):
    if len(identity) != 32 or any(c not in '0123456789abcdef' for c in identity):
        raise BudgetStop('Invalid process session identity')
    session_path = path.parent / (path.name + '.sessions') / identity
    try:
        fd = os.open(session_path, os.O_RDWR)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def integer(value):
    if type(value) is not int or value < 0:
        raise BudgetStop('Expected a nonnegative integer monetary/token amount')
    return value


def validate_config(config):
    if config.get('schema_version') != 1 or not isinstance(config.get('run_id'), str):
        raise BudgetStop('Invalid evaluation budget configuration')
    integer(config['cap_nusd'])
    if not config.get('chat_models') or not config.get('embedding_models') or not config.get('ocr'):
        raise BudgetStop('Explicit chat, embedding and regional OCR prices required')
    for model, rates in config['chat_models'].items():
        integer(rates['input_nusd_per_token']); integer(rates['output_nusd_per_token'])
        if 'cached_input_nusd_per_token' in rates:
            integer(rates['cached_input_nusd_per_token'])
            if rates['cached_input_nusd_per_token'] > rates['input_nusd_per_token']:
                raise BudgetStop('Cached input price exceeds ordinary input price')
    for model, rates in config['embedding_models'].items():
        integer(rates['input_nusd_per_token'])
    for key, rate in config['ocr'].items():
        integer(rate)
    if config.get('prices_status') not in ('fixture', 'verified'):
        raise BudgetStop('Prices must be explicitly marked fixture or verified')
    if not config.get('price_sources') or not config.get('prices_checked_on'):
        raise BudgetStop('Pricing provenance required')
    return config


class Ledger:
    def __init__(self, path, config):
        self.path = Path(path)
        self.config = validate_config(config)
        self.hash = checksum(config)

    @classmethod
    def initialize(cls, path, config):
        ledger = cls(path, config)
        if config.get("prices_status") == "verified":
            approval_path = os.environ.get("RAG_EVAL_BUDGET_APPROVAL")
            if not approval_path:
                raise BudgetStop("Verified-price ledger requires explicit execution-cap approval")
            approval = json.loads(Path(approval_path).read_text())
            if (approval.get("approved") is not True or approval.get("config_hash") != ledger.hash or
                    approval.get("cap_nusd") != config["cap_nusd"] or not approval.get("approval_source")):
                raise BudgetStop("Execution-cap approval does not match proposed configuration")
        ledger.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(ledger.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        with closing(sqlite3.connect(ledger.path)) as db:
            db.executescript('''
                CREATE TABLE meta (id INTEGER PRIMARY KEY CHECK(id=1), config_hash TEXT NOT NULL,
                    config_json TEXT NOT NULL, paused INTEGER NOT NULL, reason TEXT);
                CREATE TABLE calls (id TEXT PRIMARY KEY, kind TEXT NOT NULL, model TEXT NOT NULL,
                    input_bound INTEGER NOT NULL, output_bound INTEGER NOT NULL, reserved INTEGER NOT NULL,
                    actual INTEGER, status TEXT NOT NULL, pid INTEGER NOT NULL, process_start TEXT NOT NULL,
                    context TEXT NOT NULL);
                CREATE TABLE audit (id INTEGER PRIMARY KEY, utc TEXT NOT NULL, action TEXT NOT NULL,
                    call_id TEXT, details TEXT NOT NULL);
            ''')
            db.execute('INSERT INTO meta VALUES(1,?,?,0,NULL)', (ledger.hash, json.dumps(config, sort_keys=True)))
            ledger._audit(db, 'initialized', None, {'config_hash': ledger.hash})
            db.commit()
        return ledger

    @contextmanager
    def transaction(self):
        db = None
        try:
            # mode=rw prevents a missing ledger from being silently created.
            db = sqlite3.connect(self.path.resolve().as_uri() + '?mode=rw', uri=True, timeout=10)
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA synchronous=FULL')
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT * FROM meta WHERE id=1').fetchone()
            if not row or row['config_hash'] != self.hash:
                raise BudgetStop('Budget configuration checksum mismatch')
            yield db
            db.commit()
        except BudgetStop:
            if db is not None:
                db.rollback()
            raise
        except Exception as exc:
            if db is not None:
                db.rollback()
            raise BudgetStop(f'Evaluation ledger unavailable: {type(exc).__name__}') from exc
        finally:
            if db is not None:
                db.close()

    def _audit(self, db, action, call_id, details):
        db.execute('INSERT INTO audit(utc,action,call_id,details) VALUES(?,?,?,?)',
                   (timestamp(), action, call_id, json.dumps(details, sort_keys=True)))

    def _pause(self, db, reason):
        db.execute('UPDATE meta SET paused=1,reason=? WHERE id=1', (reason,))
        self._audit(db, 'paused', None, {'reason': reason})

    def cost(self, kind, model, inputs, outputs=0):
        integer(inputs); integer(outputs)
        try:
            if kind == 'chat':
                rates = self.config['chat_models'][model]
                return inputs * rates['input_nusd_per_token'] + outputs * rates['output_nusd_per_token']
            if kind == 'embedding':
                return inputs * self.config['embedding_models'][model]['input_nusd_per_token']
            if kind == 'ocr':
                return inputs * self.config['ocr'][model]
        except KeyError:
            pass
        self.pause(f'Unsupported pricing/model: {kind}/{model}')
        raise BudgetStop('Unsupported pricing/model settings')

    def _recover_dead(self, db):
        for call in db.execute("SELECT * FROM calls WHERE status='reserved'").fetchall():
            if not session_alive(self.path, call['process_start']):
                db.execute("UPDATE calls SET status='unknown' WHERE id=?", (call['id'],))
                self._audit(db, 'crash_detected', call['id'], {})
                self._pause(db, 'Uncertain billing after process exit')

    def reserve(self, kind, model, inputs, outputs=0, *, call_id=None):
        amount = self.cost(kind, model, inputs, outputs)
        try:
            identity = process_session(self.path)
        except Exception as exc:
            raise BudgetStop('Cannot establish budget process session') from exc
        error = None
        key = uuid4().hex
        from app import tracing
        state = tracing.current() or {}
        context = {k: state.get(k) for k in ('trace_id', 'span_id', 'owner_id', 'case_id', 'job_id')}
        context['call_id'] = call_id
        with self.transaction() as db:
            self._recover_dead(db)
            meta = db.execute('SELECT * FROM meta').fetchone()
            used = db.execute("SELECT COALESCE(SUM(CASE WHEN status='completed' THEN actual ELSE reserved END),0) FROM calls").fetchone()[0]
            if meta['paused']:
                error = 'Evaluation budget paused: ' + str(meta['reason'])
            elif used + amount > self.config['cap_nusd']:
                self._pause(db, 'Insufficient allowance')
                error = 'Insufficient evaluation allowance'
            else:
                db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,NULL,?,?,?,?)',
                           (key, kind, model, inputs, outputs, amount, 'reserved', os.getpid(), identity, json.dumps(context)))
                self._audit(db, 'reserved', key, {'reserved_nusd': amount})
        if error:
            raise BudgetStop(error)
        try:
            tracing.record('budget.reserved', reservation_id=key, kind=kind, model=model,
                           input_bound=inputs, output_bound=outputs, reserved_nusd=amount, config_hash=self.hash, call_id=call_id)
        except BaseException:
            self.uncertain(key, 'Trace failure before provider dispatch')
            raise
        return key

    def dispatch(self, key):
        stopped = False
        with self.transaction() as db:
            self._recover_dead(db)
            call = db.execute('SELECT * FROM calls WHERE id=?', (key,)).fetchone()
            if not call or call['status'] != 'reserved':
                raise BudgetStop('Dispatch requires a live reservation')
            if db.execute('SELECT paused FROM meta').fetchone()[0]:
                # Known not to have reached a provider, unlike an abandoned call.
                db.execute("UPDATE calls SET actual=0,status='completed' WHERE id=?", (key,))
                self._audit(db, 'cancelled_before_dispatch', key, {'actual_nusd': 0})
                stopped = True
            else:
                self._audit(db, 'dispatched', key, {})
        if stopped:
            raise BudgetStop('Evaluation paused before provider dispatch')
        from app import tracing
        try:
            tracing.record('budget.dispatch', reservation_id=key, kind=call['kind'],
                           call_id=json.loads(call['context']).get('call_id'))
        except BaseException:
            self.uncertain(key, 'Trace failure at provider dispatch boundary')
            raise

    def settle(self, key, inputs, outputs=0, *, resolved_model=None, cached_input_tokens=0):
        overrun = False
        with self.transaction() as db:
            call = db.execute('SELECT * FROM calls WHERE id=?', (key,)).fetchone()
            if not call or call['status'] != 'reserved':
                raise BudgetStop('Reservation missing or already finalized')
            # The requested priced model is authoritative; returned snapshot is recorded.
            actual = self.cost(call['kind'], call['model'], inputs, outputs)
            integer(cached_input_tokens)
            if cached_input_tokens > inputs:
                raise BudgetStop('Cached tokens exceed total input usage')
            if call['kind'] == 'chat':
                rates = self.config['chat_models'][call['model']]
                actual -= cached_input_tokens * (rates['input_nusd_per_token'] - rates.get('cached_input_nusd_per_token', rates['input_nusd_per_token']))
            db.execute("UPDATE calls SET actual=?,status='completed' WHERE id=?", (actual, key))
            self._audit(db, 'settled', key, {'actual_nusd': actual, 'input_tokens_or_pages': inputs,
                                           'output_tokens': outputs, 'cached_input_tokens': cached_input_tokens, 'resolved_model': resolved_model})
            overrun = actual > call['reserved']
            if overrun:
                self._pause(db, 'Reported cost exceeded reservation')
        from app import tracing
        tracing.record('budget.settled', reservation_id=key, actual_nusd=actual, reservation_exceeded=overrun)
        if overrun:
            raise BudgetStop('Reported cost exceeded reservation; evaluation paused')

    def uncertain(self, key, reason):
        with self.transaction() as db:
            db.execute("UPDATE calls SET status='unknown' WHERE id=? AND status='reserved'", (key,))
            self._audit(db, 'uncertain', key, {'reason': reason})
            self._pause(db, reason)

    def pause(self, reason):
        if not reason.strip():
            raise BudgetStop('A pause reason is required')
        with self.transaction() as db:
            self._pause(db, reason)

    def reconcile(self, key, actual_nusd, reason):
        integer(actual_nusd)
        if not reason.strip():
            raise BudgetStop('A reconciliation reason is required')
        with self.transaction() as db:
            self._recover_dead(db)
            row = db.execute('SELECT * FROM calls WHERE id=?', (key,)).fetchone()
            if not row or row['status'] != 'unknown':
                raise BudgetStop('Only uncertain charges can be reconciled')
            db.execute("UPDATE calls SET actual=?,status='completed' WHERE id=?", (actual_nusd, key))
            self._audit(db, 'reconciled', key, {'actual_nusd': actual_nusd, 'reason': reason})
            # Resume is separate and explicit, even after all uncertainty is resolved.

    def resume(self, reason):
        if not reason.strip():
            raise BudgetStop('A resume reason is required')
        with self.transaction() as db:
            self._recover_dead(db)
            if db.execute("SELECT COUNT(*) FROM calls WHERE status!='completed'").fetchone()[0]:
                raise BudgetStop('Cannot resume with outstanding reservations or uncertain billing')
            used = db.execute('SELECT COALESCE(SUM(actual),0) FROM calls').fetchone()[0]
            if used >= self.config['cap_nusd']:
                raise BudgetStop('No remaining allowance')
            db.execute('UPDATE meta SET paused=0,reason=NULL')
            self._audit(db, 'resumed', None, {'reason': reason})

    def report(self):
        with self.transaction() as db:
            self._recover_dead(db)
            meta = dict(db.execute('SELECT * FROM meta').fetchone())
            calls = [dict(r) for r in db.execute('SELECT * FROM calls ORDER BY rowid')]
            audit = [dict(r) for r in db.execute('SELECT * FROM audit ORDER BY id')]
        spent = sum(c['actual'] for c in calls if c['status'] == 'completed')
        held = sum(c['reserved'] for c in calls if c['status'] != 'completed')
        return {'run_id': self.config['run_id'], 'config_hash': self.hash, 'cap_nusd': self.config['cap_nusd'],
                'spent_nusd': spent, 'held_nusd': held, 'remaining_nusd': self.config['cap_nusd'] - spent - held,
                'paused': bool(meta['paused']), 'reason': meta['reason'], 'calls': calls, 'audit': audit}


def expected_profile():
    from app.config import CHUNK_SIZE, CHUNK_OVERLAP, RAG_MAX_RETRIES, RETRIEVAL_MODE, RETRIEVAL_K
    from app.file_extract import OCR_REGION
    profile = {"retrieval_mode": RETRIEVAL_MODE, "k": RETRIEVAL_K,
            "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
            "max_refinements": RAG_MAX_RETRIES, "ocr_region": OCR_REGION,
            "chat_model": "gpt-4o-mini", "embedding_model": "text-embedding-3-small",
            "output_limit": 1024, "sdk_retries": 0,
            "chat_timeout_seconds": 60, "embedding_ocr_timeout_seconds": 30}
    resources_path = os.environ.get("RAG_EVAL_RESOURCE_PROFILE")
    if resources_path:
        from app import config
        from app.semantic_cache import CACHE_INDEX_NAME
        from app.retrieval_cache import RETRIEVAL_CACHE_INDEX_NAME
        actual = {"document_index": config.COLLECTION_NAME,
                  "answer_cache_index": CACHE_INDEX_NAME, "retrieval_cache_index": RETRIEVAL_CACHE_INDEX_NAME,
                  "bypass_caches": config.EVAL_BYPASS_CACHES,
                  "s3_bucket": os.environ.get("S3_BUCKET"), "sqs_queue_url": os.environ.get("SQS_QUEUE_URL"),
                  "sqs_dlq_url": os.environ.get("SQS_DLQ_URL"),
                  "s3_endpoint": os.environ.get("AWS_ENDPOINT_URL_S3"), "sqs_endpoint": os.environ.get("AWS_ENDPOINT_URL_SQS"),
                  "ocr_profile": os.environ.get("RAG_EVAL_TEXTRACT_PROFILE"),
                  "opensearch_url": config.OPENSEARCH_URL, "redis_url": config.REDIS_URL,
                  "mysql_database": config.MYSQL_DATABASE, "mysql_host": config.MYSQL_HOST, "mysql_port": config.MYSQL_PORT}
        if json.loads(Path(resources_path).read_text()) != actual:
            raise BudgetStop("Evaluation resources differ from frozen profile")
        profile["resources"] = actual
    return profile


def validate_execution_mode(*, worker=False):
    if worker and os.environ.get("RAG_EVAL_PREFLIGHT_ONLY") == "1":
        raise BudgetStop("Preflight-only configuration cannot start an ingestion worker")
    if (os.environ.get("RAG_EVAL_RESOURCE_PROFILE") and
            os.environ.get("RAG_EVAL_PREFLIGHT_ONLY") != "1" and not configured()):
        raise BudgetStop("Evaluation resources require an approved guarded execution configuration")
    return runtime()


def pause_runtime(reason):
    ledger = runtime()
    if ledger is not None:
        ledger.pause(reason)


def configured():
    return bool(os.environ.get('RAG_EVAL_BUDGET_CONFIG') or os.environ.get('RAG_EVAL_BUDGET_LEDGER'))


def runtime():
    if not configured():
        return None
    from app import tracing
    try:
        trace = tracing.settings()
        config = validate_config(json.loads(Path(os.environ['RAG_EVAL_BUDGET_CONFIG']).read_text()))
        path = Path(os.environ['RAG_EVAL_BUDGET_LEDGER']).resolve()
        if trace is None or trace.run_id != config['run_id'] or not path.is_relative_to(tracing.TRACE_ROOT.resolve()):
            raise BudgetStop('Budget requires matching trace run and a local evaluation ledger')
        from app.config import RETRIEVAL_MODE, RETRIEVAL_K
        if RETRIEVAL_MODE != 'dense' or RETRIEVAL_K != 4:
            raise BudgetStop('Guarded smoke profile requires dense retrieval with k=4')
        if config.get('profile') != expected_profile():
            raise BudgetStop('Budget runtime profile mismatch')
        ledger = Ledger(path, config)
        # Validate an existing ledger without resetting its cap/status.
        with ledger.transaction():
            pass
        return ledger
    except BudgetStop:
        raise
    except Exception as exc:
        raise BudgetStop(f'Invalid evaluation budget settings: {type(exc).__name__}') from exc


def active_ledger():
    ledger = runtime()
    if ledger is not None:
        from app import tracing
        if not tracing.active():
            ledger.pause('Provider call has no allowlisted trace context')
            raise BudgetStop('Guarded provider calls require an authenticated trace context')
    return ledger


def input_bound(value):
    # One token per UTF-8 byte is deliberately conservative for supported text
    # and integer token arrays; extra room covers chat role/framing overhead.
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()) + 1024


class BudgetChatCallback(BaseCallbackHandler):
    raise_error = True
    run_inline = True

    def __init__(self):
        import threading
        self.calls = {}
        self.lock = threading.Lock()

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        ledger = active_ledger()
        if ledger is None:
            return
        from app import tracing
        params = kwargs.get('invocation_params') or {}
        model = params.get('model') or params.get('model_name')
        if len(messages) != 1:
            ledger.pause('Batched chat calls are not supported by this smoke profile')
            raise BudgetStop('One chat request per reservation is required')
        if (params.get('max_tokens') or params.get('max_completion_tokens')) != OUTPUT_LIMIT or params.get('n', 1) != 1:
            ledger.pause('Missing or unsupported output bound')
            raise BudgetStop('Guarded chat requires n=1 and a 1024-token output limit')
        if params.get('tools') or params.get('functions') or (params.get('response_format') or {}).get('type') not in (None, 'text', 'json_object'):
            ledger.pause('Unsupported tool/schema billing input')
            raise BudgetStop('Guarded smoke supports text/JSON without external tools')
        payload = tracing.serial(messages)
        if any(not isinstance(message.content, str) for batch in messages for message in batch):
            ledger.pause('Unsupported multimodal message')
            raise BudgetStop('Guarded smoke supports text messages only')
        key = ledger.reserve('chat', model, input_bound(payload) + input_bound(params), OUTPUT_LIMIT, call_id=str(run_id))
        ledger.dispatch(key)
        with self.lock:
            self.calls[run_id] = (ledger, key)

    def on_llm_end(self, response, *, run_id, **kwargs):
        with self.lock:
            call = self.calls.pop(run_id, None)
        if not call:
            return
        ledger, key = call
        llm = response.llm_output or {}
        usage = llm.get('token_usage')
        model = llm.get('model_name')
        if not usage:
            items = [g.message for batch in response.generations for g in batch if hasattr(g, 'message')]
            usage = next((m.usage_metadata for m in items if getattr(m, 'usage_metadata', None)), None)
        if not usage:
            ledger.uncertain(key, 'Chat completed without usage')
            raise BudgetStop('Chat usage unknown')
        inputs = usage.get('prompt_tokens', usage.get('input_tokens'))
        outputs = usage.get('completion_tokens', usage.get('output_tokens'))
        if type(inputs) is not int or type(outputs) is not int or inputs < 0 or outputs < 0:
            ledger.uncertain(key, 'Invalid chat usage')
            raise BudgetStop('Invalid chat usage')
        details = usage.get('prompt_tokens_details') or usage.get('input_token_details') or {}
        cached = details.get('cached_tokens', details.get('cache_read', 0))
        if type(cached) is not int or cached < 0 or cached > inputs:
            ledger.uncertain(key, 'Invalid cached-token usage')
            raise BudgetStop('Invalid cached-token usage')
        ledger.settle(key, inputs, outputs, resolved_model=model, cached_input_tokens=cached)

    def on_llm_error(self, error, *, run_id, **kwargs):
        with self.lock:
            call = self.calls.pop(run_id, None)
        if call:
            call[0].uncertain(call[1], 'Chat interrupted or provider error')


def embedding_call(client, kwargs):
    ledger = active_ledger()
    if ledger is None:
        return client.create(**kwargs)
    values = kwargs.get('input')
    if isinstance(values, str):
        bound = len(values.encode())
    elif isinstance(values, list):
        if all(type(x) is int for x in values):
            bound = len(values)
        elif all(isinstance(x, str) for x in values):
            bound = sum(len(x.encode()) for x in values)
        elif all(isinstance(x, list) and all(type(t) is int for t in x) for x in values):
            bound = sum(map(len, values))
        else:
            ledger.pause('Unsupported embedding input')
            raise BudgetStop('Unsupported embedding input')
    else:
        ledger.pause('Unsupported embedding input')
        raise BudgetStop('Unsupported embedding input')
    key = ledger.reserve('embedding', kwargs.get('model'), bound + 16)
    ledger.dispatch(key)
    try:
        response = client.create(**kwargs)
    except BaseException as exc:
        ledger.uncertain(key, 'Embedding provider error or interrupted request')
        raise BudgetStop('Embedding request interrupted; billing requires reconciliation') from exc
    usage = response.get('usage') if isinstance(response, dict) else getattr(response, 'usage', None)
    if hasattr(usage, 'model_dump'):
        usage = usage.model_dump()
    tokens = (usage or {}).get('prompt_tokens', (usage or {}).get('total_tokens'))
    if type(tokens) is not int or tokens < 0:
        ledger.uncertain(key, 'Embedding usage missing or invalid')
        raise BudgetStop('Embedding usage unknown')
    ledger.settle(key, tokens)
    return response


def ocr_call(client, document, region):
    ledger = active_ledger()
    if ledger is None:
        return client.detect_document_text(Document=document)
    key = ledger.reserve('ocr', f'{region}:DetectDocumentText', 1)
    ledger.dispatch(key)
    try:
        response = client.detect_document_text(Document=document)
    except BaseException as exc:
        ledger.uncertain(key, 'Textract provider error or interrupted request')
        raise BudgetStop('Textract request interrupted; billing requires reconciliation') from exc
    ledger.settle(key, 1)
    return response
