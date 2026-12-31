# Open RAG Bench application tracing

Step 3 is implemented. Tracing is opt-in and records the existing synchronous
application path. The first benchmark profile will use dense retrieval only.
BM25 and reranking do not execute in that profile. Hybrid remains the application
default; instrumentation does not adopt Mini direct or change the original prompts.

## Configuration

Set these variables in both the API and worker environments before starting fresh
processes. Use the same absolute directory and run ID in both environments:

```sh
RAG_RETRIEVAL_MODE=dense
RAG_TRACE_DIR=/absolute/path/to/backend/evaluation/openrag/traces
RAG_TRACE_RUN_ID=smoke-dense-001
RAG_TRACE_OWNER_IDS='["verified-cognito-sub"]'
```

The directory must resolve inside this checkout's `backend/evaluation/openrag/`.
All three trace variables are required together; omit all three to disable
tracing. Run IDs and owner IDs accept letters, digits, underscores and hyphens,
up to 128 characters. An invalid configuration fails startup. Only allowlisted,
authenticated owners are traced. A header cannot set ownership.

Requests may include `X-RAG-Eval-Case-ID` using the same ID syntax. A traced
response includes `X-RAG-Trace-ID`. This header identifies one HTTP trace;
upload, vectorization and worker attempts are joined using job IDs and SQS message
IDs. Queue payloads and SQL schemas are unchanged.

Dense mode uses separate `retrieval_result_cache_dense` and
`semantic_response_cache_dense` indices, so hybrid cache entries are not replayed.
Embedding caching remains unchanged. Caches still operate: a primary quality run
must explicitly settle cache bypass/clearing policy before execution. This step
does not implement an evaluation cache-bypass switch.

The graph still requests its existing k=4. Character chunking, PDF OCR eligibility
and whole-page replacement, planner, subanswer/merge flow, validation, refinement,
model settings and SDK retry policy remain unchanged. This is instrumentation
and an opt-in retrieval mode, not a tuned benchmark configuration.

## Saved evidence

Each run directory contains:

- `trace_manifest.json`: schema and run identity.
- `process.<pid>.json`: whitelisted settings, dependency versions, Git revision
  when available, and hashes of application/worker sources.
- `events.<pid>.jsonl`: append-only events with owner, request, span, job, case,
  process/thread, sequence, UTC and monotonic timing identities.

Events capture these parts of execution:

- Upload and queue correlation; worker attempts, completion and acknowledgment.
- PDF page text, image/OCR decisions, provider output, warnings, chosen page text
  and final extraction text. OCR payload image bytes are not stored.
- Chunks before/after existing prefixes, source offsets and page overlap where
  uniquely recoverable, index receipts and chunk references. Ambiguous alignment
  is recorded as ambiguous rather than assigned an invented offset.
- Actual search queries, branch scores, final ranks, exact passages, cache events
  and evidence formatted for model input. Dense events explicitly record BM25
  and reranking as disabled. Hybrid branch tracing is available separately.
- Actual model messages/settings, responses, reported model versions, usage,
  cached-token fields when provided, finish reasons, truncation and errors.
- Graph stages, parallel subquestions, subanswers, validation feedback,
  refinements and retry-limit decisions.
- Stream events, first-answer timing, terminal answer, completion/disconnect and
  full HTTP lifetime. The terminal answer is authoritative when draft tokens are
  replaced during refinement.

Trace directories use mode 0700 and event/manifest files 0600. They contain full
document passages and model inputs, so keep them local and Git-ignored. The
recorder excludes authorization headers, credentials and embedding vectors;
known secret fields/error values are redacted. Trace write failures stop the
active traced operation rather than silently losing evidence.

## Offline verification

The trace verifier in `backend/tests/trace_verify.py` checks event sequences, span/model completion, process manifests,
owner correlation, chunk identities/index receipts, dense-mode flags and stream
completion. It reports unknown usage and uncertain alignment separately. A
question-only trace may warn that its earlier ingestion receipt is absent.
Verification establishes trace integrity, not answer quality or correct billing.

The Step 3 backend suite passed 238 tests. Two saved fixture runs demonstrate
the upload → queue → worker → dense retrieval → generation → validation/refinement
→ stream recording path:

- Native-text fixture report (kept privately)
  — 93 events, four traces, five fake model calls.
- Mixed-page fixture report (kept privately)
  — 97 events, four traces, five fake model calls, fake OCR output.

Both verify without warnings and link the retrieved chunk to its indexing
receipt. Their external services and token verifier are mocked; socket connections
were prohibited during execution. They are not real authentication, OCR, model,
queue or benchmark results. No paid calls were made.

## Remaining gates

Step 4 is complete: the [evaluation budget guard](open-rag-budget.md) adds shared
reservations, usage settlement, output limits and zero SDK retries when enabled.
Tracing alone still does not enforce a budget. Guarded calls require the matching
ledger/configuration in both API and worker; unguarded defaults are unchanged.
Step 5 must confirm service/auth readiness, isolated resources and cache policy,
then supply verified pricing and the approved execution cap before paid work.
Missing usage after an error remains unknown, never assumed free.

Trace timing includes recording overhead. Full-page OCR transcription ground
truth is still needed before reporting CER/WER. The five real benchmark questions
have not run through the live services in this milestone.
