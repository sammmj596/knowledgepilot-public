# Step 4: offline verification and evaluation budget

Step 4 is complete for the dense-only smoke profile. The shared guard is opt-in;
normal application defaults and historical WikiEval budget code are unchanged.
The saved verification uses synthetic prices and fake providers. No live cap has
been approved and no paid service was called.

## Runtime configuration

In addition to the [trace configuration](open-rag-tracing.md), set these variables
in fresh API and worker processes:

```sh
RAG_RETRIEVAL_MODE=dense
RAG_EVAL_BUDGET_CONFIG=/absolute/path/to/budget-config.json
RAG_EVAL_BUDGET_LEDGER=/absolute/path/to/backend/evaluation/openrag/STUDY/budget.sqlite
```

Both processes must use the same configuration and SQLite file. Keep the database
and its `.sessions` directory on the same local filesystem; this implementation
is for the local benchmark, not distributed hosts or network-mounted databases.
Tracing, matching run IDs, allowlisted owner context, dense retrieval and k=4 are
required. Missing files or mismatched configuration fail closed. Restart processes
after changing profiles; do not toggle guarding on already cached model clients.

The version-1 JSON configuration records:

- `schema_version`, `run_id`, `cap_nusd` and `profile`.
- `prices_status` (`fixture` or `verified`), `prices_checked_on`, `price_sources`.
- `chat_models`: requested model IDs mapped to `input_nusd_per_token` and
  `output_nusd_per_token`; optional `cached_input_nusd_per_token`.
- `embedding_models`: model IDs mapped to `input_nusd_per_token`.
- `ocr`: `REGION:DetectDocumentText` mapped to nano-USD per page.

Amounts are nonnegative integers: 1 USD = 1,000,000,000 nano-USD. The profile must
match `app.evaluation_budget.expected_profile()`: current character chunk settings,
refinement limit, OCR region, dense k=4, the existing mini/embedding models,
1,024 output tokens, zero SDK retries and the bounded provider timeouts. The
configuration checksum includes prices, profile and cap. No historical allowance
is imported. Step 5 will produce the verified configuration; the saved fixture
configuration must not be used as live pricing or spending approval.

## Spending behavior

The ledger reserves funds atomically using SQLite transactions. Chat reserves a
conservative UTF-8-byte-based input bound with framing allowance plus the maximum
1,024 output tokens. Only one text chat request per reservation is supported;
tool/multimodal requests are rejected. Embeddings reserve each actual input batch;
OCR reserves each submitted page. These conservative bounds may be substantially
larger than expected costs; settlement releases unused funds.

Every provider admission rechecks the shared paused state. A reservation cancelled
at that boundary is recorded as zero cost because it provably never reached a
provider. Abandoned or interrupted calls are never automatically treated as free.
Already admitted calls may finish and settle while the ledger is paused.

Chat/embedding settlement uses reported usage and configured prices. Reservations
assume no cache discount; settlement can apply an explicitly configured cached
input rate when reported usage identifies cached tokens. If no cached rate is
configured, accounting remains conservative at the ordinary rate. Successful OCR
settles the submitted page count at the regional operation price. These are
usage-based costs, not a claim of provider invoice reconciliation.

Timeouts, missing/invalid usage, interrupted model streams and provider errors hold
their full reservation and pause the run. OS-held process-session locks identify
crashes without PID reuse or expiry-based release. The next reservation or status
check discovers a dead session, marks its pending charges uncertain, and pauses
further admissions. Paused workers stop instead of spending on redelivery. A job
is preserved for inspection; a budget stop is not an optional OCR warning.

An HTTP answer-stream disconnect also pauses evaluation. An already-running call
can still return known usage; otherwise its reservation remains held. Costs above
a reservation, unsupported pricing, and insufficient allowance stop new calls.
An unavailable ledger blocks dispatch. A successful cache lookup incurs no charge
unless it invokes an embedding provider.

Guarded chat has a 60-second SDK timeout; embeddings have 30 seconds. Textract has
30-second connect/read timeouts. These are provider transport timeouts, not a
guaranteed total graph deadline. SDK automatic retries are disabled for all three.
MCP discovery and tools are disabled. The original prompts and graph routing remain
unchanged. This guard covers the current synchronous application path.

## Verification evidence

The offline verification report (kept privately)
links the trace and ledger records. Checks passed:

- 259 backend tests, including 21 budget tests and the existing tracing suite.
- Eight frontend authentication tests and the frontend production build.
- Real process contention for the final allowance, parallel reservations,
  recovery, manual reconciliation, cache accounting, stream interruption and
  worker stops. Provider calls are mocked with socket connections prohibited.
- Guarded native and complex/mixed-page application fixtures: 20 total provider
  admissions, each with a prior reservation; all charges settled, nothing held.
- Original prompt comparisons and source-review/snapshot checks.

This verifies offline behavior. Step 5 still needs current official prices, live
service/authentication readiness, isolated resources and an approved execution
cap. The actual five-question benchmark has not run.
