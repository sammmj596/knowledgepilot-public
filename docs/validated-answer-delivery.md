# Validated answer delivery

The application sends progress events while planning, retrieving, generating,
validating, and refining. Model tokens remain internal until the graph completes.
Only a nonempty final candidate with a final validation `pass` is delivered as an
answer. A validator PASS is a model assessment, not a guarantee of factual truth.

If validation still fails after the existing refinement limit, the public answer
is the fixed fallback:

> I couldn't confidently verify an answer from the available documents. Try narrowing or rephrasing your question.

Missing validation or an empty candidate also produces the fallback. No partial
draft is returned. Both `/api/chat` and `/api/chat/stream` apply this delivery
policy; graph execution and the existing prompts and retry limit are unchanged.
Direct graph callers still receive the diagnostic draft/state and must not treat
that state as a public answer without applying a delivery policy.

## Streaming contract

1. `status` events describe progress. No `token` or `replace` event exposes a draft.
2. After graph completion, `token` events deliver the accepted final text or the
   fixed fallback in chunks of at most 256 characters. This uses saved final text,
   not another model call, and adds no artificial delay.
3. `done.text` is authoritative and matches the concatenated final tokens.
   `done.validation` contains the final validator result, or `unavailable`;
   `done.fallback` distinguishes fallback delivery. A cache hit returns `done`
   directly, with `cached: true`.

The existing frontend supports this event sequence: progress remains visible
until final answer text starts, and `done` sets the final answer bubble. Time to
first answer now includes validation/refinement. Compare new timing results with
historical draft-streaming measurements only with that distinction recorded.

Provider streaming is still consumed internally so usage callbacks and evaluation
budget settlement continue working. Transport/provider errors retain the existing
in-band `error` behavior; a failed operation does not expose or cache its draft.

## Cache and diagnostics

Only accepted answers enter the semantic answer cache. Fallbacks and rejected
drafts are never cached. The cache index gains `_validated_v1`, preserving owner,
dense-mode, and evaluation namespace isolation. This avoids reading historical
entries that may have been stored after failed validation. It does not delete old
indices or data, and it does not change the existing semantic similarity policy.

Opt-in traces preserve graph drafts, validation feedback, and refinements. A new
`chat.delivery` event records the public text, validation result, fallback flag,
retry count, and rejected draft when applicable. Public SSE does not contain that
rejected draft. Tracing must be enabled to retain those diagnostic records.

## Offline verification

`backend/tests/test_validated_delivery.py` checks delivery ordering, repeated
refinement failure, stale/missing validation, empty output, internal/tool token
suppression, error handling, both HTTP delivery paths, and validated-cache use.
Its socket connections are blocked. Existing application fixtures additionally
exercise the real graph through successful refinement and retry exhaustion,
retaining private model traces and reconstructing final public text.

No live services or paid calls are needed for these checks. Historical benchmark
answers and source reviews remain unchanged; the new fallback policy must be
reported separately when evaluating future runs.
