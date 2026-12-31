# OCR reading order: opt-in correction

`OCR_READING_ORDER=columns_v1` enables conservative two-column ordering of
Textract `LINE` blocks in the PDF extraction path. The default is `provider`,
which retains existing behavior. Restart the ingestion worker after changing
this setting; it does not retroactively change indexed documents.

The correction uses normalized bounding boxes, not document titles, keywords,
gold answers, or an LLM. It looks for a clear central gutter with overlapping
prose on both sides, keeps full-width headers between vertical bands, and reads
each band's left column before its right. Tall margin notes are retained at the
end. Every nonempty line is kept exactly once, including its original wording
and hyphenation. No additional OCR request is made.

Pages with missing/invalid geometry, insufficient column evidence, detected
table-like grids or overlapping spanning lines keep provider order. These are
conservative heuristics, not a general table, figure or arbitrary-layout parser.
Two-column tables can still resemble prose; do not treat all reordered output
as semantically verified. It does not repair recognition mistakes, captions,
equations or broken words.

The existing extraction policy remains: on qualifying image pages, successful
whole-page OCR replaces native text; optional OCR failures retain native text
with a warning. This change only orders OCR's existing lines. Native extraction,
OCR permissions/pricing, owner metadata, source pages and chunk settings remain
unchanged. New output offsets refer to the newly ordered text and must be mapped
again when building a new index; old chunk IDs/offsets cannot be reused.

Tracing keeps the raw `ocr.end` blocks and adds `ocr.reading_order`, including
version, applied/fallback reason, gutter position when found, and the permutation
of nonempty LINE blocks. `pdf.page.selected` and page ranges describe selected
output as before.

## Verification and rollout

The recorded RTSS page-1 fixture verifies that the interrupted potential-benefit
sentence becomes contiguous without adding/removing any lines. Synthetic tests
cover headers, columns, invalid/missing coordinates, single-column pages,
nonoverlapping blocks, margin notes, ambiguous captions and table-like grids.

An offline audit (kept privately) replays all 21
saved OCR pages and the full original RTSS PDF with mocked OCR. It preserves the
frozen benchmark and performs no live OCR, embeddings, index writes or model
calls. Text retention on the replay corpus is not a semantic accuracy benchmark.

Before enabling by default, review representative multi-column/table layouts,
then re-extract and reindex into a separate evaluation index with this setting
recorded. Recompute evidence offsets and assess retrieval and end-to-end answers.
Keep the existing index as control. The earlier manual reading-order experiment
improved benefit recovery, but its unnecessary final abstention remains a
separate issue; this implementation does not claim to resolve that behavior.
