"""Offline trace integrity checks; these do not grade RAG quality."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import hashlib


def verify_trace(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "trace_manifest.json").read_text())
    events = []
    issues = []
    warnings = []
    for path in sorted(directory.glob("events.*.jsonl")):
        previous = 0
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            try:
                event = json.loads(line)
            except ValueError:
                issues.append(f"{path.name}:{line_number}: invalid/truncated JSON")
                continue
            required = {"schema_version", "event", "run_id", "trace_id", "span_id", "owner_id", "process_id", "sequence", "utc", "monotonic_ns", "data"}
            if not isinstance(event, dict) or not required <= event.keys():
                issues.append(f"{path.name}:{line_number}: missing event fields")
                continue
            if not isinstance(event["data"], dict) or not isinstance(event["sequence"], int) or not isinstance(event["monotonic_ns"], int):
                issues.append(f"{path.name}:{line_number}: invalid event field types")
                continue
            if event["run_id"] != manifest["run_id"] or event["schema_version"] != 1:
                issues.append(f"{path.name}:{line_number}: run/schema mismatch")
            if event["sequence"] != previous + 1:
                issues.append(f"{path.name}:{line_number}: non-contiguous process sequence")
            previous = event["sequence"]
            if not (directory / f"process.{event['process_id']}.json").exists():
                issues.append(f"Missing process manifest for {event['process_id']}")
            events.append(event)
    if not events:
        issues.append("No trace events")
    guarded_processes = set()
    for path in directory.glob('process.*.json'):
        process = json.loads(path.read_text())
        if process.get('evaluation_budget'):
            guarded_processes.add(int(path.name.split('.')[1]))
    reservations = {e['data']['reservation_id']: e for e in events if e['event'] == 'budget.reserved'}
    dispatches = [e for e in events if e['event'] == 'budget.dispatch']
    for event in dispatches:
        prior = reservations.get(event['data']['reservation_id'])
        if (not prior or prior['process_id'] != event['process_id'] or
                prior['trace_id'] != event['trace_id'] or prior['owner_id'] != event['owner_id'] or
                prior['sequence'] >= event['sequence']):
            issues.append('Budget dispatch lacks a preceding correlated reservation')
    traces = defaultdict(list)
    spans = {}
    terminals = defaultdict(list)
    model_starts = {}
    model_ends = defaultdict(list)
    chunks = {}
    pending_receipts = []
    retrieved = []
    for event in events:
        traces[event["trace_id"]].append(event)
        key = (event["trace_id"], event["span_id"])
        name, data = event["event"], event["data"]
        if name in {"model.start", "model.end", "model.error"} and "call_id" not in data:
            issues.append(f"Model event missing call ID: {event['trace_id']}")
            continue
        if name == "span.start":
            if key in spans:
                issues.append(f"Duplicate span {key}")
            spans[key] = event
        elif name in {"span.end", "span.error"}:
            terminals[key].append(event)
        if name == "model.start":
            call = data["call_id"]
            if call in model_starts:
                issues.append(f"Duplicate model call {call}")
            model_starts[call] = event
        elif name in {"model.end", "model.error"}:
            model_ends[data["call_id"]].append(event)
            if data.get("usage_status") == "unknown":
                warnings.append(f"Unknown model usage: {data['call_id']}")
        elif name == "chunks.prepared":
            for chunk in data["chunks"]:
                chunks[chunk["chunk_ref"]] = chunk
                if chunk["alignment"] != "exact_unique":
                    warnings.append(f"Uncertain chunk alignment: {chunk['chunk_ref']}")
        elif name == "index.receipt":
            pending_receipts.extend(data["chunks"])
        if name == "retrieval.evidence":
            retrieved.extend(data["documents"])
        elif name in {"retrieval.results", "retrieval.branch"}:
            retrieved.extend(data["results"])
        if name == "retrieval.results" and data.get("method") == "dense":
            if data.get("bm25") != "disabled" or data.get("reranker") != "disabled":
                issues.append("Dense retrieval incorrectly reports BM25/reranker enabled")
            if any(r["owner_id"] != event["owner_id"] for r in data["results"]):
                issues.append("Foreign-owner evidence in dense retrieval")
    for key, start in spans.items():
        if len(terminals[key]) != 1:
            issues.append(f"Span has {len(terminals[key])} terminal events: {key}")
        parent = start.get("parent_span_id")
        if parent and (start["trace_id"], parent) not in spans:
            issues.append(f"Missing parent span: {key}")
    for key in terminals:
        if key not in spans:
            issues.append(f"Terminal event without span start: {key}")
    for call, start in model_starts.items():
        if start['process_id'] in guarded_processes:
            admission = [e for e in dispatches if e['data'].get('call_id') == call and
                         e['process_id'] == start['process_id'] and e['trace_id'] == start['trace_id'] and
                         e['sequence'] < start['sequence']]
            if len(admission) != 1:
                issues.append(f'Guarded chat lacks exactly one prior budget admission: {call}')
        ends = model_ends[call]
        if len(ends) != 1:
            issues.append(f"Model call has {len(ends)} terminal events: {call}")
        elif ends[0]["trace_id"] != start["trace_id"] or ends[0]["span_id"] != start["span_id"]:
            issues.append(f"Model call correlation differs: {call}")
    for call in model_ends:
        if call not in model_starts:
            issues.append(f"Model terminal without start: {call}")
    for receipt in pending_receipts:
        if receipt["chunk_ref"] not in chunks:
            issues.append(f"Index receipt without prepared chunk: {receipt['chunk_ref']}")
        if receipt.get("opensearch_id") is None:
            warnings.append(f"Unknown indexed ID: {receipt['chunk_ref']}")
    receipt_ids = {r["chunk_ref"]: r.get("opensearch_id") for r in pending_receipts}
    linked = set()
    for document in list(chunks.values()) + retrieved:
        ref = {k: document.get(k) for k in ("index", "owner_id", "job_id", "attempt_id", "chunk_index", "text_sha256")}
        expected_ref = hashlib.sha256(json.dumps(ref, sort_keys=True).encode()).hexdigest()
        if document.get("chunk_ref") != expected_ref or hashlib.sha256(document["text"].encode()).hexdigest() != document["text_sha256"]:
            issues.append("Chunk text/identity hash mismatch")
    for document in retrieved:
        key = document["chunk_ref"]
        if key not in receipt_ids:
            warnings.append(f"Retrieved chunk has no ingestion receipt in this trace run: {key}")
        else:
            linked.add(key)
            if document.get("opensearch_id") and receipt_ids[key] and document["opensearch_id"] != receipt_ids[key]:
                issues.append("Retrieved OpenSearch ID differs from indexing receipt")
    summaries = []
    for trace_id, group in traces.items():
        group.sort(key=lambda e: e["monotonic_ns"])
        owners = {e["owner_id"] for e in group}
        if len(owners) != 1:
            issues.append(f"Owners mixed in trace {trace_id}")
        sse = [e["data"]["sse"] for e in group if e["event"] == "stream.event"]
        final = [e for e in sse if e.get("type") == "done"]
        http = [e["data"] for e in group if e["event"] == "http.end"]
        if any(e["event"] == "span.start" and e["stage"] == "http" for e in group) and not http:
            issues.append(f"HTTP trace missing completion: {trace_id}")
        if any(h.get("disconnected") or h.get("stream_complete") is False for h in http):
            issues.append(f"HTTP stream did not complete: {trace_id}")
        if sse:
            completed = bool(http and http[-1].get("stream_complete"))
            if completed and len(final) != 1:
                issues.append(f"Completed stream needs exactly one done event: {trace_id}")
            if not http:
                issues.append(f"Stream missing HTTP completion/disconnect: {trace_id}")
            if not completed:
                issues.append(f"Stream execution incomplete: {trace_id}")
        kinds = {e["event"] for e in group}
        if "embedding.start" in kinds and "embedding.end" not in kinds and "embedding.error" not in kinds:
            issues.append(f"Embedding call missing terminal event: {trace_id}")
        if "ocr.start" in kinds and "ocr.end" not in kinds and "ocr.error" not in kinds:
            issues.append(f"OCR call missing terminal event: {trace_id}")
        routes = [e["data"] for e in group if e["event"] == "validation.route"]
        summaries.append({"trace_id": trace_id, "owner_id": next(iter(owners)), "events": len(group),
                          "final_answer": final[-1].get("text") if final else None,
                          "cached_answer": bool(final and final[-1].get("cached")),
                          "http_status": http[-1].get("status") if http else None,
                          "final_validation_route": routes[-1] if routes else None,
                          "execution_error": any(e["event"] in {"span.error", "model.error", "stream.error", "worker.error"} for e in group)
                                             or bool(http and http[-1].get("execution_error"))})
    return {"status": "verified" if not issues else "incomplete_or_invalid", "event_count": len(events),
            "trace_count": len(traces), "model_call_count": len(model_starts),
            "budget_reservation_count": len(reservations), "budget_dispatch_count": len(dispatches), "issues": issues,
            "warnings": sorted(set(warnings)), "linked_retrieved_chunk_count": len(linked), "traces": summaries,
            "scope": "Trace integrity only; not answer quality, billing reconciliation, or spend authorization"}
