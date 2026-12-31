from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.auth import owner_filter, require_owner
from app.config import CHUNK_OVERLAP, CHUNK_SIZE
from app.file_extract import extract_document, save_uploaded_file
from app.ingestion_jobs import (
    create_ingestion_job,
    get_ingestion_job,
    update_ingestion_job,
)
from app.vector_store import get_vector_store
from app.object_store import download_bytes
from app import tracing
from datetime import datetime, timedelta, UTC
import uuid


def refresh_documents() -> None:
    """Make recently written or deleted chunks visible to search."""
    store = get_vector_store()
    store.client.indices.refresh(index=store.index_name)


def delete_other_attempts(job_id: str, owner_id: str, attempt_id: str) -> int:
    """Delete this owner's chunks for a job from every attempt except attempt_id.

    The owner filter is applied in the query, so a job's chunks can only be removed
    for the owner who created them.
    """
    store = get_vector_store()
    res = store.client.delete_by_query(
        index=store.index_name,
        body={
            "query": {
                "bool": {
                    "filter": [owner_filter(owner_id)],
                    "must": [{"match_phrase": {"metadata.job_id": job_id}}],
                    "must_not": [{"match_phrase": {"metadata.attempt_id": attempt_id}}],
                }
            }
        },
    )
    return res.get("deleted", 0)


def ingest_text(raw_text: str, metadata: dict | None = None, *, page_ranges: list[dict] | None = None) -> int:
    """Split text, embed chunks, and store in the vector database."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(raw_text.strip())
    if not chunks:
        return 0
    meta = metadata or {}
    require_owner(meta.get("owner_id"))
    label = meta.get("source") or meta.get("filename") or ""
    docs = [
        Document(page_content=f"[Source: {label}]\n{c}" if label else c,
		 metadata={**meta, "chunk_index": i})
        for i, c in enumerate(chunks)
    ]
    store = get_vector_store()
    records = []
    if tracing.active():
        for chunk, document in zip(chunks, docs):
            offsets = []
            start = raw_text.find(chunk)
            while start != -1 and len(offsets) < 100:
                offsets.append(start)
                start = raw_text.find(chunk, start + 1)
            unique = len(offsets) == 1 and start == -1
            pages = [p["pdf_page"] for p in (page_ranges or [])
                     if unique and p["start"] < offsets[0] + len(chunk) and p["end"] > offsets[0]]
            records.append({**tracing.document_record(document, index=store.index_name), "pre_prefix_text": chunk,
                            "alignment": "exact_unique" if unique else "ambiguous" if offsets else "not_found",
                            "source_start": offsets[0] if unique else None,
                            "source_end": offsets[0] + len(chunk) if unique else None,
                            "candidate_offsets": offsets, "candidate_offsets_truncated": start != -1,
                            "pdf_pages": pages})
        tracing.record("chunks.prepared", count=len(docs), chunks=records)
    with tracing.span("index.write", count=len(docs)):
        ids = store.add_documents(docs)
        if tracing.active():
            tracing.record("index.receipt", index=store.index_name, count=len(docs),
                           chunks=[{"chunk_ref": r["chunk_ref"], "opensearch_id": ids[i] if ids and i < len(ids) else None}
                                   for i, r in enumerate(records)])
    return len(docs)


def upload_document_file(
    data: bytes,
    *,
    filename: str,
    owner_id: str,
    source: str | None = None,
) -> dict:
    """Save the original file to disk and create an ingestion job (no vector ingest)."""
    if not filename.strip():
        raise ValueError("filename is required")
    if not data:
        raise ValueError("file is empty")

    require_owner(owner_id)
    label = source or filename
    metadata = {"source": label, "filename": filename, "owner_id": owner_id}

    job = create_ingestion_job(owner_id=owner_id, source=label, metadata=metadata, status="uploading")
    job_id = job["id"]
    tracing.link(job_id=job_id)
    tracing.record("ingestion.job_created", job_id=job_id, filename=filename, owner_id=owner_id)

    try:
        relative_path = save_uploaded_file(data, job_id=job_id, filename=filename)
        updated = update_ingestion_job(
            job_id,
            status="uploaded",
            file_path=relative_path,
            source=label,
            clear_error=True,
        )
    except Exception as exc:
        update_ingestion_job(job_id, error_message=str(exc))
        raise

    if updated is None:
        raise RuntimeError(f"Ingestion job disappeared: {job_id}")
    tracing.record("ingestion.uploaded", job_id=job_id, file_path=relative_path, status=updated["status"])
    return updated


def run_vector_ingest(job_id: str) -> dict:
    """Read a saved file for a job, extract text, and ingest into the vector database."""
    job = get_ingestion_job(job_id)
    if job is None:
        raise ValueError(f"Ingestion job not found: {job_id}")

    owner_id = require_owner(job.get("owner_id"))
    file_path = job.get("file_path")
    if not file_path:
        raise ValueError(f"job {job_id} has no saved file")

    from datetime import datetime, timedelta

    STUCK_THRESHOLD = timedelta(minutes=10)  # longer than your SQS visibility timeout

    updated_at = None
    if job["status"] == "chunking":
        updated_at = job.get("updated_at")
    if updated_at:
        age = datetime.now(UTC).replace(tzinfo=None) - datetime.fromisoformat(updated_at)
        if age < STUCK_THRESHOLD:
            raise ValueError(f"job {job_id} is already being vectorized")
        # else: stale — treat as abandoned, allow reprocessing
    # no updated_at, treat as stale/allow reprocessing

    data = download_bytes(file_path)
    filename = (job.get("metadata") or {}).get("filename") or file_path.split("/")[-1]
    extracted = extract_document(data, filename=filename)
    text = extracted.text

    base_meta = dict(job.get("metadata") or {})
    base_meta["owner_id"] = owner_id
    meta = dict(base_meta)
    meta.setdefault("source", job.get("source") or filename)
    meta.setdefault("filename", filename)
    meta.setdefault("file_path", file_path)
    meta.setdefault("job_id", job_id)
    attempt_id = str(uuid.uuid4())
    meta["attempt_id"] = attempt_id
    tracing.record("ingestion.attempt", job_id=job_id, attempt_id=attempt_id)

    update_ingestion_job(job_id, status="chunking", content=text, clear_error=True)
    try:
        # Write first, so a failure leaves the previous copy searchable.
        if tracing.active():
            chunk_count = ingest_text(text, metadata=meta, page_ranges=extracted.page_ranges)
        else:
            chunk_count = ingest_text(text, metadata=meta)
        refresh_documents()
        delete_other_attempts(job_id, owner_id, attempt_id)
        refresh_documents()
        from app.semantic_cache import clear_cache
        from app.retrieval_cache import clear_retrieval_cache
        clear_cache(owner_id=owner_id)
        clear_retrieval_cache(owner_id=owner_id)
        updated = update_ingestion_job(
            job_id,
            status="chunked",
            chunk_count=chunk_count,
            clear_error=True,
            metadata={**base_meta, "extraction_warnings": extracted.warnings},
        )
    except Exception as exc:
        update_ingestion_job(job_id, status="uploaded", error_message=str(exc))
        raise

    if updated is None:
        raise RuntimeError(f"Ingestion job disappeared: {job_id}")
    tracing.record("ingestion.completed", job_id=job_id, attempt_id=attempt_id, chunk_count=chunk_count,
                   status=updated["status"], warnings=extracted.warnings)
    return updated
