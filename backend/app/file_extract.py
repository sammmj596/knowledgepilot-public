from __future__ import annotations

import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path

from app.config import INGEST_DATA_DIR
from app.object_store import upload_bytes
from app import tracing, evaluation_budget

logger = logging.getLogger(__name__)

# OCR fallback for pages with no text layer (scans, screenshots). Textract bills per page sent.
OCR_ENABLED = os.environ.get("OCR_ENABLED", "1") == "1"
OCR_REGION = os.environ.get("OCR_REGION", "us-west-1")
OCR_MAX_PAGES = int(os.environ.get("OCR_MAX_PAGES", "200"))
# Evaluation opt-in until layout regressions and reindexing are reviewed.
OCR_READING_ORDER = os.environ.get("OCR_READING_ORDER", "provider")
if OCR_READING_ORDER not in {"provider", "columns_v1"}:
    raise ValueError("OCR_READING_ORDER must be provider or columns_v1")
# Pictures smaller than this on both sides (bullets, icons) are ignored.
MIN_PICTURE_PIXELS = int(os.environ.get("MIN_PICTURE_PIXELS", "40"))
# A picture on a text page that appears on this many pages or more is treated as a logo and skipped.
REPEAT_PAGE_LIMIT = 3
# How many form objects deep to look for pictures. Real files rarely go past 2.
MAX_FORM_DEPTH = 5

# User-facing messages; the job's error_message shows these as-is.
NO_TEXT_MESSAGE = (
    "This PDF doesn't contain any readable text, even after scanning its pages. "
    "Check that the file isn't blank or corrupted, then upload it again."
)
OCR_FAILED_MESSAGE = (
    "We couldn't read this PDF. Try uploading it again later. "
    "If it keeps failing, export the pages as a new PDF and upload that."
)

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv", ".json", ".log", ".rst"}
HTML_SUFFIXES = {".html", ".htm"}
PDF_SUFFIXES = {".pdf"}
DOCX_SUFFIXES = {".docx"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | HTML_SUFFIXES | PDF_SUFFIXES | DOCX_SUFFIXES


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self._parts.append(text)

    def get_text(self) -> str:
        return "\n".join(self._parts)


def save_uploaded_file(data: bytes, *, job_id: str, filename: str) -> str:
    """Save raw upload under INGEST_DATA_DIR/{job_id}/ and return relative path."""
    safe_name = Path(filename).name
    if not safe_name:
        raise ValueError("invalid filename")

    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"unsupported file type: {suffix or '(none)'}. Supported: {supported}")

    base = Path(INGEST_DATA_DIR).resolve()
    dest_dir = base / job_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / safe_name
    dest.write_bytes(data)

    relative_path = f"{job_id}/{safe_name}"
    upload_bytes(data, key=relative_path)
    return relative_path


def resolve_ingest_path(path_str: str) -> Path:
    """Resolve a path and ensure it stays under INGEST_DATA_DIR."""
    base = Path(INGEST_DATA_DIR).resolve()
    base.mkdir(parents=True, exist_ok=True)

    candidate = Path(path_str)
    if not candidate.is_absolute():
        candidate = base / candidate
    resolved = candidate.resolve()

    if resolved != base and base not in resolved.parents:
        raise ValueError(f"path must be under ingest directory: {base}")
    if not resolved.is_file():
        raise FileNotFoundError(f"file not found: {resolved}")
    return resolved


def extract_text_from_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"unsupported file type: {suffix or '(none)'}. Supported: {supported}")
    data = path.read_bytes()
    return extract_text_from_bytes(data, filename=path.name)


@dataclass
class ExtractedDocument:
    text: str
    warnings: list[str] = field(default_factory=list)
    page_ranges: list[dict] = field(default_factory=list)


def extract_text_from_bytes(data: bytes, *, filename: str) -> str:
    return extract_document(data, filename=filename).text


def extract_document(data: bytes, *, filename: str) -> ExtractedDocument:
    with tracing.span("extraction", filename=filename):
        if tracing.active():
            tracing.record("extraction.input", filename=filename, bytes=len(data), sha256=tracing.digest(data))
        suffix = Path(filename).suffix.lower()
        result = _extract_pdf(data) if suffix in PDF_SUFFIXES else ExtractedDocument(text=_extract_non_pdf(data, suffix))
        tracing.record("extraction.result", text=result.text, warnings=result.warnings, page_ranges=result.page_ranges)
        return result


def _extract_non_pdf(data: bytes, suffix: str) -> str:
    if suffix in TEXT_SUFFIXES:
        return _decode_text(data)
    if suffix in HTML_SUFFIXES:
        return _extract_html(data)
    if suffix in DOCX_SUFFIXES:
        return _extract_docx(data)
    supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
    raise ValueError(f"unsupported file type: {suffix or '(none)'}. Supported: {supported}")


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            text = data.decode(encoding).strip()
            if text:
                return text
        except UnicodeDecodeError:
            continue
    raise ValueError("unable to decode text file")


def _extract_html(data: bytes) -> str:
    html = _decode_text(data)
    parser = _HTMLTextExtractor()
    parser.feed(html)
    text = parser.get_text().strip()
    if text:
        return text
    return re.sub(r"<[^>]+>", " ", html)


def _extract_pdf(data: bytes, *, ocr_client=None) -> ExtractedDocument:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support requires pypdf. Install with: pip install pypdf") from exc

    reader = PdfReader(BytesIO(data))
    texts = []
    for index, page in enumerate(reader.pages):
        started = time.perf_counter_ns()
        text = (page.extract_text() or "").strip()
        texts.append(text)
        tracing.record("pdf.page.parse", pdf_page=index + 1, text=text, elapsed_ns=time.perf_counter_ns() - started)
    page_pictures = [_page_pictures(page, index) for index, page in enumerate(reader.pages)]
    # Count each picture once per page, so repeats across pages are visible.
    repeat_counts = Counter(pid for pictures in page_pictures for pid in {p[0] for p in pictures})

    results: dict[int, str] = {}
    warnings: list[str] = []
    selected_methods = {}
    ocr_outputs = {}
    # Each job is (page index, required). Required pages have no text, so failing them fails the file.
    ocr_jobs: list[tuple[int, bool]] = []
    for index, text in enumerate(texts):
        pictures = [p for p in page_pictures[index] if _is_content_picture(p, repeat_counts, has_text=bool(text))]
        tracing.record("pdf.page.decision", pdf_page=index + 1, has_selectable_text=bool(text),
                       picture_count=len(page_pictures[index]), qualifying_picture_count=len(pictures),
                       ocr_needed=bool(pictures), ocr_enabled=OCR_ENABLED, ocr_required=not bool(text) and bool(pictures),
                       min_picture_pixels=MIN_PICTURE_PIXELS, repeat_page_limit=REPEAT_PAGE_LIMIT)
        if text:
            results[index] = text
            selected_methods[index] = "pypdf"
            if pictures:
                ocr_jobs.append((index, False))
        elif pictures:
            ocr_jobs.append((index, True))
        # else: blank page, skipped so Textract isn't billed for nothing

    if ocr_jobs and not OCR_ENABLED:
        # Without OCR, text pages keep their text and get a warning; scanned pages can't be read.
        for index, required in ocr_jobs:
            if not required:
                warnings.append(_picture_warning(index))
        ocr_jobs = []

    if ocr_jobs:
        if len(ocr_jobs) > OCR_MAX_PAGES:
            raise ValueError(
                f"This PDF has {len(ocr_jobs)} pages that need reading, more than the {OCR_MAX_PAGES} "
                "this app will read. Split it into smaller files and upload each one."
            )
        client = ocr_client or _textract_client()
        for index, required in ocr_jobs:
            try:
                ocr_text = _ocr_page(reader, index, client)
            except ValueError:
                tracing.record("pdf.page.ocr_failed", pdf_page=index + 1, required=required,
                               fallback="none" if required else "pypdf")
                if required:
                    raise
                warnings.append(_picture_warning(index))
                continue
            if ocr_text:
                # Textract reads the whole page, including the text pypdf already had,
                # so its output replaces the page's text instead of being added to it.
                results[index] = ocr_text
                selected_methods[index] = "ocr"
            ocr_outputs[index] = ocr_text

    text = "\n\n".join(results[i] for i in sorted(results)).strip()
    if not text:
        raise ValueError(NO_TEXT_MESSAGE)
    ranges = []
    if tracing.active():
        cursor = 0
        for index in sorted(results):
            value = results[index]
            ranges.append({"pdf_page": index + 1, "start": cursor, "end": cursor + len(value),
                           "method": selected_methods.get(index), "text_sha256": tracing.digest(value)})
            cursor += len(value) + 2
        for index in range(len(texts)):
            tracing.record("pdf.page.selected", pdf_page=index + 1, pypdf_text=texts[index],
                           ocr_text=ocr_outputs.get(index), selected_text=results.get(index),
                           method=selected_methods.get(index, "omitted"))
    return ExtractedDocument(text=text, warnings=warnings, page_ranges=ranges)


def _page_pictures(page, index: int) -> list[tuple[object, int, int]]:
    """Return (id, width, height) for each picture on a page, read from the PDF's dictionaries.

    Pictures inside form objects (reusable blocks a page can draw) are included, up to
    MAX_FORM_DEPTH levels deep. Pixel data is never decoded, so Pillow is not needed.
    The id is the picture's PDF object reference, which is the same for a logo reused on several pages.
    """
    try:
        return list(_pictures_in_resources(page.get("/Resources"), depth=0))
    except Exception:
        # Can't read the page's pictures: treat it as having one, so content isn't dropped silently.
        logger.exception("Could not read pictures on page %s", index + 1)
        return [(("unreadable", index), MIN_PICTURE_PIXELS, MIN_PICTURE_PIXELS)]


def _pictures_in_resources(resources, depth: int):
    if resources is None or depth > MAX_FORM_DEPTH:
        return
    xobjects = resources.get_object().get("/XObject")
    if xobjects is None:
        return
    for ref in xobjects.get_object().values():
        obj = ref.get_object()
        subtype = obj.get("/Subtype")
        if subtype == "/Image":
            pid = (ref.idnum, ref.generation) if hasattr(ref, "idnum") else id(obj)
            yield (pid, int(obj["/Width"]), int(obj["/Height"]))
        elif subtype == "/Form":
            yield from _pictures_in_resources(obj.get("/Resources"), depth + 1)


def _is_content_picture(picture: tuple[object, int, int], repeat_counts: Counter, *, has_text: bool) -> bool:
    pid, width, height = picture
    if max(width, height) < MIN_PICTURE_PIXELS:
        return False
    if has_text and repeat_counts[pid] >= REPEAT_PAGE_LIMIT:
        return False
    return True


def _picture_warning(index: int) -> str:
    return f"Picture on page {index + 1} could not be read, so its text is not included."


def _textract_client():
    import boto3

    profile = os.environ.get("RAG_EVAL_TEXTRACT_PROFILE")
    if profile:
        from botocore.config import Config
        # Explicit profile and endpoint isolate real OCR from Moto env settings.
        return boto3.Session(profile_name=profile, region_name=OCR_REGION).client(
            "textract", endpoint_url=f"https://textract.{OCR_REGION}.amazonaws.com",
            config=Config(connect_timeout=30, read_timeout=30,
                          ignore_configured_endpoint_urls=True,
                          retries={"total_max_attempts": 1, "mode": "standard"}))
    if evaluation_budget.runtime() is not None:
        from botocore.config import Config
        return boto3.client("textract", region_name=OCR_REGION,
                            config=Config(connect_timeout=30, read_timeout=30,
                                          retries={"total_max_attempts": 1, "mode": "standard"}))
    return boto3.client("textract", region_name=OCR_REGION)


def _ocr_page(reader, index: int, client) -> str:
    """Send one page to Textract as a single-page PDF and return its text."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_page(reader.pages[index])
    buffer = BytesIO()
    writer.write(buffer)
    with tracing.span("ocr.provider", pdf_page=index + 1):
        tracing.record("ocr.start", pdf_page=index + 1, operation="DetectDocumentText", pages=1)
        try:
            response = evaluation_budget.ocr_call(client, {"Bytes": buffer.getvalue()}, OCR_REGION)
        except evaluation_budget.BudgetStop as exc:
            tracing.record("ocr.error", pdf_page=index + 1, error=tracing.error_info(exc),
                           billing_status="consult_evaluation_ledger", budget_stopped=True)
            raise
        except tracing.TraceWriteError:
            raise
        except Exception as exc:
            tracing.record("ocr.error", pdf_page=index + 1, error=tracing.error_info(exc), billing_status="unknown")
            logger.exception("Textract failed on page %s", index + 1)
            raise ValueError(OCR_FAILED_MESSAGE) from exc
        tracing.record("ocr.end", pdf_page=index + 1, operation="DetectDocumentText", pages=1,
                       request_id=(response.get("ResponseMetadata") or {}).get("RequestId"),
                       sdk_retries=(response.get("ResponseMetadata") or {}).get("RetryAttempts"),
                       blocks=[{k: b[k] for k in ("Id", "BlockType", "Text", "Confidence", "Geometry", "Relationships") if k in b}
                               for b in response.get("Blocks", [])])
    if OCR_READING_ORDER == "columns_v1":
        from app.ocr_reading_order import order_lines
        text, decision = order_lines(response.get("Blocks", []))
        tracing.record("ocr.reading_order", pdf_page=index + 1, **decision)
        return text
    tracing.record("ocr.reading_order", pdf_page=index + 1, version="provider", applied=False,
                   reason="default_provider_order")
    lines = [b.get("Text", "") for b in response.get("Blocks", []) if b.get("BlockType") == "LINE"]
    return "\n".join(line for line in lines if line).strip()


def _extract_docx(data: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError(
            "DOCX support requires python-docx. Install with: pip install python-docx"
        ) from exc

    document = Document(BytesIO(data))
    paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
    text = "\n".join(paragraphs).strip()
    if not text:
        raise ValueError("no text extracted from DOCX")
    return text
