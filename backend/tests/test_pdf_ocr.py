"""Checks the Textract fallback and the picture rule for PDF pages.

Test PDFs are built by hand, so pictures can have chosen sizes and be reused across pages,
and Textract is replaced with a fake. Runs offline:
    cd backend && SQS_QUEUE_URL=x OPENAI_API_KEY=x .venv/bin/python -m unittest tests.test_pdf_ocr -v
"""
from __future__ import annotations

import unittest
from io import BytesIO
from unittest import mock

from pypdf import PdfWriter

import app.file_extract as fe


def build_pdf(pages: list[dict]) -> bytes:
    """Build a PDF. Each page may have:
    - 'text': a string drawn on the page
    - 'pictures': (width, height, key) tuples drawn directly on the page
    - 'form': a list of items wrapped in one form object on the page. An item is either a
      (width, height, key) picture or {'form': [...]} for a form nested inside a form.

    Pictures with the same key are one shared object, like a logo repeated on every page.
    """
    objects: dict[int, bytes] = {}
    next_number = [3]  # 1 is the catalog and 2 is the page tree

    def alloc() -> int:
        number = next_number[0]
        next_number[0] += 1
        return number

    font_number = alloc()
    objects[font_number] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    image_numbers: dict[str, int] = {}

    def image_object(width: int, height: int, key: str) -> int:
        if key not in image_numbers:
            number = alloc()
            image_numbers[key] = number
            pixels = b"\xff\x00\x00" * (width * height)  # uncompressed 8-bit RGB
            objects[number] = (
                f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {len(pixels)} >>\nstream\n"
            ).encode() + pixels + b"\nendstream"
        return image_numbers[key]

    def form_object(items: list) -> int:
        number = alloc()
        xobjects: list[str] = []
        draw: list[str] = []
        for position, item in enumerate(items, start=1):
            if isinstance(item, dict):
                nested = form_object(item["form"])
                xobjects.append(f"/Fm{position} {nested} 0 R")
                draw.append(f"q 1 0 0 1 0 {50 * position} cm /Fm{position} Do Q")
            else:
                width, height, key = item
                xobjects.append(f"/Im{position} {image_object(width, height, key)} 0 R")
                draw.append(f"q {width} 0 0 {height} 0 {100 * position} cm /Im{position} Do Q")
        content = "\n".join(draw).encode()
        objects[number] = (
            f"<< /Type /XObject /Subtype /Form /BBox [0 0 612 792] "
            f"/Resources << /XObject << {' '.join(xobjects)} >> >> /Length {len(content)} >>\nstream\n"
        ).encode() + content + b"\nendstream"
        return number

    page_numbers: list[int] = []
    for page in pages:
        page_number, content_number = alloc(), alloc()
        page_numbers.append(page_number)
        xobjects: list[str] = []
        draw: list[str] = []
        if page.get("text"):
            escaped = page["text"].replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            draw.append(f"BT /F1 12 Tf 72 740 Td ({escaped}) Tj ET")
        for position, (width, height, key) in enumerate(page.get("pictures", []), start=1):
            xobjects.append(f"/Im{position} {image_object(width, height, key)} 0 R")
            draw.append(f"q {width} 0 0 {height} 72 {600 - 80 * position} cm /Im{position} Do Q")
        if page.get("form"):
            xobjects.append(f"/Pf {form_object(page['form'])} 0 R")
            draw.append("q 1 0 0 1 72 72 cm /Pf Do Q")

        resources = f"<< /Font << /F1 {font_number} 0 R >>"
        if xobjects:
            resources += " /XObject << " + " ".join(xobjects) + " >>"
        resources += " >>"
        content = "\n".join(draw).encode()
        objects[content_number] = f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"
        objects[page_number] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources {resources} /Contents {content_number} 0 R >>"
        ).encode()

    kids = " ".join(f"{n} 0 R" for n in page_numbers)
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_numbers)} >>".encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    count = max(objects) + 1
    xref_at = len(out)
    out += f"xref\n0 {count}\n0000000000 65535 f \n".encode()
    for number in range(1, count):
        out += f"{offsets[number]:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {count} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()
    return bytes(out)


def blank_pdf(pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def scanned(pages: int) -> bytes:
    """Pages with no text and one large picture each, like a scan."""
    return build_pdf([{"pictures": [(100, 100, f"scan{i}")]} for i in range(pages)])


class FakeTextract:
    def __init__(self, lines: list[str] | None = None, error: Exception | None = None) -> None:
        self.lines = lines or []
        self.error = error
        self.calls = 0

    def detect_document_text(self, *, Document: dict) -> dict:
        self.calls += 1
        if self.error:
            raise self.error
        assert Document["Bytes"].startswith(b"%PDF"), "Textract needs a PDF or image, not raw text"
        return {"Blocks": [{"BlockType": "LINE", "Text": line} for line in self.lines]}


class ScannedPageTests(unittest.TestCase):
    def test_scanned_pages_are_read_by_textract(self) -> None:
        client = FakeTextract(lines=["Invoice 42", "Total due: 9"])

        result = fe._extract_pdf(scanned(2), ocr_client=client)

        self.assertIn("Invoice 42", result.text)
        self.assertEqual(client.calls, 2)

    def test_no_text_from_textract_gives_no_text_message(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            fe._extract_pdf(scanned(1), ocr_client=FakeTextract(lines=[]))
        self.assertEqual(str(ctx.exception), fe.NO_TEXT_MESSAGE)

    def test_textract_error_on_scanned_page_fails_the_file(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            fe._extract_pdf(scanned(1), ocr_client=FakeTextract(error=RuntimeError("throttled")))
        self.assertEqual(str(ctx.exception), fe.OCR_FAILED_MESSAGE)

    def test_ocr_disabled_never_calls_textract(self) -> None:
        client = FakeTextract(lines=["should not be read"])
        with mock.patch.object(fe, "OCR_ENABLED", False):
            with self.assertRaises(ValueError) as ctx:
                fe._extract_pdf(scanned(1), ocr_client=client)
        self.assertEqual(client.calls, 0)
        self.assertEqual(str(ctx.exception), fe.NO_TEXT_MESSAGE)

    def test_page_cap_stops_before_any_textract_call(self) -> None:
        client = FakeTextract(lines=["x"])
        with mock.patch.object(fe, "OCR_MAX_PAGES", 1):
            with self.assertRaises(ValueError) as ctx:
                fe._extract_pdf(scanned(2), ocr_client=client)
        self.assertEqual(client.calls, 0)
        self.assertIn("2 pages", str(ctx.exception))


class BlankPageTests(unittest.TestCase):
    def test_blank_pages_are_not_sent_to_textract(self) -> None:
        client = FakeTextract(lines=["should not be read"])
        with self.assertRaises(ValueError) as ctx:
            fe._extract_pdf(blank_pdf(3), ocr_client=client)
        self.assertEqual(client.calls, 0)
        self.assertEqual(str(ctx.exception), fe.NO_TEXT_MESSAGE)

    def test_tiny_picture_on_a_scanned_page_counts_as_blank(self) -> None:
        client = FakeTextract(lines=["should not be read"])
        with self.assertRaises(ValueError):
            fe._extract_pdf(build_pdf([{"pictures": [(1, 1, "dot")]}]), ocr_client=client)
        self.assertEqual(client.calls, 0)

    def test_only_scanned_pages_are_sent_in_a_mixed_file(self) -> None:
        client = FakeTextract(lines=["scanned text"])
        mixed = PdfWriter()
        from pypdf import PdfReader

        mixed.add_page(PdfReader(BytesIO(scanned(1))).pages[0])
        mixed.add_page(PdfReader(BytesIO(blank_pdf(1))).pages[0])
        buffer = BytesIO()
        mixed.write(buffer)

        result = fe._extract_pdf(buffer.getvalue(), ocr_client=client)

        self.assertEqual(client.calls, 1)
        self.assertEqual(result.text, "scanned text")


class PictureRuleTests(unittest.TestCase):
    def test_text_page_with_large_picture_is_sent_and_textract_text_replaces_it(self) -> None:
        pdf = build_pdf([{"text": "Lecture notes", "pictures": [(200, 100, "chart")]}])
        client = FakeTextract(lines=["Lecture notes", "Axis: time"])

        result = fe._extract_pdf(pdf, ocr_client=client)

        self.assertEqual(client.calls, 1)
        self.assertEqual(result.text, "Lecture notes\nAxis: time")
        self.assertEqual(result.warnings, [])

    def test_text_page_with_tiny_picture_is_not_sent(self) -> None:
        pdf = build_pdf([{"text": "Bullet point text", "pictures": [(12, 12, "bullet")]}])
        client = FakeTextract(lines=["should not be read"])

        result = fe._extract_pdf(pdf, ocr_client=client)

        self.assertEqual(client.calls, 0)
        self.assertIn("Bullet point text", result.text)

    def test_logo_repeated_on_several_text_pages_is_not_sent(self) -> None:
        logo = (200, 60, "logo")
        pdf = build_pdf([{"text": f"Slide {i}", "pictures": [logo]} for i in range(fe.REPEAT_PAGE_LIMIT)])
        client = FakeTextract(lines=["should not be read"])

        result = fe._extract_pdf(pdf, ocr_client=client)

        self.assertEqual(client.calls, 0)
        self.assertIn("Slide 0", result.text)

    def test_textract_failure_on_text_page_keeps_text_and_warns(self) -> None:
        pdf = build_pdf([{"text": "Keep this text", "pictures": [(200, 100, "chart")]}])
        client = FakeTextract(error=RuntimeError("throttled"))

        result = fe._extract_pdf(pdf, ocr_client=client)

        self.assertIn("Keep this text", result.text)
        self.assertEqual(result.warnings, ["Picture on page 1 could not be read, so its text is not included."])

    def test_ocr_disabled_keeps_text_on_picture_pages_and_warns(self) -> None:
        pdf = build_pdf([{"text": "Still here", "pictures": [(200, 100, "chart")]}])
        client = FakeTextract(lines=["should not be read"])

        with mock.patch.object(fe, "OCR_ENABLED", False):
            result = fe._extract_pdf(pdf, ocr_client=client)

        self.assertEqual(client.calls, 0)
        self.assertIn("Still here", result.text)
        self.assertEqual(len(result.warnings), 1)

    def test_picture_inside_a_form_is_found(self) -> None:
        pdf = build_pdf([{"text": "Figure below", "form": [(200, 100, "fig")]}])
        client = FakeTextract(lines=["Figure text"])

        result = fe._extract_pdf(pdf, ocr_client=client)

        self.assertEqual(client.calls, 1)
        self.assertEqual(result.text, "Figure text")

    def test_picture_inside_nested_forms_is_found(self) -> None:
        pdf = build_pdf([{"text": "Deep figure", "form": [{"form": [(200, 100, "deep")]}]}])
        client = FakeTextract(lines=["Deep text"])

        fe._extract_pdf(pdf, ocr_client=client)

        self.assertEqual(client.calls, 1)

    def test_tiny_picture_inside_a_form_is_not_sent(self) -> None:
        pdf = build_pdf([{"text": "Only text", "form": [(10, 10, "dot")]}])
        client = FakeTextract(lines=["should not be read"])

        result = fe._extract_pdf(pdf, ocr_client=client)

        self.assertEqual(client.calls, 0)
        self.assertEqual(result.text, "Only text")

    def test_page_cap_counts_text_pages_with_pictures(self) -> None:
        pdf = build_pdf([{"text": "a", "pictures": [(200, 100, "p1")]}, {"text": "b", "pictures": [(200, 100, "p2")]}])
        client = FakeTextract(lines=["x"])

        with mock.patch.object(fe, "OCR_MAX_PAGES", 1):
            with self.assertRaises(ValueError) as ctx:
                fe._extract_pdf(pdf, ocr_client=client)

        self.assertEqual(client.calls, 0)
        self.assertIn("2 pages", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
