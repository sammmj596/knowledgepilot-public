"""Offline checks of conservative column ordering and OCR integration."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import socket
import unittest
from unittest.mock import Mock, patch

from pypdf import PdfReader
from app.ocr_reading_order import order_lines
from app import file_extract as fe
from tests.test_pdf_ocr import blank_pdf


def line(text, x, y, width=.36, height=.015):
    return {'BlockType': 'LINE', 'Text': text, 'Geometry': {'BoundingBox': {
        'Left': x, 'Top': y, 'Width': width, 'Height': height}}}


def columns():
    return [block for i in range(5) for block in (
        line(f'left-{i}', .08, .3 + i * .045), line(f'right-{i}', .56, .3 + i * .045))]


class OCRReadingOrderTests(unittest.TestCase):
    def setUp(self):
        blocked = patch.object(socket.socket, 'connect', side_effect=AssertionError('Offline only'))
        blocked.start()
        self.addCleanup(blocked.stop)

    def test_two_columns_keep_all_lines_once_and_separate_paragraphs(self):
        blocks = columns()
        text, decision = order_lines(blocks)
        self.assertTrue(decision['applied'])
        self.assertEqual(text.splitlines(), [f'left-{i}' for i in range(5)] + [f'right-{i}' for i in range(5)])
        self.assertEqual(Counter(text.splitlines()), Counter(b['Text'] for b in blocks))

    def test_full_width_headings_remain_between_vertical_bands(self):
        blocks = [line('title', .08, .1, .84)] + columns()
        blocks += [line('new section', .08, .6, .84)]
        blocks += [line('left below', .08, .7), line('right below', .56, .7)]
        text, decision = order_lines(blocks)
        self.assertTrue(decision['applied'])
        self.assertTrue(text.startswith('title\nleft-0'))
        self.assertTrue(text.endswith('new section\nleft below\nright below'))

    def test_no_geometry_and_single_column_keep_original_order(self):
        for blocks in ([{'BlockType': 'LINE', 'Text': 'one'}, {'BlockType': 'LINE', 'Text': 'two'}],
                       [line(str(i), .1, .1 + i * .04, .8) for i in range(10)]):
            text, decision = order_lines(blocks)
            self.assertFalse(decision['applied'])
            self.assertEqual(text, '\n'.join(b['Text'] for b in blocks))

    def test_invalid_geometry_keeps_provider_order(self):
        blocks = columns()
        blocks[0]['Geometry']['BoundingBox']['Left'] = float('nan')
        text, decision = order_lines(blocks)
        self.assertFalse(decision['applied'])
        self.assertEqual(text, '\n'.join(b['Text'] for b in blocks))

    def test_nonoverlapping_columns_do_not_trigger(self):
        blocks = [line(f'left-{i}', .08, .1 + i * .025) for i in range(5)]
        blocks += [line(f'right-{i}', .56, .6 + i * .025) for i in range(5)]
        self.assertFalse(order_lines(blocks)[1]['applied'])

    def test_repeated_table_cells_trigger_conservative_fallback(self):
        blocks = columns() + [line(f'cell-{r}-{c}', .1 + c * .25, .65 + r * .04, .1)
                              for r in range(3) for c in range(3)]
        text, decision = order_lines(blocks)
        self.assertEqual(decision['reason'], 'table_or_grid_geometry')
        self.assertEqual(text, '\n'.join(b['Text'] for b in blocks))

    def test_tall_margin_note_retained_without_splitting_body(self):
        blocks = columns() + [line('vertical note', .01, .3, .02, .4)]
        text, decision = order_lines(blocks)
        self.assertTrue(decision['applied'])
        self.assertTrue(text.endswith('vertical note'))
        self.assertEqual(len(text.splitlines()), len(blocks))

    def test_spanning_caption_overlapping_body_is_ambiguous(self):
        blocks = columns() + [line('overlapping caption', .2, .3, .6)]
        self.assertEqual(order_lines(blocks)[1]['reason'], 'spanning_line_overlaps_columns')

    def test_ocr_provider_default_and_opt_in_use_same_response(self):
        reader = PdfReader(BytesIO(blank_pdf(1)))
        blocks = columns()
        client = Mock()
        with patch.object(fe.evaluation_budget, 'ocr_call', return_value={'Blocks': blocks}) as paid:
            with patch.object(fe, 'OCR_READING_ORDER', 'provider'):
                baseline = fe._ocr_page(reader, 0, client)
            with patch.object(fe, 'OCR_READING_ORDER', 'columns_v1'):
                candidate = fe._ocr_page(reader, 0, client)
        self.assertEqual(paid.call_count, 2)
        self.assertEqual(baseline, '\n'.join(b['Text'] for b in blocks))
        self.assertEqual(candidate, order_lines(blocks)[0])
        client.detect_document_text.assert_not_called()

    def test_synthetic_two_column_page_recovers_split_sentence(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/synthetic-ocr-page-lines.json').read_text())
        blocks = fixture['blocks']
        original = '\n'.join(b['Text'] for b in blocks)
        expected = ('The demo service could en-\nhance reading comfort from a design standpoint, while also\n'
                    'reducing storage costs from an engineering perspective.')
        self.assertNotIn(expected, original)
        repaired, decision = order_lines(blocks)
        self.assertTrue(decision['applied'])
        self.assertIn(expected, repaired)
        self.assertEqual(Counter(original.splitlines()), Counter(repaired.splitlines()))


if __name__ == '__main__':
    unittest.main()
