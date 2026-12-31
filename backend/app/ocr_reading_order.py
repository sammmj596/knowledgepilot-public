"""Conservative two-column ordering of existing Textract LINE blocks.

No OCR, text reconstruction, word changes, or removal. Ambiguous geometry and
table-like grids retain provider order. This is not a general layout parser.
"""
from __future__ import annotations

import math


def order_lines(blocks):
    lines = [b for b in blocks if b.get('BlockType') == 'LINE' and b.get('Text')]
    original = '\n'.join(b['Text'] for b in lines).strip()

    def fallback(reason):
        return original, {'version': 'columns_v1', 'applied': False, 'reason': reason,
                          'line_count': len(lines), 'line_order': list(range(len(lines)))}

    boxes = []
    for i, block in enumerate(lines):
        box = (block.get('Geometry') or {}).get('BoundingBox') or {}
        values = [box.get(k) for k in ('Left', 'Top', 'Width', 'Height')]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            return fallback('missing_or_invalid_geometry')
        left, top, width, height = values
        if min(left, top) < 0 or min(width, height) <= 0 or left + width > 1.01 or top + height > 1.01:
            return fallback('missing_or_invalid_geometry')
        boxes.append({'i': i, 'l': left, 'r': left + width, 't': top, 'b': top + height,
                      'w': width, 'h': height})
    # Repeated rows of three or more narrow cells are likely a table/grid rather
    # than two prose columns. Do not turn row relationships into column text.
    rows = []
    for box in sorted(boxes, key=lambda b: b['t']):
        if box['w'] >= .2 or box['h'] > .04:
            continue
        row = next((row for row in rows if abs(row[0]['t'] - box['t']) < .006), None)
        if row is None:
            rows.append([box])
        else:
            row.append(box)
    grid_rows = 0
    for row in rows:
        starts = []
        for box in sorted(row, key=lambda b: b['l']):
            if not starts or box['l'] - starts[-1] > .07:
                starts.append(box['l'])
        grid_rows += len(starts) >= 3
    if grid_rows >= 3:
        return fallback('table_or_grid_geometry')

    prose = [b for b in boxes if .22 <= b['w'] <= .49 and b['h'] <= .04]
    if len(prose) < 8:
        return fallback('insufficient_two_column_evidence')
    candidates = []
    for step in range(35, 66):
        split = step / 100
        left = [b for b in prose if b['r'] <= split - .005]
        right = [b for b in prose if b['l'] >= split + .005]
        if min(len(left), len(right)) < 4 or len(left) + len(right) < .85 * len(prose):
            continue
        overlap = min(max(b['b'] for b in left), max(b['b'] for b in right)) - max(min(b['t'] for b in left), min(b['t'] for b in right))
        if overlap < .10:
            continue
        gutter_left = max(b['r'] for b in left)
        gutter_right = min(b['l'] for b in right)
        if gutter_right - gutter_left < .02:
            continue
        candidates.append((len(left) + len(right), min(len(left), len(right)), -abs(split - .5),
                           (gutter_left + gutter_right) / 2))
    if not candidates:
        return fallback('no_clear_two_column_gutter')
    split = max(candidates)[-1]
    # Preserve full-width headers/section boundaries in vertical bands. Within
    # each band read the left column fully, then the right. Tall margin notes
    # are retained at the end rather than interrupting a paragraph mid-sentence.
    notes = [b for b in boxes if b['h'] > .06]
    body = [b for b in boxes if b not in notes]
    spanning = sorted([b for b in body if b['l'] < split < b['r']], key=lambda b: (b['t'], b['i']))
    remaining = [b for b in body if b not in spanning]
    for divider in spanning:
        if any(min(divider['b'], b['b']) - max(divider['t'], b['t']) > .005
               for b in prose if b not in spanning):
            return fallback('spanning_line_overlaps_columns')
    order = []

    def columns(group):
        left = sorted([b for b in group if (b['l'] + b['r']) / 2 < split], key=lambda b: (b['t'], b['l'], b['i']))
        right = sorted([b for b in group if (b['l'] + b['r']) / 2 >= split], key=lambda b: (b['t'], b['l'], b['i']))
        return [b['i'] for b in left + right]

    for divider in spanning:
        band = [b for b in remaining if (b['t'] + b['b']) / 2 < (divider['t'] + divider['b']) / 2]
        order.extend(columns(band))
        remaining = [b for b in remaining if b not in band]
        order.append(divider['i'])
    order.extend(columns(remaining))
    order.extend(b['i'] for b in sorted(notes, key=lambda b: (b['t'], b['l'], b['i'])))
    if sorted(order) != list(range(len(lines))):
        raise RuntimeError('OCR ordering lost or duplicated a line')
    return '\n'.join(lines[i]['Text'] for i in order).strip(), {
        'version': 'columns_v1', 'applied': True, 'reason': 'clear_two_column_gutter',
        'gutter_x': split, 'line_count': len(lines), 'line_order': order,
        'margin_notes_retained': len(notes), 'spanning_lines': len(spanning)}
