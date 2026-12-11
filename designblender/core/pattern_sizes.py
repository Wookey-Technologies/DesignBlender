# SPDX-License-Identifier: Apache-2.0
"""All-size drawings with a bounded document record for our own round trip."""

import base64
import copy
import zlib
import xml.etree.ElementTree as ET

import numpy as np

from . import document, editing, sizes, starters
from .pattern_files import MAX_TEXT, PatternError, Result, check_text


def _subset(garment, piece_ids):
    result = copy.deepcopy(garment)
    if piece_ids is not None:
        ids = set(piece_ids)
        removed = [p.id for p in result.pieces if p.id not in ids]
        if removed:
            editing.delete_pieces(result, removed)
    if not result.pieces:
        raise PatternError('Choose at least one piece to export')
    return result


def _encode(garment):
    return base64.b64encode(zlib.compress(document.dumps(garment).encode('utf-8'))).decode('ascii')


def _decode(text):
    try:
        raw = base64.b64decode(text, validate=True)
        decoder = zlib.decompressobj()
        data = decoder.decompress(raw, MAX_TEXT + 1)
        if len(data) > MAX_TEXT or not decoder.eof or decoder.unused_data:
            raise ValueError('Size record exceeds 8 MB or is incomplete')
        return document.loads(data.decode('utf-8'))
    except (ValueError, zlib.error, UnicodeError) as error:
        raise PatternError(f'Invalid size record: {error}') from error


def svg(garment, piece_ids, dumps):
    garment = _subset(garment, piece_ids)
    ns = '{http://www.w3.org/2000/svg}'
    root = None
    bounds = []
    for index, size in enumerate(garment.sizes, 1):
        part = ET.fromstring(dumps(sizes.at_size(garment, size.name)))
        box = np.array([float(v) for v in part.get('viewBox').split()])
        bounds.append((box[:2], box[:2] + box[2:]))
        if root is None:
            root = ET.Element(part.tag, dict(part.attrib))
        group = ET.SubElement(root, ns + 'g', {'data-size': size.name, 'id': f'size-{index}'})
        ET.SubElement(group, ns + 'title').text = size.name
        group.extend(list(part))
    low, high = np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)
    root.set('viewBox', ' '.join(f'{v:.15g}' for v in [*low, *(high - low)]))
    root.set('width', f'{high[0] - low[0]:.15g}mm')
    root.set('height', f'{high[1] - low[1]:.15g}mm')
    metadata = ET.SubElement(root, ns + 'metadata', {'data-designblender-sizes': '13'})
    metadata.text = _encode(garment)
    return ET.tostring(root, encoding='unicode', xml_declaration=True)


def dxf(garment, piece_ids, dumps):
    garment = _subset(garment, piece_ids)
    drawing = document.new_garment(garment.name)
    size_names = {}
    for size in garment.sizes:
        part = sizes.at_size(garment, size.name)
        for piece in part.pieces:
            piece.name += f' [Size: {size.name}]'
        ids, _ = starters.merge_garment(drawing, part)
        size_names.update((pid, size.name) for pid in ids)
    text = dumps(drawing, _size_names=size_names)
    payload = _encode(garment)
    record = ''.join('999\nDBSIZES ' + payload[i:i + 200] + '\n' for i in range(0, len(payload), 200))
    return text.replace('0\nEOF\n', record + '0\nEOF\n')


def restored(payload):
    garment = _decode(payload)
    return Result(pieces=garment.pieces, garment=garment)


def read_svg(text):
    check_text(text)
    if 'data-designblender-sizes' not in text:
        return None
    # Use the same XML safety boundary as the ordinary SVG importer.
    if '<!DOCTYPE' in text.upper() or '<!ENTITY' in text.upper():
        raise PatternError('SVG document types and entities are not supported')
    try:
        root = ET.fromstring(text)
    except ET.ParseError as error:
        raise PatternError(f'Invalid SVG: {error}') from error
    records = [e for e in root.iter() if 'data-designblender-sizes' in e.attrib]
    if len(records) != 1 or records[0].get('data-designblender-sizes') != '13':
        raise PatternError('Invalid or newer size record')
    return restored(records[0].text or '')


def read_dxf(text):
    check_text(text)
    lines = text.splitlines()
    payload = ''.join(lines[i + 1][8:] for i in range(0, len(lines) - 1, 2)
                      if lines[i].strip() == '999' and lines[i + 1].startswith('DBSIZES '))
    return restored(payload) if payload else None
