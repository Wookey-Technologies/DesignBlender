# SPDX-License-Identifier: Apache-2.0
"""Field and value checks for the draft cloth format."""

import math
import re

from .sansar_glb import GlbError

MAX_PARTICLES = 50_000
MAX_TRIANGLES = 100_000
MAX_PARTS = 256
MAX_PART_TRIANGLES = 10_000
MIN_BODY_GAP, MAX_BODY_GAP = .0001, .05  # contactDistance, meters
DEFAULT_BODY_GAP = .002  # what readers use when the field is absent

FIELDS = {
    'root': ('schemaVersion mesh particleCount fabrics pieces',
             'body triangleRestScale seams folds attachments parts layer exporter'),
    'part': ('name node anchor', ''),
    'anchor': ('particles posWeights uWeights vWeights', ''),
    'body': ('kind pose', 'id meshSha256 clearance'),
    'fabric': ('name density stretchWarp stretchWeft shear bendWarp bendWeft friction thickness',
               'preset poisson contactDistance damping'),
    'piece': ('name fabric', 'grain id layer pressure'),
    'welded': ('name kind particles', 'fold id'),
    'stitched': ('name kind pairs', 'restLength fold id'),
    'fold': ('name particles fold', 'id'),
    'angle': ('angle direction', ''),
    'body_attachment': ('name kind particles', 'weights region stiffness maxSlide'),
    'pin_attachment': ('name kind particles', 'weights'),
    'elastic_attachment': ('name kind particles relaxed strength', 'closed'),
    'layer': ('order category thickness', ''),
    'exporter': ('name version blender', ''),
}
REGIONS = 'neck shoulders upperArms chest waist hips thighs wrists ankles other'.split()


def require(condition, message):
    if not condition:
        raise GlbError(message)


def number(value, low, high, path, integer=False):
    require(type(value) in (int, float) and math.isfinite(value), f'{path}: use a finite number.')
    if integer:
        require(value == int(value), f'{path}: expected an exact integer')
    require(low <= value <= high, f'{path}: use a value from {low:g} to {high:g}.')
    return value


def fields(obj, schema, path):
    require(isinstance(obj, dict), f'{path}: expected an object.')
    required, optional = (set(s.split()) for s in FIELDS[schema])
    for key in obj:
        require(key in required | optional, f'{path}: unknown field {key!r}')
    for key in sorted(required):
        require(key in obj, f'{path}: missing {key}.')
    for key in ('name', 'id', 'preset', 'version', 'blender', 'region'):
        if key in obj:
            require(isinstance(obj[key], str), f'{path}.{key}: expected text.')


def fold(value, path):
    fields(value, 'angle', path)
    number(value['angle'], 0, math.pi, path + '.angle')
    require(value['direction'] in ('mountain', 'valley'), f'{path}: choose mountain or valley.')


def metadata(ext):
    fields(ext, 'root', 'SANSAR_cloth')
    require(type(ext['schemaVersion']) is int and ext['schemaVersion'] == 3,
            'SANSAR_cloth: schemaVersion must be 3.')
    require(type(ext['mesh']) is int and ext['mesh'] == 0, 'SANSAR_cloth: mesh must be 0.')
    number(ext['particleCount'], 1, MAX_PARTICLES, 'particleCount; increase particle distance', integer=True)
    for key in ('fabrics', 'pieces', 'seams', 'folds', 'attachments', 'parts'):
        items = ext.get(key, [])
        require(isinstance(items, list), f'{key}: expected a list.')
        low, high = (1, 256) if key in ('fabrics', 'pieces') else (0, 4096)
        if key == 'parts':
            high = MAX_PARTS
        require(low <= len(items) <= high, f'{key}: use {low}..{high} entries; simplify the garment.')
    if 'body' in ext:
        b = ext['body']
        fields(b, 'body', 'body')
        require(b['kind'] in ('stock', 'custom') and b['pose'] == 'bind', 'body: use stock or custom in bind pose.')
        require(b['kind'] != 'stock' or isinstance(b.get('id'), str), 'body: stock body needs an id.')
        if 'meshSha256' in b:
            require(isinstance(b['meshSha256'], str) and re.fullmatch(r'[0-9a-fA-F]{64}', b['meshSha256']),
                    'body: meshSha256 must contain 64 hexadecimal digits.')
        number(b.get('clearance', 0), -math.inf, math.inf, 'body.clearance')
    for i, f in enumerate(ext['fabrics']):
        path = f'fabrics[{i}]'
        fields(f, 'fabric', path)
        for key, high in (('density', 10), ('stretchWarp', 1e7), ('stretchWeft', 1e7), ('shear', 1e7)):
            require(number(f[key], 0, high, path + '.' + key) > 0, f'{path}.{key}: use a positive value.')
        for key, low, high, default in (
                ('bendWarp', 0, 1, 0), ('bendWeft', 0, 1, 0), ('friction', 0, 1, 0),
                ('thickness', .0001, .05, .002), ('contactDistance', MIN_BODY_GAP, MAX_BODY_GAP, DEFAULT_BODY_GAP),
                ('poisson', 0, .49, 1 / 3), ('damping', 0, 100, 5)):
            number(f.get(key, default), low, high, path + '.' + key)
        require(1 - f.get('poisson', 1 / 3)**2 * f['stretchWeft'] / f['stretchWarp'] > 0,
                f'{path}: reduce Poisson ratio for a positive plane-stress denominator.')
    for i, p in enumerate(ext['pieces']):
        path = f'pieces[{i}]'
        fields(p, 'piece', path)
        number(p['fabric'], 0, len(ext['fabrics']) - 1, path + '.fabric', integer=True)
        number(p.get('layer', 0), -1000, 1000, path + '.layer', integer=True)
        for key in ('grain', 'pressure'):
            number(p.get(key, 0), -math.inf, math.inf, path + '.' + key)
    if 'layer' in ext:
        layer = ext['layer']
        fields(layer, 'layer', 'layer')
        number(layer['order'], -1000, 1000, 'layer.order', integer=True)
        number(layer['thickness'], 0, .05, 'layer.thickness')
        require(layer['category'] in ('underwear', 'top', 'bottom', 'dress', 'outer', 'accessory'),
                'layer: unknown garment category.')
    if 'exporter' in ext:
        fields(ext['exporter'], 'exporter', 'exporter')
