# SPDX-License-Identifier: Apache-2.0
"""Read and validate finished v3 GLB bytes without Blender."""

import math

import numpy as np

from . import sansar_glb as glb, sansar_parts
from .sansar_v3_schema import fields, fold, metadata, number, require, MAX_PART_TRIANGLES, MAX_TRIANGLES, REGIONS

_DTYPES = {5120: '<i1', 5121: '<u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
_WIDTHS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}


def _index(items, index, path):
    require(type(index) is int and 0 <= index < len(items), f'{path}: index refers to a missing entry.')
    return items[index]


class Accessors:
    def __init__(self, doc, binary):
        self.doc, self.binary, self.cache = doc, binary, {}

    def raw(self, view_index, offset, count, dtype, width, path, packed=False):
        view = _index(self.doc.get('bufferViews', []), view_index, path + '.bufferView')
        dtype = np.dtype(dtype)
        element = dtype.itemsize * width
        stride = view.get('byteStride', element)
        require(not packed or 'byteStride' not in view, f'{path}: index lists must not have a byte stride.')
        number(offset, 0, len(self.binary), path + '.byteOffset', integer=True)
        require(offset % dtype.itemsize == 0 and view.get('byteOffset', 0) % dtype.itemsize == 0
                and stride >= element and stride % dtype.itemsize == 0, f'{path}: accessor is misaligned.')
        require(offset + (count - 1) * stride + element <= view['byteLength'],
                f'{path}: accessor runs past its buffer view.')
        return np.ndarray((count, width), dtype=dtype, buffer=self.binary,
                          offset=view.get('byteOffset', 0) + offset, strides=(stride, dtype.itemsize)).copy()

    def read(self, index, shape=None, components=None, count=None, packed=False):
        a = _index(self.doc.get('accessors', []), index, 'accessor')
        path = f'accessors[{index}]'
        require(a.get('type') in _WIDTHS and a.get('componentType') in _DTYPES, f'{path}: invalid accessor type.')
        require(shape is None or a['type'] == shape, f'{path}: expected {shape}.')
        require(components is None or a['componentType'] in components, f'{path}: wrong component type.')
        require(type(a.get('normalized', False)) is bool and not a.get('normalized', False),
                f'{path}: cloth accessors must not be normalized.')
        n = a.get('count')
        number(n, 1, 1000000, path + '.count', integer=True)
        require(type(n) is int, f'{path}: count must be an integer.')
        require(count is None or count == n, f'{path}: count does not match the cloth mesh.')
        if packed and 'bufferView' in a:
            view = _index(self.doc.get('bufferViews', []), a['bufferView'], path)
            require('byteStride' not in view, f'{path}: index lists must not have a byte stride.')
        if index not in self.cache:
            width, dtype = _WIDTHS[a['type']], _DTYPES[a['componentType']]
            if 'bufferView' in a:
                values = self.raw(a['bufferView'], a.get('byteOffset', 0), n, dtype, width, path, packed)
            else:
                require('sparse' in a and a.get('byteOffset', 0) == 0, f'{path}: missing buffer view.')
                values = np.zeros((n, width), dtype=dtype)
            if 'sparse' in a:
                sparse = a['sparse']
                size = sparse['count']
                number(size, 1, n, path + '.sparse.count', integer=True)
                ix, val = sparse['indices'], sparse['values']
                require(ix['componentType'] in (5121, 5123, 5125), f'{path}: invalid sparse indices.')
                ids = self.raw(ix['bufferView'], ix.get('byteOffset', 0), size,
                               _DTYPES[ix['componentType']], 1, path, True).ravel()
                require((ids < n).all() and (ids[1:] > ids[:-1]).all(), f'{path}: sparse indices must increase within bounds.')
                values[ids] = self.raw(val['bufferView'], val.get('byteOffset', 0), size, dtype, width, path, True)
            require(np.isfinite(values).all(), f'{path}: contains a non-finite value.')
            for key, actual in (('min', values.min(axis=0)), ('max', values.max(axis=0))):
                if key in a:
                    bounds = a[key]
                    require(isinstance(bounds, list) and len(bounds) == width, f'{path}.{key}: wrong bounds.')
                    require(all(type(v) in (int, float) and math.isfinite(v) for v in bounds), f'{path}.{key}: invalid bounds.')
                    # Round float bounds to storage precision. Casting integer bounds would truncate fractions.
                    if values.dtype.kind == 'f':
                        with np.errstate(over='ignore'):
                            bounds = np.asarray(bounds, dtype=dtype).tolist()
                    require(bounds == actual.tolist(), f'{path}.{key}: bounds do not match the values.')
            self.cache[index] = values
        values = self.cache[index]
        return values.ravel() if a['type'] == 'SCALAR' else values


def _container(doc, binary):
    def walk(obj):
        if isinstance(obj, dict):
            require('uri' not in obj, 'Keep all garment data in the GLB; remove the URI.')
            require(not set(obj.get('extensions', {})) - {glb.EXTENSION}, 'Remove unsupported glTF extensions.')
            for value in obj.values():
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)
        elif isinstance(obj, float):
            require(math.isfinite(obj), 'The file contains a non-finite value.')
    walk(doc)
    glb.check_render_content(doc, len(binary))
    for texture in doc.get('textures', []):
        _index(doc.get('images', []), texture.get('source'), 'texture image')
        if 'sampler' in texture:
            _index(doc.get('samplers', []), texture['sampler'], 'texture sampler')
    for material in doc.get('materials', []):
        require(material.get('alphaMode', 'OPAQUE') in ('OPAQUE', 'MASK'), 'Use an opaque or alpha clip material.')
        pbr = material.get('pbrMetallicRoughness', {})
        for info in (pbr.get('baseColorTexture'), pbr.get('metallicRoughnessTexture'),
                     material.get('normalTexture'), material.get('occlusionTexture'), material.get('emissiveTexture')):
            if info is not None:
                _index(doc.get('textures', []), info.get('index'), 'material texture')
    for primitive in (p for mesh in doc['meshes'] for p in mesh['primitives']):
        if 'material' in primitive:
            _index(doc.get('materials', []), primitive['material'], 'primitive material')
    require(glb.EXTENSION in doc.get('extensionsUsed', []), 'List SANSAR_cloth in extensionsUsed.')
    require(glb.EXTENSION not in doc.get('extensionsRequired', []), 'SANSAR_cloth must not be required by ordinary glTF viewers.')
    length = doc['buffers'][0]['byteLength']
    require(type(length) is int and 0 <= len(binary) - length <= 3, 'The binary buffer length is incorrect.')
    for i, view in enumerate(doc.get('bufferViews', [])):
        for key in ('byteOffset', 'byteLength', 'buffer'):
            require(type(view.get(key, 0)) is int, f'bufferViews[{i}].{key}: use an integer.')
    for i, image in enumerate(doc.get('images', [])):
        _index(doc.get('bufferViews', []), image['bufferView'], f'images[{i}]')
    glb._check_image_budget(doc, binary)
    for sampler in doc.get('samplers', []):
        require(sampler.get('wrapS', 10497) == sampler.get('wrapT', 10497) == 10497, 'Texture samplers must repeat.')
    for node in doc.get('nodes', []):
        if node.get('mesh'):
            continue
        for key, identity in (('matrix', [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
                              ('translation', [0, 0, 0]), ('rotation', [0, 0, 0, 1]), ('scale', [1, 1, 1])):
            if key in node:
                require(node[key] == identity, 'The garment node must have an identity transform.')
        for child in node.get('children', []):
            _index(doc.get('nodes', []), child, 'node child')
    for scene in doc.get('scenes', []):
        for index in scene.get('nodes', []):
            _index(doc.get('nodes', []), index, 'scene node')
    if 'scene' in doc:
        _index(doc.get('scenes', []), doc['scene'], 'scene')


def _integers(values, high, name):
    bad = np.flatnonzero(values != np.floor(values))
    require(not len(bad), f'{name}[{int(bad[0]) if len(bad) else 0}]: expected an exact integer')
    require(((values >= 0) & (values < high)).all(), f'{name}: index is outside the garment.')
    return values.astype(np.int64)


def _rest_check(corners, owners, names):
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    cross2 = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])**2
    longest2 = np.maximum.reduce((np.sum(u*u, axis=1), np.sum(v*v, axis=1), np.sum((v-u)**2, axis=1)))
    flat = (cross2 == 0) | (cross2 < 1e-12 * longest2**2)
    bad = np.flatnonzero((cross2 < 1e-15) | flat)
    if len(bad):
        i = bad[0]
        reason = ('too flat. Increase its height or shorten its longest edge.' if flat[i] else
                  'too small. Use at least 0.015812 mm² per triangle.')
        raise glb.GlbError(f'{names[owners[i]]}: a rest triangle is {reason}')


def _mesh(doc, ext, access):
    triangles, rests, pieces, positions, particles = [], [], [], [], []
    vertices = 0
    for prim in doc['meshes'][0]['primitives']:
        attrs = prim['attributes']
        for key in ('POSITION', 'TEXCOORD_0', '_SANSAR_PARTICLE', '_SANSAR_REST', '_SANSAR_PIECE'):
            require(key in attrs, f'The garment mesh is missing {key}.')
        pos = access.read(attrs['POSITION'], 'VEC3', (5126,))
        n = len(pos)
        vertices += n
        require(vertices <= 300000, 'Too many render vertices; increase particle distance or simplify materials.')
        for key in ('min', 'max'):
            require(key in doc['accessors'][attrs['POSITION']], f'POSITION needs {key} bounds.')
        access.read(attrs['TEXCOORD_0'], 'VEC2', (5126,), n)
        ids = _integers(access.read(attrs['_SANSAR_PARTICLE'], 'SCALAR', (5126,), n), ext['particleCount'], '_SANSAR_PARTICLE')
        part = _integers(access.read(attrs['_SANSAR_PIECE'], 'SCALAR', (5126,), n), len(ext['pieces']), '_SANSAR_PIECE')
        rest = access.read(attrs['_SANSAR_REST'], 'VEC2', (5126,), n)
        for key, shape in (('NORMAL', 'VEC3'), ('TANGENT', 'VEC4')):
            if key in attrs:
                access.read(attrs[key], shape, (5126,), n)
        for key, index in attrs.items():
            access.read(index, count=n)
        require((np.abs(pos) <= 100).all() and (np.abs(rest) <= 100).all(),
                'Move the garment or pattern within 100 m of its origin; check its scale.')
        ix = access.read(prim['indices'], 'SCALAR', (5121, 5123, 5125), packed=True).astype(np.int64)
        require(len(ix) % 3 == 0 and (ix < n).all(), 'Render triangle indices are outside the mesh or have the wrong count.')
        faces = ix.reshape(-1, 3)
        triangles.append(ids[faces])
        rests.append(rest[faces].astype(np.float64))
        pieces.append(part[faces])
        positions.append(pos)
        particles.append(ids)
    tri, rest, part = np.concatenate(triangles), np.concatenate(rests), np.concatenate(pieces)
    require(1 <= len(tri) <= MAX_TRIANGLES, 'Use 1..100,000 triangles; increase particle distance.')
    pos, ids = np.concatenate(positions), np.concatenate(particles)
    require(np.array_equal(np.unique(tri), np.arange(ext['particleCount'])), 'Particles must have no gaps and every point must belong to a triangle.')
    order = np.argsort(ids, kind='stable')
    same = ids[order[1:]] == ids[order[:-1]]
    bits = pos.view(np.uint32)
    require((bits[order[1:]][same] == bits[order[:-1]][same]).all(), 'Vertices sharing a particle must have bitwise identical positions.')
    sorted_tri = np.sort(tri, axis=1)
    require((np.diff(sorted_tri, axis=1) > 0).all(), 'A triangle has repeated particles; adjust the seams.')
    require(len(np.unique(sorted_tri, axis=0)) == len(tri), 'Two triangles overlap using the same particles; adjust the seams.')
    directed = np.concatenate((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]))
    require(len(np.unique(directed, axis=0)) == len(directed), 'Two faces use an edge in the same direction; check piece fronts and seams.')
    require((part == part[:, :1]).all(), 'All corners of a triangle must belong to one piece.')
    particle_pos = np.empty((ext['particleCount'], 3), dtype=np.float64)
    particle_pos[ids] = pos
    corners = particle_pos[tri]
    require((np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) >= 1e-10).all(),
            'A draped triangle is too small or flat; simulate again or adjust the pattern.')
    names = [piece['name'] for piece in ext['pieces']]
    _rest_check(rest, part[:, 0], names)
    if 'triangleRestScale' in ext:
        scales = access.read(ext['triangleRestScale'], 'SCALAR', (5126,), len(tri))
        require(((scales >= .1) & (scales <= 10)).all(), 'triangleRestScale must be from 0.1 to 10.')
        _rest_check(rest * scales[:, None, None], part[:, 0], names)
    edges = {}
    for face, piece in zip(tri.tolist(), part[:, 0].tolist()):
        for a, b in zip(face, face[1:] + face[:1]):
            edges.setdefault(tuple(sorted((a, b))), []).append(piece)
    return edges, tri, part[:, 0], particle_pos, rest


def _paths(ext, access, edges):
    entries, pairs_seen = 0, set()

    def listing(index, path, pairs=False):
        nonlocal entries
        values = access.read(index, 'VEC2' if pairs else 'SCALAR', (5123,), packed=True)
        require((values < ext['particleCount']).all(), f'{path}: particle is outside the garment.')
        entries += len(values)
        require(entries <= 1000000, 'Too many seam, fold and attachment entries; simplify the garment to at most 1,000,000.')
        return values

    def path_check(ids, path, boundary=False, internal=False, closed=False):
        require(len(ids) >= (3 if closed else 2), f'{path}: the path is too short.')
        pairs = list(zip(ids[:-1], ids[1:]))
        if closed:
            pairs.append((ids[-1], ids[0]))
        for a, b in pairs:
            key = tuple(sorted((int(a), int(b))))
            faces = edges.get(key, [])
            require(bool(faces), f'{path}: {a} -> {b} is not a mesh edge')
            require(not boundary or len(faces) == 1, f'{path}: folded stitched sides must follow boundary edges.')
            require(not internal or len(faces) == 2 and faces[0] == faces[1], f'{path}: internal folds need two triangles of the same piece.')

    for i, seam in enumerate(ext.get('seams', [])):
        path = f'seams[{i}]'
        require(isinstance(seam, dict) and seam.get('kind') in ('welded', 'stitched'), f'{path}: choose welded or stitched.')
        fields(seam, seam['kind'], path)
        if 'fold' in seam:
            fold(seam['fold'], path + '.fold')
        if seam['kind'] == 'welded':
            path_check(listing(seam['particles'], path + '.particles'), path + '.particles')
            continue
        pairs = listing(seam['pairs'], path + '.pairs', True)
        lengths = access.read(seam['restLength'], 'SCALAR', (5126,), len(pairs)) if 'restLength' in seam else np.zeros(len(pairs))
        require((lengths >= 0).all(), f'{path}: rest lengths must not be negative.')
        for j, (a, b) in enumerate(pairs):
            key = tuple(sorted((int(a), int(b))))
            require(key not in pairs_seen, f'{path}: a stitched pair is repeated.')
            pairs_seen.add(key)
            require(a != b or j in (0, len(pairs) - 1) and lengths[j] == 0, f'{path}: only the first or last pair may be a dart tip, with rest length 0')
        require((pairs[:, 0] != pairs[:, 1]).any(), f'{path}: a seam needs at least one pair besides its dart tips.')
        if 'fold' in seam:
            for side in pairs.T:
                path_check(side, path + '.pairs', boundary=True)
    for i, line in enumerate(ext.get('folds', [])):
        path = f'folds[{i}]'
        fields(line, 'fold', path)
        fold(line['fold'], path + '.fold')
        path_check(listing(line['particles'], path), path, internal=True)
    for i, item in enumerate(ext.get('attachments', [])):
        path = f'attachments[{i}]'
        require(isinstance(item, dict) and item.get('kind') in ('body', 'pin', 'elastic'), f'{path}: unknown attachment kind.')
        fields(item, item['kind'] + '_attachment', path)
        ids = listing(item['particles'], path)
        require(len(np.unique(ids)) == len(ids), f'{path}: a particle is repeated.')
        if 'weights' in item:
            weights = access.read(item['weights'], 'SCALAR', (5126,), len(ids))
            require(((weights >= 0) & (weights <= 1)).all(), f'{path}: weights must be from 0 to 1.')
        if item['kind'] == 'body':
            require('region' not in item or item['region'] in REGIONS, f'{path}: unknown body region.')
            for key in ('stiffness', 'maxSlide'):
                number(item.get(key, 0), 0, math.inf, path + '.' + key)
        if item['kind'] == 'elastic':
            number(item['relaxed'], .5, 1, path + '.relaxed')
            require(item['relaxed'] < 1, f'{path}: relaxed must be less than 1.')
            number(item['strength'], 0, math.inf, path + '.strength')
            require(type(item.get('closed', False)) is bool, f'{path}: closed must be a boolean.')
            path_check(ids, path, closed=item.get('closed', False))


def _part_triangles(mesh, access):
    count = 0
    for prim in mesh['primitives']:
        attrs = prim['attributes']
        n = len(access.read(attrs['POSITION'], 'VEC3', (5126,)))
        position = access.doc['accessors'][attrs['POSITION']]
        require('min' in position and 'max' in position, 'Part POSITION needs min and max bounds.')
        for key, index in attrs.items():
            shape = {'NORMAL': 'VEC3', 'TANGENT': 'VEC4', 'TEXCOORD_0': 'VEC2'}.get(key)
            access.read(index, shape, (5126,) if shape else None, n)
        ix = access.read(prim['indices'], 'SCALAR', (5121, 5123, 5125), packed=True)
        require(len(ix) % 3 == 0 and (ix < n).all(), 'Invalid part triangle indices.')
        count += len(ix) // 3
    return count


def _transform(node, path):
    require(not {'children', 'matrix', 'skin', 'camera', 'weights'} & node.keys(),
            f'{path}: a part must be a leaf with only a TRS transform.')

    def vector(key, default):
        values = node.get(key, default)
        require(isinstance(values, list) and len(values) == len(default), f'{path}: invalid {key}.')
        return np.array([number(v, -math.inf, math.inf, path + '.' + key) for v in values], float)

    scale = vector('scale', [1, 1, 1])
    require(np.all(scale != 0), f'{path}: part scale must be nonzero.')
    q = vector('rotation', [0, 0, 0, 1])
    require(abs(np.linalg.norm(q) - 1) < 1e-5, f'{path}: expected a unit rotation quaternion.')
    x, y, z, w = q / np.linalg.norm(q)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    matrix = np.eye(4)
    matrix[:3, :3] = (np.eye(3) + 2 * (w * skew + skew @ skew)) * scale
    matrix[:3, 3] = vector('translation', [0, 0, 0])
    return matrix


def _charts(ext, access, triangles):
    """Index directed sides so a stencil can be checked from its fastening face."""
    blocked = set()
    for line in ext.get('folds', []) + ext.get('seams', []):
        if 'particles' in line:
            path = access.read(line['particles']).tolist()
            blocked.update(tuple(sorted(pair)) for pair in zip(path, path[1:]))
    incident, sides = {}, {}
    for i, face in enumerate(triangles.tolist()):
        for a, b in zip(face, face[1:] + face[:1]):
            incident.setdefault(a, []).append(i)
            sides[a, b] = i
    return incident, sides, blocked


def _stencil(face, ids, triangles, pieces, rest, sides, blocked):
    """Collect the local rest chart, keeping both banks of a dart separate."""
    chart = {}
    seen, todo = {face}, [face]
    while todo:
        i = todo.pop()
        tri = triangles[i].tolist()
        for k, (a, b) in enumerate(zip(tri, tri[1:] + tri[:1])):
            if a in chart and not np.array_equal(chart[a], rest[i, k]):
                return None
            chart[a] = rest[i, k]
            other = sides.get((b, a))
            if other is None or pieces[other] != pieces[face] or not ids.issuperset(triangles[other]):
                continue
            # Both triangles are in this stencil. A path around the tip
            # of a crease must not make its opposite bank usable.
            if (min(a, b), max(a, b)) in blocked:
                return None
            if other not in seen:
                seen.add(other)
                todo.append(other)
    return chart if len(chart) == len(ids) else None


def _check_anchor(anchor, path, triangles, pieces, rest, charts):
    incident, sides, blocked = charts
    ids = anchor['particles']
    support = {k for k, w in zip(ids, anchor['posWeights']) if w}
    stencil = set(ids)
    found = False
    for face in incident[next(iter(support))]:
        if not support <= set(triangles[face]) <= stencil:
            continue
        chart = _stencil(face, stencil, triangles, pieces, rest, sides, blocked)
        if chart is None:
            continue
        found = True
        # A mark on an edge can belong to either face. Put the candidate's
        # corners first for the distance scale in the weighted fit.
        order = [ids.index(k) for k in triangles[face]]
        order.extend(i for i in range(len(ids)) if i not in order)
        points = np.array([chart[ids[i]] for i in order])
        point = np.asarray(anchor['posWeights'])[order] @ points
        expected = sansar_parts.gradients(points, point)
        actual = np.array([anchor['uWeights'], anchor['vWeights']])[:, order]
        if np.allclose(actual, expected, rtol=1e-5, atol=1e-5):
            return
    require(found, f'{path}: anchor needs a fastening triangle on one piece, clear of folds and darts.')
    raise glb.GlbError(f'{path}: gradient weights do not match the rest chart.')


def _parts(doc, ext, access, triangles, pieces, positions, rest):
    nodes = doc.get('nodes', [])
    instances = {i for i, node in enumerate(nodes) if node.get('mesh')}
    counts = {i: _part_triangles(mesh, access) for i, mesh in enumerate(doc['meshes']) if i}
    require(set(counts) == {nodes[i]['mesh'] for i in instances}, 'Unreferenced part mesh.')
    seen, total = set(), 0
    access.part_bindings = {}
    if not instances and not ext.get('parts'):
        return
    children = {i for node in nodes for i in node.get('children', [])}
    roots = _index(doc.get('scenes', []), doc.get('scene', 0), 'scene').get('nodes', [])
    charts = _charts(ext, access, triangles)
    for i, part in enumerate(ext.get('parts', [])):
        path = f'parts[{i}]'
        fields(part, 'part', path)
        path += ' ' + part['name']
        index = part['node']
        node = _index(nodes, index, path + '.node')
        require(index in instances and index not in seen and index not in children and roots.count(index) == 1,
                f'{path}: use a unique root node with its own part mesh.')
        seen.add(index)
        matrix = _transform(node, path)
        total += counts[node['mesh']]
        require(total <= MAX_PART_TRIANGLES,
                f'Use at most {MAX_PART_TRIANGLES:,} part triangles across instances. Simplify or bake some parts.')
        anchor = part['anchor']
        fields(anchor, 'anchor', path + '.anchor')
        ids = anchor['particles']
        require(isinstance(ids, list) and 3 <= len(ids) <= 16 and
                all(type(k) is int and 0 <= k < len(positions) for k in ids) and len(set(ids)) == len(ids),
                f'{path}: use 3..16 distinct cloth particles.')
        for key, target in (('posWeights', 1), ('uWeights', 0), ('vWeights', 0)):
            values = anchor[key]
            require(isinstance(values, list) and len(values) == len(ids), f'{path}: {key} count must match particles.')
            for v in values:
                number(v, 0 if target else -math.inf, math.inf, path + '.' + key)
            require(abs(math.fsum(values) - target) <= 1e-5, f'{path}: {key} must sum to {target}.')
        _check_anchor(anchor, path, triangles, pieces, rest, charts)
        basis = sansar_parts.frame(anchor, positions)
        require(basis is not None, f'{path}: degenerate part frame at the drape.')
        local = np.linalg.solve(basis, matrix)
        require(np.isfinite(local).all() and np.allclose(basis @ local, matrix, atol=1e-8),
                f'{path}: invalid part bind pose.')
        access.part_bindings[index] = local
    require(seen == instances, 'Every part node needs exactly one anchor.')


def check(data):
    """Return the decoded document after checking every v3 rule, or raise GlbError."""
    return read_checked(data).doc


def read_checked(data):
    """Validate once and keep the document, binary buffer and decoded accessors together."""
    try:
        doc, binary = glb.read_glb(data)
        _container(doc, binary)
        ext = doc.get('extensions', {}).get(glb.EXTENSION)
        metadata(ext)
        access = Accessors(doc, binary)
        edges, tri, pieces, positions, rest = _mesh(doc, ext, access)
        _paths(ext, access, edges)
        _parts(doc, ext, access, tri, pieces, positions, rest)
        for i in range(len(doc.get('accessors', []))):
            access.read(i)
        return access
    except glb.GlbError as error:
        raise glb.GlbError(str(error).splitlines()[0]) from error
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, OverflowError, np.linalg.LinAlgError) as error:
        raise glb.GlbError('The GLB has an invalid field or data range. Re-export the garment.') from error
