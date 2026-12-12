# SPDX-License-Identifier: Apache-2.0
"""Per-piece relief in the fabric material, shared by cloth and finish."""
import hashlib

import bpy
import numpy as np

from ..core import fabrics, puckering
from . import colorway_look, fabric_look, graphic_look, shape_object

GROUP = 'Seam Puckering'
_KEY = 'designblender_puckering'
_DIGEST = 'designblender_pucker_digest'
WARNING = 'designblender_pucker_warning'


def normal_input(mat):
    """Fabric maps and lining feed the relief group when present."""
    group = fabric_look.node(mat, GROUP)
    if group and group.get(_KEY):
        return group.inputs[0]
    return fabric_look.node(mat, fabric_look.SURFACE).inputs['Normal']


def supported(mat):
    surface = fabric_look.node(mat, fabric_look.SURFACE)
    group = fabric_look.node(mat, GROUP)
    return bool(surface and surface.type == 'BSDF_PRINCIPLED' and (not group or group.get(_KEY)))


def _untouched(image):
    """Only the exact packed image we made is disposable. Paint can be packed too."""
    if not image or not image.get(_KEY):
        return False
    if (not image.is_dirty and image.packed_file
            and image.get(_DIGEST) == hashlib.sha256(image.packed_file.data).hexdigest()):
        return True
    del image[_KEY]
    image.pop(_DIGEST, None)
    image.use_fake_user = True
    if image.is_dirty:
        image.pack()
    return False


def _images(group):
    if group and group.get(_KEY) and group.node_tree:
        return [n.image for n in group.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image]
    return []


def _discard(data):
    if not data or data.users:
        return
    images = {n.image for n in data.nodes if n.type == 'TEX_IMAGE' and n.image}
    bpy.data.node_groups.remove(data)
    for image in images:
        if not image.users and _untouched(image):
            bpy.data.images.remove(image)


def remove(mat, *, defer=False):
    group = fabric_look.node(mat, GROUP)
    if not group or not group.get(_KEY):
        return
    tree = mat.node_tree
    if group.inputs[0].is_linked:
        for link in list(group.outputs[0].links):
            tree.links.new(group.inputs[0].links[0].from_socket, link.to_socket)
    old = group.node_tree
    tree.nodes.remove(group)
    if defer:
        return old
    _discard(old)


def _pages(entries):
    """Lay crops in rows. Keep large crops at their original resolution."""
    tiles = []
    x = y = width = height = 0
    for index, crop in sorted(entries, key=lambda item: -item[1].size[1]):
        w, h = map(int, crop.size)
        if x + w > 4096:
            x, y = 0, height
        if tiles and (max(width, x + w) * max(height, y + h) > 4096**2 or y + h > 8196):
            yield (width, height), tiles
            tiles = []
            x = y = width = height = 0
        tiles.append((index, crop, x, y))
        x += w
        width, height = max(width, x), max(height, y + h)
    if tiles:
        yield (width, height), tiles


def _key(size, tiles):
    digest = hashlib.sha256(repr(size).encode())
    for _, crop, x, y in tiles:
        # The cut edges matter too. A new vent can interrupt an existing fold.
        for loop in crop.paths[0].boundaries:
            digest.update(len(loop).to_bytes(8))
            digest.update(loop.tobytes())
        values = [(b.seed, b.settings, b.curve.tolist(), b.span, b.start, b.end, b.length, b.count)
                  for b in crop.paths]
        digest.update(repr((x, y, values)).encode())
    return digest.hexdigest()


def _image(size, tiles, key):
    w, h = size
    rgba = np.empty((h, w, 4), np.float32)
    rgba[:] = (.5, .5, 1, 1)
    for _, crop, x, y in tiles:
        normal = puckering.relief(crop)[2]
        rgba[y:y+normal.shape[0], x:x+normal.shape[1], :3] = normal * .5 + .5
    image = bpy.data.images.new(GROUP, w, h, is_data=True)
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.pack()
    image[_KEY] = key
    image[_DIGEST] = hashlib.sha256(image.packed_file.data).hexdigest()
    return image


def _turn(data, angles):
    # Only the tangent basis turns with the print. Keep pixels in pattern space.
    for node in data.nodes:
        if node.type == 'VECTOR_ROTATE' and _KEY in node:
            angle = node.inputs['Angle']
            value = float(np.float32(-angles[node[_KEY]]))
            if angle.default_value != value:
                angle.default_value = value


def refresh(root, garment, piece_ids):
    materials = {}
    for links in root.get(colorway_look.MATERIALS, {}).values():
        for fid, mat in links.items():
            if mat and mat.use_nodes:
                materials.setdefault(mat, set()).add(fid)
    if not materials:
        return
    # Never take a writable paint slot from another garment.
    linked = {image for mat in materials for image in _images(fabric_look.node(mat, GROUP))}
    images = {im[_KEY]: im for im in linked if _untouched(im)}
    paths = puckering.bands(garment)
    entries, angles, old = [], {}, set()
    for index, pid in enumerate(piece_ids):
        if pid in paths:
            piece = garment.piece(pid)
            angles[index] = fabrics.print_frame(piece)[2]
            entries.extend((piece.fabric or garment.default_fabric, index, crop)
                           for crop in puckering.crops(paths[pid]))
    for mat, ids in materials.items():
        selected = [(i, crop) for fid, i, crop in entries if fid in ids] if supported(mat) else []
        wanted = []
        warning = ''
        if selected:
            slots = graphic_look.free_slots(mat)
            if any(crop.limited for _, crop in selected):
                warning = 'Some folds are too fine. Increase Width or reduce Density.'
            for page, (size, tiles) in enumerate(_pages(selected)):
                if page >= slots:
                    warning = 'Too many images. Some puckering is hidden.'
                    break
                key = _key(size, tiles)
                if key not in images:
                    images[key] = _image(size, tiles, key)
                wanted.extend((i, crop, x, y, images[key]) for i, crop, x, y in tiles)
        if mat.get(WARNING, '') != warning:
            mat[WARNING] = warning
        if not wanted:
            old.add(remove(mat, defer=True))
            continue
        tree = mat.node_tree
        group = tree.nodes.get(GROUP)
        if group and group.node_tree:
            current = [(n[_KEY], n.image) for n in group.node_tree.nodes if n.type == 'TEX_IMAGE' and _KEY in n]
            if current == [(i, image) for i, _, _, _, image in wanted]:
                _turn(group.node_tree, angles)
                continue
        data = _build(wanted)
        _turn(data, angles)
        if group:
            old.add(group.node_tree)
            group.node_tree = data
        else:
            target = tree.nodes[fabric_look.SURFACE].inputs['Normal']
            group = tree.nodes.new('ShaderNodeGroup')
            group.name, group.label, group.location = GROUP, GROUP, (550, -350)
            group[_KEY] = True
            group.node_tree = data
            if target.is_linked:
                tree.links.new(target.links[0].from_socket, group.inputs[0])
            tree.links.new(group.outputs[0], target)
    # A piece may have moved between materials. Reconnect it before
    # removing an old group that was the last user of its image.
    for group in old:
        _discard(group)


def _build(entries):
    data = bpy.data.node_groups.new(GROUP, 'ShaderNodeTree')
    data.interface.new_socket(name='Fabric Normal', in_out='INPUT', socket_type='NodeSocketVector')
    data.interface.new_socket(name='Normal', in_out='OUTPUT', socket_type='NodeSocketVector')
    link = data.links.new

    def node(kind, x, y):
        value = data.nodes.new(kind)
        value.location = x, y
        return value

    def vector(op, x, y, a, b=None):
        n = node('ShaderNodeVectorMath', x, y)
        n.operation = op
        link(a, n.inputs[0])
        if b is not None:
            link(b, n.inputs['Scale'] if op == 'SCALE' else n.inputs[1])
        return n

    def attribute(name, y):
        attr = node('ShaderNodeAttribute', -1250, y)
        attr.attribute_name = name
        return attr

    rest = attribute(shape_object._REST, 300)
    piece = attribute(shape_object._PIECE, 0)
    ready = attribute(graphic_look.READY, -300)
    total = None
    for row, (index, crop, x, y, image) in enumerate(entries):
        top = 300 - 550 * row
        size = np.array(image.size)
        offset = np.array([x, y])
        # Convert rest meters straight to atlas UVs. Clamp in the flat border
        # so a point outside this crop never reads another panel.
        uv = vector('MULTIPLY_ADD', -1030, top, rest.outputs['Vector'])
        uv.inputs[1].default_value = (*(1 / (size * crop.step)), 0)
        uv.inputs[2].default_value = (*((offset - crop.low / crop.step) / size), 0)
        lower = vector('MAXIMUM', -840, top, uv.outputs[0])
        lower.inputs[1].default_value = (*((offset + 1.5) / size), 0)
        upper = vector('MINIMUM', -650, top, lower.outputs[0])
        upper.inputs[1].default_value = (*((offset + crop.size - 1.5) / size), 0)
        tex = node('ShaderNodeTexImage', -450, top)
        tex.image, tex.extension, tex[_KEY] = image, 'EXTEND', index
        link(upper.outputs[0], tex.inputs['Vector'])
        delta = vector('SUBTRACT', -150, top, tex.outputs['Color'])
        delta.inputs[1].default_value = (128 / 255, 128 / 255, 1)
        turn = node('ShaderNodeVectorRotate', 40, top)
        turn.rotation_type, turn[_KEY] = 'Z_AXIS', index
        link(delta.outputs[0], turn.inputs['Vector'])
        same = node('ShaderNodeMath', 40, top - 260)
        same.operation = 'COMPARE'
        link(piece.outputs['Fac'], same.inputs[0])
        same.inputs[1].default_value = index
        same.inputs[2].default_value = 1e-5
        part = vector('SCALE', 240, top, turn.outputs[0], same.outputs[0]).outputs[0]
        total = part if total is None else vector('ADD', 430, top, total, part).outputs[0]
    neutral = vector('ADD', 630, 450, total)
    neutral.inputs[1].default_value = (.5, .5, 1)
    normal = node('ShaderNodeNormalMap', 820, 200)
    normal.uv_map = 'Pattern'
    link(neutral.outputs[0], normal.inputs['Color'])
    link(ready.outputs['Fac'], normal.inputs['Strength'])
    # The fabric normal is a unit vector when connected and zero otherwise.
    # Add its deviation from the smooth surface, then normalize once.
    base = node('NodeGroupInput', 630, -120).outputs[0]
    geometry = node('ShaderNodeNewGeometry', 630, -340).outputs['Normal']
    length = vector('LENGTH', 820, -130, base).outputs['Value']
    flat = vector('SCALE', 1010, -200, geometry, length)
    difference = vector('SUBTRACT', 1200, -80, base, flat.outputs[0])
    result = vector('ADD', 1390, 180, normal.outputs[0], difference.outputs[0])
    unit = vector('NORMALIZE', 1580, 180, result.outputs[0])
    link(unit.outputs[0], node('NodeGroupOutput', 1770, 180).inputs[0])
    return data
