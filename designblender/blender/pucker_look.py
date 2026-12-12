# SPDX-License-Identifier: Apache-2.0
"""Per-piece relief in the fabric material, shared by cloth and finish."""
import hashlib

import bpy
import numpy as np

from ..core import fabrics, puckering
from . import colorway_look, fabric_look, graphic_look, shape_object

GROUP = 'Seam Puckering'
_KEY = 'designblender_puckering'


def normal_input(mat):
    """Fabric maps and lining feed the relief group when present."""
    group = fabric_look.node(mat, GROUP)
    if group and group.get(_KEY):
        return group.inputs[0]
    return fabric_look.node(mat, fabric_look.SURFACE).inputs['Normal']


def _discard(data):
    if not data or data.users:
        return
    images = {n.image for n in data.nodes if n.type == 'TEX_IMAGE' and n.image}
    bpy.data.node_groups.remove(data)
    for image in images:
        if not image.users and image.get(_KEY):
            bpy.data.images.remove(image)


def remove(mat):
    group = fabric_look.node(mat, GROUP)
    if not group or not group.get(_KEY):
        return
    tree = mat.node_tree
    if group.inputs[0].is_linked:
        for link in list(group.outputs[0].links):
            tree.links.new(group.inputs[0].links[0].from_socket, link.to_socket)
    old = group.node_tree
    tree.nodes.remove(group)
    return old


def _image(paths, angle, key):
    low, size, normal = puckering.relief(paths)
    # Sample at rest positions. Only the basis of the Normal Map node
    # turns with the print, so express the slopes in that basis too.
    normal[..., :2] = fabrics.pattern_uv(normal[..., :2], angle)
    h, w = normal.shape[:2]
    image = bpy.data.images.new(GROUP, w, h, is_data=True)
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = normal * .5 + .5
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.pack()
    image[_KEY] = key
    image['origin'], image['extent'] = low.tolist(), size.tolist()
    return image


def refresh(root, garment, piece_ids):
    materials = {}
    for links in root.get(colorway_look.MATERIALS, {}).values():
        for fid, mat in links.items():
            if mat and mat.use_nodes:
                materials.setdefault(mat, set()).add(fid)
    if not materials:
        return
    paths = puckering.bands(garment)
    images = {im[_KEY]: im for im in bpy.data.images if im.get(_KEY)} if paths else {}
    entries, old = [], set()
    for index, pid in enumerate(piece_ids):
        if pid not in paths:
            continue
        piece = garment.piece(pid)
        angle = fabrics.print_frame(piece)[2]
        # Include full precision control points, even on miniature cloth.
        values = [(b.seed, b.settings, b.curve.tolist(), b.span, b.start, b.end, b.length, b.count)
                  for b in paths[pid]]
        key = hashlib.sha256(repr((angle, values)).encode()).hexdigest()
        if key not in images:
            images[key] = _image(paths[pid], angle, key)
        entries.append((index, piece.fabric or garment.default_fabric, images[key]))
    for mat, ids in materials.items():
        wanted = [(index, image) for index, fid, image in entries if fid in ids]
        if not wanted:
            old.add(remove(mat))
            continue
        surface = fabric_look.node(mat, fabric_look.SURFACE)
        if not surface or surface.type != 'BSDF_PRINCIPLED':
            continue
        tree = mat.node_tree
        group = tree.nodes.get(GROUP)
        if group and not group.get(_KEY):
            continue
        if group and group.node_tree:
            current = [(n[_KEY], n.image) for n in group.node_tree.nodes if n.type == 'TEX_IMAGE' and _KEY in n]
            if current == wanted:
                continue
        data = _build(wanted)
        if group:
            old.add(group.node_tree)
            group.node_tree = data
        else:
            target = surface.inputs['Normal']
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
    color = None
    for row, (index, image) in enumerate(entries):
        y = -550 * row
        delta = vector('SUBTRACT', -1020, y + 300, rest.outputs['Vector'])
        delta.inputs[1].default_value = (*image['origin'], 0)
        uv = vector('DIVIDE', -820, y + 300, delta.outputs[0])
        uv.inputs[1].default_value = (*image['extent'], 1)
        tex = node('ShaderNodeTexImage', -620, y + 300)
        tex.image, tex.extension, tex[_KEY] = image, 'EXTEND', index
        link(uv.outputs[0], tex.inputs['Vector'])
        same = node('ShaderNodeMath', -810, y + 40)
        same.operation = 'COMPARE'
        link(piece.outputs['Fac'], same.inputs[0])
        same.inputs[1].default_value = index
        same.inputs[2].default_value = 1e-5
        mix = node('ShaderNodeMixRGB', -290, y + 220)
        link(same.outputs[0], mix.inputs[0])
        if color:
            link(color, mix.inputs[1])
        else:
            mix.inputs[1].default_value = (128 / 255, 128 / 255, 1, 1)
        link(tex.outputs['Color'], mix.inputs[2])
        color = mix.outputs[0]
    # The nearest neutral red and green in the packed image are 128/255.
    neutral = vector('SUBTRACT', -90, 450, color)
    neutral.inputs[1].default_value = (1 / 510, 1 / 510, 0)
    normal = node('ShaderNodeNormalMap', -40, 200)
    normal.uv_map = 'Pattern'
    link(neutral.outputs[0], normal.inputs['Color'])
    link(ready.outputs['Fac'], normal.inputs['Strength'])
    # The fabric normal is a unit vector when connected and zero otherwise.
    # Add its deviation from the smooth surface, then normalize once.
    base = node('NodeGroupInput', -40, -120).outputs[0]
    geometry = node('ShaderNodeNewGeometry', -40, -340).outputs['Normal']
    length = vector('LENGTH', 150, -130, base).outputs['Value']
    flat = vector('SCALE', 340, -200, geometry, length)
    difference = vector('SUBTRACT', 535, -80, base, flat.outputs[0])
    result = vector('ADD', 735, 180, normal.outputs[0], difference.outputs[0])
    unit = vector('NORMALIZE', 935, 180, result.outputs[0])
    link(unit.outputs[0], node('NodeGroupOutput', 1135, 180).inputs[0])
    return data
