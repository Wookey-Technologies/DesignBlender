# SPDX-License-Identifier: Apache-2.0
"""Image links and material groups owned by the garment."""

import json
import math

import bpy

from . import shape_object

IMAGES = "designblender_graphic_images"
GROUP = "Garment Graphics"
_SIGNATURE = "designblender_graphics_signature"
_MANAGED = "designblender_graphics_managed"


def image_for_graphic(root, graphic):
    """The linked Blender image, or None when its key or image is missing."""
    return root.get(IMAGES, {}).get(graphic.image) if graphic.image else None


def link_image(root, garment, image):
    """Keep an image as an ID user, including images used only by artwork."""
    if IMAGES not in root:
        root[IMAGES] = {}
    for key, current in root[IMAGES].items():
        if current == image:
            return key
    key = garment.new_id("image")
    root[IMAGES][key] = image
    return key


def prune(root, garment):
    used = {g.image for p in garment.pieces for g in p.graphics}
    links = root.get(IMAGES, {})
    for key in list(links):
        if key not in used:
            del links[key]


def make_local(material):
    node = material.node_tree.nodes.get(GROUP) if material.use_nodes else None
    if node and node.node_tree:
        node.node_tree = node.node_tree.copy()


def refresh(root, garment, material, fabric_ids, mesh_pieces):
    """Rebuild only changed artwork. Respect a user bypassing the group."""
    from . import fabric_look
    if not material.use_nodes:
        return
    tree = material.node_tree
    group = tree.nodes.get(GROUP)
    entries = [(mesh_pieces.index(p.id), g) for p in garment.pieces if p.id in mesh_pieces
               and (p.fabric or garment.default_fabric) in fabric_ids for g in p.graphics]
    surface = tree.nodes.get(fabric_look.SURFACE)
    if not entries:
        if group and group.get(_MANAGED):
            source = group.inputs[0]
            for link in list(group.outputs[0].links):
                if source.is_linked:
                    tree.links.new(source.links[0].from_socket, link.to_socket)
                else:
                    link.to_socket.default_value = source.default_value
            old = group.node_tree
            tree.nodes.remove(group)
            if old.users == 0:
                bpy.data.node_groups.remove(old)
        if _MANAGED in material:
            del material[_MANAGED]
        return
    if surface is None or surface.type != 'BSDF_PRINCIPLED':
        return
    if group is None and material.get(_MANAGED):
        return  # the user removed it
    signature = json.dumps([(index, g.id, tuple(float(v) for v in g.position), float(g.rotation), float(g.width), float(g.height),
                             g.image, image_for_graphic(root, g) is not None)
                            for index, g in entries])
    if group and group.get(_MANAGED) and group.node_tree.get(_SIGNATURE) == signature:
        current = [n.image for n in group.node_tree.nodes if n.type == 'TEX_IMAGE']
        wanted = [image_for_graphic(root, g) for _, g in entries if image_for_graphic(root, g)]
        if current == wanted:
            return
    if group and not group.get(_MANAGED):
        return
    data = _build(root, entries)
    data[_SIGNATURE] = signature
    if group is None:
        group = tree.nodes.new('ShaderNodeGroup')
        group.name, group.label, group.location = GROUP, GROUP, (surface.location.x - 220, surface.location.y + 180)
        group.node_tree = data
        group[_MANAGED] = True
        material[_MANAGED] = True
        base = surface.inputs['Base Color']
        group.inputs[0].default_value = base.default_value
        if base.is_linked:
            tree.links.new(base.links[0].from_socket, group.inputs[0])
        tree.links.new(group.outputs[0], base)
    else:
        old = group.node_tree
        group.node_tree = data
        if old.users == 0:
            bpy.data.node_groups.remove(old)


def _build(root, entries):
    data = bpy.data.node_groups.new(GROUP, 'ShaderNodeTree')
    data.interface.new_socket(name='Fabric', in_out='INPUT', socket_type='NodeSocketColor')
    data.interface.new_socket(name='Color', in_out='OUTPUT', socket_type='NodeSocketColor')
    nodes, links = data.nodes, data.links

    def node(kind):
        return nodes.new(kind)

    def math_node(operation, a, b=None):
        n = node('ShaderNodeMath')
        n.operation = operation
        for socket, value in zip(n.inputs, (a, b)):
            if value is None:
                continue
            if isinstance(value, (float, int)):
                socket.default_value = value
            else:
                links.new(value, socket)
        return n.outputs[0]

    def dot(vector, direction):
        n = node('ShaderNodeVectorMath')
        n.operation = 'DOT_PRODUCT'
        links.new(vector, n.inputs[0])
        n.inputs[1].default_value = direction
        return n.outputs['Value']

    incoming, outgoing = node('NodeGroupInput'), node('NodeGroupOutput')
    rest, piece = node('ShaderNodeAttribute'), node('ShaderNodeAttribute')
    rest.attribute_name, piece.attribute_name = shape_object._REST, shape_object._PIECE
    geometry = node('ShaderNodeNewGeometry')
    front = math_node('SUBTRACT', 1.0, geometry.outputs['Backfacing'])
    color = incoming.outputs[0]
    for index, graphic in entries:
        delta = node('ShaderNodeVectorMath')
        delta.operation = 'SUBTRACT'
        links.new(rest.outputs['Vector'], delta.inputs[0])
        delta.inputs[1].default_value = (*graphic.position, 0)
        c, s = math.cos(graphic.rotation), math.sin(graphic.rotation)
        u = math_node('ADD', dot(delta.outputs[0], (c / graphic.width, s / graphic.width, 0)), 0.5)
        v = math_node('ADD', dot(delta.outputs[0], (-s / graphic.height, c / graphic.height, 0)), 0.5)
        vector = node('ShaderNodeCombineXYZ')
        links.new(u, vector.inputs[0])
        links.new(v, vector.inputs[1])
        image = image_for_graphic(root, graphic)
        tex = None
        if image:
            tex = node('ShaderNodeTexImage')
            tex.image = image
            tex.extension = 'CLIP'
            links.new(vector.outputs[0], tex.inputs['Vector'])
            opacity = tex.outputs['Alpha']
        else:
            # Missing images remain an empty outline, in flat pattern meters.
            borders = []
            for coordinate, size in ((u, graphic.width), (v, graphic.height)):
                low = math_node('LESS_THAN', coordinate, 0.001 / size)
                high = math_node('GREATER_THAN', coordinate, 1 - 0.001 / size)
                borders.append(math_node('MAXIMUM', low, high))
            opacity = math_node('MAXIMUM', *borders)
        belongs = math_node('COMPARE', piece.outputs['Fac'], float(index))
        alpha = math_node('MULTIPLY', opacity, belongs)
        alpha = math_node('MULTIPLY', alpha, front)
        for coordinate in (u, v):
            alpha = math_node('MULTIPLY', alpha, math_node('GREATER_THAN', coordinate, 0.0))
            alpha = math_node('MULTIPLY', alpha, math_node('LESS_THAN', coordinate, 1.0))
        mix = node('ShaderNodeMixRGB')
        links.new(alpha, mix.inputs[0])
        links.new(color, mix.inputs[1])
        if tex:
            links.new(tex.outputs['Color'], mix.inputs[2])
        else:
            mix.inputs[2].default_value = (0.7, 0.7, 0.7, 1)
        color = mix.outputs[0]
    links.new(color, outgoing.inputs[0])
    return data
