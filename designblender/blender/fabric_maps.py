# SPDX-License-Identifier: Apache-2.0
"""Optional fabric channels. Each colorway owns its nodes with the print."""

import os

import bpy

from . import fabric_look, graphic_look

CHANNELS = ('normal', 'roughness', 'opacity')
SLOTS = ('texture', *CHANNELS, 'back_texture', *('back_' + key for key in CHANNELS))
_BACK = 'Fabric Back Color'
_ROUGHNESS = 'Fabric Plain Back Roughness'
_SIDE = 'Fabric Inside'
_GEOMETRY = 'Fabric Facing'
_SHELL = 'Fabric Shell'
_INPUT = {'texture': 'Base Color', 'normal': 'Normal', 'roughness': 'Roughness', 'opacity': 'Alpha'}


def _name(slot):
    return 'Fabric ' + slot.replace('_', ' ').title()


def image(mat, slot):
    tex = fabric_look.node(mat, _name(slot))
    return getattr(tex, 'image', None)


def different_back(mat):
    return fabric_look.node(mat, _SIDE) is not None


def slots(mat):
    return SLOTS if different_back(mat) else SLOTS[:4]


def first_image(mat):
    # The print sets the aspect. A scan without a print can still be rectangular.
    return next((im for slot in slots(mat) if (im := image(mat, slot)) and all(im.size)), None)


def missing(mat, slot):
    """A broken file link or an image removed while its controls remain."""
    im = image(mat, slot)
    if im:
        return not all(im.size)
    if slot.endswith('texture'):
        tint = fabric_look.node(mat, _BACK if slot == 'back_texture' else fabric_look.TINT)
        return bool(tint and tint.inputs[0].default_value)
    return strength(mat, slot) is not None


def signature(mat):
    """Image and slider edits live outside the game asset's document stamp."""
    surface = fabric_look.node(mat, fabric_look.SURFACE)
    if not surface or surface.type != 'BSDF_PRINCIPLED':
        return ()
    values = [surface.inputs['Roughness'].default_value, fabric_look.width(mat)]
    if metallic := fabric_look.metallic(mat):  # keeps the stamps of older assets valid
        values.append(('metallic', metallic))
    for slot in slots(mat):
        im = image(mat, slot)
        if im:
            control = strength(mat, slot)
            path = os.path.normpath(bpy.path.abspath(im.filepath, library=im.library)) if im.filepath else ''
            values.append((slot, im.name, path, im.is_dirty, im.colorspace_settings.name, im.alpha_mode,
                           control.default_value if control else None))
    if different_back(mat) and back_color(mat) and back_roughness(mat):
        values.extend((tuple(back_color(mat).default_value), back_roughness(mat).default_value))
    return tuple(values)


def _new(mat, kind, name, x, y):
    node = mat.node_tree.nodes.new('ShaderNode' + kind)
    node.name, node.location = name, (x, y)
    return node


def _remove(mat, name):
    found = fabric_look.node(mat, name)
    if found:
        mat.node_tree.nodes.remove(found)


def _control(slot):
    return _name(slot) + ' Strength'


def strength(mat, slot):
    node = fabric_look.node(mat, _control(slot))
    if node:
        return node.inputs.get('Strength') if slot.endswith('normal') else node.inputs[0]


def back_color(mat):
    tint = fabric_look.node(mat, _BACK)
    return tint.inputs[1] if tint else None


def back_roughness(mat):
    value = fabric_look.node(mat, _ROUGHNESS)
    return value.outputs[0] if value else None


def _base(mat):
    group = fabric_look.node(mat, graphic_look.GROUP)
    if group and group.get(graphic_look._MANAGED):
        return group.inputs[0]
    return fabric_look.node(mat, fabric_look.SURFACE).inputs['Base Color']


def _mix_name(key):
    return _SIDE + ' ' + key.title()


def _target(mat, key):
    if key == 'texture':
        return _base(mat)
    if key == 'normal':
        from . import pucker_look
        return pucker_look.normal_input(mat)
    return fabric_look.node(mat, fabric_look.SURFACE).inputs[_INPUT[key]]


def _front(mat, key):
    mix = fabric_look.node(mat, _mix_name(key))
    if mix:
        return mix.inputs[{'texture': 1, 'normal': 4}.get(key, 2)]
    return _target(mat, key)


def sync_roughness(mat):
    """Keep the plain roughness editable even with a map or lining."""
    value = fabric_look.node(mat, fabric_look.SURFACE).inputs['Roughness'].default_value
    control = fabric_look.node(mat, _control('roughness'))
    if control:
        control.inputs[2].default_value = value
    elif different_back(mat):
        _front(mat, 'roughness').default_value = value


def _result(mat, slot):
    if slot == 'back_texture':
        return fabric_look.node(mat, _BACK).outputs[0]
    control = fabric_look.node(mat, _control(slot))
    if control:
        return control.outputs[0]
    if slot == 'back_roughness':
        return back_roughness(mat)


def _wire(mat, key):
    """Mix before artwork, leaving one Principled surface for the game baker."""
    tree = mat.node_tree
    name = _mix_name(key)
    mix = tree.nodes.get(name)
    target = _target(mat, key)
    front = _front(mat, key)
    back = _result(mat, 'back_' + key)
    # Only mix normals/opacity when at least one face uses the channel.
    linked = front.is_linked and front.links[0].from_node.name != _GEOMETRY
    enabled = different_back(mat) and (back is not None or linked)
    if not enabled:
        if mix:
            if linked:
                tree.links.new(front.links[0].from_socket, target)
            _remove(mat, name)
        return
    color, vector = key == 'texture', key == 'normal'
    index = 1 if color else 4 if vector else 2
    if not mix:
        mix = _new(mat, 'MixRGB' if color else 'Mix', name, 310, 300 - 240 * list(_INPUT).index(key))
        if vector:
            mix.data_type = 'VECTOR'
        tree.links.new(tree.nodes[_SIDE + ' Weight'].outputs[0], mix.inputs[0])
        if target.is_linked:
            tree.links.new(target.links[0].from_socket, mix.inputs[index])
        tree.links.new(mix.outputs[int(vector)], target)
    a, b = mix.inputs[index], mix.inputs[index + 1]
    if back is not None:
        tree.links.new(back, b)
    for socket in (a, b):
        if socket.is_linked:
            continue
        if vector:
            tree.links.new(tree.nodes[_GEOMETRY].outputs['Normal'], socket)
        else:
            socket.default_value = target.default_value if socket == a else 1.


def set_back(mat, enabled):
    if enabled == different_back(mat):
        return
    tree = mat.node_tree
    if enabled:
        if back_color(mat) is None:
            tint = _new(mat, 'MixRGB', _BACK, -50, -1410)
            tint.blend_type = 'MULTIPLY'
            tint.inputs[0].default_value = 0
            tint.inputs[1].default_value = tree.nodes[fabric_look.TINT].inputs[1].default_value
            value = _new(mat, 'Value', _ROUGHNESS, -290, -2270)
            value.outputs[0].default_value = tree.nodes[fabric_look.SURFACE].inputs['Roughness'].default_value
        # Solidify writes 0 on the outer shell, 1 inside and interpolates
        # across the cut edge. On thin cloth the missing weight reads as zero.
        geometry = _new(mat, 'NewGeometry', _GEOMETRY, -340, 700)
        shell = _new(mat, 'Attribute', _SHELL, -340, 370)
        shell.attribute_name = graphic_look.SHELL
        side = _new(mat, 'Math', _SIDE, -80, 560)
        side.operation = 'SUBTRACT'
        tree.links.new(shell.outputs['Fac'], side.inputs[0])
        tree.links.new(geometry.outputs['Backfacing'], side.inputs[1])
        absolute = _new(mat, 'Math', _SIDE + ' Weight', 110, 560)
        absolute.operation = 'ABSOLUTE'
        tree.links.new(side.outputs[0], absolute.inputs[0])
    else:
        # Keep the swatches for the next toggle. No back nodes are evaluated.
        for name in (_GEOMETRY, _SHELL, _SIDE, _SIDE + ' Weight'):
            _remove(mat, name)
    for key in _INPUT:
        _wire(mat, key)
    fabric_look.set_width(mat, fabric_look.width(mat))


def _data_copy(image):
    """Changing an image's color space must not change another material or print."""
    from . import fabric_library
    if image.is_dirty or image.source == 'GENERATED':
        copy = fabric_library.packed_copy(image)
        if not copy.packed_file:
            bpy.data.images.remove(copy)
            raise ValueError(f'Save {image.name} before using it as a map')
    else:
        copy = image.copy()
    copy.colorspace_settings.name = 'Non-Color'
    return copy


def set_image(mat, slot, source):
    if slot == 'texture':
        fabric_look.set_image(mat, source)
        return
    key = slot.removeprefix('back_')
    if key not in _INPUT or slot not in slots(mat):
        raise ValueError('Choose a fabric image slot first')
    if source and key != 'texture' and source.colorspace_settings.name != 'Non-Color':
        source = _data_copy(source)
    tree = mat.node_tree
    name = _name(slot)
    tex = tree.nodes.get(name)
    if source and not tex:
        y = -340 * SLOTS.index(slot)
        tex = _new(mat, 'TexImage', name, -570, y)
        tex.extension = 'REPEAT'
        tree.links.new(tree.nodes[fabric_look.MAPPING].outputs['Vector'], tex.inputs['Vector'])
        if key == 'texture':
            tree.links.new(tex.outputs['Color'], tree.nodes[_BACK].inputs[2])
        elif key == 'normal':
            normal = tree.nodes.get(_control(slot)) or _new(mat, 'NormalMap', _control(slot), -80, y)
            normal.uv_map = 'Pattern'
            tree.links.new(tex.outputs['Color'], normal.inputs['Color'])
        else:
            # The image node alone may have been deleted in the Shader Editor.
            red = tree.nodes.get(name + ' Channel') or _new(mat, 'SeparateColor', name + ' Channel', -290, y)
            mix = tree.nodes.get(_control(slot))
            if not mix:
                mix = _new(mat, 'Mix', _control(slot), -80, y)
                mix.inputs[0].default_value = 1
                mix.inputs[2].default_value = 1
            if slot == 'back_roughness':
                tree.links.new(back_roughness(mat), mix.inputs[2])
            tree.links.new(tex.outputs['Color'], red.inputs[0])
            tree.links.new(red.outputs[0], mix.inputs[3])
    if source:
        tex.image = source
    else:
        for part in (name, name + ' Channel', _control(slot)):
            _remove(mat, part)
    if key == 'texture':
        tree.nodes[_BACK].inputs[0].default_value = float(source is not None)
    elif not slot.startswith('back_') and source:
        tree.links.new(_result(mat, slot), _front(mat, key))
    _wire(mat, key)
    sync_roughness(mat)
    fabric_look.set_width(mat, fabric_look.width(mat))
