# SPDX-License-Identifier: Apache-2.0
"""Pin marks follow the displayed cloth, including a running drape."""

import blf
import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from ..core import buttons, measure
from . import cloth_drag, hidden_pieces, shape_object, state, surface_parts


def pick(context, event):
    obj = surface_parts._source(state.root(context))
    if obj is None:
        return None
    found = cloth_drag.hit(context, event, obj)
    if found is None:
        return None
    _, point, _ = found
    pieces, owners, flat, corners = surface_parts._surface(obj, context.evaluated_depsgraph_get())
    foot, _ = measure.tri_closest_features(np.array(point), *corners.transpose(1, 0, 2))
    index = int(np.argmin(np.linalg.norm(foot-point, axis=1)))
    tri = corners[index]
    uv = np.linalg.lstsq((tri[1:]-tri[0]).T, foot[index]-tri[0], rcond=None)[0]
    position = np.r_[1-uv.sum(), uv] @ flat[index]
    return pieces[owners[index]], tuple(position)


def markers(context, garment, mesh=None, positions=None, root=None):
    if not any(pin.enabled for piece in garment.pieces for pin in piece.pins):
        return []
    root = root or state.root(context)
    obj = surface_parts._source(root) if root else None
    if obj is None or obj.mode != 'OBJECT' or not obj.visible_get() or not obj.visible_in_viewport_get(context.space_data):
        return []
    stopped = mesh is None
    if stopped:
        surface = surface_parts._surface(obj, context.evaluated_depsgraph_get())
    else:
        surface = mesh.pieces, mesh.vertex_piece[mesh.triangles[:, 0]], mesh.rest[mesh.triangles], positions[mesh.triangles]
    if surface is None:
        return []
    result, hidden = [], hidden_pieces.hidden(root)
    for piece in garment.pieces:
        if piece.state == 'off' or not piece.pins or piece.id in hidden:
            continue
        found = buttons._frames(surface, piece.id, [p.position for p in piece.pins])
        if found is None:
            continue
        for pin, frame, valid in zip(piece.pins, *found):
            point = (np.array(shape_object.world_matrix(root) @ Vector(pin.target))
                     if stopped and pin.target is not None else frame[0])
            screen = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, Vector(point))
            if valid and pin.enabled and screen is not None:
                result.append((pin, point, np.array(screen)))
    return result


def draw():
    from . import pin_tools

    context = bpy.context
    if context.region_data is None or state.root(context) is None:
        return
    from . import simulate
    if simulate._operator is not None:
        rows = [(m.garment, m.drag.mesh, m.drag.positions, bpy.data.objects.get(m.root))
                for m in simulate._operator.members]
    else:
        rows = [(*pin_tools.display(context), state.root(context))]
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    depth = gpu.state.depth_test_get()
    width = gpu.state.line_width_get()
    blend = gpu.state.blend_get()
    gpu.state.depth_test_set('NONE')
    gpu.state.line_width_set(2)
    gpu.state.blend_set('ALPHA')
    try:
        marks = [mark for garment, mesh, positions, root in rows
                 for mark in markers(context, garment, mesh, positions, root)]
        for pin, _, screen in marks:
            color = (1, .75, .1, 1) if pin.id == pin_tools.selection(context) else ((.3, .85, 1, 1) if pin.hold == 'body' else (1, .4, .3, 1))
            angle = np.linspace(0, 2*np.pi, 25)
            ring = (screen + np.column_stack((np.cos(angle), np.sin(angle))) * 9).astype(np.float32)
            shader.bind()
            disk = np.array([[screen, a, b] for a, b in zip(ring[:-1], ring[1:])], np.float32).reshape(-1, 2)
            shader.uniform_float('color', (.04, .04, .04, .9))
            batch_for_shader(shader, 'TRIS', {'pos': disk}).draw(shader)
            shader.uniform_float('color', color)
            batch_for_shader(shader, 'LINE_STRIP', {'pos': ring}).draw(shader)
            blf.size(0, 11)
            blf.color(0, *color)
            blf.position(0, screen[0]-4, screen[1]-4, 0)
            blf.draw(0, 'B' if pin.hold == 'body' else 'S')
    finally:
        gpu.state.blend_set(blend)
        gpu.state.depth_test_set(depth)
        gpu.state.line_width_set(width)
