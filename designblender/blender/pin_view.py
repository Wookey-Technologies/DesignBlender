# SPDX-License-Identifier: Apache-2.0
"""Pin marks follow the displayed cloth, including a running drape."""

import weakref

import blf
import bpy
import gpu
import numpy as np
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from ..core import buttons, cloth_lines, cloth_scale, measure, pins, polylines
from ..core.document import PinArea
from . import cloth_drag, cloth_view, hidden_pieces, shape_object, state, surface_parts


def pick(context, event):
    obj = surface_parts._source(state.root(context))
    if obj is None:
        return None
    found = cloth_drag.hit(context, event, obj)
    if found is None:
        return None
    _, point, face = found
    surface = surface_parts._surface(obj, context.evaluated_depsgraph_get(), hit_face=face)
    if surface is None or not len(surface[1]):
        if shape_object._MARK not in obj.data:
            raise ValueError('Update the finished mesh before pinning this piece')
        return None
    pieces, owners, flat, corners = surface
    foot, _ = measure.tri_closest_features(np.array(point), *corners.transpose(1, 0, 2))
    index = int(np.argmin(np.linalg.norm(foot-point, axis=1)))
    tri = corners[index]
    uv = np.linalg.lstsq((tri[1:]-tri[0]).T, foot[index]-tri[0], rcond=None)[0]
    position = np.r_[1-uv.sum(), uv] @ flat[index]
    piece = pieces[owners[index]]
    if not any(p.id == piece for p in state.garment(context).pieces):
        raise ValueError('Update the finished mesh before pinning this piece')
    return piece, tuple(position)


def _samples(shown, owner):
    """Map both sides of finished cloth to the same flat triangles."""
    own = shown.owners == owner
    flat = shown.flat[own].reshape(-1, 2)
    points = shown.corners[own].reshape(-1, 3)
    if shown.back is None or not len(flat):
        _, first, index = np.unique(flat, axis=0, return_index=True, return_inverse=True)
        return flat, index, points[first], None

    # Subdivision rounds the same vertex differently in adjacent faces.
    # Keep distant corners separate where a seam welds a piece to itself.
    vertices = shown.vertices[own].ravel()
    tolerance = np.ptp(flat, axis=0).max() * 1e-6
    canonical = np.empty(len(flat), int)
    remaining = np.arange(len(flat))
    while len(remaining):
        _, first, group = np.unique(vertices[remaining], return_index=True, return_inverse=True)
        same = remaining[first[group]]
        close = np.abs(flat[remaining] - flat[same]).max(axis=1) <= tolerance
        canonical[remaining[close]] = same[close]
        remaining = remaining[~close]
    back_owner, back_flat, back_points = shown.back
    back = back_owner == owner
    reverse = None
    if back.any():
        # Solidify copies the original corner coordinates onto its reverse.
        uv = np.concatenate((flat, back_flat[back].reshape(-1, 2)))
        _, ids = np.unique(uv, axis=0, return_inverse=True)
        match = np.full(ids.max()+1, -1, int)
        match[ids[len(flat):]] = np.arange(len(uv)-len(flat))
        rows = match[ids[:len(flat)]]
        reverse = back_points[back].reshape(-1, 3)[rows]
        reverse[rows < 0] = points[rows < 0]
    flat = flat[canonical]
    _, first, index = np.unique(flat, axis=0, return_index=True, return_inverse=True)
    return flat, index, points[first], reverse[first] if reverse is not None else None


def areas(context, root, polygon):
    """Pick visible vertices once on release. X-Ray reaches through folds."""
    shown = cloth_view.view(context, root)
    if shown is None:
        return {}
    region, view = context.region, context.region_data
    owners = {child: (root, None) for child in root.children}
    owners[surface_parts._source(root)] = root, shown
    shading = context.space_data.shading
    through = shading.show_xray_wireframe if shading.type == 'WIREFRAME' else shading.show_xray
    step = 1e-5 * cloth_scale.pattern_unit(shown.garment.pieces)

    def visible(points):
        screen, front = cloth_view._pixels(region, view, points)
        chosen = front & polylines.contains(polygon, screen)
        if not through:
            for i in np.flatnonzero(chosen):
                x, y = screen[i]
                origin, direction = cloth_drag.ray(region, view, region.x+x, region.y+y)
                direction.normalize()
                # Start at the cloth. A ray from the far end of an orthographic
                # view can miss its own vertex by more than the gap to a fold.
                start = Vector(points[i]) - direction * step
                depth = (start - origin).dot(direction)
                if cloth_view._surfaces(context, start, -direction, owners, stop=depth, step=step):
                    chosen[i] = False
        return chosen

    result = {}
    for piece in shown.garment.pieces:
        if piece.state != 'active' or piece.id not in shown.pieces:
            continue
        flat, index, points, reverse = _samples(shown, shown.pieces.index(piece.id))
        chosen = visible(points)
        if reverse is not None:
            chosen[~chosen] = visible(reverse[~chosen])
        if chosen.any():
            loops = pins.outline(flat.reshape(-1, 3, 2), chosen[index].reshape(-1, 3))
            result[piece.id] = PinArea(loops, pins.frame(piece, shown.pattern))
    return result


# The flat triangles and the area stay fixed while an animation or drape moves.
_boundaries = {}


def _area_paths(piece, pin, surface, key, pattern):
    pieces, owners, flat, corners = surface
    if piece.id not in pieces:
        return []
    cached = _boundaries.get(id(pin.area))
    if cached is None or cached[0]() is not pin.area or cached[1]() is not key:
        rows = np.flatnonzero(owners == pieces.index(piece.id))
        if not len(rows):
            return []
        paths = pins.contours(pins.frame(piece, pattern), pin.area)
        faces, weights = cloth_lines.on_cloth(flat[rows], np.concatenate(paths))
        area_id = id(pin.area)

        def forget(ref):
            _boundaries.pop(area_id, None)

        cached = (weakref.ref(pin.area, forget), weakref.ref(key, forget), rows[faces], weights,
                  np.cumsum([len(path) for path in paths])[:-1])
        _boundaries[area_id] = cached
    _, _, faces, weights, cuts = cached
    return np.split(np.einsum('ni,nij->nj', weights, corners[faces]), cuts)


def markers(context, garment, mesh=None, positions=None, root=None, strokes=None):
    if not any(pin.enabled for piece in garment.pieces for pin in piece.pins):
        return []
    root = root or state.root(context)
    obj = surface_parts._source(root) if root else None
    if obj is None or obj.mode != 'OBJECT' or not obj.visible_get() or not obj.visible_in_viewport_get(context.space_data):
        return []
    if mesh is None:
        shown = cloth_view.view(context, root)
        if shown is None:
            return []
        surface = shown.pieces, shown.owners, shown.flat, shown.corners
    else:
        surface = mesh.pieces, mesh.triangle_piece, mesh.rest[mesh.triangles], positions[mesh.triangles]
    result, hidden = [], hidden_pieces.hidden(root)

    def mark(pin, point):
        screen = view3d_utils.location_3d_to_region_2d(context.region, context.region_data, Vector(point))
        if screen is not None:
            result.append((pin, point, np.array(screen)))

    for piece in garment.pieces:
        if piece.state == 'off' or not piece.pins or piece.id in hidden:
            continue
        spots = [p for p in piece.pins if p.enabled and p.position is not None]
        if spots:
            found = buttons._frames(surface, piece.id, [p.position for p in spots])
            if found is not None:
                for pin, frame, valid in zip(spots, *found):
                    if valid:
                        mark(pin, np.array(shape_object.world_matrix(root) @ Vector(pin.target))
                             if mesh is None and pin.target is not None else frame[0])
        for pin in piece.pins:
            if not pin.enabled or pin.position is not None:
                continue
            if pin.area:
                paths = _area_paths(piece, pin, surface, mesh.rest if mesh is not None else shown.flat,
                                    None if mesh is not None else shown.pattern)
            elif mesh is None:
                paths = shown.lines.paths(shown.samples, pin.path)
            else:
                paths = [positions[mesh.edge_vertices[e.id]] for e in pins.path_edges(piece, pin.path)
                         if e.id in mesh.edge_vertices]
            if paths:
                points = np.concatenate(paths)
                mark(pin, points[len(points)//2])
                if strokes is not None:
                    strokes.append((pin, paths))
    return result


def stroke(points, color, width, kind='LINE_STRIP'):
    shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    shader.bind()
    shader.uniform_float('viewportSize', gpu.state.viewport_get()[2:])
    shader.uniform_float('lineWidth', width)
    shader.uniform_float('color', color)
    coords = np.column_stack((points, np.zeros(len(points)))).astype(np.float32)
    batch_for_shader(shader, kind, {'pos': coords}).draw(shader)


def _color(root, pin):
    from . import pin_tools
    if pin_tools.selected == (root.name, pin.id):
        return (1, .78, .12, 1)
    return (.3, .85, 1, 1) if pin.hold == 'body' else (1, .4, .3, 1)


def draw():
    from . import simulate
    context = bpy.context
    if context.region_data is None or state.root(context) is None:
        return
    if simulate._operator is not None:
        rows = [(m.garment, m.drag.mesh, m.drag.positions, bpy.data.objects.get(m.root))
                for m in simulate._operator.members]
    else:
        rows = [(state.garment(context), None, None, state.root(context))]
    marks, lines = [], {}
    for garment, mesh, positions, root in rows:
        if root is None:
            continue
        strokes = []
        for pin, _, screen in markers(context, garment, mesh, positions, root, strokes):
            marks.append((pin, screen, _color(root, pin)))
        for pin, paths in strokes:
            for path in paths:
                pixels, front = cloth_view._pixels(context.region, context.region_data, path)
                segments = np.stack((pixels[:-1], pixels[1:]), axis=1)[front[:-1] & front[1:]]
                if len(segments):
                    lines.setdefault(_color(root, pin), []).append(segments.reshape(-1, 2))
    if not marks and not lines:
        return
    depth = gpu.state.depth_test_get()
    blend = gpu.state.blend_get()
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('ALPHA')
    try:
        for color, paths in lines.items():
            points = np.concatenate(paths)
            stroke(points, (.03, .03, .04, .7), 4, 'LINES')
            stroke(points, color, 2, 'LINES')
        if marks:
            _draw_marks(marks)
    finally:
        gpu.state.blend_set(blend)
        gpu.state.depth_test_set(depth)


def _draw_marks(marks):
    angle = np.linspace(0, 2*np.pi, 25)
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    centers = np.array([screen for _, screen, _ in marks])[:, None, :]
    shader = gpu.shader.from_builtin('FLAT_COLOR')
    shader.bind()
    for radius, colors in ((10, [color for _, _, color in marks]), (8, [(.014, .014, .016, 1)] * len(marks))):
        ring = centers + circle * radius
        disk = np.stack((np.broadcast_to(centers, ring[:, :-1].shape), ring[:, :-1], ring[:, 1:]), axis=2)
        batch_for_shader(shader, 'TRIS', {'pos': disk.reshape(-1, 2).astype(np.float32),
                         'color': np.repeat(np.float32(colors), 72, axis=0)}).draw(shader)
    blf.size(0, 11)
    for pin, screen, color in marks:
        blf.color(0, *color)
        blf.position(0, screen[0]-4, screen[1]-4, 0)
        blf.draw(0, 'B' if pin.hold == 'body' else 'S')
