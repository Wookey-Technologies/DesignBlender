# SPDX-License-Identifier: Apache-2.0
"""Check placed cloth and finished triangles against the body and other layers."""

import numpy as np
from mathutils.bvhtree import BVHTree

from ..core import checks, cloth_scale
from . import body, finish_clearance, finish_layers, finished_mesh, shape_object, store, surface_parts


def objects(root):
    """Details follow the simulated cloth when the finish is turned off."""
    obj = finished_mesh.find(root)
    if not obj:
        return []
    result = [obj]
    if root.get(finished_mesh._SHOW):
        marks = [kind.MARK for kind in surface_parts.kinds()]
        result.extend(o for o in root.children if o.type == 'MESH' and any(o.get(m) for m in marks))
    return result


def _surface(collision, unit):
    bp = np.asarray(collision.positions, float)
    if unit != 1:
        bp = bp / unit
    return finish_clearance.prepare_surface(bp, collision.triangles)


def _crossings(points, triangles, tree, surface, distance):
    bp, bt, (normals, *_) = surface
    cloth = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)
    pairs = np.asarray(cloth.overlap(tree), int).reshape(-1, 2)
    crossing = np.zeros(len(triangles), bool)
    if len(pairs):
        hit = checks._triangles_intersect(
            np.concatenate((points, bp)), np.concatenate((triangles, bt + len(points))),
            pairs[:, 0], pairs[:, 1] + len(triangles))
        crossing[pairs[hit, 0]] = True
    # Tree overlap skips coplanar patches, including a body face entirely
    # within a cloth triangle. Query a sphere enclosing each nearby face.
    corners = points[triangles]
    low, high = corners.min(1), corners.max(1)
    diameter = np.linalg.norm(high - low, axis=1)
    near = np.flatnonzero(~crossing & (np.abs(distance[triangles]).max(1) <= diameter + 1e-10))
    centers = (low + high) * .5
    padding = 4 * np.finfo(np.float32).eps * np.maximum(1., np.abs(centers).max(1) + diameter)
    for start in range(0, len(near), 1024):
        pairs = []
        for i in near[start:start + 1024]:
            hits = tree.find_nearest_range(centers[i], diameter[i] * .5 + padding[i])
            pairs.extend((i, hit[2]) for hit in hits)
        if pairs:
            ci, bi = np.asarray(pairs).T
            delta = corners[ci] - bp[bt[bi, 0], None]
            plane = np.einsum('kij,kj->ki', delta, normals[bi])
            flat = np.abs(plane).max(1) <= 1e-11
            if flat.any():
                ci, bi = ci[flat], bi[flat]
                hit = checks._coplanar_overlap(corners[ci], bp[bt[bi]], normals[bi])
                crossing[ci[hit]] = True
    return np.flatnonzero(crossing)


def _affected(points, triangles, tree, surface):
    bp, bt, _ = surface
    distance, _ = finish_clearance._signed(tree, points, surface)
    faces = _crossings(points, triangles, tree, surface, distance)
    if len(faces):
        yield faces, 'crosses'
    # A separate lining can be buried even when the outer shell crosses.
    inside = finish_clearance.enclosed(points, triangles, bp, bt, distance < -1e-10, faces)
    buried = np.flatnonzero(inside[triangles].any(axis=1))
    if len(buried):
        yield buried, 'is inside'


def placement_warning(garment, mesh, positions, collision, *, pieces=None, surfaces=None):
    """Name pieces buried in or cutting through the body, without moving them."""
    triangles = mesh.triangles
    owners = mesh.vertex_piece[triangles[:, 0]]
    if pieces is not None:
        selected = [i for i, pid in enumerate(mesh.pieces) if pid in pieces]
        keep = np.isin(owners, selected)
        if not keep.all():
            # Don't check old cloth as isolated points when adding to a garment.
            vertices, local = np.unique(triangles[keep], return_inverse=True)
            positions, triangles, owners = positions[vertices], local.reshape(-1, 3), owners[keep]
    if not len(triangles):
        return ""
    bp = collision.positions
    if (positions.max(0) < bp.min(0)).any() or (bp.max(0) < positions.min(0)).any():
        return ""
    unit = cloth_scale.mesh_unit(mesh)
    points = positions / unit if unit != 1 else positions
    if surfaces is None:
        surfaces = {}
    key = id(collision), unit
    if key not in surfaces:
        surfaces[key] = _surface(collision, unit)
    affected = set()
    for faces, _ in _affected(points, triangles, *surfaces[key]):
        affected.update(owners[faces])
    if not affected:
        return ""
    names = ", ".join(garment.piece(mesh.pieces[i]).name for i in sorted(affected))
    return f"Cloth inside the body ({names}). Stop if running. Use Place Piece to drag each panel outside."


def _piece(obj, data, face, names):
    attribute = data.attributes.get(shape_object._PIECE)
    polygon = data.loop_triangles[face].polygon_index
    if attribute and attribute.domain == 'FACE' and polygon < len(attribute.data):
        index = attribute.data[polygon].value
        pieces = obj.data.get(finished_mesh._PIECES, ())
        if 0 <= index < len(pieces) and pieces[index] in names:
            return ' on ' + names[pieces[index]]
    return ''


def _layers(obj, data, working, triangles, points, names):
    # In Edit Mode only the evaluated copy has the current faces and IDs.
    owner, ids = finish_layers.pieces(data, obj.data)
    if owner is None:
        return
    if finish_layers.GAME_SHEETS in obj.data:
        sheet = np.asarray(obj.data[finish_layers.GAME_SHEETS])[owner]
    else:
        layout = finish_layers.sheets(obj, triangles, (owner, ids))
        if layout is None:
            return
        sheet = layout.sheet
    for _, _, a, b in finish_layers.crossings(working, triangles, sheet, check=True):
        faces = np.unique(np.r_[a, b])
        labels = [names.get(ids[i], ids[i]) for i in np.unique(owner[faces])]
        message = f"{obj.name} has crossing layers on {', '.join(labels)}."
        yield checks.Finding('finished_layers', 'Finished layers', message, len(faces), np.empty(0, int),
                             detail={'marks': points[triangles[faces]], 'object': obj.name})


def findings(context, root, collision, levels=()):
    """Keep world triangles for drawing. Evaluated indices cannot select drape points."""
    items = [*objects(root), *levels]
    if not items:
        return []
    target = context.scene.designblender.body
    garment = store.load(root)
    obj = finished_mesh.find(root)
    unit = obj.data.get(finished_mesh._UNIT) if obj else None
    if unit is None:
        unit = cloth_scale.pattern_unit(garment.pieces)
    # Test intersections in working meters, but draw and report the actual pose.
    if collision:
        tree, surface = _surface(collision, unit)
    names = {p.id: p.name for p in garment.pieces}
    result = []
    with finish_clearance.enabled(context, items):
        graph = context.evaluated_depsgraph_get()
        for obj in items:
            layers = obj.get(finished_mesh.MARK) or finish_layers.GAME_SHEETS in obj.data
            if not collision and not layers:
                continue
            evaluated = obj.evaluated_get(graph)
            if not evaluated.is_evaluated:
                message = f'Enable {obj.name} in this view layer to check it.'
                result.append(checks.Finding('finished_crossing', 'Finished triangles', message,
                                              0, np.empty(0, int), skipped=True))
                continue
            # In Edit Mode evaluated.data can have no faces or empty attributes.
            data = evaluated.to_mesh()
            try:
                if not len(data.polygons):
                    continue
                world = np.array(evaluated.matrix_world)
                points = finish_clearance._positions(data) @ world[:3, :3].T + world[:3, 3]
                triangles = finish_clearance._triangles(data)
                working = points / unit if unit != 1 else points
                if layers:
                    result.extend(_layers(obj, data, working, triangles, points, names))
                if not collision:
                    continue
                for faces, problem in _affected(working, triangles, tree, surface):
                    marks = points[triangles[faces]]
                    piece = _piece(obj, data, int(faces[0]), names)
                    near = ', '.join(f'{v:.4f}' if unit == 1 else f'{v:.7g}' for v in marks[0].mean(axis=0))
                    message = f'{obj.name} {problem} {target.name}{piece} near ({near}) m in world space.'
                    result.append(checks.Finding('finished_crossing', 'Finished triangles', message,
                                                  len(faces), np.empty(0, int),
                                                  detail={'marks': marks, 'object': obj.name}))
            finally:
                evaluated.to_mesh_clear()
    return result


def export_warnings(context, root, levels=()):
    """Recheck now, even if the user never ran Check Garment."""
    target = context.scene.designblender.body
    if not levels and not finished_mesh.find(root):
        return []
    try:
        collision = body.read(context, target) if target else None
    except body.BodyError as error:
        return [f'Could not check the finished mesh against {target.name}. {error}']
    return [f.message for f in findings(context, root, collision, levels)]
