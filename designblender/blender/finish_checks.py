# SPDX-License-Identifier: Apache-2.0
"""Check placed cloth and finished triangles against the body in its current pose."""

import numpy as np
from mathutils.bvhtree import BVHTree

from ..core import checks, cloth_scale
from . import body, finish_clearance, finished_mesh, shape_object, store, surface_parts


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
    bp, bt = collision.positions, collision.triangles
    if unit != 1:
        bp = bp / unit
    tree = BVHTree.FromPolygons(bp.tolist(), bt.tolist(), all_triangles=True)
    return tree, (bp, bt, checks._body_normals(bp, bt)[:4])


def _affected(points, triangles, tree, surface):
    bp, bt, _ = surface
    cloth = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)
    pairs = np.asarray(cloth.overlap(tree), int).reshape(-1, 2)
    crossing = np.zeros(len(triangles), bool)
    if len(pairs):
        # Reject mere edge contact using the same test as the simulated cloth.
        hit = checks._triangles_intersect(
            np.concatenate((points, bp)), np.concatenate((triangles, bt + len(points))),
            pairs[:, 0], pairs[:, 1] + len(triangles))
        crossing[pairs[hit, 0]] = True
    distance, _ = finish_clearance._signed(tree, points, surface)
    # Blender's overlap test skips coplanar faces. Test just the contact area.
    touching = np.flatnonzero((np.abs(distance) <= 1e-10)[triangles].any(axis=1))
    if len(touching):
        found = checks.check_surface_crossings(points, triangles[touching], bp, bt)
        crossing[touching[found.triangles]] = True
    faces = np.flatnonzero(crossing)
    if len(faces):
        yield faces, 'crosses'
    # A separate lining can be buried even when the outer shell crosses.
    inside = finish_clearance.enclosed(points, triangles, bp, bt, distance < -1e-10, faces)
    buried = np.flatnonzero(inside[triangles].any(axis=1))
    if len(buried):
        yield buried, 'is inside'


def placement_warning(garment, mesh, positions, collision, *, pieces=None):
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
    unit = cloth_scale.mesh_unit(mesh)
    points = positions / unit if unit != 1 else positions
    affected = set()
    for faces, _ in _affected(points, triangles, *_surface(collision, unit)):
        affected.update(owners[faces])
    if not affected:
        return ""
    names = ", ".join(garment.piece(mesh.pieces[i]).name for i in sorted(affected))
    return f"Cloth inside the body ({names}). Move it outside with G before simulating."


def _piece(obj, data, face, names):
    attribute = data.attributes.get(shape_object._PIECE)
    polygon = data.loop_triangles[face].polygon_index
    if attribute and attribute.domain == 'FACE' and polygon < len(attribute.data):
        index = attribute.data[polygon].value
        pieces = obj.data.get(finished_mesh._PIECES, ())
        if 0 <= index < len(pieces) and pieces[index] in names:
            return ' on ' + names[pieces[index]]
    return ''


def findings(context, root, collision, levels=()):
    """Keep world triangles for drawing. Evaluated indices cannot select drape points."""
    items = [*objects(root), *levels]
    if not items or collision is None:
        return []
    target = context.scene.designblender.body
    garment = store.load(root)
    obj = finished_mesh.find(root)
    unit = obj.data.get(finished_mesh._UNIT) if obj else None
    if unit is None:
        unit = cloth_scale.pattern_unit(garment.pieces)
    # Test intersections in working meters, but draw and report the actual pose.
    tree, surface = _surface(collision, unit)
    names = {p.id: p.name for p in garment.pieces}
    result = []
    with finish_clearance.enabled(context, items):
        graph = context.evaluated_depsgraph_get()
        for obj in items:
            evaluated = obj.evaluated_get(graph)
            if not evaluated.is_evaluated:
                message = f'Enable {obj.name} in this view layer to check it against {target.name}.'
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
    if not target or (not levels and not finished_mesh.find(root)):
        return []
    try:
        collision = body.read(context, target)
    except body.BodyError as error:
        return [f'Could not check the finished mesh against {target.name}. {error}']
    return [f.message for f in findings(context, root, collision, levels)]
