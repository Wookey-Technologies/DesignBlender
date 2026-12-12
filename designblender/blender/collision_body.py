# SPDX-License-Identifier: Apache-2.0
"""Closed collision copies. Never edits the avatar's mesh or modifiers."""

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core import checks
from ..solver import Body, components


class PreparationError(ValueError):
    pass


def arrays(bm):
    bm.verts.index_update()
    return Body(np.array([v.co for v in bm.verts]),
                np.array([[c.vert.index for c in t] for t in bm.calc_loop_triangles()]))


def recalculate(bm):
    # Recalculate Outside uses the current face normals to choose a side.
    # They can still be in object space after a transform, or missing on new faces.
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))


def _near(point):
    return "near world XYZ (" + ", ".join(f"{v:.7g}" for v in point) + ") m"


def solid_arrays(bm, name):
    """Check the actual triangles sent to the solver, one closed part at a time."""
    surface = arrays(bm)
    points, faces = surface.positions, surface.triangles
    # Measure from a point in each part, even far from the scene origin.
    part = components(len(points), faces)[faces[:, 0]]
    a, b, c = points[faces].transpose(1, 0, 2)
    volume = np.bincount(part, weights=checks._volume_terms(a, b, c, points[part]))
    bad = (volume[part] == 0) | ~np.isfinite(volume[part])
    if bad.any():
        index = np.flatnonzero(bad)[0]
        raise PreparationError(f"{name} encloses no usable volume {_near(a[index])}. "
                               "In Edit Mode check for overlapping faces, or add thickness with Solidify.")
    inward = volume[part] < 0
    faces[inward] = faces[inward, ::-1]
    return surface


def _parts(bm):
    remaining = set(bm.faces)
    parts = []
    for seed in bm.faces:
        if seed not in remaining:
            continue
        remaining.remove(seed)
        faces, stack = [], [seed]
        while stack:
            face = stack.pop()
            faces.append(face)
            for edge in face.edges:
                if len(edge.link_faces) > 2:
                    continue
                for neighbor in edge.link_faces:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
        parts.append(faces)
    return parts


def _copy(faces):
    bm = bmesh.new()
    vertices = dict.fromkeys(v for f in faces for v in f.verts)
    for v in vertices:
        vertices[v] = bm.verts.new(v.co)
    for face in faces:
        bm.faces.new([vertices[v] for v in face.verts])
    return bm


def _modified(context, bm, kind, size):
    mesh = bpy.data.meshes.new("Collision copy")
    obj = bpy.data.objects.new("Collision copy", mesh)
    try:
        bm.to_mesh(mesh)
        context.scene.collection.objects.link(obj)
        modifier = obj.modifiers.new("Collision surface", kind)
        if kind == "SOLIDIFY":
            modifier.thickness, modifier.offset = size, 0
            modifier.solidify_mode = "NON_MANIFOLD"
        else:
            modifier.mode, modifier.voxel_size = "VOXEL", size
            modifier.use_smooth_shade = False
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        result = bmesh.new()
        try:
            result.from_mesh(evaluated.to_mesh())
        finally:
            evaluated.to_mesh_clear()
        return result
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def _union(context, first, second):
    objects = []
    meshes = []
    try:
        for part in (first, second):
            mesh = bpy.data.meshes.new("Collision union")
            meshes.append(mesh)
            part.to_mesh(mesh)
            obj = bpy.data.objects.new("Collision union", mesh)
            objects.append(obj)
            context.scene.collection.objects.link(obj)
        modifier = objects[0].modifiers.new("Join collision parts", "BOOLEAN")
        modifier.operation, modifier.solver, modifier.object = "UNION", "EXACT", objects[1]
        evaluated = objects[0].evaluated_get(context.evaluated_depsgraph_get())
        result = bmesh.new()
        try:
            result.from_mesh(evaluated.to_mesh())
        finally:
            evaluated.to_mesh_clear()
        return result
    finally:
        for obj in objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)


def _size(bm):
    return float(np.ptp(np.array([v.co for v in bm.verts]), axis=0).max())


def _closed(bm):
    return bool(bm.faces) and all(e.is_manifold for e in bm.edges)


def _usable_union(bm):
    """Boolean results need usable triangles as well as closed edges."""
    if not _closed(bm):
        return False
    size = _size(bm)
    if abs(bm.calc_volume()) <= size**3 * 1e-12:
        return False
    points = np.array([[corner.vert.co for corner in triangle]
                       for triangle in bm.calc_loop_triangles()], dtype=float)
    areas = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    # The body may be read before a garment exists. Check small copies at
    # their own scale and leave the exact working area limit to the solver.
    unit = min(1., size / .5)
    return bool(np.isfinite(areas).all() and (areas >= 1e-10 * unit**2).all())


def _voxel(context, bm, size):
    result = _modified(context, bm, "REMESH", size)
    recalculate(result)
    result.normal_update()
    # Cover the original surface despite the grid rounding inward at corners.
    for vertex in result.verts:
        vertex.co += vertex.normal * (np.sqrt(3) * size)
    return result


def _repair(context, bm, label, changes):
    size = _size(bm)
    if size <= 1e-10:
        bm.free()
        raise PreparationError(f"{label} has no usable surface. Delete it in Edit Mode or add thickness with Solidify.")
    recalculate(bm)
    if not _closed(bm):
        boundary = [e for e in bm.edges if e.is_boundary]
        simple = all(e.is_manifold or e.is_boundary for e in bm.edges)
        original = bm.copy()
        try:
            if simple:
                bmesh.ops.holes_fill(bm, edges=boundary, sides=0)
                recalculate(bm)
            area = sum(f.calc_area() for f in bm.faces)
            if simple and _closed(bm) and abs(bm.calc_volume()) > area * size * .01:
                changes.add("closed openings")
            else:
                bm.free()
                bm = _modified(context, original, "SOLIDIFY", size / 1000)
                changes.add("thickened sheets")
        finally:
            original.free()
    if not _closed(bm):
        rebuilt = _voxel(context, bm, size / 192)
        bm.free()
        bm = rebuilt
        changes.add("rebuilt damaged parts")
    if not _closed(bm) or abs(bm.calc_volume()) <= size**3 * 1e-12:
        bm.free()
        raise PreparationError(f"{label} could not enclose a volume. Delete overlapping faces in Edit Mode "
                               "or add thickness with Solidify.")
    recalculate(bm)
    return bm


def _inside(tree, part, point, size):
    direction = Vector((.819, .337, .465)).normalized()
    origin = Vector(point)
    seen = set()
    while True:
        hit, _, face, _ = tree.ray_cast(origin, direction)
        if hit is None:
            return len(seen) % 2 == 1
        if face in seen:
            # A repeated hit makes the ray count unreliable.
            surface = arrays(part)
            a, b, c = surface.positions[surface.triangles].astype(float).transpose(1, 0, 2)
            return checks._inside_closed(a, b, c, np.array(point))
        seen.add(face)
        # All three components point forward. Advance at least one float32
        # step even when the part is small compared with its world position.
        step = hit + direction * (size * 1e-6)
        origin = Vector(np.nextafter(np.asarray(step, np.float32), np.float32(np.inf)))


def _outer(context, parts, changes, name):
    if len(parts) < 2:
        return parts
    trees = [BVHTree.FromBMesh(p) for p in parts]
    bounds = [(np.array([v.co for v in p.verts]).min(0),
               np.array([v.co for v in p.verts]).max(0)) for p in parts]
    groups = [{i} for i in range(len(parts))]
    hidden = set()
    for i, (lo, hi) in enumerate(bounds):
        for j in range(i):
            low, high = bounds[j]
            if np.any(lo > high) or np.any(low > hi):
                continue
            if trees[i].overlap(trees[j]):
                group = groups[i] | groups[j]
                for k in group:
                    groups[k] = group
            elif _inside(trees[j], parts[j], next(iter(parts[i].verts)).co, float((high - low).max())):
                hidden.add(i)
            elif _inside(trees[i], parts[i], next(iter(parts[j].verts)).co, float((hi - lo).max())):
                hidden.add(j)
    if hidden:
        changes.add("removed enclosed parts")
    output, visited = [], set()
    for i, part in enumerate(parts):
        if i in hidden or i in visited:
            continue
        group = groups[i] - hidden
        visited.update(group)
        if len(group) == 1:
            output.append(part)
            continue
        joined = part.copy()
        try:
            for k in sorted(group - {i}):
                combined = _union(context, joined, parts[k])
                joined.free()
                joined = combined
                if not _usable_union(joined):
                    break
            if _usable_union(joined):
                rebuilt = joined.copy()
            else:
                joined.free()
                joined = _copy([f for k in sorted(group) for f in parts[k].faces])
                rebuilt = _voxel(context, joined, _size(joined) / 256)
                changes.add("rebuilt overlapping parts")
            recalculate(rebuilt)
            if not _usable_union(rebuilt):
                rebuilt.free()
                labels = ', '.join(str(k + 1) for k in sorted(group))
                raise PreparationError(f"{name}, parts {labels} could not be joined. Separate or thicken the touching parts.")
            output.append(rebuilt)
        finally:
            joined.free()
        changes.add("joined overlapping parts")
    for i, part in enumerate(parts):
        if part not in output:
            part.free()
    return output


def prepare(context, bm, name):
    changes = set()
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    recalculate(bm)
    # Keep the vertex and triangle order of clean closed avatars, including mirrors.
    if _closed(bm):
        parts = _parts(bm)
        if len(parts) == 1 and abs(bm.calc_volume()) > _size(bm)**3 * 1e-12:
            return solid_arrays(bm, name), "", False
    seen, duplicate = set(), []
    for face in bm.faces:
        key = frozenset(face.verts)
        if key in seen or face.calc_area() == 0:
            duplicate.append(face)
        seen.add(key)
    if duplicate:
        bmesh.ops.delete(bm, geom=duplicate, context="FACES_ONLY")
        changes.add("removed damaged faces")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    parts = []
    try:
        for i, faces in enumerate(_parts(bm)):
            label = f"{name}, part {i + 1} {_near(faces[0].verts[0].co)}"
            try:
                parts.append(_repair(context, _copy(faces), label, changes))
            except PreparationError:
                raise
            except (ValueError, RuntimeError) as error:
                raise PreparationError(f"{label} could not be closed. Delete it in Edit Mode "
                                       "or add thickness with Solidify.") from error
        if not parts:
            raise PreparationError(f"{name}, part 1 has no usable faces. Delete it in Edit Mode "
                                   "or add thickness with Solidify.")
        parts = _outer(context, parts, changes, name)
        if not changes:
            return solid_arrays(bm, name), "", False
        positions, triangles, count = [], [], 0
        for part in parts:
            data = solid_arrays(part, name)
            positions.append(data.positions)
            triangles.append(data.triangles + count)
            count += len(data.positions)
        return (Body(np.concatenate(positions), np.concatenate(triangles)),
                f"{name}: {', '.join(sorted(changes))} for cloth collision.", False)
    finally:
        for part in parts:
            part.free()
