# SPDX-License-Identifier: Apache-2.0
"""Sew a second layer to the cloth as it lies in 3D."""

from dataclasses import replace

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.types import Operator
from mathutils.bvhtree import BVHTree

from ..core import checks, cloth_scale, document, drape, editing, folding, layers, meshing, placement, surface_pattern
from . import body, fold_tools, mirror_sewing, shape_object, state, store
from .delaunay import cdt
from .edit_tools import Command

_failure = None


def _selection(context):
    target = context.scene.designblender.body
    return (state.root(context).session_uid, state.revision(), target.session_uid if target else None,
            frozenset(state.selection))


def last_failure(context):
    """Keep the reason beside the buttons for the selection that failed."""
    if _failure and _failure[0] == _selection(context):
        return _failure[1]


@persistent
def _body_changed(scene, depsgraph):
    global _failure
    if not _failure:
        return
    target = scene.designblender.body
    if target and target.session_uid == _failure[0][2] and any(
            (u.is_updated_geometry or u.is_updated_transform)
            and u.id.original in (target, target.data) for u in depsgraph.updates):
        _failure = None
        state.redraw(bpy.context)


def _fronts(mesh, positions, chosen, unit):
    """One smooth offset across seams that are already closed."""
    joined = []
    for chain in mesh.chains:
        a, b = chain.a, chain.b
        close = chosen[a] & chosen[b] & (np.linalg.norm(positions[a] - positions[b], axis=1) < 2e-7 * unit)
        joined.append((a[close], b[close]))
    groups = checks._vertex_groups(len(positions), joined)
    return surface_pattern.vertex_normals(positions, groups[mesh.triangles])[groups]


def _outside(tree, points, normals, unit):
    """Choose one side per piece so that folds stay together."""
    if tree is None:
        return 1
    score = 0.
    for point, normal in zip(points, normals):
        foot, face, _, distance = tree.find_nearest(point, .25 * unit)
        if foot is not None:
            away = (point - foot) / distance if distance > 1e-7 * unit else face
            score += normal @ away
    return -1 if score < 0 else 1


def _placement(root, garment, piece, offset):
    """Offset the reset placement at its origin, in the placement's own frame."""
    place = piece.placement
    if place is None:
        return None
    rotation = placement.rotation_matrix(place.rotation)
    if place.guide is None:
        linear = np.array(root.matrix_world)[:3, :3]
        normal = np.cross(*(linear @ rotation)[:, :2].T)
        delta = np.linalg.solve(linear, normal / np.linalg.norm(normal))
    else:
        guide = next(g for g in garment.guides if g.id == place.guide)
        delta = rotation @ placement.guide_frame(guide, place.around, place.height)[3]
    return replace(place, location=tuple(float(x) for x in place.location + offset * delta))


def _prepare(context, root, garment, sources, edges, outside):
    obj = shape_object.find(root)
    if obj and obj.mode != 'OBJECT':
        raise editing.EditError("Leave Edit Mode before adding a layer")
    if obj:
        shape = shape_object.read(obj)
        stamp = obj.data.get(shape_object._TOPOLOGY)
        if stamp is None:
            stamp = shape_object.topology_stamp(meshing.build(garment, cdt, shape.pieces))
        if (stamp != shape_object.topology_stamp(shape) or len(obj.data.polygons) != len(shape.triangles)
                or any(edge.is_loose for edge in obj.data.edges)):
            raise editing.EditError("The cloth topology was edited. Undo the mesh edits before adding a layer")
    old, positions, _ = shape_object.starting_shape(root, garment)
    ids = {}
    copies, neighbors = layers.add_layer(garment, sources, edges, outside=outside,
                                         mirror=mirror_sewing.on(), copied_ids=ids)
    for pid in set(sources + neighbors):
        if pid not in old.pieces:
            raise editing.EditError(f"Place {garment.piece(pid).name} in 3D before adding a layer")
    target = context.scene.designblender.body
    collider = body.read(context, target) if target is not None else None
    tree = (BVHTree.FromPolygons(collider.positions.tolist(), collider.triangles.tolist(), all_triangles=True)
            if collider is not None else None)
    chosen = np.isin(old.vertex_piece, [old.pieces.index(pid) for pid in neighbors])
    unit = cloth_scale.mesh_unit(old)
    fronts = _fronts(old, positions, chosen, unit)
    gap = folding.clearance(garment, old) + .001 * unit
    lifted = positions.copy()
    for pid, copy in zip(neighbors, copies):
        piece = garment.piece(pid)
        own = old.vertex_piece == old.pieces.index(pid)
        side = _outside(tree, positions[own], fronts[own], unit)
        offset = side * (copy.layer - piece.layer) * gap
        lifted[own] += offset * fronts[own]
        copy.placement = _placement(root, garment, piece, offset)

    # An edge sewn elsewhere can give the two panels different triangulations.
    # Use their common pattern coordinates, never their vertex numbers.
    created = [p.id for p in copies]
    mesh = meshing.build(garment, cdt, [*old.pieces, *created])
    original = drape.Shape(old.pieces, old.vertex_piece, old.rest, old.triangles, positions)
    result, _ = drape.transfer(original, mesh)
    raised = replace(original, positions=lifted)
    for pid, new in zip(neighbors, created):
        faces = old.triangles[old.triangle_piece == old.pieces.index(pid)]
        own = mesh.vertex_piece == mesh.pieces.index(new)
        result[own] = drape._carry(raised, faces, mesh.rest[own])
    new = np.isin(mesh.vertex_piece, [mesh.pieces.index(pid) for pid in created])
    moving = new[mesh.triangles[:, 0]]
    # Pressure pulls the two faces apart as soon as sewing starts. Seat the
    # rim of a padded panel first, leaving the offset across its interior.
    padded = {mesh.pieces.index(q.id) for q in copies if q.pressure}
    for chain in mesh.chains:
        if not new[chain.a[0]] and mesh.vertex_piece[chain.b[0]] in padded:
            result[chain.b] = result[chain.a]
    if collider is not None:
        hits = checks.check_surface_crossings(result, mesh.triangles[moving],
                                              collider.positions, collider.triangles).vertices
        if not len(hits):
            inside = checks.check_body_penetration(collider.positions, collider.triangles, result[new])
            hits = np.flatnonzero(new)[inside.vertices]
        if len(hits):
            copy = mesh.pieces[mesh.vertex_piece[hits[0]]]
            name = garment.piece(neighbors[created.index(copy)]).name
            raise editing.EditError(f"No room for a layer at {name}. Move the pieces farther from the body "
                                    "in Placement and add the layer before draping.")
    if checks.check_cloth_crossings(result, mesh.triangles, moving=moving).count:
        raise editing.EditError("The new layer crosses cloth. Spread the pieces or open tight folds first")
    return created, mesh, result, ids


class _AddLayer(Command):
    def execute(self, context):
        global _failure
        from . import simulate
        _failure = None
        if simulate.running():
            self.report({'WARNING'}, "Stop simulation before adding a layer")
            return {'CANCELLED'}
        root = state.root(context)
        garment = store.load(root)
        edges = {e.id for p in garment.pieces for e in p.outline if e.id in state.selection}
        sources = [p.id for p in garment.pieces if p.id in state.selection or any(e.id in edges for e in p.outline)]
        try:
            created, mesh, result, ids = _prepare(context, root, garment, sources, edges, self.outside)
            store.save(root, garment)
        except (editing.EditError, document.DocumentError, meshing.MeshError, placement.PlacementError,
                body.BodyError) as error:
            _failure = _selection(context), str(error)
            state.redraw(context)
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        shape_object.show(root, mesh, result)
        for item, other in fold_tools.fold_sides(root).items():
            if item in ids:
                fold_tools._remember(root, [ids[item]], True, other)
        state.hover = None
        state.selection.clear()
        state.selection.update(created)
        state.redraw(context)
        return {'FINISHED'}


class DESIGNBLENDER_OT_add_layer_outside(_AddLayer, Operator):
    """Copy cloth away from the body and sew the selected outline edges or all free edges"""

    bl_idname = "designblender.add_layer_outside"
    bl_label = "Add Layer Outside"
    outside = True


class DESIGNBLENDER_OT_add_layer_inside(_AddLayer, Operator):
    """Copy cloth toward the body and sew the selected outline edges or all free edges"""

    bl_idname = "designblender.add_layer_inside"
    bl_label = "Add Layer Inside"
    outside = False


_CLASSES = (DESIGNBLENDER_OT_add_layer_outside, DESIGNBLENDER_OT_add_layer_inside)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.handlers.depsgraph_update_post.append(_body_changed)


def unregister():
    global _failure
    _failure = None
    bpy.app.handlers.depsgraph_update_post.remove(_body_changed)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
