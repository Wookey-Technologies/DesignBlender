# SPDX-License-Identifier: Apache-2.0
"""Pattern from selected, evaluated mesh faces. Never edits the source surface."""

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty
from bpy.types import Operator, Panel
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .. import solver
from ..core import checks, document, editing, meshing, placement, surface_pattern
from . import body, shape_object, simulate, state, store
from .delaunay import cdt


def report_pattern(operator, result, pieces, seams, stretch):
    piece_count = "1 piece" if pieces == 1 else f"{pieces} pieces"
    seam_count = "1 seam" if seams == 1 else f"{seams} seams"
    operator.report({"INFO"}, f"Made {piece_count} with {seam_count}. {stretch}")
    if result.has_unsewn_marks():
        operator.report({"WARNING"}, "Some internal lines were not sewn. Extend them to a cloth edge or another cut")


def read_selection(context):
    """Selected topology and posed world coordinates, with full surface normals."""
    obj = context.active_object
    if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
        raise surface_pattern.SurfaceError("Select faces on one mesh in Edit Mode first")
    if len(context.objects_in_mode_unique_data) != 1:
        raise surface_pattern.SurfaceError("Edit one mesh at a time for Pattern from Faces")
    obj.update_from_editmode()
    original = obj.data
    selected = {p.index for p in original.polygons if p.select and not p.hide}
    if not selected:
        raise surface_pattern.SurfaceError("Select some faces in Edit Mode first")
    if len(selected) > 20000:
        raise surface_pattern.SurfaceError("Select at most 20,000 faces; use a simpler copy for a larger mesh")
    # Edit Mode can suppress deformation modifiers. Evaluate a private object
    # copy in Object Mode so the posed surface does not depend on cage display.
    copy = obj.copy()
    data = original.copy()
    copy.data = data
    context.scene.collection.objects.link(copy)
    copy.hide_set(True)
    context.view_layer.update()
    evaluated = copy.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        same = (len(mesh.vertices) == len(original.vertices)
                and len(mesh.polygons) == len(original.polygons)
                and len(mesh.loops) == len(original.loops))
        if same:
            before, after = np.empty(len(original.loops), np.int32), np.empty(len(mesh.loops), np.int32)
            original.loops.foreach_get("vertex_index", before)
            mesh.loops.foreach_get("vertex_index", after)
            same = np.array_equal(before, after) and all(a.loop_total == b.loop_total for a, b in zip(original.polygons, mesh.polygons))
        if not same:
            raise surface_pattern.SurfaceError("A modifier changes the face topology. Duplicate the source, apply that modifier on the copy, then select its faces")
        world = np.asarray(evaluated.matrix_world)
        if not np.isfinite(world).all() or np.linalg.slogdet(world[:3, :3])[0] == 0:
            raise surface_pattern.SurfaceError("The source has zero or invalid scale; fix its transform first")
        vertices = np.empty(len(mesh.vertices) * 3, np.float64)
        mesh.vertices.foreach_get("co", vertices)
        vertices = vertices.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        mesh.calc_loop_triangles()
        faces = np.array([t.vertices[:] for t in mesh.loop_triangles], int).reshape(-1, 3)
        groups = np.array([t.polygon_index for t in mesh.loop_triangles], int)
        own = np.array([p in selected for p in groups], bool)
        if np.linalg.det(world[:3, :3]) < 0:
            faces = faces[:, ::-1].copy()
        _, count = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0, return_counts=True)
        if len(count) and (count == 2).all():
            center = vertices.mean(axis=0)
            a, b, c = (vertices[faces[:, k]] - center for k in range(3))
            if np.sum(a * np.cross(b, c)) < 0:
                faces = faces[:, ::-1].copy()
        seams = [tuple(e.vertices) for e in original.edges if e.use_seam]
        normals = surface_pattern.vertex_normals(vertices, faces)
        return vertices, faces, faces[own], seams, normals
    finally:
        evaluated.to_mesh_clear()
        bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.meshes.remove(data)


def clear_surface(positions, vertices, triangles, margin):
    """Keep remeshed cloth outside the source, including coarse source corners."""
    tree = BVHTree.FromPolygons(vertices.tolist(), triangles.tolist(), all_triangles=True)
    result = positions.copy()
    for _ in range(8):
        moved = False
        for i, point in enumerate(result):
            nearest, normal, _, distance = tree.find_nearest(Vector(point))
            if nearest is None:
                raise surface_pattern.SurfaceError("Could not find the source surface for the starting cloth")
            signed = (Vector(point) - nearest).dot(normal)
            if signed < margin - margin * 1e-5:
                result[i] += np.array(normal) * (margin - signed)
                moved = True
        if not moved:
            break
    return result, tree


def fitted_mesh(root, garment, shape, vertices, all_faces, margin):
    added_pieces = [p for p in garment.pieces if p.id in shape.pieces]
    added_edges = {e.id for p in added_pieces for e in p.outline}
    new_seams = {s.id for s in garment.seams if s.a[0].edge in added_edges}
    for attempt in range(3):
        if root is None:
            mesh = meshing.build(garment, cdt)
            positions = surface_pattern.map_to_mesh(shape, mesh)
        else:
            mesh, positions, _ = shape_object.starting_shape(root, garment)
            added = surface_pattern.map_to_mesh(shape, mesh)
            own = np.array([mesh.pieces[int(i)] in shape.pieces for i in mesh.vertex_piece])
            positions[own] = added[own]
        own = np.array([mesh.pieces[int(i)] in shape.pieces for i in mesh.vertex_piece])
        positions = surface_pattern.close_seams(positions, [c for c in mesh.chains if c.seam in new_seams])
        positions[own], tree = clear_surface(positions[own], vertices, all_faces, margin)
        if not np.isfinite(positions).all():
            raise surface_pattern.SurfaceError("Some cloth could not be mapped back onto the surface")
        faces = mesh.triangles[own[mesh.triangles].all(axis=1)]
        cloth = BVHTree.FromPolygons(positions.tolist(), faces.tolist(), all_triangles=True)
        if not tree.overlap(cloth):
            rounded = positions.astype(np.float32).astype(float)
            crossing = checks.check_cloth_crossings(rounded, mesh.triangles, mesh.chains)
            if crossing.count and own[mesh.triangles[crossing.triangles, 0]].any():
                raise surface_pattern.SurfaceError("The new cloth overlaps itself or existing pieces. Select a single layer, different faces, or increase Ease")
            return mesh, positions
        if attempt < 2:
            # Large bodies with little ease need finer cloth at sharp bends.
            for piece in added_pieces:
                piece.particle_distance = (piece.particle_distance or garment.particle_distance) / 2
    raise surface_pattern.SurfaceError("The starting cloth crosses a tight fold in the surface. Select a smaller patch or increase Ease")


def prepare(context, root, garment, name, surface, ease, max_stretch, detail, smooth_edges=True):
    """Prepare and check both the document and starting cloth before saving."""
    vertices, all_faces, selected, seams, normals = surface
    used = {garment.default_fabric} | {p.fabric or garment.default_fabric for p in garment.pieces if p.state != 'off'}
    thickness = max(f.thickness for f in garment.fabrics if f.id in used)
    margin = thickness / 2 + .001
    if root is None:
        offset = vertices + (ease + margin) * normals
        a, b, c = (offset[selected[:, k]] for k in range(3))
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
        garment.particle_distance = max(float(np.sqrt(area / 6000)),
                                        float(np.ptp(vertices[np.unique(selected)], axis=0).max()) / 250,
                                        max(.004, 6 * thickness))
    frame = np.eye(4) if root is None else np.asarray(root.matrix_world.inverted())
    before_fit = document.dumps(garment)
    result = surface_pattern.build(vertices, selected, seams, ease + margin, max_stretch, normals,
                                   smooth_edges=smooth_edges, body_triangles=all_faces, collision_gap=margin)
    for refinement in range(4):
        garment = document.loads(before_fit)
        try:
            shape = surface_pattern.add_to_garment(garment, result, name, detail / 4**refinement, frame)
            garment = document.loads(document.dumps(garment))
            mesh, positions = fitted_mesh(root, garment, shape, vertices, all_faces,
                                          margin + ease if result.rounded else margin)
            break
        except (meshing.MeshError, editing.EditError) as error:
            # A garment with several sizes checks the outlines while adding them.
            if refinement == 3 or not any(word in str(error) for word in ("crosses itself", "cross itself", "touches itself")):
                raise
        except document.DocumentError as error:
            raise surface_pattern.SurfaceError(
                "Could not make clean outlines from these faces; mark simpler seams or select a smaller region") from error
    data, _ = solver.cloth_input(garment, mesh, positions,
                                  pin_matrix=None if root is None else np.asarray(root.matrix_world))
    target = context.scene.designblender.body
    needs_body = any(a.enabled for a in garment.attachments) or any(
        pin.enabled and pin.hold == "body" for piece in garment.pieces for pin in piece.pins)
    bodies = [body.read(context, target)] if needs_body and target is not None else []
    preview = solver.backend().start(data, bodies, gravity=0)
    preview.close()
    return garment, result, shape, mesh, positions


class DESIGNBLENDER_OT_pattern_from_faces(Operator):
    bl_idname = "designblender.pattern_from_faces"
    bl_label = "Pattern from Faces"
    bl_description = ("Make flat pieces from selected faces without changing the source. "
                      "Mark seams that open the surface or divide it into panels")
    bl_options = {"REGISTER", "UNDO"}

    ease: FloatProperty(name="Ease (mm)", default=15, min=0, soft_max=100,
                        description="Room outward along smooth surface normals, in millimeters")
    max_stretch: FloatProperty(name="Max Stretch (%)", default=10, min=.01, max=50,
                               description="Split again if flattening changes any length by more than this percent")
    outline_detail: FloatProperty(name="Outline Detail (mm)", default=1, min=.05, soft_max=5,
                                  description="Curve fitting detail; smaller values keep more points. Smooth Edges removes small mesh steps first")
    smooth_edges: BoolProperty(name="Smooth Edges", default=True,
                                description="Smooth selection steps within one face width; keep corners and marked seams")
    new_garment: BoolProperty(name="Start New Garment", default=True,
                              description="Turn off to add pieces to the current garment")

    @classmethod
    def poll(cls, context):
        if simulate.running():
            cls.poll_message_set("Stop simulation before making a pattern")
            return False
        obj = context.active_object
        if obj is None or obj.type != "MESH" or obj.mode != "EDIT":
            cls.poll_message_set("Select faces on a mesh in Edit Mode")
            return False
        return True

    def execute(self, context):
        source = context.active_object
        root = None if self.new_garment else state.root(context)
        created = False
        try:
            if not self.new_garment and root is None:
                raise surface_pattern.SurfaceError("Choose a current garment first, or enable Start New Garment")
            if root is not None:
                shape_object.check_transform(root)
                obj = shape_object.find(root)
                if obj is not None and obj.mode != "OBJECT":
                    raise surface_pattern.SurfaceError("Leave the garment's Edit Mode before adding pieces")
                linear = np.asarray(root.matrix_world)[:3, :3]
                if not np.allclose(linear.T @ linear, np.eye(3), atol=1e-5) or np.linalg.det(linear) < 0:
                    raise surface_pattern.SurfaceError("Apply the current garment's scale before adding surface pieces")
            surface = read_selection(context)
            garment = document.new_garment(source.name + " garment") if root is None else store.load(root)
            previous_seams = len(garment.seams)
            garment, result, shape, mesh, positions = prepare(
                context, root, garment, source.name, surface, self.ease / 1000,
                self.max_stretch / 100, self.outline_detail / 1000, self.smooth_edges)
            target = context.scene.designblender.body
            if target is not None and target != source:
                collision = body.read(context, target)
                own = np.array([mesh.pieces[int(i)] in shape.pieces for i in mesh.vertex_piece])
                inside = checks.check_body_penetration(collision.positions, collision.triangles, positions[own])
                tree = BVHTree.FromPolygons(collision.positions.tolist(), collision.triangles.tolist(), all_triangles=True)
                faces = mesh.triangles[own[mesh.triangles].all(axis=1)]
                cloth = BVHTree.FromPolygons(positions.tolist(), faces.tolist(), all_triangles=True)
                clearance = min(tree.find_nearest(Vector(p))[3] for p in positions[own])
                if inside.count or tree.overlap(cloth) or clearance < .001:
                    raise surface_pattern.SurfaceError("The new cloth reaches the chosen Body. Increase Ease or move the source surface outside it")
            # All geometry is prepared before touching the saved document.
            if root is None:
                root = store.create(context, garment)
                created = True
            else:
                before = root[store.PROPERTY]
                store.save(root, garment)
            try:
                shape_object.show(root, mesh, positions)
            except Exception:
                if created:
                    shape_object.clear(root)
                    bpy.data.objects.remove(root, do_unlink=True)
                else:
                    root[store.PROPERTY] = before
                raise
            context.scene.designblender.garment = root
            if context.scene.designblender.body is None:
                vertices, faces = surface[:2]
                points = vertices[np.unique(faces)]
                # A flat pattern template is not a collision body.
                if np.linalg.matrix_rank(points - points.mean(axis=0)) == 3:
                    context.scene.designblender.body = source
            state.selection.clear()
            state.selection.update(shape.pieces)
            state.redraw(context)
            report_pattern(self, result, len(shape.pieces), len(garment.seams) - previous_seams,
                           f"Flattening stretch {result.worst_stretch * 100:.2f}% worst, {result.mean_stretch * 100:.2f}% mean")
            return {"FINISHED"}
        except (surface_pattern.SurfaceError, document.DocumentError, meshing.MeshError,
                placement.PlacementError, solver.SolverError, body.BodyError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


class DESIGNBLENDER_PT_surface_pattern(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Pattern from Surface"
    bl_order = 0

    @classmethod
    def poll(cls, context):
        return context.mode == "EDIT_MESH"

    def draw(self, context):
        layout = self.layout
        layout.label(text="Select mesh faces in Edit Mode")
        layout.operator(DESIGNBLENDER_OT_pattern_from_faces.bl_idname, icon="UV")
        layout.label(text="Mark seams to choose the cuts")


def _face_menu(self, context):
    self.layout.operator(DESIGNBLENDER_OT_pattern_from_faces.bl_idname, icon="UV")


_CLASSES = (DESIGNBLENDER_OT_pattern_from_faces, DESIGNBLENDER_PT_surface_pattern)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.VIEW3D_MT_edit_mesh_faces.append(_face_menu)


def unregister():
    bpy.types.VIEW3D_MT_edit_mesh_faces.remove(_face_menu)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
