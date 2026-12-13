# SPDX-License-Identifier: Apache-2.0
"""Everyday drafting tools in the Pattern Editor."""

import copy
import math
from dataclasses import replace

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, IntProperty
from bpy.types import Menu, Operator, WorkSpaceTool

from ..core import draft_edits, drape, editing, meshing, picking, placement, shaping, sizes
from ..core.document import piece_edges
from . import draw_tools, fabric_panels, pattern_editor, placement_tools, shape_object, shape_tools, state, store, tack_body
from .edit_tools import Command, PatternWorkSpaceTool
from .delaunay import cdt
from .pattern_tool import PatternTool


class DESIGNBLENDER_OT_round_corner(shape_tools._ShapeEdit, Operator):
    """Drag a corner or type a radius; selected corners round together"""

    bl_idname = "designblender.round_corner"
    bl_label = "Round Corner"
    bl_options = {"UNDO"}
    status = "Drag: radius    Type: radius    Enter: confirm    Esc: cancel"

    def choose(self, context):
        hit = picking.pick(self.base, self.start, self.reach, kinds=("point",))
        if hit is None:
            return self.cancelled(context)
        self.start = np.array(hit.position)
        self.corners = sorted(i for p in self.base.pieces for i in p.points if i in state.selection)
        if hit.id not in self.corners:
            self.corners = [hit.id]
        try:
            self.limit = draft_edits.largest_radius(self.base, self.corners)
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return self.cancelled(context)
        return None

    def change(self, garment, context):
        radius = self.typed_length(context)
        if self.typed and radius is None:
            raise editing.EditError("Type a radius")
        radius = float(np.linalg.norm(self.pointer - self.start)) if radius is None else radius
        limited = radius > self.limit
        radius = min(radius, self.limit)
        draft_edits.round_corners(garment, self.corners, radius)
        label = state.format_length(context, radius)
        return f"Radius limited to {label} to fit these edges" if limited else f"Radius: {label}"


class DESIGNBLENDER_OT_divide_edge(Command, Operator):
    """Divide selected edges into equal lengths, keeping their sewing and marks"""

    bl_idname = "designblender.divide_edge"
    bl_label = "Divide Edge"

    parts: IntProperty(name="Equal Parts", default=2, min=2, max=draft_edits.MAX_PARTS)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def change(self, garment):
        edges = [e.id for p in garment.pieces for e in piece_edges(p) if e.id in state.selection]
        draft_edits.divide_edges(garment, edges, self.parts)


class _LineEnd(PatternTool):
    bl_options = {"UNDO"}
    trim = False
    status = "Click near the end to change    Esc: cancel"

    def begin(self, context):
        if state.root(context) is None:
            return self.cancelled(context)
        self.base = store.load(state.root(context))

    def target(self):
        hit = picking.pick(self.base, self.pointer, self.reach, kinds=("line",))
        if hit is None:
            raise editing.EditError("Choose an open internal line near the end to change")
        piece, line = shaping._find_line(self.base, hit.id)
        ends = editing.to_table(piece, [piece.points[line.edges[0].start], piece.points[line.edges[-1].end]])
        return line.id, bool(np.linalg.norm(ends[1] - self.pointer) <= np.linalg.norm(ends[0] - self.pointer))

    def change(self, garment):
        line_id, at_end = self.target()
        (draft_edits.trim_line if self.trim else draft_edits.extend_line)(garment, line_id, at_end)

    def preview(self, context):
        drawing = pattern_editor.Drawing()
        state.set_preview(None)
        garment = copy.deepcopy(self.base)
        try:
            with sizes.preview():
                self.change(garment)
            state.set_preview(garment)
            label, color = self.bl_label, draw_tools.PREVIEW
        except editing.EditError as error:
            label, color = str(error), draw_tools.BAD
        drawing.labels.append((self.pointer + (2 * self.reach, 3 * self.reach), label))
        drawing.points.append((np.array([self.pointer]), 7.0, color))
        return drawing

    def press(self, context):
        return self.confirm(context)

    def confirm(self, context):
        garment = copy.deepcopy(self.base)
        try:
            self.change(garment)
        except editing.EditError as error:
            context.workspace.status_text_set(str(error) + "    Esc: cancel")
            return None
        state.set_preview(None)
        store.save(state.root(context), garment)
        state.garment(context)
        return self.finish(context)


class DESIGNBLENDER_OT_extend_line(_LineEnd, Operator):
    """Continue an internal line to the next line or the outline"""

    bl_idname = "designblender.extend_line"
    bl_label = "Extend Line"


class DESIGNBLENDER_OT_trim_line(_LineEnd, Operator):
    """Trim an internal line back to a junction with another line"""

    bl_idname = "designblender.trim_line"
    bl_label = "Trim Line"
    trim = True


def _mirror_placement(garment, piece, root, origin, normal):
    place = piece.placement
    if place is None:
        return
    mirror = np.eye(3) - 2 * np.outer(normal, normal)
    rotation = placement.rotation_matrix(place.rotation)
    if place.guide is None:
        world = np.array(root.matrix_world)
        linear, offset = world[:3, :3], world[:3, 3]
        position = np.linalg.solve(linear, mirror @ (linear @ place.location + offset - origin) + origin - offset)
        turn = np.linalg.solve(linear, mirror @ linear @ rotation) @ np.diag([-1., 1., 1.])
        if not np.allclose(turn.T @ turn, np.eye(3), rtol=0, atol=2e-5):
            raise placement.PlacementError("Use even scales on the garment before flipping sewn pieces")
        piece.placement = replace(place, location=tuple(position), rotation=placement_tools.matrix_to_quat(turn))
    else:
        guide = next(g for g in garment.guides if g.id == place.guide)
        other = placement_tools._mirror_guide(garment, guide, origin, mirror)
        radial = placement.rotation_matrix(guide.rotation) @ [math.cos(place.around), math.sin(place.around), 0.]
        radial = placement.rotation_matrix(other.rotation).T @ mirror @ radial
        piece.placement = replace(place, guide=other.id, around=math.atan2(radial[1], radial[0]), tilt=-place.tilt,
                                  location=tuple(mirror @ place.location),
                                  rotation=placement_tools.matrix_to_quat(mirror @ rotation @ mirror))


def _keep_triangles(source, mesh, edge_images):
    """Keep folds exact when the old boundary samples still fit the flipped cloth."""
    if (source.pieces != mesh.pieces or not source.topology
            or not np.array_equal(source.triangles, source.topology['triangles'])):
        return None
    mapping = np.full(len(mesh.rest), -1, int)
    for edge, vertices in mesh.edge_vertices.items():
        old = source.topology['edges'].get(edge_images.get(edge, edge))
        if old is None:
            return None
        old = np.array(old, int)
        if not len(old) or (old < 0).any() or (old >= len(source.rest)).any():
            return None
        distances = np.linalg.norm(mesh.rest[vertices, None] - source.rest[old], axis=2)
        nearest = distances.argmin(axis=1)
        if (distances[np.arange(len(vertices)), nearest] > 2e-7).any():
            return None
        found = old[nearest]
        if ((mapping[vertices] >= 0) & (mapping[vertices] != found)).any():
            return None
        mapping[vertices] = found
    chains = [replace(c, a=mapping[c.a], b=mapping[c.b]) for c in mesh.chains]
    if any((c.a < 0).any() or (c.b < 0).any() for c in chains):
        return None
    triangles = source.triangles.copy()
    a, b, c = source.rest[triangles].transpose(1, 0, 2)
    negative = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]) < 0
    triangles[negative] = triangles[negative, ::-1]
    return replace(mesh, rest=source.rest, vertex_piece=source.vertex_piece, triangles=triangles,
                   triangle_piece=source.vertex_piece[triangles[:, 0]], chains=chains,
                   edge_vertices={edge: mapping[vertices] for edge, vertices in mesh.edge_vertices.items()})


def _flip_shape(context, root, before, garment, plan, origin, normal):
    """Carry a drape, pins and body tacks with the cloth, including unplaced pieces."""
    obj = shape_object.find(root)
    if obj is not None and obj.mode != 'OBJECT':
        raise placement.PlacementError("Leave Edit Mode before flipping pieces")
    if obj is not None:
        shape_object.check_transform(obj)
    source = shape_object.read(obj) if obj is not None else None
    if source is not None:
        source.pattern = None
        source.positions = source.positions.astype(float)
    world = np.array(root.matrix_world)
    linear, offset = world[:3, :3], world[:3, 3]
    body_surface, body_places = tack_body.flip_places(context, before, plan.pieces)
    edge_images = {}
    for pid in plan.pieces:
        old, new = before.piece(pid), garment.piece(pid)
        point = next(iter(old.points))
        center = (old.points[point][0] + new.points[point][0]) / 2
        own = None if source is None or pid not in source.pieces else source.vertex_piece == source.pieces.index(pid)
        if old.symmetry is not None and pid not in plan.together:
            edge_images.update((e.id, old.symmetry[e.id]) for e in piece_edges(old))

            def shift(first, last):
                points = np.array([first, last])
                if own is not None:
                    triangles = source.triangles[own[source.triangles[:, 0]]]
                    positions = drape._carry(source, triangles, points)
                elif old.placement is not None:
                    positions = shape_object.placed_positions(root, before, old, points)
                else:
                    return np.zeros(3)
                return positions[1] - positions[0]

            for pin in new.pins:
                if pin.target is not None:
                    old_pin = next(p for p in old.pins if p.id == pin.id)
                    pin.target = tuple(np.asarray(pin.target) + np.linalg.solve(linear, shift(old_pin.position, pin.position)))
            for point in new.tack_points:
                if point.id in body_places:
                    old_point = next(p for p in old.tack_points if p.id == point.id)
                    body_places[point.id] += shift(old_point.position, point.position)
            continue
        if pid in plan.together:
            at, across = origin, normal
        elif old.placement is not None:
            frame = shape_object.placed_positions(root, before, old, [(center, 0), (center + .001, 0)])
            at, across = frame[0], frame[1] - frame[0]
            across /= np.linalg.norm(across)
        elif own is not None:
            at, across = source.positions[own].mean(axis=0), np.array([1., 0., 0.])
        else:
            continue
        mirror = np.eye(3) - 2 * np.outer(across, across)
        if own is not None:
            source.rest[own, 0] = 2 * center - source.rest[own, 0]
            source.positions[own] = (source.positions[own] - at) @ mirror.T + at
        for pin in new.pins:
            if pin.target is not None:
                target = linear @ pin.target + offset
                pin.target = tuple(np.linalg.solve(linear, mirror @ (target - at) + at - offset))
        for point in new.tack_points:
            if point.id in body_places:
                body_places[point.id] = mirror @ (body_places[point.id] - at) + at
    tack_body.keep_flipped(root, garment, body_surface, body_places)
    ready = {p.id for p in garment.pieces if p.placement is not None}
    if source is not None:
        ready.update(source.pieces)
    mesh = meshing.build(garment, cdt, ready, spacing_scale=shape_object.mesh_spacing(obj))
    if source is not None:
        kept = _keep_triangles(source, mesh, edge_images)
        if kept is not None:
            return kept, source.positions
    positions, missing = (drape.transfer(source, mesh) if source is not None else
                          (np.zeros((len(mesh.rest), 3)), mesh.pieces))
    for pid in missing:
        own = mesh.vertex_piece == mesh.pieces.index(pid)
        positions[own] = shape_object.placed_positions(root, garment, garment.piece(pid), mesh.rest[own])
    return mesh, positions


class DESIGNBLENDER_OT_flip(Command, Operator):
    """Flip cloth and grain; linked partners flip too, sewn selections swap body sides"""

    bl_idname = "designblender.flip"
    bl_label = "Flip Piece"
    vertical: BoolProperty(name="Vertically", default=False)

    def execute(self, context):
        from . import simulate
        if simulate.running():
            self.report({"WARNING"}, "Stop simulation before flipping pieces")
            return {"CANCELLED"}
        root = state.root(context)
        garment = store.load(root)
        before = copy.deepcopy(garment)
        selected = [p.id for p in fabric_panels._selected_pieces(garment)]
        try:
            plan = draft_edits.flip_plan(garment, selected)
            if plan.crossing:
                a, b = plan.crossing[0]
                raise editing.EditError(f"Select {b} too, so its sewing to {a} stays on the same side")
            draft_edits.flip_pieces(garment, selected, self.vertical)
            origin, normal = placement_tools.mirror_plane(context.scene.designblender.body)
            shape_object.check_transform(root)
            for piece in garment.pieces:
                if piece.id in plan.together:
                    _mirror_placement(garment, piece, root, origin, normal)
            prepared = _flip_shape(context, root, before, garment, plan, origin, normal)
        except (editing.EditError, meshing.MeshError, placement.PlacementError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        store.save(root, garment)
        if prepared[0].pieces:
            shape_object.show(root, *prepared)
        state.hover = None
        state.garment(context)
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_OT_align(Command, Operator):
    """Line selected pieces up on the pattern table"""

    bl_idname = "designblender.align"
    bl_label = "Align Pieces"
    side: EnumProperty(items=tuple((s, s.title(), "") for s in draft_edits._ALIGN))

    def change(self, garment):
        draft_edits.align_pieces(garment, [p.id for p in fabric_panels._selected_pieces(garment)], self.side)


class DESIGNBLENDER_OT_distribute(Command, Operator):
    """Make the gaps between selected pieces equal on the pattern table"""

    bl_idname = "designblender.distribute"
    bl_label = "Distribute Pieces"
    vertical: BoolProperty(name="Vertically", default=False)

    def change(self, garment):
        draft_edits.distribute_pieces(garment, [p.id for p in fabric_panels._selected_pieces(garment)], int(self.vertical))


class DESIGNBLENDER_MT_drafting(Menu):
    bl_label = "Drafting"

    def draw(self, context):
        layout = self.layout
        layout.operator_context = "INVOKE_REGION_WIN"
        for name in ("round_corner", "divide_edge", "extend_line", "trim_line"):
            layout.operator(f"designblender.{name}")
        layout.separator()
        layout.operator("designblender.flip", text="Flip Horizontally").vertical = False
        layout.operator("designblender.flip", text="Flip Vertically").vertical = True
        layout.separator()
        for side in draft_edits._ALIGN:
            layout.operator("designblender.align", text=f"Align {side.title()}").side = side
        layout.separator()
        layout.operator("designblender.distribute", text="Distribute Horizontally").vertical = False
        layout.operator("designblender.distribute", text="Distribute Vertically").vertical = True


def _menu(self, context):
    self.layout.separator()
    self.layout.menu("DESIGNBLENDER_MT_drafting")


class RoundCornerTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.round_corner_tool"
    bl_label = "Round Corner"
    bl_description = "Drag a corner or type a radius; selected corners round together"
    bl_icon = "ops.mesh.bevel"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (("designblender.round_corner", {"type": "LEFTMOUSE", "value": "PRESS"}, None),)


class ExtendLineTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.extend_line_tool"
    bl_label = "Extend Line"
    bl_description = "Click near an internal line end to continue it to the next line or outline"
    bl_icon = "ops.curve.extrude_cursor"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (("designblender.extend_line", {"type": "LEFTMOUSE", "value": "PRESS"}, None),)


class TrimLineTool(PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = "designblender.trim_line_tool"
    bl_label = "Trim Line"
    bl_description = "Click near an internal line end to trim it back to the next junction"
    bl_icon = "ops.mesh.bisect"
    bl_cursor = "CROSSHAIR"
    bl_keymap = (("designblender.trim_line", {"type": "LEFTMOUSE", "value": "PRESS"}, None),)


_CLASSES = (DESIGNBLENDER_OT_round_corner, DESIGNBLENDER_OT_divide_edge, DESIGNBLENDER_OT_extend_line,
            DESIGNBLENDER_OT_trim_line, DESIGNBLENDER_OT_flip, DESIGNBLENDER_OT_align,
            DESIGNBLENDER_OT_distribute, DESIGNBLENDER_MT_drafting)
_TOOLS = (RoundCornerTool, ExtendLineTool, TrimLineTool)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    after = "designblender.offset_tool"
    for tool in _TOOLS:
        bpy.utils.register_tool(tool, after={after})
        after = tool.bl_idname
    shape_tools.DESIGNBLENDER_MT_shape.append(_menu)


def unregister():
    shape_tools.DESIGNBLENDER_MT_shape.remove(_menu)
    for tool in reversed(_TOOLS):
        bpy.utils.unregister_tool(tool)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
