# SPDX-License-Identifier: Apache-2.0
"""Move a placed garment between evaluated bodies."""

import bpy
from bpy.props import BoolProperty, StringProperty
from bpy.types import Operator
from mathutils import Matrix
from mathutils.bvhtree import BVHTree
import numpy as np

from ..core import body_guides, cloth_scale, document, measure, retarget, tacks
from ..export import body_record
from . import (animation, animation_cache, body, check_tools, drape_record, finish_clearance,
               hold_record, outfit_contact, shape_object, simulate, starter_tools, state, store, tack_body)


def _frame(obj, skin):
    """Align the shoulders before fitting even if a diagonal fit would pass."""
    local = np.array(obj.matrix_world.to_quaternion().to_matrix())
    turned = starter_tools._turned_body(skin)
    for axes in (turned[1] if turned else np.eye(3), local):
        vertices = skin.positions @ axes
        try:
            fitted = body_guides.fit(vertices, skin.triangles)
            if body.facing(vertices, skin.triangles) > 0:
                axes = axes @ np.diag([-1., -1., 1.])
                vertices = skin.positions @ axes
                fitted = body_guides.fit(vertices, skin.triangles)
            return axes, (vertices, skin.triangles, fitted)
        except body_guides.GuideError:
            pass
    return local, (skin.positions @ local, skin.triangles, None)


class _Surface:
    def __init__(self, skin):
        self.tree, self.surface = finish_clearance.prepare_surface(skin.positions, skin.triangles)

    def __call__(self, points):
        return finish_clearance._signed(self.tree, points, self.surface)

    def crossings(self, points, triangles):
        cloth = BVHTree.FromPolygons(points, triangles, all_triangles=True)
        return np.unique([a for a, _ in cloth.overlap(self.tree)]).astype(int)


def _is_body(item):
    return item is not None and item.type == 'MESH' and not store.is_root(item.parent)


def source_body(context, root, target):
    """Add Mannequin selects the new body. Find the old one by its drape."""
    current = context.scene.designblender.body
    obj = shape_object.find(root)
    record = drape_record.read(obj.data) if obj else None
    if not record:
        return current
    for item in dict.fromkeys([current, *context.scene.objects]):
        if not _is_body(item) or item == target:
            continue
        try:
            skin = body.read(context, item)
        except body.BodyError:
            continue
        if body_record.mesh_sha256(skin.positions, skin.triangles) == record['meshSha256']:
            return item
    raise ValueError("Restore the original body and pose used for the drape before moving the garment")


def _placement(source, target, old, new, shape, points, world, grade):
    """Map the cloth, anchors and garment frame before writing to the scene."""
    n = len(shape.positions)
    frame = world.copy()
    match = retarget.similarity(old.positions, new.positions)
    if match is None or (not grade and match[1] != 1):
        a, first = _frame(source, old)
        b, second = _frame(target, new)
        if first[2] and second[2]:
            # The garment keeps its size. Fit the skin sections for ease.
            match = None
    if match is not None:
        turn, scale, offset = match
        mapped = scale * points @ turn.T + offset
        factor = scale if grade else 1.
        method = 'shape'
        frame[:3, 3] = scale * turn @ world[:3, 3] + offset
    else:
        center = shape.positions.mean(0) @ a
        mapped, method, factor = retarget.correspondence(first, second, points @ a, grade, center)
        mapped = mapped @ b.T
        turn = b @ a.T
        # A local frame, such as Around Body, follows the cloth center.
        if not np.allclose(world, np.eye(4)):
            frame[:3, 3] = mapped[:n].mean(0) + turn @ (world[:3, 3] - shape.positions.mean(0))
    frame[:3, :3] = turn @ world[:3, :3]
    positions = mapped[:n]
    if match is None or match[1] != factor:
        margin = .003 * min(factor * cloth_scale.mesh_unit(shape), np.ptp(new.positions, axis=0).max())
        positions = retarget.clearance(shape.positions, shape.triangles, positions,
                                       _Surface(old), _Surface(new), margin, factor)
    return mapped, positions, frame, method, factor, match is not None and match[1] == 1


def move(context, root, source, target, grade):
    obj = shape_object.find(root)
    if obj is None:
        raise ValueError("Place the garment in 3D first")
    if abs(context.scene.unit_settings.scale_length - 1) > 1e-6:
        raise ValueError("Set Unit Scale to 1.0")
    if animation_cache.enabled(obj):
        raise ValueError("Use Frame as Drape before moving recorded cloth")
    if obj.data.shape_keys:
        raise ValueError("Apply or remove the cloth shape keys before moving the garment")
    for item in (source, target):
        if not _is_body(item):
            raise ValueError("Choose a source and target body mesh other than the garment")
    if source == target:
        raise ValueError("Choose a different target body")
    shape_object.check_transform(root)
    shape_object.check_transform(obj)
    warnings = []
    old = body.read(context, source)
    record = drape_record.read(obj.data)
    if record and record['meshSha256'] != body_record.mesh_sha256(old.positions, old.triangles):
        raise ValueError("Choose the original body in the pose used for the drape")
    new = body.read(context, target, report=warnings.append, repeat_report=True)
    shape = shape_object.read(obj)
    garment = store.load(root)
    if obj.data.get(shape_object._TOPOLOGY) != shape_object.topology_stamp(shape):
        # A missing seam vertex makes even Check Garment impossible.
        check_tools._check_shape(root, garment)
    world = np.array(shape_object.world_matrix(root))
    pins = {p.id: p.target for piece in garment.pieces for p in piece.pins if p.target is not None}
    held = [t for t in garment.tacks if t.body]
    anchors = [world[:3, :3] @ p + world[:3, 3] for p in pins.values()]
    if held:
        fingerprint, vertices, _ = tack_body.surface(context, source)
        for tack in held:
            anchors.append(tacks.place(tack.body, vertices) if tack.body.mesh == fingerprint else
                           world[:3, :3] @ tack.body.position + world[:3, 3])
    points = np.vstack([shape.positions, *anchors])
    n = len(shape.positions)
    mapped, positions, frame, method, factor, rigid = _placement(
        source, target, old, new, shape, points, world, grade)
    if method == 'torso':
        warnings.append("The arms meet the torso. Cloth wraps both together. "
                        "Separate the arms from the torso to fit sleeves.")

    if factor != 1:
        previous, mesh = shape_object._size_pattern(garment, shape, factor, shape_object.manual_frames(root), obj)
    inverse = np.linalg.inv(frame)
    if pins:
        # A pin sitting on the cloth should follow even a local correction
        # around a fold. Interpolate that correction in the mapped triangle.
        corners = mapped[shape.triangles]
        delta = positions - mapped[:n]
        for key, point in zip(pins, mapped[n:]):
            face, _, weights = measure.nearest_triangle(point, corners)
            point = point + weights @ delta[shape.triangles[face]]
            pins[key] = tuple(float(v) for v in inverse[:3, :3] @ point + inverse[:3, 3])
        for piece in garment.pieces:
            for pin in piece.pins:
                if pin.id in pins:
                    pin.target = pins[pin.id]
    if held:
        fingerprint, vertices, faces = tack_body.surface(context, target)
        corners = vertices[faces]
        for tack, point in zip(held, mapped[n + len(pins):]):
            face, foot, weights = measure.nearest_triangle(point, corners)
            local = inverse[:3, :3] @ foot + inverse[:3, 3]
            tacks.set_body(garment, tack.id, tack_body.make_local(fingerprint, faces[face], weights, local))

    document.validate(garment)
    if obj.data.users > 1:
        obj.data = obj.data.copy()
    if factor != 1:
        shape_object.write_size(obj.data, shape, previous, mesh)
    old_world = np.array(shape_object.world_matrix(obj))
    root.matrix_world = Matrix(frame)
    context.view_layer.update()
    # If the frame alone moved the cloth, avoid rounding local vertices
    # through world space. Even a one-bit change breaks a saved contact.
    carried = shape_object.read(obj).positions if rigid else None
    if rigid and np.allclose(carried, positions, rtol=0, atol=2e-6 * cloth_scale.mesh_unit(shape)):
        positions = carried
        shape_object.move(obj, positions, only=np.zeros(n, bool))
        outfit_contact.moved(obj, old_world, old, new)
    else:
        shape_object.move(obj, positions)
        outfit_contact.clear(obj.data)
    store.save(root, garment)
    hold_record.clear(obj.data)
    drape_record.write(obj.data, new, positions, settled=False)
    context.scene.designblender.body = target
    context.view_layer.update()
    state.redraw(context)
    return dict(source=source.name, target=target.name, method=method, scale=factor), warnings


class DESIGNBLENDER_OT_move_to_body(Operator):
    """Move the current cloth and its fastenings, then check the placement before simulating"""

    bl_idname = "designblender.move_to_body"
    bl_label = "Move to Body"
    bl_options = {"REGISTER", "UNDO"}

    source: StringProperty(name="From", options={"SKIP_SAVE"})
    target: StringProperty(name="To", options={"SKIP_SAVE"})
    grade: BoolProperty(name="Grade Pattern", options={"SKIP_SAVE"},
                        description="Scale the pattern by the ratio of body girths")

    @classmethod
    def poll(cls, context):
        if context.mode != 'OBJECT' or simulate.running() or animation.running():
            cls.poll_message_set("Stop simulation and switch to Object Mode first")
            return False
        root = state.root(context)
        if not root or not shape_object.find(root):
            cls.poll_message_set("Place the garment in 3D first")
            return False
        return True

    def invoke(self, context, event):
        try:
            source = source_body(context, state.root(context), None)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        current = context.scene.designblender.body
        target = context.active_object if current == source else current
        self.source = source.name if source else ""
        self.target = target.name if target != source and _is_body(target) else ""
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        self.layout.prop_search(self, "source", context.scene, "objects")
        self.layout.prop_search(self, "target", context.scene, "objects")
        self.layout.prop(self, "grade")
        if not self.grade:
            self.layout.label(text="Keep the current pattern size")

    def execute(self, context):
        from . import api
        root = state.root(context)
        target = context.scene.objects.get(self.target)
        try:
            source = context.scene.objects.get(self.source) if self.source else source_body(context, root, target)
            result, warnings = move(context, root, source, target, self.grade)
        except (ValueError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        for message in warnings:
            self.report({"WARNING"}, message)
        try:
            _, problems = api._checks(context, root, display=True)
        except (ValueError, RuntimeError) as error:
            self.report({"WARNING"}, f"Garment moved. Check Garment failed: {error}")
            return {"FINISHED"}
        if problems:
            self.report({"WARNING"}, f"{problems[0]['message']}. {problems[0]['fix']}")
        else:
            size = f" at {result['scale']:.1%} size" if self.grade else ""
            self.report({"INFO"}, f"Placed on {target.name}{size}. Press Simulate to settle the cloth")
        return {"FINISHED"}
