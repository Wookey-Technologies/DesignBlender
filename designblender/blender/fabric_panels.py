# SPDX-License-Identifier: Apache-2.0
"""Piece and Fabric panels in the Pattern Editor sidebar."""

from pathlib import Path

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from ..core import curves, document, editing, fabrics
from . import colorway_look, fabric_library, fabric_look, fabric_maps, fabric_solid, pattern_editor, seam_view, state, store
from .field_edit import Edit, FieldEdit, normalized

_STATE_ITEMS = (("active", "Active", "Simulated cloth"),
                ("frozen", "Frozen", "Held fixed during simulation"),
                ("off", "Off", "Excluded from meshing and simulation"))
_active_fabrics = {}  # (window pointer, root.session_uid) -> fabric ID; view state only
_piece_fabric_items_cache = {}  # Keep dynamic enum strings alive for Blender.
_field_edit = None


def _selected_pieces(garment):
    return [p for p in garment.pieces if p.id in state.selection] if garment else []


def _selected_point(garment):
    if garment is None or len(state.selection) != 1:
        return None
    selected_id = next(iter(state.selection))
    for piece in garment.pieces:
        if selected_id in piece.points:
            return piece, selected_id
    return None


def _selected_edge(garment):
    if garment is None or len(state.selection) != 1:
        return None
    selected_id = next(iter(state.selection))
    for piece in garment.pieces:
        for edge in document.piece_edges(piece):
            if edge.id == selected_id:
                return piece, edge
    return None


def _view_key(context):
    return context.window.as_pointer(), state.root(context).session_uid


def active_fabric(context, garment):
    """The fabric chosen in this window and garment, or the default if deleted."""
    chosen = _active_fabrics.get(_view_key(context))
    return next((f for f in garment.fabrics if f.id == chosen),
                fabrics.find_fabric(garment, garment.default_fabric))


def _set_active_fabric(context, fabric_id):
    _active_fabrics[_view_key(context)] = fabric_id


@persistent
def _forget_field_edit(*args):
    from . import field_edit, placement_tools
    global _field_edit
    if args:  # Undo or loading a file can also interrupt a modal tool.
        for edit in list(field_edit.pending.values()):
            edit.commit()
    placement_tools._field_edit = None
    if _field_edit:
        _field_edit.commit()
    _field_edit = None


@persistent
def _before_save(*_):
    # A field set outside the sidebar has no mouse release to end its preview.
    _forget_field_edit()


@persistent
def _forget_file_state(*args):
    _forget_field_edit(*args)
    _active_fabrics.clear()
    _piece_fabric_items_cache.clear()
    _image_items_cache.clear()


def _edit_field(context, key, current, value, read, mutate, reversible=True, *, place=False):
    """Blender sends the original displayed value on Esc. Replay every
    other value on the unrounded document, including on multi-selection.
    """
    from . import placement_tools
    global _field_edit
    root = state.root(context)
    stamp = placement_tools._field_stamp if place else lambda root: root[store.PROPERTY]
    key = (context.window.as_pointer(), root.session_uid, *key)
    if _field_edit:
        _field_edit = _field_edit.continuing(key, stamp(root))
    if _field_edit and _field_edit.restores(value):
        _field_edit.snapshot.restore()
        _forget_field_edit()
    else:
        if all(normalized(v) == normalized(value) for v in read(state.garment(context))):
            return
        start = reversible and _field_edit is None
        garment = document.loads(_field_edit.snapshot.text) if _field_edit else store.load(root)
        try:
            affected = mutate(garment)
            if start:
                prints = key[-1] in ('grain', 'print_x', 'print_y', 'print_angle')
                _field_edit = FieldEdit(key, normalized(current), Edit(root, prints=prints), None)
            if _field_edit:
                _field_edit.snapshot.last = None
            if place:
                placement_tools._apply_placement(context, _field_edit.snapshot, garment, affected)
            else:
                store.save(root, garment)
        except ValueError as error:
            if start and _field_edit:
                _field_edit.snapshot.restore()
                _forget_field_edit()
            bpy.ops.designblender._fabric_report("EXEC_DEFAULT", message=str(error))
            return
        if _field_edit:
            _field_edit.snapshot.last = root[store.PROPERTY]
            _field_edit = _field_edit.advanced(stamp(root), value)
            if place:
                placement_tools._field_edit = _field_edit
            if start and context.region and context.region.type == "UI":
                bpy.ops.designblender._watch_fabric_field("INVOKE_DEFAULT")
    state.garment(context)
    state.redraw(context)


def _piece_fabric_items(self, context):
    garment = state.garment(context) if context else None
    if garment is None:
        return [("DEFAULT", "Default", "", 0)]
    default = fabrics.find_fabric(garment, garment.default_fabric)
    key = default.name, tuple((f.id, f.name) for f in garment.fabrics)
    if key not in _piece_fabric_items_cache:
        _piece_fabric_items_cache[key] = [
            ("DEFAULT", f"Default ({default.name})", "Use the garment's default fabric", 0),
            *((fid, name, "", i) for i, (fid, name) in enumerate(key[1], 1)),
        ]
    return _piece_fabric_items_cache[key]


def _property(scope, field, kind, *, scale=1.0, **options):
    """One callback pair for garment, selected pieces or the chosen fabric."""
    enum = options.get("items")

    def factor():
        return 1 / state.length_unit(bpy.context)[1] if scale is None else scale

    def targets(g):
        if scope == "garment":
            return [g]
        if scope == "fabric":
            return [active_fabric(bpy.context, g)]
        pieces = _selected_pieces(g)
        return [] if field == "name" and len(pieces) != 1 else pieces

    def display(obj, g):
        value = getattr(obj, field)
        if field == "particle_distance":
            value = g.particle_distance if value is None else value
        if enum:
            return value or "DEFAULT"
        return value * factor() if kind == FloatProperty else value

    def items():
        return enum(None, bpy.context) if callable(enum) else enum

    def getter(self):
        g = state.garment(bpy.context)
        objects = targets(g) if g else []
        value = display(objects[0], g) if objects else options.get("default", 0)
        if enum:
            return next((i for i, item in enumerate(items()) if item[0] == value), 0)
        return value

    def setter(self, value):
        context = bpy.context
        g = state.garment(context)
        objects = targets(g) if g else []
        if not objects:
            return
        if enum:
            value = items()[value][0]
        elif kind == FloatVectorProperty:
            value = tuple(value)
        stored = value
        if enum and value == "DEFAULT":
            stored = None
        elif kind == FloatProperty:
            stored = float(value) / factor()
        ids = tuple(obj.id for obj in objects) if scope != "garment" else ()

        def mutate(doc):
            if scope == "garment":
                fabrics.set_garment_particle_distance(doc, stored)
            elif scope == "fabric":
                fabrics.set_fabric(doc, ids[0], **{field: stored})
            else:
                fabrics.set_piece(doc, ids, **{field: stored})
        _edit_field(context, (scope, ids, field), display(objects[0], g), value,
                    lambda doc: [display(obj, doc) for obj in targets(doc)], mutate,
                    reversible=kind in (FloatProperty, FloatVectorProperty))

    return kind(get=getter, set=setter, **options)


def _look_material():
    context = bpy.context
    g = state.garment(context)
    return fabric_look.material(state.root(context), active_fabric(context, g).id) if g else None


def _look_property(field, **options):
    plain = field in ("roughness", "metallic")  # a single input of the surface

    def read(mat):
        if field == "roughness":
            node = fabric_look.node(mat, fabric_look.SURFACE)
            return node.inputs["Roughness"].default_value if node else 0.8
        if field == "metallic":
            return fabric_look.metallic(mat)
        return fabric_look.width(mat) * 1000

    def setter(self, value):
        global _field_edit
        context = bpy.context
        root = state.root(context)
        g = state.garment(context)
        fabric = active_fabric(context, g)
        mat = fabric_look.material(root, fabric.id)
        if normalized(read(mat)) == normalized(value):
            return
        mat = fabric_look.ensure(root, fabric)
        name = fabric_look.SURFACE if plain else fabric_look.MAPPING
        node = fabric_look.node(mat, name)
        if node is None:
            return
        if field == "metallic":
            _update_trims(root)  # an older file has to note the value its trims start from
        socket = node.inputs[field.title() if plain else "Scale"]
        current = socket.default_value
        snapshot = current if plain else tuple(current)
        stamp = root.session_uid, mat.session_uid, normalized(snapshot)
        key = context.window.as_pointer(), root.session_uid, fabric.id, field
        _field_edit = _field_edit.continuing(key, stamp) if _field_edit else None
        if _field_edit and _field_edit.restores(value):
            socket.default_value = _field_edit.snapshot
            _forget_field_edit()
        else:
            original = _field_edit or FieldEdit(key, normalized(read(mat)), snapshot, stamp)
            if plain:
                socket.default_value = value
            else:
                fabric_look.set_width(mat, value / 1000)
            start = _field_edit is None
            _field_edit = original.advanced((root.session_uid, mat.session_uid, normalized(socket.default_value)))
            if start and context.region and context.region.type == "UI":
                bpy.ops.designblender._watch_fabric_field("INVOKE_DEFAULT")
        if field == "roughness":
            fabric_maps.sync_roughness(mat)
        _changed(context)

    return FloatProperty(get=lambda self: read(_look_material()), set=setter, **options)


_image_items_cache = {}


def _image_items(self, context):
    from . import pucker_look
    key = tuple((im.session_uid, im.name) for im in bpy.data.images
                if im.type not in {"RENDER_RESULT", "COMPOSITING"} and not im.get(fabric_solid._PREVIEW)
                and not im.get(pucker_look._KEY))
    if key not in _image_items_cache:
        _image_items_cache[key] = [("NONE", "None", "No texture", 0)] + [
            (str(uid), name, "", uid) for uid, name in key]
    return _image_items_cache[key]


def _update_trims(root):
    from . import trim_mesh
    for sid, mat in root.get(trim_mesh._MATERIALS, {}).items():
        if mat:
            trim_mesh.update_material(root, sid, mat)


def _changed(context, images=False):
    from . import finished_mesh
    root = state.root(context)
    garment = state.garment(context)
    if images:
        fabric_look.refresh(root, garment)  # free slots for artwork and folds may have changed
    else:
        finished_mesh.refresh_looks(root, garment)
        fabric_solid.refresh(root)
    if garment.trims:
        _update_trims(root)
    state.redraw(context)


_editable = fabric_look.editable


def _set_image(self, value, slot='texture'):
    image = next((im for im in bpy.data.images if im.session_uid == value), None)
    context = bpy.context
    g = state.garment(context)
    if g is None or not _editable(_look_material()):
        return
    mat = fabric_look.ensure(state.root(context), active_fabric(context, g))
    fabric_maps.set_image(mat, slot, image)
    _forget_field_edit()
    _changed(context, images=True)


def _image_property(slot, label, description):
    def get(self):
        image = fabric_maps.image(_look_material(), slot)
        return image.session_uid if image else 0

    def set_image(self, value):
        _set_image(self, value, slot)

    return EnumProperty(name=label, description=description, items=_image_items, get=get, set=set_image)


def _set_back(self, enabled):
    context = bpy.context
    g = state.garment(context)
    if g and _editable(_look_material()):
        mat = fabric_look.ensure(state.root(context), active_fabric(context, g))
        fabric_maps.set_back(mat, enabled)
        _forget_field_edit()
        _changed(context, images=True)


def _map_value(field, label, default=1.):
    def socket(mat):
        if field == 'back_color':
            return fabric_maps.back_color(mat)
        if field == 'back_roughness':
            return fabric_maps.back_roughness(mat)
        return fabric_maps.strength(mat, field.removesuffix('_strength'))

    def get(self):
        target = socket(_look_material())
        if target is None:
            return default
        return target.default_value[:3] if field == 'back_color' else target.default_value

    def set_value(self, value):
        context = bpy.context
        g = state.garment(context)
        if g is None or normalized(get(self)) == normalized(value):
            return
        mat = fabric_look.ensure(state.root(context), active_fabric(context, g))
        target = socket(mat)
        if target is not None:
            target.default_value = (*value, 1) if field == 'back_color' else value
            _changed(context)

    kind = FloatVectorProperty if field == 'back_color' else FloatProperty
    options = dict(size=3, subtype='COLOR') if field == 'back_color' else {}
    return kind(name=label, min=0, max=1, get=get, set=set_value, **options)


class FabricSettings(PropertyGroup):
    pass


# Field metadata is shared by registration and the Fabric panel's drawing order.
_FABRIC_FLOATS = (  # field, label, scale, minimum, soft minimum/maximum, step, precision
    ("density", "Density (kg/m²)", 1, 1e-4, 0.02, 1.5, 1, 3),
    ("stretch_warp", "Warp Stretch (N/m)", 1, 1e-2, 100, 10000, 5000, 0),
    ("stretch_weft", "Weft Stretch (N/m)", 1, 1e-2, 100, 10000, 5000, 0),
    ("shear", "Shear (N/m)", 1, 1e-3, 1, 2500, 100, 1),
    ("bend_warp", "Warp Bend (µN·m)", 1e6, 0, 0, 200, 50, 1),
    ("bend_weft", "Weft Bend (µN·m)", 1e6, 0, 0, 200, 50, 1),
    ("buckling", "Buckling", 1, 0, 0, 1, 1, 2),
    ("friction", "Friction", 1, 0, 0, 1, 1, 2),
    ("thickness", "Thickness (mm)", 1e3, 1e-3, 0.1, 3, 5, 4),
)
_properties = {}
for scope in ("garment", "piece"):
    _properties[f"{scope}_particle_distance"] = _property(
        scope, "particle_distance", FloatProperty, name="Particle Distance (mm)",
        description="Mesh spacing in millimeters", scale=1e3, default=10.0,
        min=0.1, soft_min=2, soft_max=50, step=10, precision=2)
for scope in ("piece", "fabric"):
    _properties[f"{scope}_name"] = _property(scope, "name", StringProperty, name="Name", default="")
_properties.update(
    piece_fabric=_property("piece", "fabric", EnumProperty, name="Fabric", items=_piece_fabric_items),
    piece_grain=_property("piece", "grain", FloatProperty, name="Grain", subtype="ANGLE",
                          unit="ROTATION", step=100, precision=5),
    piece_print_x=_property("piece", "print_x", FloatProperty, name="Print X", scale=None,
                            description="Move the print along the piece's X axis", step=10, precision=3),
    piece_print_y=_property("piece", "print_y", FloatProperty, name="Print Y", scale=None,
                            description="Move the print along the piece's Y axis", step=10, precision=3),
    piece_print_angle=_property("piece", "print_angle", FloatProperty, name="Print Angle", subtype="ANGLE",
                                description="Turn the print from the grain without turning the cloth",
                                unit="ROTATION", step=100, precision=5),
    piece_state=_property("piece", "state", EnumProperty, name="State", items=_STATE_ITEMS),
    fabric_color=_property("fabric", "color", FloatVectorProperty, name="Color", subtype="COLOR",
                           size=3, min=0, max=1, default=(0.8, 0.8, 0.8)),
)
for field, label, scale, minimum, low, high, step, precision in _FABRIC_FLOATS:
    options = {}
    if field == "buckling":
        options = dict(max=1, description="Higher values let tight bends form sharper creases. Zero keeps bends round")
    _properties[f"fabric_{field}"] = _property(
        "fabric", field, FloatProperty, name=label, scale=scale, min=minimum,
        soft_min=low, soft_max=high, step=step, precision=precision, **options)
def _point_property(axis, **options):
    def unit(context):
        return state._UNITS[context.scene.designblender.unit]

    def display(doc, point_id, size):
        for piece in doc.pieces:
            if point_id in piece.points:
                return piece.points[point_id][axis] / size
        return 0.0

    def getter(self):
        context = bpy.context
        chosen = _selected_point(state.garment(context))
        if chosen is None:
            return 0.0
        piece, point_id = chosen
        return piece.points[point_id][axis] / unit(context)[1]

    def setter(self, value):
        context = bpy.context
        g = state.garment(context)
        chosen = _selected_point(g)
        if chosen is None:
            return
        piece, point_id = chosen
        unit_name, size, _ = unit(context)
        stored = float(value) * size

        def mutate(doc):
            pos = list(doc.piece(piece.id).points[point_id])
            pos[axis] = stored
            editing.set_point_position(doc, point_id, pos)

        _edit_field(context, ("point", point_id, axis, unit_name),
                    piece.points[point_id][axis] / size, value,
                    lambda doc: [display(doc, point_id, size)], mutate)

    return FloatProperty(get=getter, set=setter, **options)


def _edge_length_property(**options):
    def unit(context):
        return state._UNITS[context.scene.designblender.unit]

    def display(doc, edge_id, size):
        owners = doc.edge_owners()
        if edge_id not in owners:
            return 0.0
        piece, edge = owners[edge_id]
        return curves.length(editing.edge_curve(piece, edge)) / size

    def getter(self):
        context = bpy.context
        chosen = _selected_edge(state.garment(context))
        if chosen is None:
            return 0.0
        piece, edge = chosen
        return curves.length(editing.edge_curve(piece, edge)) / unit(context)[1]

    def setter(self, value):
        context = bpy.context
        g = state.garment(context)
        chosen = _selected_edge(g)
        if chosen is None:
            return
        piece, edge = chosen
        unit_name, size, _ = unit(context)
        edge_id = edge.id
        current = curves.length(editing.edge_curve(piece, edge)) / size
        _edit_field(context, ("edge", edge_id, "length", unit_name), current, value,
                    lambda doc: [display(doc, edge_id, size)],
                    lambda doc: editing.set_edge_length(doc, edge_id, float(value) * size))

    return FloatProperty(get=getter, set=setter, **options)


_properties.update(
    fabric_roughness=_look_property("roughness", name="Roughness", min=0, max=1,
                                    step=1, precision=2),
    fabric_metallic=_look_property("metallic", name="Metallic", min=0, max=1, step=1, precision=2,
        description="Tint the reflections with the fabric's color. Try 0.5 for satin and 1 for foil. "
                    "Applies to both sides"),
    fabric_texture_width=_look_property("width", name="Texture Width (mm)", min=0.01,
                                        soft_min=1, soft_max=1000, step=100, precision=1),
    fabric_different_back=BoolProperty(name="Different Back", set=_set_back,
        get=lambda self: fabric_maps.different_back(_look_material()),
        description="Give the inside its own color, images and roughness"),
    fabric_back_color=_map_value('back_color', 'Back Color', (.8, .8, .8)),
    fabric_back_roughness=_map_value('back_roughness', 'Back Roughness', .8),
    point_x=_point_property(
        0, name="X",
        description="Horizontal position from the piece's center (local origin), in the garment's unit",
        step=10, precision=3),
    point_y=_point_property(
        1, name="Y",
        description="Vertical position from the piece's center (local origin), in the garment's unit",
        step=10, precision=3),
    edge_length=_edge_length_property(
        name="Length",
        description="Edge length in the garment's unit. Keeps the start point and direction and moves the end point; scales curve handles along",
        soft_min=0.01, soft_max=500, step=10, precision=3),
)
_DESCRIPTIONS = {
    'texture': 'Repeating print multiplied by Color. White leaves the image unchanged',
    'normal': 'Tangent space normal map (OpenGL, green up)',
    'roughness': 'Black is shiny and white is matte. Strength blends from plain roughness',
    'opacity': 'Black is open and white is solid. Strength blends from solid cloth',
}
for slot in fabric_maps.SLOTS:
    key = slot.removeprefix('back_')
    label = ('Back Print' if slot == 'back_texture' else 'Fabric Print') if key == 'texture' else key.title()
    _properties['fabric_' + slot + ('_image' if key != 'texture' else '')] = _image_property(
        slot, label, _DESCRIPTIONS[key])
    if key != 'texture':
        _properties['fabric_' + slot + '_strength'] = _map_value(slot + '_strength', label + ' Strength')
FabricSettings.__annotations__ = _properties


class DESIGNBLENDER_OT_watch_fabric_field(Operator):
    """End the snapshot after the UI has processed a field's final setter."""
    bl_idname = "designblender._watch_fabric_field"
    bl_label = "Watch Fabric Field"
    bl_options = {"INTERNAL"}

    density_root: StringProperty()

    def invoke(self, context, event):
        from . import finished_mesh
        if self.density_root:
            self.forget = finished_mesh.watch_density(bpy.data.objects[self.density_root])
        else:
            self.forget = _forget_field_edit
        # Arrow clicks commit on release; a new modal handler would invalidate the button.
        if event.value == 'RELEASE' or event.type in {'RET', 'NUMPAD_ENTER', 'TAB', 'ESC', 'RIGHTMOUSE'}:
            self._end(event)
            return {"CANCELLED"}
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _end(self, event):
        # Esc still has to send the starting value. On release, free preview
        # meshes before Blender records its undo step.
        if self.density_root or event.type in {'ESC', 'RIGHTMOUSE'}:
            bpy.app.timers.register(self.forget)
        else:
            self.forget()

    def modal(self, context, event):
        if event.type in {"LEFTMOUSE", "RIGHTMOUSE", "RET", "NUMPAD_ENTER", "ESC", "TAB", "WINDOW_DEACTIVATE"}:
            self._end(event)
            return {"FINISHED", "PASS_THROUGH"}
        return {"PASS_THROUGH"}


class DESIGNBLENDER_OT_fabric_report(Operator):
    bl_idname = "designblender._fabric_report"
    bl_label = "Fabric Report"
    bl_options = {"INTERNAL"}

    message: StringProperty()

    def execute(self, context):
        self.report({"WARNING"}, self.message)
        return {"CANCELLED"}


class DESIGNBLENDER_OT_open_fabric_texture(Operator):
    bl_idname = "designblender.open_fabric_texture"
    bl_label = "Open Fabric Image"
    bl_description = "Open or replace this fabric image"
    bl_options = {"REGISTER", "UNDO"}

    slot: StringProperty(default="texture", options={"HIDDEN", "SKIP_SAVE"})
    filepath: StringProperty(subtype="FILE_PATH")
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.exr;*.bmp", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        if self.slot not in fabric_maps.slots(_look_material()) or not _editable(_look_material()):
            self.report({"WARNING"}, "Choose an editable fabric first")
            return {"CANCELLED"}
        # Blender may still have pixels cached after the file was removed.
        if not Path(bpy.path.abspath(self.filepath)).is_file():
            self.report({"WARNING"}, "Image file not found. Choose the file again")
            return {"CANCELLED"}
        try:
            image = fabric_look.open_image(self.filepath, data=not self.slot.endswith("texture"))
            _set_image(None, image.session_uid, self.slot)
        except (ValueError, RuntimeError) as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class DESIGNBLENDER_OT_clear_fabric_texture(Operator):
    bl_idname = "designblender.clear_fabric_texture"
    bl_label = "Clear Fabric Image"
    bl_options = {"REGISTER", "UNDO"}

    slot: StringProperty(default="texture", options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context):
        if self.slot not in fabric_maps.slots(_look_material()):
            return {"CANCELLED"}
        _set_image(None, 0, self.slot)
        return {"FINISHED"}


class DESIGNBLENDER_OT_select_fabric(Operator):
    bl_idname = "designblender.select_fabric"
    bl_label = "Select Fabric"
    bl_description = "Show and edit this fabric"
    bl_options = {"INTERNAL"}

    fabric_id: StringProperty()

    @classmethod
    def poll(cls, context):
        return state.garment(context) is not None

    def execute(self, context):
        _set_active_fabric(context, self.fabric_id)
        _forget_field_edit()
        state.redraw(context)
        return {"CANCELLED"}


class _GarmentCommand:
    nondefault = False
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        garment = state.garment(context)
        if garment is None:
            return False
        if cls.nondefault and active_fabric(context, garment).id == garment.default_fabric:
            cls.poll_message_set("Choose a fabric other than the default")
            return False
        return True

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        try:
            self.change(context, garment)
        except editing.EditError as error:
            self.report({"WARNING"}, str(error))
            return {"CANCELLED"}
        _forget_field_edit()
        store.save(root, garment)
        state.garment(context)
        state.redraw(context)
        return {"FINISHED"}


def _fabric_operator(action, label, tooltip, *, select=False, nondefault=False):
    """Adapt a core fabric operation to Blender's save/undo command."""
    def change(self, context, garment):
        source = active_fabric(context, garment)
        result = getattr(fabrics, action)(garment, source.id)
        if action == "duplicate_fabric":
            fabric_look.duplicate(state.root(context), source, result)
        if select:
            _set_active_fabric(context, result.id if result else garment.default_fabric)

    operator = {"set_default_fabric": "make_default_fabric"}.get(action, action)
    return type(f"DESIGNBLENDER_OT_{operator}", (_GarmentCommand, Operator), {
        "__module__": __name__, "bl_idname": f"designblender.{operator}", "bl_label": label,
        "bl_description": tooltip, "change": change, "nondefault": nondefault,
    })


_FABRIC_OPERATORS = (
    _fabric_operator("duplicate_fabric", "Duplicate Fabric", "Copy the chosen fabric", select=True),
    _fabric_operator("delete_fabric", "Delete Fabric",
                     "Delete the chosen fabric. Pieces using it return to the default fabric",
                     select=True, nondefault=True),
    _fabric_operator("set_default_fabric", "Make Default Fabric",
                     "Use the chosen fabric for every piece without its own", nondefault=True),
)


class _LibraryCommand(_GarmentCommand):
    """Bring a built-in or saved fabric into the garment."""
    preset: StringProperty(default="Cotton Poplin")
    saved: StringProperty(description="File of a fabric in My Fabrics, used instead of a preset",
                          options={"SKIP_SAVE"})

    def change(self, context, garment):
        root = state.root(context)
        if not self.saved:
            fabric = self.bring_preset(context, garment)
            fabric_look.set_preset(fabric_look.ensure(root, fabric), self.preset)
            return
        try:
            name, values, mat, warnings = fabric_library.load(self.saved)
        except fabric_library.FabricFileError as error:
            raise editing.EditError(str(error)) from error
        fabric = self.bring_saved(context, garment, name, values)
        colorway_look.replace_material(root, fabric, mat or fabric_look._new(fabric))
        if warnings:
            self.report({"WARNING"}, f"{name}: " + "; ".join(warnings))


class DESIGNBLENDER_OT_add_fabric(_LibraryCommand, Operator):
    bl_idname = "designblender.add_fabric"
    bl_label = "Add Fabric"
    bl_description = "Add the pictured fabric to the garment"

    def bring_preset(self, context, garment):
        fabric = fabrics.add_fabric(garment, self.preset)
        _set_active_fabric(context, fabric.id)
        return fabric

    def bring_saved(self, context, garment, name, values):
        fabric = fabrics.add_saved_fabric(garment, name, values)
        _set_active_fabric(context, fabric.id)
        return fabric


class DESIGNBLENDER_OT_apply_fabric_preset(_LibraryCommand, Operator):
    bl_idname = "designblender.apply_fabric_preset"
    bl_label = "Replace Fabric"
    bl_description = ("Turn the chosen fabric into the pictured one. Its name and its pieces stay. "
                      "A built-in fabric also keeps the texture you chose")

    def bring_preset(self, context, garment):
        fabric = active_fabric(context, garment)
        fabrics.apply_preset(garment, fabric.id, self.preset)
        return fabric

    def bring_saved(self, context, garment, name, values):
        fabric = active_fabric(context, garment)
        fabrics.set_fabric(garment, fabric.id, **values)
        return fabric


class DESIGNBLENDER_OT_reset_piece_particle_distance(_GarmentCommand, Operator):
    bl_idname = "designblender.reset_piece_particle_distance"
    bl_label = "Use Garment Default"
    bl_description = "Return the selected pieces to the garment's particle distance"

    @classmethod
    def poll(cls, context):
        pieces = _selected_pieces(state.garment(context))
        return any(p.particle_distance is not None for p in pieces)

    def change(self, context, garment):
        ids = [p.id for p in _selected_pieces(garment)]
        if not ids:
            raise editing.EditError("Select a piece first")
        fabrics.set_piece(garment, ids, particle_distance=None)


class DESIGNBLENDER_PT_point(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Point"
    bl_order = 12

    @classmethod
    def poll(cls, context):
        garment = state.garment(context) if pattern_editor.is_pattern_editor(context) else None
        return _selected_point(garment) is not None

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_fabric
        unit = state._UNITS[context.scene.designblender.unit][0]
        col = layout.column(align=True)
        col.prop(settings, "point_x", text=f"X ({unit})")
        col.prop(settings, "point_y", text=f"Y ({unit})")


class DESIGNBLENDER_PT_edge(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Edge"
    bl_order = 12

    @classmethod
    def poll(cls, context):
        garment = state.garment(context) if pattern_editor.is_pattern_editor(context) else None
        return _selected_edge(garment) is not None

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_fabric
        unit = state._UNITS[context.scene.designblender.unit][0]
        layout.prop(settings, "edge_length", text=f"Length ({unit})")


class DESIGNBLENDER_PT_piece(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Piece"
    bl_order = 10

    @classmethod
    def poll(cls, context):
        garment = state.garment(context) if pattern_editor.is_pattern_editor(context) else None
        return garment is not None and bool(_selected_pieces(garment))

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_fabric
        garment = state.garment(context)
        pieces = _selected_pieces(garment)

        if len(pieces) == 1:
            layout.prop(settings, "piece_name", text="Name")
        else:
            layout.label(text=f"{len(pieces)} pieces selected")

        layout.prop(settings, "piece_fabric", text="Fabric")
        layout.prop(settings, "piece_grain", text="Grain")

        row = layout.row(align=True)
        row.prop(settings, "piece_particle_distance", text="Particle Distance (mm)")
        sub = row.row(align=True)
        sub.enabled = any(p.particle_distance is not None for p in pieces)
        sub.operator(DESIGNBLENDER_OT_reset_piece_particle_distance.bl_idname, text="", icon="LOOP_BACK")
        default_text = f"{garment.particle_distance * 1000:g} mm"
        inherited = all(p.particle_distance is None for p in pieces)
        layout.label(text=f"Using default ({default_text})" if inherited else f"Default: {default_text}")

        layout.row(align=True).prop(settings, "piece_state", expand=True)
        if len(pieces) == 1:
            col = layout.column(align=True)
            col.prop(settings, "piece_print_x", text=state.length_label(context, "Print X"))
            col.prop(settings, "piece_print_y", text=state.length_label(context, "Print Y"))
            col.prop(settings, "piece_print_angle")
            row = layout.row(align=True)
            if pattern_editor.is_pattern_editor(context):
                row.operator("designblender.choose_pattern_tool", text="Place Print", icon="UV").tool = "place_print"
            row.operator("designblender.reset_print", text="Reset", icon="LOOP_BACK")


class DESIGNBLENDER_PT_fabric(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Fabric"
    bl_label = "Fabric"
    bl_order = 13

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_fabric
        garment = state.garment(context)

        active = active_fabric(context, garment)
        col = layout.box().column(align=True)
        for fab in garment.fabrics:
            is_default = fab.id == garment.default_fabric
            label = f"{fab.name} (Default)" if is_default and fab.name.lower() != "default" else fab.name
            col.operator("designblender.select_fabric", text=label,
                         icon="SOLO_ON" if is_default else "BLANK1",
                         depress=fab.id == active.id).fabric_id = fab.id

        layout.popover("DESIGNBLENDER_PT_fabric_library", icon="ASSET_MANAGER")
        row = layout.row(align=True)
        row.operator("designblender.make_default_fabric", text="Make Default", icon="SOLO_ON")
        row.operator("designblender.duplicate_fabric", text="", icon="DUPLICATE")
        row.operator("designblender.delete_fabric", text="", icon="TRASH")

        from ..core import colorways
        layout.label(text="Editing: " + colorways.find(garment, garment.current_colorway).name)
        layout.prop(settings, "fabric_name", text="Name")
        mat = fabric_look.material(state.root(context), active.id)
        row = layout.row()
        row.enabled = mat is None or bool(fabric_look.node(mat, fabric_look.SURFACE)
                                          and fabric_look.node(mat, fabric_look.TINT))
        row.prop(settings, "fabric_color", text="Color")
        strength = fabric_maps.strength(mat, 'roughness')
        if not strength or strength.default_value < 1:
            row = layout.row()
            row.enabled = mat is None or fabric_look.node(mat, fabric_look.SURFACE) is not None
            seam_view.labels_prop(row, context, settings, "fabric_roughness")
        row = layout.row()
        socket = fabric_look.metallic_input(mat)
        row.enabled = mat is None or bool(socket and not socket.is_linked)
        seam_view.labels_prop(row, context, settings, "fabric_metallic")
        _image_row(layout, context, mat, "texture")
        row = layout.row()
        row.enabled = mat is None or fabric_look.node(mat, fabric_look.MAPPING) is not None
        seam_view.labels_prop(row, context, settings, "fabric_texture_width")
        from . import workspace_tools
        if fabric_maps.different_back(mat) or any(fabric_maps.image(mat, slot) for slot in fabric_maps.SLOTS[:4]):
            workspace_tools.draw_material_preview(layout, context)


class DESIGNBLENDER_PT_fabric_behavior(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Fabric"
    bl_label = "Fabric behavior"
    bl_parent_id = "DESIGNBLENDER_PT_fabric"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        settings = context.scene.designblender_fabric
        garment = state.garment(context)
        for field, *_ in _FABRIC_FLOATS:
            seam_view.labels_prop(layout, context, settings, f"fabric_{field}")
        # The solver keeps one friction and one thickness for contact.
        used = {p.fabric or garment.default_fabric for p in garment.pieces if p.state != "off"}
        if len({(f.friction, f.thickness) for f in garment.fabrics if f.id in used}) > 1:
            col = layout.column(align=True)
            col.label(text="Friction and thickness: pieces", icon="INFO")
            col.label(text="share the garment's highest", icon="BLANK1")


def _image_row(layout, context, mat, slot):
    settings = context.scene.designblender_fabric
    prop = 'fabric_' + slot + ('' if slot.endswith('texture') else '_image')
    name = settings.bl_rna.properties[prop].name
    if not _editable(mat):
        row = layout.row()
        row.enabled = False
        row.prop(settings, prop, text=name)
        return
    image = fabric_maps.image(mat, slot)
    if seam_view.narrow(context):
        layout.label(text=name)
        row = layout.row(align=True)
    else:
        split = layout.split(factor=.37, align=True)
        split.label(text=name)
        row = split.row(align=True)
    row.prop(settings, prop, text="")
    row.operator("designblender.open_fabric_texture", text="", icon="FILE_FOLDER").slot = slot
    missing = fabric_maps.missing(mat, slot)
    if image or missing:
        row.operator("designblender.clear_fabric_texture", text="", icon="X").slot = slot
        if missing:
            layout.label(text="Image missing. Open it again", icon="ERROR")
        elif not slot.endswith('texture'):
            layout.prop(settings, 'fabric_' + slot + '_strength', slider=True)


class DESIGNBLENDER_PT_fabric_maps(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Fabric"
    bl_label = "Surface Images and Back"
    bl_parent_id = "DESIGNBLENDER_PT_fabric"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        mat = _look_material()
        settings = context.scene.designblender_fabric
        layout = self.layout
        if not _editable(mat):
            seam_view.labels(layout, context, "Custom material. Use the Shader Editor")
            return
        for key in fabric_maps.CHANNELS:
            _image_row(layout, context, mat, key)
        if fabric_maps.image(mat, 'opacity') and not fabric_maps.missing(mat, 'opacity'):
            from . import shape_object, workspace_tools
            if shape_object.find(state.root(context)) and workspace_tools.paired_views(context):
                layout.operator('designblender.solid_cutouts', icon='SHADING_SOLID')
                seam_view.labels(layout, context, 'Front only. Click again after image or strength edits')
        layout.prop(settings, 'fabric_different_back')
        if fabric_maps.different_back(mat):
            col = layout.column()
            col.prop(settings, 'fabric_back_color')
            strength = fabric_maps.strength(mat, 'back_roughness')
            if not strength or strength.default_value < 1:
                col.prop(settings, 'fabric_back_roughness')
            for key in ('texture', *fabric_maps.CHANNELS):
                _image_row(col, context, mat, 'back_' + key)
            if fabric_maps.image(mat, 'back_opacity') and not fabric_maps.image(mat, 'opacity'):
                seam_view.labels(col, context, 'Use Material Preview for back cutouts')


def selection_names(garment):
    """Describe the selection without building canvas or cloth geometry."""
    from . import select_tools
    return select_tools.selection_names(garment)


class DESIGNBLENDER_PT_selected_item(Panel):
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "Pattern"
    bl_label = "Selected Item"
    bl_parent_id = "DESIGNBLENDER_PT_garment"

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        from . import graphic_tools, sew_tools, stitch_tools
        garment = state.garment(context)
        names = selection_names(garment)
        if not names:
            self.layout.label(text="Nothing selected")
            return
        seam_view.labels(self.layout, context, names[0] if len(names) == 1 else f"{len(names)} items selected")
        if len(names) > 1:
            seam_view.labels(self.layout, context, "; ".join(names[:3]) + ("; …" if len(names) > 3 else ""))
        if _selected_pieces(garment):
            DESIGNBLENDER_PT_piece.draw(self, context)
        elif _selected_point(garment):
            DESIGNBLENDER_PT_point.draw(self, context)
        elif _selected_edge(garment):
            DESIGNBLENDER_PT_edge.draw(self, context)
        elif sew_tools._selected_seams(garment):
            sew_tools.DESIGNBLENDER_PT_seam.draw(self, context)
        elif graphic_tools.selected_graphic(garment):
            settings = context.scene.designblender_graphic
            self.layout.prop(settings, "name")
            seam_view.labels(self.layout, context, "Edit artwork in the Details tab")
        elif stitch_tools.selected_stitch(garment):
            seam_view.labels(self.layout, context, "Edit thread in the Details tab")
        else:
            seam_view.labels(self.layout, context, "Edit with this item's panel or tool")


_CLASSES = (
    FabricSettings,
    DESIGNBLENDER_OT_watch_fabric_field,
    DESIGNBLENDER_OT_fabric_report,
    DESIGNBLENDER_OT_select_fabric,
    DESIGNBLENDER_OT_open_fabric_texture,
    DESIGNBLENDER_OT_clear_fabric_texture,
    fabric_solid.DESIGNBLENDER_OT_solid_cutouts,
    *_FABRIC_OPERATORS,
    DESIGNBLENDER_OT_add_fabric,
    DESIGNBLENDER_OT_apply_fabric_preset,
    DESIGNBLENDER_OT_reset_piece_particle_distance,
    # The field panels also supply the 3D Selection tab; 2D uses one stable slot.
    DESIGNBLENDER_PT_selected_item,
    DESIGNBLENDER_PT_fabric,
    DESIGNBLENDER_PT_fabric_behavior,
    DESIGNBLENDER_PT_fabric_maps,
)
_HANDLERS = (bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_fabric = PointerProperty(type=FabricSettings)
    bpy.app.handlers.depsgraph_update_post.append(fabric_solid.paint_source)
    bpy.app.handlers.load_pre.append(_forget_file_state)
    bpy.app.handlers.save_pre.append(_before_save)
    for handlers in _HANDLERS:
        handlers.append(_forget_field_edit)


def unregister():
    _forget_file_state()
    bpy.app.handlers.depsgraph_update_post.remove(fabric_solid.paint_source)
    bpy.app.handlers.load_pre.remove(_forget_file_state)
    bpy.app.handlers.save_pre.remove(_before_save)
    for handlers in _HANDLERS:
        handlers.remove(_forget_field_edit)
    del bpy.types.Scene.designblender_fabric
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
