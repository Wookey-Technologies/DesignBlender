# SPDX-License-Identifier: Apache-2.0
"""Placed artwork controls in the Pattern Editor."""

import math

import bpy
import numpy as np
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, WorkSpaceTool

from ..core import drafting, editing, graphics
from . import edit_tools, fabric_look, fabric_panels, graphic_look, pattern_editor, state, store, workspace_tools


def selected_graphic(garment):
    return next(((p, g) for p in garment.pieces for g in p.graphics if g.id in state.selection), None) if garment else None


def selected_piece(garment):
    selected = selected_graphic(garment)
    if selected:
        return selected[0]
    pieces = [p for p in garment.pieces if p.id in state.selection] if garment else []
    return pieces[0] if len(pieces) == 1 else None


def _property(field, kind, scale=1.0, **options):
    def display(graphic):
        factor = scale if scale is not None else 1 / state.length_unit(bpy.context)[1]
        if field in ('x', 'y'):
            return graphic.position['xy'.index(field)] * factor
        value = getattr(graphic, field)
        return value * factor if kind == FloatProperty else value

    def get(self):
        chosen = selected_graphic(state.garment(bpy.context))
        return display(chosen[1]) if chosen else options.get('default', '' if kind == StringProperty else 0)

    def set(self, value):
        context = bpy.context
        chosen = selected_graphic(state.garment(context))
        if not chosen:
            return
        graphic_id = chosen[1].id
        def mutate(g):
            graphic = graphics.find(g, graphic_id)[1]
            factor = scale if scale is not None else 1 / state.length_unit(context)[1]
            stored = value / factor if kind == FloatProperty else value
            if field in ('x', 'y'):
                position = list(graphic.position)
                position['xy'.index(field)] = stored
                changes = {'position': position}
            else:
                changes = {field: stored}
            if field in ('width', 'height') and self.keep_proportions:
                other = 'height' if field == 'width' else 'width'
                changes[other] = getattr(graphic, other) * stored / getattr(graphic, field)
            graphics.set_graphic(g, graphic_id, **changes)
        unit = context.scene.designblender.unit if scale is None else None
        fabric_panels._edit_field(context, ('graphic', graphic_id, field, unit), display(chosen[1]), value,
                                 lambda g: [display(graphics.find(g, graphic_id)[1])], mutate,
                                 reversible=kind == FloatProperty)
    return kind(get=get, set=set, **options)


def _get_image(self):
    chosen = selected_graphic(state.garment(bpy.context))
    im = graphic_look.image_for_graphic(state.root(bpy.context), chosen[1]) if chosen else None
    return im.session_uid if im else 0


def _set_image(self, value):
    context = bpy.context
    g = state.garment(context)
    chosen = selected_graphic(g)
    if not chosen:
        return
    image = next((im for im in bpy.data.images if im.session_uid == value), None)
    root = state.root(context)
    work = store.load(root)
    key = graphic_look.link_image(root, work, image) if image else None
    graphics.set_graphic(work, chosen[1].id, image=key)
    store.save(root, work)
    state.redraw(context)


class GraphicSettings(PropertyGroup):
    keep_proportions: BoolProperty(name='Keep Proportions', default=True)
    existing_image: EnumProperty(name='Image', items=fabric_panels._image_items)
    image: EnumProperty(name='Image', items=fabric_panels._image_items, get=_get_image, set=_set_image)
    visible: _property('visible', BoolProperty, name='Show in this Colorway', default=True)
    name: _property('name', StringProperty, name='Name')
    x: _property('x', FloatProperty, None, name='X', precision=2)
    y: _property('y', FloatProperty, None, name='Y', precision=2)
    width: _property('width', FloatProperty, None, name='Width', min=0.001, precision=2)
    height: _property('height', FloatProperty, None, name='Height', min=0.001, precision=2)
    rotation: _property('rotation', FloatProperty, 180 / math.pi, name='Rotation (°)', precision=2)


class DESIGNBLENDER_OT_add_graphic(Operator):
    """Add artwork from an image file or an image already in this file"""
    bl_idname = 'designblender.add_graphic'
    bl_label = 'Add Graphic'
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default='*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.tga;*.exr;*.bmp;*.webp', options={'HIDDEN'})
    existing: BoolProperty(options={'SKIP_SAVE'})
    replace: BoolProperty(options={'SKIP_SAVE'})

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and selected_piece(state.garment(context)) is not None

    def invoke(self, context, event):
        if self.existing:
            return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        root, g = state.root(context), store.load(state.root(context))
        if self.existing:
            uid = context.scene.designblender_graphic.existing_image
            image = next((im for im in bpy.data.images if str(im.session_uid) == uid), None)
        else:
            try:
                image = bpy.data.images.load(self.filepath, check_existing=True)
            except RuntimeError as error:
                self.report({'WARNING'}, str(error))
                return {'CANCELLED'}
        if image is None or not all(image.size):
            self.report({'WARNING'}, 'Choose an image')
            return {'CANCELLED'}
        key = graphic_look.link_image(root, g, image)
        piece = selected_piece(g)
        if self.replace:
            chosen = selected_graphic(g)
            if chosen is None:
                return {'CANCELLED'}
            graphics.set_graphic(g, chosen[1].id, image=key)
            graphic = chosen[1]
        else:
            graphic = graphics.add_graphic(g, piece.id, key, image.name, image.size[0] / image.size[1])
        fabric_look.ensure(root, next(f for f in g.fabrics if f.id == (piece.fabric or g.default_fabric)))
        store.save(root, g)
        state.selection.clear()
        state.selection.add(graphic.id)
        pattern_editor.activate_tool(context, 'graphics')
        state.redraw(context)
        return {'FINISHED'}


class DESIGNBLENDER_OT_graphic_command(edit_tools.Command, Operator):
    bl_idname = 'designblender.graphic_command'
    bl_label = 'Edit Graphic'
    action: EnumProperty(items=[(s, s.title(), '') for s in ('SELECT', 'UP', 'DOWN', 'DUPLICATE', 'DELETE')])
    graphic_id: StringProperty()

    def change(self, garment):
        piece, graphic = graphics.find(garment, self.graphic_id)
        if self.action == 'DELETE':
            graphics.delete_graphic(garment, graphic.id)
            return
        if self.action == 'DUPLICATE':
            graphic = graphics.duplicate_graphic(garment, graphic.id)
        elif self.action in ('UP', 'DOWN'):
            graphics.reorder_graphic(garment, graphic.id, piece.graphics.index(graphic) + (1 if self.action == 'UP' else -1))
        state.selection.clear()
        state.selection.add(graphic.id)

    def execute(self, context):
        if self.action == 'SELECT':
            state.selection.clear()
            state.selection.add(self.graphic_id)
            pattern_editor.activate_tool(context, 'graphics')
            state.redraw(context)
            return {'CANCELLED'}
        result = super().execute(context)
        if self.action != 'DELETE':
            pattern_editor.activate_tool(context, 'graphics')
        return result


def drag_angle(angle, start, pointer, center, snap):
    """Turn a print or graphic around a point in the piece's local axes."""
    a, b = start - center, pointer - center
    angle += math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])
    return round(angle / drafting.ANGLE_STEP) * drafting.ANGLE_STEP if snap else angle


class GraphicDrag:
    """Move, resize or turn artwork on a preview copy."""
    touched = ()

    def __init__(self, garment, graphic_id, start, mode='MOVE', corner=None):
        self.base, self.graphic_id, self.start = garment, graphic_id, np.array(start)
        self.mode, self.corner = mode, corner

    def key(self, event):
        pass

    def apply(self, context, tool):
        source, original = graphics.find(self.base, self.graphic_id)
        g = editing.copy_pieces(self.base, [source.id])
        piece, graphic = graphics.find(g, self.graphic_id)
        start, pointer = editing.to_local(piece, [self.start, tool.pointer])
        if self.mode == 'MOVE':
            graphic.position = editing._vec(np.array(original.position) + pointer - start)
        elif self.mode == 'ROTATE':
            graphic.rotation = drag_angle(original.rotation, start, pointer, original.position, tool.ctrl)
        else:
            turn = editing._rotation(original.rotation)
            if self.corner is None:
                ratio = np.linalg.norm(pointer - original.position) / max(np.linalg.norm(start - original.position), 1e-9)
                graphic.width, graphic.height = max(original.width * ratio, 1e-6), max(original.height * ratio, 1e-6)
            else:
                sign = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)][self.corner])
                anchor = np.array(original.position) if tool.ctrl else graphics.corners(original)[(self.corner + 2) % 4]
                factor = 2 if tool.ctrl else 1
                sizes = ((pointer - anchor) @ turn) * sign * factor
                old = np.array([original.width, original.height])
                if not tool.shift:
                    ratio = max(float(np.dot(sizes, old) / np.dot(old, old)), 1e-6)
                    sizes = old * ratio
                sizes = np.maximum(sizes, 1e-6)
                graphic.width, graphic.height = map(float, sizes)
                if not tool.ctrl:
                    graphic.position = editing._vec(anchor + turn @ (sign * sizes / 2))
        values = {key: getattr(graphic, key) for key in ('position', 'rotation', 'width', 'height')}
        # Restore the starting mark before the core edit records its movement.
        graphic.__dict__.update(original.__dict__)
        graphics.set_graphic(g, graphic.id, **values)
        return g

    def finish_changes(self, garment, tool):
        if self.mode == 'MOVE':
            piece = graphics.top_piece(garment, tool.pointer)
            if piece:
                graphics.transfer(garment, self.graphic_id, piece.id)

    def draw(self, context, tool):
        return None


class DESIGNBLENDER_OT_graphic_edit(edit_tools._EditTool, Operator):
    bl_idname = 'designblender.graphic_edit'
    bl_label = 'Graphics'
    bl_options = {'UNDO'}
    status = 'Drag: move    Corners: resize    Shift: free proportions    Ctrl: center or 15° steps    Esc: cancel'

    def begin(self, context):
        self.action = None

    def press(self, context):
        garment = state.garment(context)
        if garment is None:
            return self.cancelled(context)
        chosen = selected_graphic(garment)
        mode, corner = 'MOVE', None
        if chosen:
            piece, graphic = chosen
            corners = editing.to_table(piece, graphics.corners(graphic))
            distance = np.linalg.norm(corners - self.pointer, axis=1)
            if min(distance) <= self.reach:
                mode, corner = 'RESIZE', int(np.argmin(distance))
            else:
                top = (corners[2] + corners[3]) / 2
                arm = top - editing.to_table(piece, graphic.position)
                handle = top + arm / np.linalg.norm(arm) * 0.025
                if np.linalg.norm(handle - self.pointer) <= self.reach:
                    mode = 'ROTATE'
                else:
                    chosen = None
        if chosen is None:
            chosen = graphics.pick(garment, self.pointer)
        state.selection.clear()
        if chosen is None:
            piece = graphics.top_piece(garment, self.pointer)
            if piece:
                state.selection.add(piece.id)
            return self.cancelled(context)
        state.selection.add(chosen[1].id)
        self.action = GraphicDrag(store.load(state.root(context)), chosen[1].id, self.pointer, mode, corner)

    def release(self, context):
        return self.save(context) if self.action and self.dragged else self.cancelled(context)

    confirm = release


class GraphicsTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = 'designblender.graphics_tool'
    bl_label = 'Graphics'
    bl_description = 'Select and place artwork. Shift D: duplicate, Delete: remove'
    bl_icon = 'ops.transform.resize'
    bl_keymap = (('designblender.graphic_edit', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True}, None),)


class DESIGNBLENDER_PT_graphics(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Details'
    bl_label = 'Graphics / Logos'
    bl_order = 1100

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        g = state.garment(context)
        piece = selected_piece(g)
        if piece is None:
            layout.label(text='Select a piece or graphic')
            return
        settings = context.scene.designblender_graphic
        if piece.graphics:
            workspace_tools.draw_material_preview(layout, context)
        mat = fabric_look.material(state.root(context), piece.fabric or g.default_fabric)
        if mat and mat.get(graphic_look._LIMIT, -1) >= 0:
            count = mat[graphic_look._LIMIT]
            layout.label(text=f'Only the first {count} images show in 3D', icon='INFO')
        chosen = selected_graphic(g)
        if chosen:
            graphic = chosen[1]
            from ..core import colorways
            layout.label(text='Editing: ' + colorways.find(g, g.current_colorway).name)
            layout.prop(settings, 'visible')
            row = layout.row(align=True)
            row.prop(settings, 'image')
            row.operator('designblender.add_graphic', text='', icon='FILE_FOLDER').replace = True
            for field in ('x', 'y', 'width', 'height', 'rotation', 'keep_proportions'):
                if field in ('x', 'y', 'width', 'height'):
                    layout.prop(settings, field, text=state.length_label(context, field.title()))
                else:
                    layout.prop(settings, field)
            row = layout.row(align=True)
            for action, icon in (('UP', 'TRIA_UP'), ('DOWN', 'TRIA_DOWN'), ('DUPLICATE', 'DUPLICATE'), ('DELETE', 'TRASH')):
                op = row.operator('designblender.graphic_command', text='', icon=icon)
                op.action, op.graphic_id = action, graphic.id
        panel_id = 'designblender_graphic_library' if chosen else 'designblender_piece_graphics'
        header, library = layout.panel(panel_id, default_closed=bool(chosen))
        header.label(text='Artwork on ' + piece.name)
        if library is not None:
            library.operator('designblender.add_graphic', icon='FILE_FOLDER')
            row = library.row(align=True)
            row.prop(settings, 'existing_image', text='')
            row.operator('designblender.add_graphic', text='', icon='ADD').existing = True
            for graphic in reversed(piece.graphics):
                op = library.operator('designblender.graphic_command', text=graphic.name,
                                      depress=graphic.id in state.selection, icon='IMAGE_DATA')
                op.action, op.graphic_id = 'SELECT', graphic.id
        mat = fabric_look.material(state.root(context), piece.fabric or g.default_fabric)
        surface = fabric_look.node(mat, fabric_look.SURFACE)
        if mat and (surface is None or surface.type != 'BSDF_PRINCIPLED'):
            layout.label(text="Can't show graphics in 3D", icon='INFO')
            layout.label(text="No Fabric Surface node")


_CLASSES = (GraphicSettings, DESIGNBLENDER_OT_add_graphic, DESIGNBLENDER_OT_graphic_command,
            DESIGNBLENDER_OT_graphic_edit, DESIGNBLENDER_PT_graphics)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_graphic = PointerProperty(type=GraphicSettings)
    bpy.utils.register_tool(GraphicsTool, separator=True)


def unregister():
    bpy.utils.unregister_tool(GraphicsTool)
    del bpy.types.Scene.designblender_graphic
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
