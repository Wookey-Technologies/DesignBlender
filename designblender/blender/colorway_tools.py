# SPDX-License-Identifier: Apache-2.0
"""Choose and manage garment looks without rebuilding the cloth."""
import bpy
from bpy.props import EnumProperty, StringProperty
from bpy.types import Operator, Panel

from ..core import colorways
from . import colorway_look, fabric_look, fabric_panels, pattern_editor, state, store

_items = {}


def _choices(self, context, all_colorways=False):
    root = self.id_data if store.is_root(getattr(self, 'id_data', None)) else state.root(context)
    g = store.load(root) if root else None
    key = (all_colorways, tuple((c.id, c.name) for c in g.colorways) if g else ())
    if key not in _items:
        entries = [('CURRENT', 'Current Colorway', 'Use the look being edited', 0)]
        if all_colorways:
            entries.append(('ALL', 'All Colorways', 'Write a separate file for each look', 1))
        entries.extend((cid, name, 'Use this colorway', 2 if cid == 'colorway-base' else int(cid.split('-')[1]) + 2)
                       for cid, name in key[1])
        _items[key] = entries
    return _items[key]


def items(self, context):
    return _choices(self, context)


def export_items(self, context):
    return _choices(self, context, True)


class DESIGNBLENDER_OT_colorway(Operator):
    """Edit a named look; the cloth and its simulation stay as they are"""
    bl_idname = 'designblender.colorway'
    bl_label = 'Colorway'
    bl_options = {'REGISTER', 'UNDO'}

    action: EnumProperty(items=[(s, s.title(), '') for s in
        ('SWITCH', 'ADD', 'DUPLICATE', 'RENAME', 'REMOVE', 'UP', 'DOWN', 'ALL_FABRIC')])
    colorway: StringProperty()
    name: StringProperty(name='Colorway Name')

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def invoke(self, context, event):
        g = state.garment(context)
        if self.action in {'ADD', 'DUPLICATE', 'RENAME'}:
            base = 'Colorway'
            self.name = colorways.find(g, g.current_colorway).name if self.action == 'RENAME' else base
            if self.action != 'RENAME':
                n = 2
                while any(c.name.casefold() == self.name.casefold() for c in g.colorways):
                    self.name = f'{base} {n}'
                    n += 1
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def draw(self, context):
        self.layout.prop(self, 'name')

    def execute(self, context):
        root = state.root(context)
        g = store.load(root)
        current = g.current_colorway
        try:
            # Validate names and indices on the document before touching IDs.
            if self.action == 'SWITCH':
                colorways.switch(g, self.colorway)
            elif self.action in {'ADD', 'DUPLICATE'}:
                new = colorways.add(g, self.name)
                colorways.switch(g, new.id)
            elif self.action == 'RENAME':
                colorways.rename(g, current, self.name)
            elif self.action == 'REMOVE':
                colorways.remove(g, current)
            elif self.action in {'UP', 'DOWN'}:
                index = [c.id for c in g.colorways].index(current)
                colorways.reorder(g, current, index + (-1 if self.action == 'UP' else 1))
            elif self.action == 'ALL_FABRIC':
                fid = fabric_panels.active_fabric(context, g).id
                colorway_look.use_fabric_in_all(root, g, fid)
            store.save(root, g)
        except (ValueError, KeyError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        fabric_panels._forget_field_edit()
        state.redraw(context)
        return {'FINISHED'}


class _Colorways:
    bl_region_type = 'UI'
    bl_label = 'Colorways'
    bl_order = 14
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        g = state.garment(context)
        layout = self.layout
        layout.label(text='Editing: ' + colorways.find(g, g.current_colorway).name, icon='COLOR')
        for look in g.colorways:
            row = layout.row(align=True)
            op = row.operator('designblender.colorway', text=look.name, depress=look.id == g.current_colorway)
            op.action, op.colorway = 'SWITCH', look.id
            for fabric in g.fabrics[:4]:
                color = fabric.color if look.id == g.current_colorway else look.colors.get(fabric.id, fabric.color)
                row.template_node_socket(color=(*color, 1))
        row = layout.row(align=True)
        for text, action in (('New', 'ADD'), ('Rename', 'RENAME'), ('Remove', 'REMOVE')):
            row.operator('designblender.colorway', text=text).action = action
        row = layout.row(align=True)
        for text, action in (('Duplicate', 'DUPLICATE'), ('Up', 'UP'), ('Down', 'DOWN')):
            row.operator('designblender.colorway', text=text).action = action
        layout.operator('designblender.colorway', text='Use in All Colorways').action = 'ALL_FABRIC'
        layout.label(text='Uses the active fabric’s color and material')


class DESIGNBLENDER_PT_colorways(_Colorways, Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_category = 'Fabric'

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None


class DESIGNBLENDER_PT_colorways_3d(_Colorways, Panel):
    bl_space_type = 'VIEW_3D'
    bl_category = 'DesignBlender'
    bl_order = 90

    @classmethod
    def poll(cls, context):
        return state.garment(context) is not None


_CLASSES = (DESIGNBLENDER_OT_colorway, DESIGNBLENDER_PT_colorways, DESIGNBLENDER_PT_colorways_3d)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
    _items.clear()
