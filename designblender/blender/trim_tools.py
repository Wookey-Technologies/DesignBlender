# SPDX-License-Identifier: Apache-2.0
"""Piping and binding controls in the Pattern Editor."""
import copy

import bpy
from bpy.app.handlers import persistent
from bpy.props import EnumProperty, FloatProperty, FloatVectorProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup, WorkSpaceTool

from ..core import trims
from . import edit_tools, fabric_panels, pattern_editor, state
from .field_edit import normalized

_color_values = {}
_fabric_choices = {}


@persistent
def _forget(*_):
    _color_values.clear()
    _fabric_choices.clear()


def selected_trim(garment):
    chosen = [t for t in garment.trims if t.id in state.selection] if garment else []
    return chosen[0] if len(chosen) == 1 else None


def _property(field, kind, scale=1.0, **options):
    def display(item):
        if field in ('start', 'end'):
            return getattr(item.spans[0], field)*100
        value = getattr(item, field)
        return value*scale if kind == FloatProperty else value

    def getter(self):
        item = selected_trim(state.garment(bpy.context))
        return display(item) if item else self.get(field, options.get('default', '' if kind == StringProperty else 0))

    def setter(self, value):
        context = bpy.context
        item = selected_trim(state.garment(context))
        if item is None:
            if field == 'width':
                self[field] = float(value)
            return
        if kind == FloatVectorProperty:
            value = tuple(value)
            key = (state.root(context).session_uid, item.id, field)
            original = tuple(item.color)
            if normalized(original) != original:
                _color_values[(*key, normalized(original))] = original
            value = _color_values.get((*key, normalized(value)), value)
        trim_id = item.id
        def change(g):
            if field in ('start', 'end'):
                spans = copy.deepcopy(trims.find(g, trim_id).spans)
                setattr(spans[0], field, float(value)/100)
                trims.set_trim(g, trim_id, spans=spans)
            else:
                stored = float(value)/scale if kind == FloatProperty else value
                trims.set_trim(g, trim_id, **{field: stored})
        fabric_panels._edit_field(context, ('trim', trim_id, field), display(item), value,
            lambda g: [display(trims.find(g, trim_id))], change, reversible=kind != StringProperty)
    return kind(get=getter, set=setter, **options)


def _fabric_items(self, context):
    g = state.garment(context) if context else None
    key = tuple((f.id, f.name) for f in g.fabrics) if g else ()
    if key not in _fabric_choices:
        _fabric_choices[key] = [('OWN', 'Piece Fabric', "Use each piece's fabric with the chosen color", 0)]
        _fabric_choices[key].extend((fid, name, 'Use this fabric with the chosen color', i+1) for i, (fid, name) in enumerate(key))
    return _fabric_choices[key]


def _get_fabric(self):
    g = state.garment(bpy.context)
    item = selected_trim(g)
    return next((i+1 for i, f in enumerate(g.fabrics) if item and f.id == item.fabric), 0) if g else 0


def _set_fabric(self, value):
    context = bpy.context
    g = state.garment(context)
    item = selected_trim(g)
    if item is None:
        return
    fid, tid = g.fabrics[value-1].id if value else None, item.id
    fabric_panels._edit_field(context, ('trim', tid, 'fabric'), item.fabric, fid,
        lambda doc: [trims.find(doc, tid).fabric], lambda doc: trims.set_trim(doc, tid, fabric=fid), reversible=False)


class TrimSettings(PropertyGroup):
    name: _property('name', StringProperty, name='Name')
    width: _property('width', FloatProperty, 1000, name='Width (mm)', default=4, min=.01, soft_max=30, precision=2,
        description='Cord diameter, or the binding coverage on each face')
    color: _property('color', FloatVectorProperty, name='Color', size=3, subtype='COLOR', default=(.65, .5, .3), min=0, max=1)
    fabric: EnumProperty(name='Fabric', items=_fabric_items, get=_get_fabric, set=_set_fabric)
    start: _property('start', FloatProperty, name='Start (%)', min=0, max=100, precision=2)
    end: _property('end', FloatProperty, name='End (%)', default=100, min=0, max=100, precision=2)


class DESIGNBLENDER_OT_add_trim(edit_tools.Command, Operator):
    bl_idname = 'designblender.add_trim'
    bl_label = 'Add Piping or Binding'
    bl_description = 'Finish selected edges or a seam; binding needs an open edge'
    kind: EnumProperty(items=(('piping', 'Piping', 'Round cord'), ('binding', 'Binding', 'Folded fabric strip')), default='piping')
    width: FloatProperty(name='Width (mm)', default=4, min=.01, soft_max=30)

    def execute(self, context):
        if not self.properties.is_property_set('width'):
            self.width = context.scene.designblender_trim.width
        return edit_tools.Command.execute(self, context)

    def change(self, garment):
        seams = [s for s in garment.seams if s.id in state.selection]
        if self.kind == 'binding' and seams:
            raise trims.EditError('Binding is only for open edges; it cannot cover a seam')
        edges = state.selection & garment.edge_owners().keys()
        from ..core import attachments
        spans = attachments._ordered_spans([e for eid, (_, e) in garment.edge_owners().items() if eid in edges])
        spans += [copy.deepcopy(span) for seam in seams for span in seam.a]
        item = trims.add_trim(garment, kind=self.kind, spans=spans, width=self.width/1000)
        state.selection.clear()
        state.selection.add(item.id)


class TrimTool(edit_tools.PatternWorkSpaceTool, WorkSpaceTool):
    bl_idname = 'designblender.trim_tool'
    bl_label = 'Select Piping and Binding'
    bl_description = 'Click a trim to edit it. Delete: remove'
    bl_icon = 'ops.generic.select'
    bl_keymap = (
        ('designblender.edit', {'type': 'LEFTMOUSE', 'value': 'PRESS', 'any': True}, {'properties': [('level', 'TRIM')]}),
        edit_tools.hover_keymap('TRIM'),
    )


class DESIGNBLENDER_PT_trims(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Trim'
    bl_label = 'Piping and Binding'
    bl_order = 1190
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        g, layout = state.garment(context), self.layout
        chosen = selected_trim(g)
        if chosen:
            settings = context.scene.designblender_trim
            layout.label(text=chosen.kind.title())
            layout.prop(settings, 'name')
            layout.prop(settings, 'width', text='Diameter (mm)' if chosen.kind == 'piping' else 'Coverage (mm)')
            layout.prop(settings, 'color')
            layout.prop(settings, 'fabric')
            if len(chosen.spans) == 1:
                layout.prop(settings, 'start'); layout.prop(settings, 'end')
            layout.operator('designblender.delete', text='Delete '+chosen.kind.title(), icon='TRASH')
        else:
            settings = context.scene.designblender_trim
            layout.prop(settings, 'width')
            row = layout.row()
            row.enabled = bool(state.selection & g.edge_owners().keys() or any(s.id in state.selection for s in g.seams))
            for kind in ('piping', 'binding'):
                op = row.operator('designblender.add_trim', text='Add '+kind.title())
                op.kind, op.width = kind, settings.width
            layout.label(text='Click with Select Piping and Binding')
        for item in ([chosen] if chosen else g.trims):
            problem = trims.geometry_problem(g, item)
            if item.kind == 'piping' and not problem and not trims.paths(g, item):
                layout.label(text='This seam uses the earlier piping')
            if problem:
                layout.label(text=problem, icon='ERROR')
                layout.label(text='Trim is hidden until it fits')
        layout.label(text='Decorative; does not change simulation')
        layout.label(text='Binding covers both faces of open edges')


_CLASSES = (TrimSettings, DESIGNBLENDER_OT_add_trim, DESIGNBLENDER_PT_trims)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_trim = PointerProperty(type=TrimSettings)
    bpy.utils.register_tool(TrimTool, separator=True)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.append(_forget)


def unregister():
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.remove(_forget)
    _forget()
    bpy.utils.unregister_tool(TrimTool)
    del bpy.types.Scene.designblender_trim
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
