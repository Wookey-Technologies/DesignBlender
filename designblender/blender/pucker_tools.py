# SPDX-License-Identifier: Apache-2.0
"""Puckering on selected seams, edges and internal lines."""
import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup

from ..core import puckering
from ..core.document import Pucker, Seam
from . import fabric_look, fabric_panels, mirror_sewing, pattern_editor, pucker_look, state, store
from .field_edit import normalized

_drag = None


@persistent
def _clear(*_):
    global _drag
    _drag = None


class DESIGNBLENDER_OT_pucker_drag(Operator):
    """Keep a slider drag cheap. Make the texture once when the value sticks"""
    bl_idname = 'designblender._pucker_drag'
    bl_label = 'Adjust Puckering'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        # A slider can change as soon as the mouse goes down. Numeric
        # input and arrow clicks are committed by the regular field setter.
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            return {'FINISHED'}  # Blender is restoring the old value on cancel
        if event.type not in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE', 'LEFTMOUSE'} or event.value == 'RELEASE':
            return {'CANCELLED'}
        self.root = state.root(context)
        self.before = self.root[store.PROPERTY]
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if not _drag or state.root(context) != self.root or self.before != self.root[store.PROPERTY]:
            _clear()
            return {'CANCELLED', 'PASS_THROUGH'}
        if event.type in {'ESC', 'RIGHTMOUSE'}:
            _clear()
            return {'CANCELLED', 'PASS_THROUGH'}
        if event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER', 'TAB'}:
            _, value, original, apply = _drag
            _clear()
            if normalized(original) != normalized(value):
                garment = store.load(self.root)
                apply(garment)
                store.save(self.root, garment)
                state.redraw(context)
            return {'FINISHED', 'PASS_THROUGH'}
        return {'PASS_THROUGH'}


def _field(field, scale=1., **options):
    toggle = field == 'enabled'

    def display(item):
        if toggle:
            return item is not None
        return getattr(item or Pucker(), field) * scale

    def get(self):
        if _drag and _drag[0] == field:
            return _drag[1]
        g = state.garment(bpy.context)
        items = puckering.targets(g, state.selection) if g else []
        return display(next((i.pucker for i in items if i.pucker), None))

    def set_value(self, value):
        global _drag
        context = bpy.context
        g = state.garment(context)
        if not g:
            return
        ids = tuple(i.id for i in puckering.targets(g, state.selection, mirror_sewing.on()))
        if not ids:
            return

        def apply(doc):
            if toggle:
                puckering.set_puckering(doc, ids, value)
            else:
                puckering.set_puckering(doc, ids, **{field: float(value) / scale})

        if not toggle and context.region and context.region.type == 'UI':
            status = {'RUNNING_MODAL'} if _drag else bpy.ops.designblender._pucker_drag('INVOKE_DEFAULT')
            if 'RUNNING_MODAL' in status:
                _drag = field, value, _drag[2] if _drag else get(self), apply
                return
            if 'FINISHED' in status:
                return
        fabric_panels._edit_field(context, ('pucker', ids, field), get(self), value,
            lambda doc: [display(i.pucker) for i in puckering.targets(doc, ids)], apply, reversible=not toggle)

    return (BoolProperty if toggle else FloatProperty)(get=get, set=set_value, **options)


class PuckerSettings(PropertyGroup):
    enabled: _field('enabled', name='Puckering', description='Show small wrinkles across the selected sewing')
    width: _field('width', 1000, name='Width (mm)', min=.001, soft_max=80, step=10, precision=3,
                  description='How far wrinkles reach on each side')
    strength: _field('strength', name='Strength', min=0, max=1, precision=2,
                     description='Depth of the folds in the normal map')
    density: _field('density', .1, name='Density / 10 cm', min=.001, soft_max=40, step=10, precision=2,
                    description='Average number of folds per 10 cm along the seam')
    variation: _field('variation', name='Variation', min=0, max=1, precision=2,
                      description='Vary the spacing, shape and depth of individual folds')


class DESIGNBLENDER_PT_puckering(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Details'
    bl_label = 'Seam Puckering'
    bl_order = 1210

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        layout = self.layout
        garment = state.garment(context)
        items = puckering.targets(garment, state.selection)
        if not items:
            layout.label(text='Select edges, lines or seams')
            return
        settings = context.scene.designblender_pucker
        layout.prop(settings, 'enabled')
        if settings.enabled:
            if len({i.pucker for i in items}) > 1:
                layout.label(text='Mixed puckering settings')
            layout.prop(settings, 'width')
            layout.prop(settings, 'strength', slider=True)
            layout.prop(settings, 'density')
            layout.prop(settings, 'variation', slider=True)
            owners = garment.edge_owners()
            edges = {item.id for item in items if not isinstance(item, Seam)}
            edges.update(s.edge for item in items if isinstance(item, Seam) for s in item.a + item.b)
            fabrics = {owners[e][0].fabric or garment.default_fabric for e in edges}
            materials = [fabric_look.material(state.root(context), fid) for fid in fabrics]
            if any(mat and not pucker_look.supported(mat) for mat in materials):
                layout.label(text="Can't show puckering in 3D", icon='INFO')
                layout.label(text='Use a Fabric Surface material')
            elif any(mat and mat.get(pucker_look.WARNING) for mat in materials):
                for message in sorted({mat[pucker_look.WARNING] for mat in materials if mat and mat.get(pucker_look.WARNING)}):
                    for part in message.split('. '):
                        layout.label(text=part, icon='INFO')
            elif any(isinstance(item, Seam) and not item.enabled for item in items):
                layout.label(text='Turn on the seam to see its folds', icon='INFO')
            else:
                layout.label(text='View in Material Preview')


_CLASSES = (PuckerSettings, DESIGNBLENDER_OT_pucker_drag, DESIGNBLENDER_PT_puckering)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_pucker = PointerProperty(type=PuckerSettings)
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.append(_clear)


def unregister():
    _clear()
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre):
        handlers.remove(_clear)
    del bpy.types.Scene.designblender_pucker
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
