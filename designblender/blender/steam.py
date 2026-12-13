# SPDX-License-Identifier: Apache-2.0
"""Steam visible cloth, with one saved edit per stroke."""

import copy
from types import SimpleNamespace

import bpy
import numpy as np
from bpy.props import BoolProperty, FloatProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup, WorkSpaceTool

from ..core import drape, meshing, steam as field
from ..core.fabric_metric import rest_metric
from ..core.sewing import sewn_runs
from ..core.steam_brush import Surface
from .delaunay import cdt
from . import cloth_drag, fit_map, seam_view, shape_object, simulate, state, store


_EDITED = 'Simulate the edited pattern before steaming it'
_checked = None, False  # the last garment and cloth, and whether they differ


def live(context, root=None):
    return simulate.member(root if root is not None else state.root(context))


def edited(context):
    """Whether stopped cloth is too old for Steam. Panels ask on every draw."""
    global _checked
    root = state.root(context)
    obj = shape_object.find(root) if root else None
    if obj is None or obj.mode != 'OBJECT' or simulate.running():
        return False
    key = root[store.PROPERTY], obj.data.session_uid, len(obj.data.vertices), len(obj.data.polygons)
    if _checked[0] != key:
        garment, shape = store.load(root), shape_object.read(obj)
        pieces = [p.id for p in garment.pieces if p.state != 'off']
        _checked = key, drape.mapped_rest(shape, pieces, drape.pattern(garment)) is None
    return _checked[1]


def displayed(context):
    operator = live(context)
    root = state.root(context)
    obj = shape_object.find(root) if root else None
    if operator:
        return operator.garment, operator.drag.mesh, operator.drag.positions, obj
    garment, shape = store.load(root), shape_object.read(obj)
    generated = meshing.build(garment, cdt, spacing_scale=shape_object.mesh_spacing(obj))
    mesh = drape.reuse(shape, generated)
    if mesh is None:
        raise ValueError(_EDITED)
    return garment, mesh, shape.positions, obj


def radius(context, garment, root=None):
    value = context.scene.designblender_steam.radius
    if value:
        return value
    diagonal = max((np.linalg.norm(np.ptp(list(p.points.values()), axis=0)) for p in garment.pieces), default=1)
    root = root if root is not None else state.root(context)
    size = max(shape_object.world_matrix(root).to_scale()) if root else 1
    return float(diagonal * .08 * size)


def publish(context, garment, save=False, root=None):
    root = root if root is not None else state.root(context)
    member = live(context, root)
    if member:
        operator = simulate._operator
        scales = (1 - field.triangle_values(garment, member.drag.mesh) / 100) / member.steam_start
        scales[np.all(member.data.locked[member.data.triangles], axis=1)] = 1
        operator.steam_scales[member.triangle_region] = scales
        operator.runner.set_steam(operator.steam_scales)
        operator.steam_changed = True
        member.garment = garment
    if save:
        store.save(root, garment)
        if member:
            member.saved = root[store.PROPERTY]
            member.sewing.document = member.saved
    display = member.fit_display if member else fit_map._others.get(root.name, fit_map._display)
    if display is not None and display.root != root.name:
        display = None
    if display is not None:
        if member is None:
            display.data.metric = rest_metric(garment, display.mesh)
        display.steaming = True
        display.document = root[store.PROPERTY]
        display.measure = display.key = display.batch = None
        display.revision += 1
    state.redraw(context)


class SteamSettings(PropertyGroup):
    radius: FloatProperty(name='Radius', description='Brush radius; zero follows the garment size',
                          default=0, min=0, subtype='DISTANCE', unit='LENGTH')
    strength: FloatProperty(name='Strength (%)', default=5, min=.1, max=40)
    limit: FloatProperty(name='Limit (%)', description='Most shrinkage; stretch stops at 20%',
                         default=40, min=0, max=40)


class DESIGNBLENDER_OT_steam(Operator):
    """Drag to shrink; Ctrl stretches; Shift smooths Steam back toward none"""
    bl_idname = 'designblender.steam'
    bl_label = 'Steam'

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        operator = live(context)
        ready = operator is None or operator.runner.state in {'running', 'settled'}
        return ready and root is not None and context.mode == 'OBJECT' and shape_object.find(root) is not None

    def invoke(self, context, event):
        operator = simulate._operator
        found, member = None, None
        if operator:
            for obstacle in operator.obstacles:
                obj = bpy.data.objects.get(obstacle.shape)
                if obj is not None and cloth_drag.hit(context, event, obj) is not None:
                    self.report({'INFO'}, f'{obstacle.root} is being kept still. Choose Simulate Too to steam it.')
                    return {'CANCELLED'}
            for member in operator.members:
                obj = bpy.data.objects.get(member.shape)
                found = cloth_drag.hit(context, event, obj) if obj is not None else None
                if found is not None:
                    garment, mesh, positions = member.garment, member.drag.mesh, member.drag.positions
                    break
        else:
            try:
                garment, mesh, positions, obj = displayed(context)
            except ValueError as error:
                self.report({'INFO'}, str(error))
                return {'CANCELLED'}
            found = cloth_drag.hit(context, event, obj)
        if found is None:
            return {'CANCELLED', 'PASS_THROUGH'}
        view, point, face = found
        if face >= len(mesh.triangles):
            return {'CANCELLED'}
        pid = mesh.pieces[mesh.triangle_piece[face]]
        if garment.piece(pid).state != 'active':
            self.report({'INFO'}, 'Make frozen cloth active before steaming it')
            return {'CANCELLED'}
        self.before = copy.deepcopy(garment)
        self.garment, self.mesh, self.obj = copy.deepcopy(garment), mesh, obj.name
        self.root = member.root if operator else state.root(context).name
        self.active_root = state.root(context).name
        self.runner = simulate._runner
        self.surface = Surface(garment, mesh, [(s.a, s.b) for s in sewn_runs(garment, mesh)])
        self.previous = None
        self.mouse = event.mouse_x, event.mouse_y
        self.changed = False
        self.apply(context, event, found)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def apply(self, context, event, found=None):
        obj = bpy.data.objects.get(self.obj)
        if obj is None:
            return
        found = found or cloth_drag.hit(context, event, obj)
        if found is None:
            self.previous = None
            return
        (area, region, view), point, face = found
        root = bpy.data.objects.get(self.root)
        member = live(context, root)
        positions = member.drag.positions if member else shape_object.read(obj).positions
        if face >= len(self.mesh.triangles):
            return
        corners = positions[self.mesh.triangles[face]]
        _, direction = cloth_drag.ray(region, view, event.mouse_x, event.mouse_y)
        if np.dot(np.cross(corners[1]-corners[0], corners[2]-corners[0]), direction) >= 0:
            return
        r = radius(context, self.garment, root)
        if self.previous is not None and np.linalg.norm(np.array(point)-self.previous) < r * .15:
            return
        settings = context.scene.designblender_steam
        stamps = self.surface.stamp(self.garment, positions, face, np.array(point), r, facing=direction)
        if not stamps:
            return
        field.paint(self.garment, stamps, -settings.strength if event.ctrl else settings.strength,
                    settings.limit, smooth=event.shift)
        publish(context, self.garment, root=root)
        self.changed = True
        self.previous = np.array(point)

    def modal(self, context, event):
        root = state.root(context)
        if root is None or root.name != self.active_root or self.runner is not simulate._runner:
            return {'CANCELLED'}
        if event.type in {'ESC', 'RIGHTMOUSE', 'WINDOW_DEACTIVATE'}:
            self.cancel(context)
            return {'CANCELLED'}
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if self.changed:
                publish(context, self.garment, save=True, root=bpy.data.objects[self.root])
                bpy.ops.ed.undo_push(message='Steam stroke')
            return {'FINISHED'}
        if event.type in {'MOUSEMOVE', 'INBETWEEN_MOUSEMOVE'}:
            end = np.array((event.mouse_x, event.mouse_y))
            start = np.array(self.mouse)
            for u in np.linspace(0, 1, max(2, int(np.linalg.norm(end-start)/6)+1))[1:]:
                x, y = start + u*(end-start)
                self.apply(context, SimpleNamespace(mouse_x=int(x), mouse_y=int(y),
                                                    ctrl=event.ctrl, shift=event.shift))
            self.mouse = tuple(end)
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def cancel(self, context):
        publish(context, self.before, root=bpy.data.objects[self.root])


class DESIGNBLENDER_OT_clear_steam(Operator):
    """Remove Steam from selected pieces or the whole garment"""
    bl_idname = 'designblender.clear_steam'
    bl_label = 'Clear Steam'
    bl_options = {'UNDO'}
    everything: BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        operator = live(context)
        return state.root(context) is not None and (operator is None or operator.runner.state in {'running', 'settled'})

    def execute(self, context):
        operator = simulate._operator
        root = state.root(context)
        if operator and any(o.root == root.name for o in operator.obstacles):
            self.report({'INFO'}, f'{root.name} is being kept still. Choose Simulate Too to change its Steam.')
            return {'CANCELLED'}
        garment = copy.deepcopy(live(context).garment if live(context) else store.load(state.root(context)))
        chosen = None if self.everything else [p.id for p in garment.pieces
            if p.id in state.selection or state.selection.intersection(p.points)]
        if chosen == []:
            self.report({'INFO'}, 'Select pieces to clear their Steam')
            return {'CANCELLED'}
        field.clear(garment, chosen)
        publish(context, garment, save=True)
        return {'FINISHED'}


class SteamTool(WorkSpaceTool):
    bl_idname = 'designblender.steam_tool'
    bl_label = 'Steam'
    bl_description = 'Shrink cloth locally; Ctrl stretches, Shift smooths back toward none'
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'OBJECT'
    bl_icon = 'ops.transform.resize'
    bl_keymap = tuple(('designblender.steam',
        {'type': 'LEFTMOUSE', 'value': 'PRESS', **modifiers}, {})
        for modifiers in ({}, {'ctrl': True}, {'shift': True}))


class DESIGNBLENDER_PT_steam(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'DesignBlender'
    bl_label = 'Steam'
    bl_order = 80
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        settings = context.scene.designblender_steam
        self.layout.operator('wm.tool_set_by_id', text='Steam', icon='BRUSH_DATA').name = SteamTool.bl_idname
        if edited(context):
            seam_view.labels(self.layout, context, _EDITED + '.')
        self.layout.prop(settings, 'radius')
        if settings.radius == 0 and state.root(context):
            garment = live(context).garment if live(context) else store.load(state.root(context))
            self.layout.label(text=f'Automatic radius: {radius(context, garment)*1000:.1f} mm')
        self.layout.prop(settings, 'strength')
        self.layout.prop(settings, 'limit')
        self.layout.label(text='Ctrl: stretch · Shift: smooth')
        self.layout.label(text='Make frozen cloth active first.')
        row = self.layout.row(align=True)
        row.operator('designblender.clear_steam', text='Clear Selected')
        row.operator('designblender.clear_steam', text='Clear All').everything = True
        self.layout.prop(context.scene.designblender_fit_map, 'mode', text='Fit Map')


def draw_status(self, context):
    """Say why a stroke will be refused while the Steam tool is in hand."""
    tool = context.workspace.tools.from_space_view3d_mode('OBJECT', create=False)
    if tool is not None and tool.idname == SteamTool.bl_idname and edited(context):
        self.layout.label(text=_EDITED, icon='INFO')


_CLASSES = (SteamSettings, DESIGNBLENDER_OT_steam, DESIGNBLENDER_OT_clear_steam, DESIGNBLENDER_PT_steam)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_steam = PointerProperty(type=SteamSettings)
    bpy.utils.register_tool(SteamTool, separator=True)
    bpy.types.STATUSBAR_HT_header.prepend(draw_status)


def unregister():
    bpy.types.STATUSBAR_HT_header.remove(draw_status)
    bpy.utils.unregister_tool(SteamTool)
    del bpy.types.Scene.designblender_steam
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
