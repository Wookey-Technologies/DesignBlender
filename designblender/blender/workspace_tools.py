# SPDX-License-Identifier: Apache-2.0
"""An explicit two-view workspace, leaving the user's layout alone."""

from functools import partial

import bpy
from bpy.app.handlers import persistent
from bpy.types import Operator
from mathutils import Vector

from . import pattern_editor, shape_object, state

_WORKSPACE = "designblender_workspace"
_pending = []


def _later(callback):
    def run():
        _pending.remove(run)
        callback()
    _pending.append(run)
    bpy.app.timers.register(run, first_interval=.1)


def _fit_view(window, workspace, view, corners):
    if window.workspace != workspace:
        return
    region = next(r for r in view.regions if r.type == "WINDOW")
    space = view.spaces.active
    rv3d = space.region_3d
    rv3d.update()
    left, bottom, right, top = pattern_editor._clear_rect(view, region, 36)
    cx, cy = (left + right) / region.width - 1, (bottom + top) / region.height - 1
    hx, hy = (right - left) / region.width, (top - bottom) / region.height
    center = rv3d.view_location.copy()
    rotation = rv3d.view_rotation
    local = [rotation.inverted() @ (p - center) for p in corners]
    fx, fy = rv3d.window_matrix[0][0], rv3d.window_matrix[1][1]
    if rv3d.view_perspective == "ORTHO":
        fx *= rv3d.view_distance
        fy *= rv3d.view_distance
        distance = max(max(abs(fx * p.x) / hx, abs(fy * p.y) / hy) for p in local)
    else:
        # Fit each corner at its own depth, including the pan past the sidebar.
        distance = max(p.z + max(abs(fx * p.x + cx * p.z) / hx,
                                 abs(fy * p.y + cy * p.z) / hy) for p in local)
    rv3d.view_distance = distance * 1.01
    rv3d.view_location = center + rotation @ Vector((-cx * rv3d.view_distance / fx,
                                                    -cy * rv3d.view_distance / fy, 0))
    depths = [rv3d.view_distance - p.z for p in local]
    if rv3d.view_perspective != "ORTHO":
        space.clip_start = min(depths) * .5
    space.clip_end = max(abs(d) for d in depths) * 2
    rv3d.update()


def _frame_views(window, workspace, pattern, view):
    if window.workspace != workspace:
        return
    for area, category in ((pattern, "Pattern"), (view, "DesignBlender")):
        sidebar = next(r for r in area.regions if r.type == "UI")
        sidebar.active_panel_category = category
    region = next(r for r in pattern.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=pattern, region=region):
        bpy.ops.wm.tool_set_by_id(name="designblender.edit_piece_tool")
        if state.garment(bpy.context) is not None:
            bpy.ops.designblender.frame_pattern(everything=True)
        root = state.root(bpy.context)
    cloth = shape_object.find(root) if root else None
    body = window.scene.designblender.body
    corners = [obj.matrix_world @ Vector(p) for obj in (cloth, body) if obj for p in obj.bound_box]
    if corners:
        low = Vector(tuple(min(p[i] for p in corners) for i in range(3)))
        high = Vector(tuple(max(p[i] for p in corners) for i in range(3)))
        rv3d = view.spaces.active.region_3d
        if rv3d.view_perspective == "CAMERA":
            rv3d.view_perspective = "PERSP"
        rv3d.view_location = (low + high) * .5
        rv3d.view_distance = (high - low).length * 1.8
        _later(partial(_fit_view, window, workspace, view, corners))
    state.redraw(bpy.context)


def _build_views(window, workspace):
    if window.workspace != workspace or workspace.get(_WORKSPACE) is True:
        return
    screen = window.screen
    # Only the duplicate is simplified; the source retains all of its editors.
    while len(screen.areas) > 1:
        other = min(screen.areas, key=lambda a: a.width * a.height)
        with bpy.context.temp_override(window=window, area=other):
            if bpy.ops.screen.area_close() != {"FINISHED"}:
                break
    area = max(screen.areas, key=lambda a: a.width * a.height)
    area.type = "VIEW_3D"
    before = set(screen.areas)
    with bpy.context.temp_override(window=window, area=area):
        bpy.ops.screen.area_split(direction="VERTICAL", factor=.5)
    other = next(a for a in screen.areas if a not in before)
    pattern, view = sorted((area, other), key=lambda a: a.x)
    pattern.ui_type = pattern_editor.TREE_TYPE
    for target in (pattern, view):
        with bpy.context.temp_override(window=window, area=target):
            target.spaces.active.show_region_toolbar = True
            target.spaces.active.show_region_ui = True
    workspace[_WORKSPACE] = True
    _later(partial(_frame_views, window, workspace, pattern, view))


class DESIGNBLENDER_OT_open_garment_workspace(Operator):
    """Open a separate Pattern Editor and 3D View; return using the workspace tabs"""

    bl_idname = "designblender.open_garment_workspace"
    bl_label = "Open Garment Workspace"

    @classmethod
    def poll(cls, context):
        return context.window is not None and context.area is not None

    def execute(self, context):
        workspace = next((w for w in bpy.data.workspaces if w.get(_WORKSPACE)), None)
        if workspace is not None:
            context.window.workspace = workspace
            if workspace.get(_WORKSPACE) == "pending":
                _later(partial(_build_views, context.window, workspace))
            return {"FINISHED"}
        before = set(bpy.data.workspaces)
        bpy.ops.workspace.duplicate()
        workspace = next(w for w in bpy.data.workspaces if w not in before)
        workspace.name = "Garment"
        workspace[_WORKSPACE] = "pending"
        _later(partial(_build_views, context.window, workspace))
        return {"FINISHED"}


@persistent
def _cancel_pending(*_):
    while _pending:
        callback = _pending.pop()
        if bpy.app.timers.is_registered(callback):
            bpy.app.timers.unregister(callback)


def paired_views(context):
    """3D views in this window; other windows keep their own shading."""
    return [area for area in context.window.screen.areas if area.type == 'VIEW_3D'] if context.window else []


def draw_material_preview(layout, context):
    views = paired_views(context)
    if not views:
        return
    if any(area.spaces.active.shading.type in {'SOLID', 'WIREFRAME'} for area in views):
        layout.label(text='See artwork in Material Preview', icon='INFO')
        layout.operator('designblender.preview_materials', icon='SHADING_TEXTURE')
    layout.operator('designblender.frame_garment', icon='VIEWZOOM')


def _frame_object(context, viewport):
    from . import finished_mesh, game_asset
    root = state.root(context)
    if root is None:
        return None
    return next((obj for obj in (shape_object.find(root), finished_mesh.find(root), *game_asset.levels(root))
                 if obj is not None and obj.visible_get(view_layer=context.view_layer,
                                                        viewport=viewport)), None)


class DESIGNBLENDER_OT_preview_materials(Operator):
    """Show fabric prints and graphics in this window's 3D views"""
    bl_idname = 'designblender.preview_materials'
    bl_label = 'Preview Materials'

    @classmethod
    def poll(cls, context):
        return bool(paired_views(context))

    def execute(self, context):
        for area in paired_views(context):
            if area.spaces.active.shading.type in {'SOLID', 'WIREFRAME'}:
                area.spaces.active.shading.type = 'MATERIAL'
        return {'FINISHED'}


class DESIGNBLENDER_OT_frame_garment(Operator):
    """Fit the garment in the paired 3D views, keeping the current selection"""
    bl_idname = 'designblender.frame_garment'
    bl_label = 'Frame Garment'

    @classmethod
    def poll(cls, context):
        return (context.mode == 'OBJECT' and any(
            _frame_object(context, area.spaces.active) is not None for area in paired_views(context)))

    def execute(self, context):
        selected, active = list(context.selected_objects), context.view_layer.objects.active
        try:
            for item in selected:
                item.select_set(False)
            for area in paired_views(context):
                obj = _frame_object(context, area.spaces.active)
                if obj is None:
                    continue
                region = next(r for r in area.regions if r.type == 'WINDOW')
                locked = obj.hide_select
                try:
                    obj.hide_select = False
                    obj.select_set(True)
                    context.view_layer.objects.active = obj
                    with context.temp_override(area=area, region=region):
                        bpy.ops.view3d.view_selected(use_all_regions=False)
                finally:
                    obj.select_set(False)
                    obj.hide_select = locked
        finally:
            for item in selected:
                item.select_set(True)
            context.view_layer.objects.active = active
        return {'FINISHED'}


_CLASSES = (DESIGNBLENDER_OT_open_garment_workspace, DESIGNBLENDER_OT_preview_materials, DESIGNBLENDER_OT_frame_garment)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_pre.append(_cancel_pending)


def unregister():
    _cancel_pending()
    bpy.app.handlers.load_pre.remove(_cancel_pending)
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
