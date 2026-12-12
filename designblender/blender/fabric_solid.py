# SPDX-License-Identifier: Apache-2.0
"""Workbench reads just the active image and UV layer. Give it a front swatch."""

import bpy
import numpy as np

from ..export import texture_bake
from . import fabric_look, fabric_maps, sansar_textures, shape_object, state

_UV = 'designblender_solid_print'
_NODE = 'Fabric Solid Preview'
_PREVIEW = 'designblender_solid_preview'


def discard(mat):
    node = fabric_look.node(mat, _NODE)
    if node:
        image = node.image
        mat.node_tree.nodes.remove(node)
        if image and not image.users and image.get(_PREVIEW):
            bpy.data.images.remove(image)


def _swatch(mat, force):
    color = fabric_maps.image(mat, 'texture')
    opacity = fabric_maps.image(mat, 'opacity')
    control = fabric_maps.strength(mat, 'opacity')
    if not opacity or not control or not all(opacity.size):
        discard(mat)
        return
    strength = control.default_value
    tint = tuple(fabric_look.node(mat, fabric_look.TINT).inputs[1].default_value[:3])
    stamp = str((color and color.session_uid, opacity.session_uid, strength, tint))
    node = fabric_look.node(mat, _NODE)
    if not force and node and node.image and node.image.get(_PREVIEW) == stamp:
        return

    w, h = opacity.size
    scale = min(1., 1024 / max(w, h))
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    pixels = np.empty((h, w, 4), np.float32)
    pixels[..., :3] = tint
    # Sample one repeat. Keep the position and rotation on the mesh.
    step = np.diag([1 / w, 1 / h])
    for channel, image in (('color', color), ('opacity', opacity)):
        if not image or not all(image.size):
            continue
        source = sansar_textures.read_image(image)
        for y in range(0, h, 64):
            rows = pixels[y:y+64]
            uv = np.indices((len(rows), w)).reshape(2, -1)[::-1].T
            uv = (uv + (0.5, y + 0.5)) / (w, h)
            values = source.sample(uv, step, True).reshape(rows.shape)
            if channel == 'color':
                rows[..., :3] *= values[..., :3]
            else:
                rows[..., 3] = 1 + (values[..., 0] - 1) * strength >= .5
    pixels[..., :3] = texture_bake.to_srgb(pixels[..., :3])
    discard(mat)
    image = bpy.data.images.new(mat.name + ' Solid', w, h, alpha=True)
    image[_PREVIEW] = stamp
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    image.pack()
    nodes = mat.node_tree.nodes
    node = nodes.new('ShaderNodeTexImage')
    node.name, node.image, node.location = _NODE, image, (-850, 420)
    nodes.active = node


def _update(obj, force, done):
    if not obj or obj.mode == 'EDIT':
        return
    mesh = obj.data
    layer = mesh.uv_layers.get(_UV)
    if not mesh.uv_layers.get('Pattern'):
        return
    if not force and layer is None and not any(fabric_look.node(m, _NODE) for m in mesh.materials):
        return
    masks = {}
    for index, slot in enumerate(obj.material_slots):
        mat = slot.material
        if not fabric_look.node(mat, fabric_look.MAPPING):
            continue
        if mat not in done:
            try:
                _swatch(mat, force)
            except (ValueError, RuntimeError):
                if force:
                    raise
                discard(mat)
            done.add(mat)
        if fabric_look.node(mat, _NODE):
            masks[index] = fabric_look.mapping(mat)
    if not masks:
        if layer:
            if mesh.uv_layers.active == layer:
                mesh.uv_layers.active = mesh.uv_layers['Pattern']
            mesh.uv_layers.remove(layer)
        return
    if layer is None:
        layer = mesh.uv_layers.new(name=_UV)
        force = True
    uv = np.empty((len(mesh.loops), 2), np.float32)
    mesh.uv_layers['Pattern'].uv.foreach_get('vector', uv.ravel())
    indices = np.empty(len(mesh.polygons), np.int32)
    sizes = np.empty_like(indices)
    mesh.polygons.foreach_get('material_index', indices)
    mesh.polygons.foreach_get('loop_total', sizes)
    materials = np.repeat(indices, sizes)
    for index, matrix in masks.items():
        own = materials == index
        uv[own] = uv[own] @ matrix[:2, :2].T + matrix[:2, 2]
    before = np.empty_like(uv)
    layer.uv.foreach_get('vector', before.ravel())
    if not np.array_equal(uv, before):
        layer.uv.foreach_set('vector', uv.ravel())
    if force:
        mesh.uv_layers.active = layer


def refresh(root, force=False):
    from . import finished_mesh
    done = set()
    for obj in (shape_object.find(root), finished_mesh.find(root)):
        _update(obj, force, done)


class DESIGNBLENDER_OT_solid_cutouts(bpy.types.Operator):
    """Refresh the front print and cutouts in Solid texture mode. Use Material Preview for both sides"""
    bl_idname = 'designblender.solid_cutouts'
    bl_label = 'Preview Cutouts in Solid'
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        root = state.root(context)
        return root is not None and shape_object.find(root) is not None and context.mode == 'OBJECT'

    def execute(self, context):
        from . import workspace_tools
        root = state.root(context)
        fabric_look.make_local(root)
        try:
            refresh(root, True)
        except (ValueError, RuntimeError) as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        for area in workspace_tools.paired_views(context):
            shading = area.spaces.active.shading
            shading.type, shading.color_type = 'SOLID', 'TEXTURE'
        state.redraw(context)
        return {'FINISHED'}
