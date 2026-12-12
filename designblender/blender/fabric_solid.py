# SPDX-License-Identifier: Apache-2.0
"""Workbench reads just the active image and UV layer. Give it a front swatch."""

import hashlib

import bpy
from bpy.app.handlers import persistent
import numpy as np

from ..export import texture_bake
from . import fabric_look, fabric_maps, sansar_textures, shape_object, state

_UV = 'designblender_solid_print'
_NODE = 'Fabric Solid Preview'
_PREVIEW = 'designblender_solid_preview'


@persistent
def paint_source(*_):
    """Workbench and Texture Paint both start with the active image node."""
    obj = getattr(bpy.context, 'object', None)
    if not obj or obj.mode != 'TEXTURE_PAINT':
        return
    for slot in obj.material_slots:
        mat = slot.material
        preview = fabric_look.node(mat, _NODE)
        if not preview or not mat.texture_paint_images:
            continue
        images = list(mat.texture_paint_images)
        if mat.paint_active_slot < len(images) and images[mat.paint_active_slot] == preview.image:
            for key in ('texture', 'opacity'):
                source = fabric_maps.image(mat, key)
                if source and source in images:
                    mat.paint_active_slot = images.index(source)
                    break


def discard(mat):
    node = fabric_look.node(mat, _NODE)
    if node:
        image = node.image
        mat.node_tree.nodes.remove(node)
        if image and not image.users and image.get(_PREVIEW):
            # Keep artwork even if the user painted and repacked the swatch itself.
            if (not image.is_dirty and image.packed_file
                    and image[_PREVIEW] == hashlib.sha256(image.packed_file.data).hexdigest()):
                bpy.data.images.remove(image)
            else:
                del image[_PREVIEW]
                image.use_fake_user = True
                if image.is_dirty:
                    image.pack()


def _swatch(mat):
    color = fabric_maps.image(mat, 'texture')
    opacity = fabric_maps.image(mat, 'opacity')
    control = fabric_maps.strength(mat, 'opacity')
    strength = control.default_value
    tint = tuple(fabric_look.node(mat, fabric_look.TINT).inputs[1].default_value[:3])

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
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    image.pack()
    image[_PREVIEW] = hashlib.sha256(image.packed_file.data).hexdigest()
    nodes = mat.node_tree.nodes
    node = nodes.new('ShaderNodeTexImage')
    node.name, node.image, node.location = _NODE, image, (-850, 420)
    nodes.active = node


def remove_uv(mesh):
    layer = mesh.uv_layers.get(_UV)
    if layer:
        if mesh.uv_layers.active == layer:
            mesh.uv_layers.active = mesh.uv_layers['Pattern']
        mesh.uv_layers.remove(layer)


def _full(mesh):
    return _UV not in mesh.uv_layers and len(mesh.uv_layers) >= 8


def _update(obj, force, done):
    mesh = obj.data
    layer = mesh.uv_layers.get(_UV)
    if not mesh.uv_layers.get('Pattern') or _full(mesh):
        return
    if not force and layer is None and not any(fabric_look.node(s.material, _NODE) for s in obj.material_slots):
        return
    masks = {}
    for index, slot in enumerate(obj.material_slots):
        mat = slot.material
        if not mat or not fabric_look.editable(mat):
            continue
        if mat not in done:
            # Only the preview button resamples and packs pixels. Placement
            # still follows the garment on every edit, undo and file load.
            opacity = fabric_maps.image(mat, 'opacity')
            if not opacity or not fabric_maps.strength(mat, 'opacity') or not all(opacity.size):
                discard(mat)
            elif force:
                _swatch(mat)
            done.add(mat)
        if fabric_look.node(mat, _NODE):
            masks[index] = fabric_look.mapping(mat)
    if not masks:
        remove_uv(mesh)
        return
    if layer is None:
        layer = mesh.uv_layers.new(name=_UV)
        if layer is None:
            return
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
    objects = [obj for obj in (shape_object.find(root), finished_mesh.find(root)) if obj and obj.mode != 'EDIT']
    if force:
        for obj in objects:
            if _full(obj.data):
                raise ValueError(f'{obj.name} needs a free UV map for Solid preview')
        fabric_look.make_local(root)
    done = set()
    for obj in objects:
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
