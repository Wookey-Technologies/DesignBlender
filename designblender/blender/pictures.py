# SPDX-License-Identifier: Apache-2.0
"""Reference pictures to trace, kept on the garment's Empty and drawn behind the pattern.

They are not part of the garment document, so sizes, colorways, prints and
exports never see them.
"""

import bpy
import gpu
import numpy as np
from bpy.props import (
    BoolProperty, CollectionProperty, FloatProperty, FloatVectorProperty, IntProperty, PointerProperty, StringProperty,
)
from bpy.types import PropertyGroup
from gpu_extras.batch import batch_for_shader

from ..core import pictures
from . import state

_preview = None  # (root's session_uid, index, Placement) while a tool is dragging
_shader = None


def _changed(self, context):
    state.redraw(context)


def _get_width(self):
    low, high = pictures.box(placement(self))[[0, 1]]
    return float(np.hypot(*(high - low))) * 1000.0


def _set_width(self, value):
    now = placement(self)
    place(self, pictures.resized(now, value / _get_width(self), pictures.box(now).mean(axis=0)))


def _get_rotation(self):
    return self.rotation


def _set_rotation(self, value):
    now = placement(self)
    place(self, pictures.turned(now, value - self.rotation, pictures.box(now).mean(axis=0)))


class ReferencePicture(PropertyGroup):
    image: PointerProperty(name="Image", description="The picture to trace", type=bpy.types.Image, update=_changed)
    name: StringProperty(name="Name")
    visible: BoolProperty(name="Show", description="Show the picture", default=True, update=_changed)
    locked: BoolProperty(
        name="Lock", description="Keep the picture from being moved, resized or removed", update=_changed)
    opacity: FloatProperty(
        name="Opacity", description="How strongly the picture shows", min=0.0, max=1.0, default=0.6,
        subtype="FACTOR", update=_changed)
    position: FloatVectorProperty(size=2)
    rotation: FloatProperty()
    width: FloatProperty(default=1.0)
    warp: FloatVectorProperty(size=9, default=pictures.FLAT)
    shown_width: FloatProperty(
        name="Width (mm)", description="Width of the whole picture", min=1.0, soft_max=10000.0, precision=1,
        get=_get_width, set=_set_width, update=_changed)
    shown_rotation: FloatProperty(
        name="Rotation", description="Turn the picture about its middle", subtype="ANGLE",
        get=_get_rotation, set=_set_rotation, update=_changed)


def loaded(item):
    """Whether the picture has an image to show."""
    return item.image is not None and all(item.image.size)


def placement(item):
    size = item.image.size if loaded(item) else (1, 1)
    return pictures.Placement(tuple(item.position), item.rotation, item.width, size[1] / size[0], tuple(item.warp))


def place(item, value):
    item.position, item.rotation, item.width, item.warp = value.position, value.rotation, value.width, value.warp


def active(root):
    """The picture chosen in the panel, or None."""
    if root is None or not 0 <= root.designblender_active_picture < len(root.designblender_pictures):
        return None
    return root.designblender_pictures[root.designblender_active_picture]


def set_preview(root, index=None, value=None):
    """Show a picture somewhere else without saving that, or stop if `value` is None."""
    global _preview
    _preview = None if value is None else (root.session_uid, index, value)


def visible(root):
    """Index and Placement of each picture to draw, from back to front."""
    result = []
    for index, item in enumerate(root.designblender_pictures):
        if item.visible and loaded(item):
            shown = _preview[2] if _preview is not None and _preview[:2] == (root.session_uid, index) else placement(item)
            result.append((index, shown))
    return result


def bounds(root):
    """Lowest and highest corner of each visible picture."""
    outlines = [pictures.outline(shown) for _, shown in visible(root)]
    return [(outline.min(axis=0), outline.max(axis=0)) for outline in outlines]


def _program():
    global _shader
    if _shader is None:
        interface = gpu.types.GPUStageInterfaceInfo("reference_picture")
        interface.smooth("VEC3", "place")
        info = gpu.types.GPUShaderCreateInfo()
        info.push_constant("MAT4", "ModelViewProjectionMatrix")
        info.push_constant("FLOAT", "opacity")
        info.push_constant("BOOL", "premultiplied")
        info.sampler(0, "FLOAT_2D", "image")
        info.vertex_in(0, "VEC2", "pos")
        info.vertex_in(1, "VEC3", "seen")
        info.vertex_out(interface)
        info.fragment_out(0, "VEC4", "fragColor")
        info.vertex_source(
            "void main() { place = seen; gl_Position = ModelViewProjectionMatrix * vec4(pos, 0.0, 1.0); }")
        info.fragment_source("""
            void main() {
                // Dividing here, not at the corners, keeps a corrected photo straight.
                vec4 pixel = texture(image, place.xy / place.z);
                // Show transparent drawings on white paper, so black lines stay visible.
                vec3 rgb = max((premultiplied ? pixel.rgb : pixel.rgb * pixel.a) + 1.0 - pixel.a, vec3(0.0));
                rgb = mix(12.92 * rgb, 1.055 * pow(rgb, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), rgb));
                fragColor = vec4(rgb, opacity);
            }
        """)
        _shader = gpu.shader.create_from_info(info)
    return _shader


def draw(root, units):
    """Draw the visible pictures. Returns whether there were any."""
    shown = visible(root)
    for index, where in shown:
        item = root.designblender_pictures[index]
        corners = pictures.outline(where)
        seen = np.column_stack((corners, np.ones(len(corners)))) @ np.linalg.inv(pictures.matrix(where)).T
        program = _program()
        batch = batch_for_shader(program, "TRI_FAN", {
            "pos": (corners * units).astype(np.float32), "seen": seen.astype(np.float32)})
        gpu.state.blend_set("ALPHA")
        program.bind()
        program.uniform_float("ModelViewProjectionMatrix",
                              gpu.matrix.get_projection_matrix() @ gpu.matrix.get_model_view_matrix())
        program.uniform_float("opacity", item.opacity)
        program.uniform_bool("premultiplied", item.image.alpha_mode == "PREMUL")
        program.uniform_sampler("image", gpu.texture.from_image(item.image))
        batch.draw(program)
        gpu.state.blend_set("NONE")
    return bool(shown)


def register():
    bpy.utils.register_class(ReferencePicture)
    bpy.types.Object.designblender_pictures = CollectionProperty(type=ReferencePicture)
    bpy.types.Object.designblender_active_picture = IntProperty(name="Active Picture", update=_changed)


def unregister():
    global _shader
    _shader = None
    set_preview(None)
    del bpy.types.Object.designblender_pictures
    del bpy.types.Object.designblender_active_picture
    bpy.utils.unregister_class(ReferencePicture)
