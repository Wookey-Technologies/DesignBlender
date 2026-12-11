# SPDX-License-Identifier: Apache-2.0
"""Read garment appearance without changing its Blender images or materials."""

from mathutils import Euler
import numpy as np

from ..core import stitches
from ..export import texture_bake
from . import colorway_look, fabric_look, graphic_look

SIZE_ITEMS = [(str(size), str(size), f"{size} × {size} pixels") for size in texture_bake.SIZES]


def matters(root, garment):
    if root is None or garment is None:
        return False
    for piece in garment.pieces:
        if piece.state == "off":
            continue
        if len(stitches.segments(garment, piece.id).positions):
            return True
        mat = colorway_look.material(root, piece.fabric or garment.default_fabric, garment.current_colorway)
        tex = fabric_look.node(mat, fabric_look.TEXTURE)
        if mat is not None and (tex is None or fabric_look.node(mat, fabric_look.SURFACE) is None):
            continue
        if (tex and tex.image) or any(graphic_look.image_for_graphic(root, g) for g in piece.graphics if g.visible):
            return True
    return False


def read_image(image, artwork=False):
    """Image.pixels exposes stored channel values, before texture color conversion."""
    w, h = image.size
    if not w or not h or len(image.pixels) != w * h * 4:
        raise ValueError("image is unavailable")
    pixels = np.empty((h, w, 4), np.float32)
    image.pixels.foreach_get(pixels.ravel())
    if not np.isfinite(pixels).all():
        raise ValueError("image contains invalid colors")
    space = image.colorspace_settings.name
    data = image.colorspace_settings.is_data
    if image.alpha_mode == 'PREMUL':
        pixels[..., :3] /= np.maximum(pixels[..., 3:4], 1e-8)
    # Float buffers are already linear, including ones labelled sRGB.
    if space == 'sRGB' and not image.is_float:
        pixels[..., :3] = texture_bake.to_linear(pixels[..., :3])
    elif not data and space not in {'sRGB', 'Linear Rec.709'}:
        raise ValueError(f"image uses {space}")
    if image.alpha_mode == 'NONE':
        pixels[..., 3] = 1
    pixels[..., 3] = pixels[..., 3].clip(0, 1)
    return texture_bake.Image(pixels, artwork)


def _mapping(mat):
    node = fabric_look.node(mat, fabric_look.MAPPING)
    if node is None:
        return np.diag([10, 10, 1])
    scale = np.array(node.inputs['Scale'].default_value)
    rotation = Euler(node.inputs['Rotation'].default_value).to_matrix()
    matrix = np.eye(3)
    matrix[:2, :2] = (np.array(rotation) @ np.diag(scale))[:2, :2]
    matrix[:2, 2] = node.inputs['Location'].default_value[:2]
    if not np.isfinite(matrix).all():
        raise ValueError("fabric size is invalid")
    return matrix


def read(root, garment, piece_ids):
    """Return looks, warnings and whether any decoration needs baking."""
    fabrics = {f.id: f for f in garment.fabrics}
    cache, warnings, looks = {}, [], []

    def image_pixels(image, artwork, label):
        key = (image, artwork)
        if key not in cache:
            try:
                cache[key] = read_image(image, artwork)
            except (ValueError, RuntimeError):
                cache[key] = None
                warnings.append(f'{label}: the image could not be read; exported without that image.')
        return cache[key]

    for pid in piece_ids:
        piece = garment.piece(pid)
        fabric = fabrics[piece.fabric or garment.default_fabric]
        look = texture_bake.Look(fabric.color)
        look.thread = stitches.segments(garment, pid)
        looks.append(look)
        mat = colorway_look.material(root, fabric.id, garment.current_colorway)
        surface = fabric_look.node(mat, fabric_look.SURFACE)
        tex = fabric_look.node(mat, fabric_look.TEXTURE)
        if mat is not None and (surface is None or tex is None):
            message = f'{fabric.name}: the custom material was exported as the plain fabric color.'
            if message not in warnings:
                warnings.append(message)
            continue
        if surface:
            look.roughness = float(surface.inputs['Roughness'].default_value)
        if tex and tex.image:
            look.image = image_pixels(tex.image, False, fabric.name)
            try:
                look.mapping = _mapping(mat)
            except ValueError:
                look.image = None
                warnings.append(f'{fabric.name}: the fabric size is invalid; exported as the plain fabric color.')
        elif tex:
            tint = fabric_look.node(mat, fabric_look.TINT)
            if tint and tint.inputs[0].default_value > 0:
                message = f'{fabric.name}: the fabric image is missing; exported as the plain fabric color.'
                if message not in warnings:
                    warnings.append(message)
        for graphic in piece.graphics:
            if not graphic.visible:
                continue
            image = graphic_look.image_for_graphic(root, graphic)
            if image is None:
                warnings.append(f'{piece.name} — {graphic.name}: the graphic image is missing; exported without it.')
                continue
            pixels = image_pixels(image, True, f'{piece.name} — {graphic.name}')
            if pixels is not None:
                look.graphics.append((graphic, pixels))
    return looks, warnings, any(look.image is not None or look.graphics or len(look.thread.positions) for look in looks)
