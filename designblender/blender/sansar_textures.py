# SPDX-License-Identifier: Apache-2.0
"""Read garment appearance without changing its Blender images or materials."""

import numpy as np

from ..core import editing, puckering, stitches
from ..core.document import piece_edges
from ..export import texture_bake
from . import colorway_look, fabric_look, fabric_maps, graphic_look, sansar_choices, sansar_details

SIZE_ITEMS = [(str(size), str(size), f"{size} × {size} pixels") for size in texture_bake.SIZES]


def matters(root, garment, colorway="CURRENT"):
    if root is None or garment is None:
        return False
    if any(item.enabled and item.pucker and item.pucker.strength for item in garment.seams):
        return True
    if garment.trims:
        owners = garment.edge_owners()
        if any(owners[span.edge][0].state != "off" for trim in garment.trims for span in trim.spans):
            return True
        # A cord can still show on the other side of a seam. Keep panel
        # drawing cheap by checking edges without building trim geometry.
        piping = {s.edge for trim in garment.trims if trim.kind == 'piping' for s in trim.spans}
        for seam in garment.seams:
            if seam.enabled and piping and (not seam.zipper or seam.zipper.closed):
                for source, target in ((seam.a, seam.b), (seam.b, seam.a)):
                    if (any(s.edge in piping for s in source)
                            and any(owners[s.edge][0].state != "off" for s in target)):
                        return True
    current = garment.current_colorway
    selected = current if colorway == 'CURRENT' else colorway
    looks = [look for look in garment.colorways if selected in ('ALL', look.id)]
    offsets = {}
    for stitch in garment.stitches:
        for span in stitch.spans:
            offsets[span.edge] = min(offsets.get(span.edge, np.inf), abs(stitch.offset))
    for piece in garment.pieces:
        if piece.state == "off":
            continue
        if piece.buttons or piece.buttonholes or any(sansar_choices.baked(root, x) for x in piece.hardware):
            return True
        if any(e.pucker and e.pucker.strength for e in piece_edges(piece)):
            return True
        # Test the outline's control box cheaply on redraw. Only the
        # actual bake needs to dash and clip individual rows of thread.
        if offsets:
            offset = min((offsets.get(e.id, np.inf) for e in piece_edges(piece)), default=np.inf)
            if np.isfinite(offset):
                controls = np.concatenate([editing.edge_curve(piece, e) for e in piece.outline])
                if offset <= np.linalg.norm(np.ptp(controls, axis=0)):
                    return True
        for look in looks:
            mat = colorway_look.material(root, piece.fabric or garment.default_fabric, look.id)
            if mat and not (fabric_look.node(mat, fabric_look.TEXTURE) and fabric_look.node(mat, fabric_look.SURFACE)):
                continue
            if any(fabric_maps.image(mat, key) for key in fabric_maps.SLOTS[:4]):
                return True
            for graphic in piece.graphics:
                item = graphic if look.id == current else look.graphics.get(graphic.id, graphic)
                if item.visible and graphic_look.image_for_graphic(root, item):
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


def read(root, garment, piece_ids, *, mesh=None, bounds=None):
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

    paths = puckering.bands(garment)
    for pid in piece_ids:
        piece = garment.piece(pid)
        fabric = fabrics[piece.fabric or garment.default_fabric]
        look = texture_bake.Look(fabric.color, puckers=paths.get(pid, []))
        if any(crop.limited for crop in puckering.crops(look.puckers)):
            warnings.append(f'{piece.name}: some puckering was too fine. Increase Width or reduce Density.')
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
            look.metallic = float(fabric_look.metallic(mat))
            socket = fabric_look.metallic_input(mat)
            if socket and socket.is_linked:
                message = f'{fabric.name}: Metallic is linked to other nodes; exported as 0. Unlink it to use the slider.'
                if message not in warnings:
                    warnings.append(message)
        if fabric_maps.different_back(mat):
            message = f'{fabric.name}: Sansar uses the front fabric on both sides.'
            if message not in warnings:
                warnings.append(message)
        if tex:
            for key in fabric_maps.SLOTS[:4]:
                image = fabric_maps.image(mat, key)
                if image:
                    pixels = image_pixels(image, False, f'{fabric.name} {key}')
                    field = {'texture': 'image', 'roughness': 'roughness_image'}.get(key, key)
                    setattr(look, field, pixels)
                    control = fabric_maps.strength(mat, key)
                    if control:
                        setattr(look, key + '_strength', control.default_value)
                elif fabric_maps.strength(mat, key):
                    warnings.append(f'{fabric.name}: the {key} image is missing.')
            tint = fabric_look.node(mat, fabric_look.TINT)
            if not tex.image and tint and tint.inputs[0].default_value > 0:
                message = f'{fabric.name}: the fabric image is missing; exported as the plain fabric color.'
                if message not in warnings:
                    warnings.append(message)
            try:
                look.mapping = fabric_look.mapping(mat)
            except ValueError:
                look.image = look.normal = look.roughness_image = look.opacity = None
                warnings.append(f'{fabric.name}: the fabric size is invalid; exported as the plain fabric color.')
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
    sansar_details.collect(root, garment, dict(zip(piece_ids, looks)), warnings, mesh, bounds=bounds)
    return looks, warnings, any(look.textured() for look in looks)
