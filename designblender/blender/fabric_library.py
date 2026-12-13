# SPDX-License-Identifier: Apache-2.0
"""Fabrics the user saves to use again in any file.

A saved fabric is a JSON file with its physical values and color, a .blend with
its material and images, and a small picture. Only the JSON is required.
"""

import hashlib
import json
from pathlib import Path
import tempfile

import bpy
import numpy as np

from ..core import document, fabrics
from . import fabric_look, fabric_maps, fabric_solid, fabric_swatch, graphic_look, saved_files

VALUES = ("density", "stretch_warp", "stretch_weft", "shear", "bend_warp", "bend_weft",
          "friction", "thickness", "buckling", "color")
_FORMAT = 2
_LOOK, _PICTURE, _TEMPORARY = ".fabric.blend", ".jpg", ".tmp-fabric-"
_LARGEST = 1024 * 1024
_DIGEST, _NAME = "designblender_saved_image", "designblender_saved_name"
_custom_folder = None  # optional override for tests
_list_cache = None  # both kept by saved_files.listing
_name_cache = {}


class FabricFileError(ValueError):
    """A saved fabric cannot be read or written."""


def folder(create=False):
    if _custom_folder is None:
        return saved_files.folder("fabrics", create)
    if create:
        Path(_custom_folder).mkdir(parents=True, exist_ok=True)
    return Path(_custom_folder)


def path_for(name, create=False):
    """Where a fabric of this name is saved."""
    display = saved_files.clean_name(name, "fabric", FabricFileError)
    return folder(create) / (saved_files.stem(display, "fabric") + ".json")


def saved():
    """[(name, path), ...] sorted by name. Cheap enough to call while drawing."""
    global _list_cache
    found, _list_cache = saved_files.listing(
        folder(), _list_cache, _name_cache,
        lambda path: saved_files.read_name(path, "fabric_name", _LARGEST))
    return found


def version():
    """Changes whenever a saved fabric is added, replaced, renamed or deleted."""
    saved()
    return _list_cache and _list_cache[:2]


def _read(path):
    try:
        if path.stat().st_size > _LARGEST:
            raise FabricFileError("Saved fabric file is too large")
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except FileNotFoundError as error:
        raise FabricFileError(f"Saved fabric '{path.stem}' is missing") from error
    except (OSError, ValueError) as error:
        raise FabricFileError(f"Could not read saved fabric: {error}") from error
    if not isinstance(data, dict) or type(data.get("format")) is not int:
        raise FabricFileError("File is not a saved DesignBlender fabric")
    if data["format"] > _FORMAT:
        raise FabricFileError("Saved fabric needs a newer DesignBlender")
    return data


def _beside(path, data, key, ending):
    """A file named in the JSON, only if it belongs to this fabric and exists."""
    name = data.get(key)
    if saved_files.owns(path, name, ending) and path.with_name(name).is_file():
        return path.with_name(name)
    return None


def picture(path):
    """The saved picture's path, or None."""
    try:
        return _beside(path, _read(path), "picture", _PICTURE)
    except FabricFileError:
        return None


def _previous_picture(path, data):
    """Reuse a picture only when the saved values and color still match."""
    try:
        old = _read(path)
        _, previous = _values(old)
    except FabricFileError:
        return None
    if all(previous[key] == data[key] for key in VALUES):
        return _beside(path, old, "picture", _PICTURE)
    return None


def values(path):
    """The name, physical values and color of a saved fabric, checked."""
    return _values(_read(Path(path)))


def _values(data):
    name = saved_files.clean_name(data.get("fabric_name"), "fabric", FabricFileError)
    try:
        if data["format"] < 2:
            data = dict(data, buckling=0.0, legacy_bend=None)
        wanted = {key: data[key] for key in VALUES}
        wanted["legacy_bend"] = data.get("legacy_bend")
        fabric = fabrics.add_saved_fabric(document.new_garment("Check"), name, wanted)
        if data["format"] < 2:
            fabric.use_mean_bend()
            wanted.update(bend_warp=fabric.bend_warp, bend_weft=fabric.bend_weft,
                          legacy_bend=fabric.legacy_bend)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise FabricFileError(f"Saved fabric '{name}' is damaged: {error}") from error
    return name, wanted


# --- Saving -------------------------------------------------------------------


def save(root, garment, fabric, name, replace=False):
    """Save a fabric under `name`. Returns (path, warnings)."""
    display = saved_files.clean_name(name, "fabric", FabricFileError)
    try:
        path = path_for(display, create=True)
    except OSError as error:
        raise FabricFileError(f"Could not open My Fabrics: {error}") from error
    if path.exists() and not replace:
        raise FileExistsError(f"A fabric named '{display}' is already saved")
    data = {"fabric_name": display, "format": _FORMAT}
    data.update((key, getattr(fabric, key)) for key in VALUES)
    if pair := fabric.original_bend():
        data["legacy_bend"] = pair
    data["color"] = list(fabric.color)
    made, warnings = [], []
    try:
        material = _portable_material(root, garment, fabric, made, warnings)
        data["material"] = material.name
        data["look"] = saved_files.write_library(path, {material}, _LOOK, _TEMPORARY)
        try:
            data["picture"] = _save_picture(fabric, material, path)
        except (RuntimeError, OSError, ValueError) as error:
            previous = _previous_picture(path, data) if replace else None
            if previous:
                data["picture"] = previous.name
                warnings.append(f"kept the previous picture: {error}")
            else:
                warnings.append(f"no picture was made: {error}")
        saved_files.write_json(path, data, _TEMPORARY)
        saved_files.remove_companions(path, _LOOK, keep=data["look"])
        saved_files.remove_companions(path, _PICTURE, keep=data.get("picture"))
    except (OSError, RuntimeError) as error:
        raise FabricFileError(f"Could not save fabric: {error}") from error
    finally:
        bpy.data.batch_remove(made)
    return path, warnings


def _save_picture(fabric, material, path):
    temporary = path.with_name(_TEMPORARY + path.stem + _PICTURE)
    try:
        fabric_swatch.render(fabric, material, temporary)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()[:16]
        target = path.with_name(f"{path.stem}.{digest}{_PICTURE}")
        temporary.replace(target)
        return target.name
    finally:
        temporary.unlink(missing_ok=True)


def _portable_material(root, garment, fabric, made, warnings):
    """A copy of the fabric's material that holds its own images."""
    current = fabric_look.material(root, fabric.id)
    copy = current.copy() if current else fabric_look._new(fabric)
    made.append(copy)
    from . import pucker_look
    pucker_look.remove(copy)
    fabric_solid.discard(copy)
    graphic_look.refresh(root, garment, copy, set(), [])  # artwork belongs to the garment
    if copy.use_nodes:
        _pack(copy.node_tree, {}, made, warnings)
    return copy


def _pack(tree, copies, made, warnings):
    for node in tree.nodes:
        if node.type == "GROUP" and node.node_tree:
            group = node.node_tree
            if group not in copies:
                copies[group] = group.copy()
                made.append(copies[group])
                _pack(copies[group], copies, made, warnings)
            node.node_tree = copies[group]
        elif getattr(node, "image", None):
            image = node.image
            if image not in copies:
                copies[image] = _packed(image, warnings)
                made.append(copies[image])
            node.image = copies[image]


def packed_copy(image):
    """Image.copy alone loses edits that are still in the pixel buffers."""
    if image.source == "TILED" and image.is_dirty:
        copy = _painted_tiles(image)
    elif image.source == "GENERATED" or image.is_dirty:
        copy = bpy.data.images.new(image.name, *image.size, alpha=True, float_buffer=image.is_float)
        copy.colorspace_settings.name = image.colorspace_settings.name
        copy.alpha_mode = image.alpha_mode
        pixels = np.empty(len(image.pixels), np.float32)
        image.pixels.foreach_get(pixels)
        copy.pixels.foreach_set(pixels)
    else:
        copy = image.copy()
    if not copy.packed_file:
        try:
            copy.pack()
        except RuntimeError:
            pass
    return copy


def _packed(image, warnings):
    """A copy with its pixels inside, so the saved fabric needs no other file."""
    copy = packed_copy(image)
    copy[_NAME] = image.name
    if copy.packed_file:
        copy[_DIGEST] = _image_digest(copy)
    else:
        warnings.append(f"image '{image.name}' is missing")
    return copy


def _painted_tiles(image):
    """Save all current tile buffers without changing the user's image."""
    filepath, file_format = image.filepath_raw, image.file_format
    try:
        with tempfile.TemporaryDirectory() as directory:
            extension = "exr" if image.is_float else "png"
            image.file_format = "OPEN_EXR" if image.is_float else "PNG"
            path = Path(directory) / f"fabric.<UDIM>.{extension}"
            with bpy.context.temp_override(edit_image=image):
                bpy.ops.image.save_as(filepath=str(path), copy=True)
            first = next(iter(image.tiles)).number
            copy = bpy.data.images.load(str(path).replace("<UDIM>", str(first)))
            copy.source, copy.filepath = "TILED", str(path)
            for tile in image.tiles:
                if copy.tiles.get(tile.number) is None:
                    copy.tiles.new(tile.number)
            copy.reload()
            copy.colorspace_settings.name = image.colorspace_settings.name
            copy.alpha_mode = image.alpha_mode
            copy.pack()
            return copy
    finally:
        image.filepath_raw, image.file_format = filepath, file_format


def _image_digest(image):
    """Identify the complete packed image, including every tile and its layout."""
    structure = (image.source, tuple(image.size), image.channels, image.is_float,
                 image.use_multiview, image.views_format,
                 [(tile.number, tuple(tile.size), tile.channels) for tile in image.tiles])
    digest = hashlib.sha256(json.dumps(structure).encode())
    for packed in sorted(image.packed_files, key=lambda item: (item.tile_number, item.view)):
        payload = packed.packed_file.data
        digest.update(f"{packed.tile_number}:{packed.view}:{len(payload)}:".encode())
        digest.update(payload)
    return digest.hexdigest()


# --- Loading ------------------------------------------------------------------


def load(path):
    """Read a saved fabric. Returns (name, values, material or None, warnings).

    Damaged looks and missing images leave warnings, never an unusable fabric.
    """
    path = Path(path)
    data = _read(path)
    name, wanted = _values(data)
    look = _beside(path, data, "look", _LOOK)
    material = None
    if look:
        try:
            with bpy.data.libraries.load(str(look), link=False) as (source, target):
                wanted_material = data.get("material")
                if wanted_material in source.materials:
                    target.materials = [wanted_material]
                elif wanted_material is None and len(source.materials) == 1:
                    target.materials = source.materials
            material = target.materials[0] if target.materials else None
        except (OSError, RuntimeError):
            pass
    if material is None:
        return name, wanted, None, ["its material is missing, so only its color was used"]
    material.name = name
    material.use_fake_user = False
    return name, wanted, material, _settle_images(material)


def _settle_images(material):
    warnings = []
    if not material.use_nodes:
        return warnings
    for image in graphic_look._images(material.node_tree):
        image.use_fake_user = False
        image.name = image.get(_NAME, image.name)
        if image.packed_file:
            _reuse(image)
        elif image.source == "FILE" and not Path(bpy.path.abspath(image.filepath)).is_file():
            warnings.append(f"image '{image.name}' is missing")
            if fabric_look.node(material, fabric_look.TINT):
                for slot in fabric_maps.slots(material):
                    if fabric_maps.image(material, slot) == image:
                        fabric_maps.set_image(material, slot, None)
    return warnings


def _reuse(image):
    """Loading a fabric twice should not store its images twice."""
    digest = _image_digest(image)
    image[_DIGEST] = digest
    for other in bpy.data.images:
        if (digest and other != image and other.get(_DIGEST) == digest and other.library is None
                and other.packed_file and not other.is_dirty
                and other.colorspace_settings.name == image.colorspace_settings.name
                and other.alpha_mode == image.alpha_mode
                and _image_digest(other) == digest):
            image.user_remap(other)
            bpy.data.images.remove(image)
            return


# --- Renaming and deleting ----------------------------------------------------


def rename(path, name):
    """Save the fabric under another name and return its new path."""
    path = Path(path)
    data = _read(path)
    display = saved_files.clean_name(name, "fabric", FabricFileError)
    target = path_for(display)
    if target == path:
        return path
    if target.exists():
        raise FabricFileError(f"A fabric named '{display}' is already saved")
    data["fabric_name"] = display
    try:
        for key, ending in (("look", _LOOK), ("picture", _PICTURE)):
            companion = _beside(path, data, key, ending)
            if companion is None:
                data.pop(key, None)
                continue
            data[key] = target.stem + companion.name[len(path.stem):]
            target.with_name(data[key]).write_bytes(companion.read_bytes())
        saved_files.write_json(target, data, _TEMPORARY)
        delete(path)
    except OSError as error:
        raise FabricFileError(f"Could not rename fabric: {error}") from error
    return target


def delete(path):
    path = Path(path)
    try:
        path.unlink()
        for ending in (_LOOK, _PICTURE):
            saved_files.remove_companions(path, ending)
    except FileNotFoundError as error:
        raise FabricFileError(f"Saved fabric '{path.stem}' was not found") from error
    except OSError as error:
        raise FabricFileError(f"Could not delete fabric: {error}") from error
