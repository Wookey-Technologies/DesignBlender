# SPDX-License-Identifier: Apache-2.0
"""Saved starters keep editable shader trees in a small Blender library."""
from pathlib import Path

import bpy

from . import colorway_look, fabric_look, graphic_look, saved_files

META = '__colorway_library__'
ENDING = '.looks.blend'
TEMPORARY = '.tmp-starter-'


def save(root, path):
    banks = root.get(colorway_look.MATERIALS, {})
    if not banks and fabric_look.MATERIALS not in root:
        return None
    holder = bpy.data.objects.new('Colorway Looks', None)
    holder[colorway_look.MATERIALS] = {cid: dict(links.items()) for cid, links in banks.items()}
    current = root.get(colorway_look.CURRENT)
    if current:
        holder[colorway_look.MATERIALS][current] = {
            fid: fabric_look.material(root, fid) for fid in root.get(fabric_look.MATERIALS, {})}
    holder[graphic_look.IMAGES] = dict(root.get(graphic_look.IMAGES, {}).items())
    try:
        return saved_files.write_library(Path(path), {holder}, ENDING, TEMPORARY)
    finally:
        bpy.data.objects.remove(holder)


def install(root, garment, mapping, meta):
    path = meta.get(META) if meta else None
    if not path:
        return []
    if not Path(path).is_file():
        return ['saved colorway material library']
    with bpy.data.libraries.load(str(path), link=False) as (source, target):
        target.objects = source.objects[:1]
    holder = target.objects[0] if target.objects else None
    if holder is None:
        return ['saved colorway material library']
    try:
        if colorway_look.MATERIALS not in root:
            root[colorway_look.MATERIALS] = {}
        banks = root[colorway_look.MATERIALS]
        for cid, links in holder.get(colorway_look.MATERIALS, {}).items():
            dest = mapping.get(cid)
            if not dest:
                continue
            if dest not in banks:
                banks[dest] = {}
            for fid, mat in links.items():
                if fid in mapping and mat:
                    banks[dest][mapping[fid]] = mat
        if graphic_look.IMAGES not in root:
            root[graphic_look.IMAGES] = {}
        for key, image in holder.get(graphic_look.IMAGES, {}).items():
            if key in mapping and image:
                root[graphic_look.IMAGES][mapping[key]] = image
        root[fabric_look.MATERIALS] = dict(banks.get(garment.current_colorway, {}).items())
        root[colorway_look.CURRENT] = garment.current_colorway
        root[fabric_look._OWNER] = root
        return []
    finally:
        bpy.data.objects.remove(holder)
