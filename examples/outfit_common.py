# SPDX-License-Identifier: Apache-2.0
"""Scene helpers for the headless outfit examples."""

import math
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

from designblender.core import sewing
from designblender.core.document import Placement, Span


def require(reply):
    for message in reply['warnings']:
        print(message, flush=True)
    if not reply['ok']:
        raise RuntimeError("\n".join(p["message"] for p in reply["problems"]))
    return reply['result']


def current():
    return bpy.context.scene.designblender.garment


def mannequin_frame():
    return bpy.context.scene.designblender.body.matrix_world.copy()


def fitted_frame(starter_tools, torso_length, base):
    """Move and scale a whole outfit from its sample torso to the fitted one."""
    context = bpy.context
    guides, front, _, rigid = starter_tools._try_human_guides(context, "shirt")
    if not guides:
        raise ValueError("Choose a body or use placement='cursor'")
    torso = next(g for g in guides if g.name == "Torso")
    scale = round(torso.length / torso_length, 6)
    turn = Matrix.Rotation(math.pi, 4, 'Z') if front > 0 else Matrix.Identity(4)
    frame = Matrix.Translation(Vector(torso.location) - turn @ base * scale) @ turn
    if rigid:
        frame = Matrix.Translation(rigid[0]) @ Matrix(rigid[1]).to_4x4() @ frame
    # Keep the exact object transform when it matches the fitted one.
    if context.scene.designblender.body:
        local = mannequin_frame().normalized()
        if np.allclose(frame, local, rtol=0, atol=1e-6):
            frame = local
    return frame, scale


def facing():
    front = mannequin_frame().to_quaternion() @ Vector((0, -1, 0))
    # Keep named axes only within the precision of Blender's rotation.
    if abs(front.y) < 5e-7 and abs(front.x) > .999999:
        return "+X" if front.x > 0 else "-X"
    if abs(front.x) < 5e-7 and abs(front.y) > .999999:
        return "+Y" if front.y > 0 else "-Y"
    return (front.x, front.y)


def save_scene(path):
    def replace_path(owner, key, value):
        # Blender saves the whole field, even bytes past the new path.
        previous = getattr(owner, key)
        size = len(previous if isinstance(previous, bytes) else previous.encode())
        setattr(owner, key, value[:1] * size)
        setattr(owner, key, value)

    scene = bpy.context.scene
    replace_path(scene.render, "filepath", "//renders/")
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == 'FILE_BROWSER' and space.params:
                    replace_path(space.params, "directory", b'//')
    # The appended mannequin also remembers the library it came from.
    for item in bpy.data.user_map():
        if item.library_weak_reference:
            replace_path(item.library_weak_reference, "filepath", "//mannequins.blend")
    # Packed files keep a separate copy of the original image path.
    bpy.ops.file.pack_all()
    for image in bpy.data.images:
        if image.filepath and image.packed_file:
            replace_path(image, "filepath_raw", "//" + Path(image.filepath).name)
            for packed in image.packed_files:
                replace_path(packed, "filepath", image.filepath)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), relative_remap=False)


def wear_together(roots, outfit):
    outfit.order(roots)
    for root in roots:
        for other in roots:
            if other != root:
                outfit.choose(root, other, 'STILL')


def wrap(g, piece, angle, layer):
    guide = g.guides[0]
    piece.placement = Placement(guide=guide.id, around=angle - math.pi / 2, height=guide.length / 2)
    piece.layer = layer


def close_ring(g, pieces):
    for p, q in zip(pieces, pieces[1:] + pieces[:1]):
        sewing.add_seam(g, [Span(p.outline[1].id)], [Span(q.outline[-1].id, 1, 0)])


def empty_folder(folder):
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError(f"Choose an empty output directory. {folder} already contains files.")


def front_view():
    # Open the saved scene facing the front of the mannequin.
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            view = area.spaces.active
            view.overlay.show_overlays = False
            view.shading.type = 'MATERIAL'
            view.region_3d.view_perspective = 'ORTHO'
            frame = mannequin_frame()
            view.region_3d.view_location = frame @ Vector((0, 0, .95))
            view.region_3d.view_rotation = frame.to_quaternion() @ Quaternion((1, 0, 0), math.pi / 2)
            view.region_3d.view_distance = 3.1 * frame.to_scale().z
