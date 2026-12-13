# SPDX-License-Identifier: Apache-2.0
"""The Mirror Sewing switch, and what the sewing tools do with it.

Each function here acts on the mirror image too while the switch is on, and
exactly like the plain core function while it is off.
"""

import bpy
from bpy.props import BoolProperty

from ..core import attachments, mirror_sewing, mirroring, sewing, stitches
from . import pattern_editor, state

_PREVIEW = (1.0, 0.7, 0.3, 0.75)


def on():
    return bpy.context.scene.designblender_mirror_sewing


def images(garment, ids):
    """These IDs, with those of their mirror images."""
    return mirror_sewing.with_images(garment, ids) if on() else list(ids)


def highlighted(garment):
    """Mirror images of what is selected or under the pointer."""
    ids = state.selection | ({state.hover.id} if state.hover else set())
    return set(images(garment, ids)) - ids if ids else set()


def sew(garment, a, b):
    return (mirror_sewing.sew if on() else sewing.add_seam)(garment, a, b)


def slide(garment, seam_id, side, spans):
    return (mirror_sewing.slide if on() else sewing.set_seam_side)(garment, seam_id, side, spans)


def moves_both_ends(garment, seam_id, side):
    return on() and mirror_sewing.mirrors_itself(garment, seam_id, side)


def add_stitch(garment, edges, spans=None):
    if on():
        return mirror_sewing.add_stitch(garment, edges, spans)
    return stitches.add_stitch(garment, edges, spans=spans)


def stitched(garment, before, side):
    """Whether rows other than those `before` cover a seam's side already, as the image of another side."""
    return on() and mirror_sewing.covers([s for s in garment.stitches if s.id not in before], side)


def set_stitch(garment, stitch_id, **values):
    return (mirror_sewing.set_stitch if on() else stitches.set_stitch)(garment, stitch_id, **values)


def add_attachment(garment, edges, region):
    return (mirror_sewing.add_attachment if on() else attachments.add_attachment)(garment, edges, region)


def mirror_copy(garment, piece_ids):
    """Returns the copies, and messages about what is left to sew."""
    if on():
        return mirror_sewing.mirror_copy(garment, piece_ids)
    return mirroring.mirror_copy(garment, piece_ids), []


def preview(drawing, garment, a, b=None):
    """Show the mirror image on the pattern and return its sides for the cloth."""
    if not on():
        return ()
    if b:
        sides = mirror_sewing.image(garment, a, b)
        if sides is not None:
            if drawing is not None:
                pattern_editor.add_seam(drawing, *sides, garment.edge_owners(), 5.0, _PREVIEW)
            return sides
    else:
        side = mirror_sewing.side_image(garment, a)
        if side is not None:
            if drawing is not None:
                pattern_editor.add_side(drawing, side, garment.edge_owners(), 5.0, _PREVIEW)
            return (side,)
    return ()


class SwitchKey:
    """Mix into a PatternTool before it: M turns Mirror Sewing on or off. `steps` is the status text."""

    steps = ""

    @property
    def status(self):
        return f"{self.steps}    M: turn Mirror Sewing {'off' if on() else 'on'}"

    def key(self, context, event):
        if event.type == "M":
            context.scene.designblender_mirror_sewing = not on()
            context.workspace.status_text_set(self.status)


def _header(self, context):
    if pattern_editor.is_pattern_editor(context) and state.garment(context):
        self.layout.prop(context.scene, "designblender_mirror_sewing", icon="MOD_MIRROR", toggle=True)


def register():
    bpy.types.Scene.designblender_mirror_sewing = BoolProperty(
        name="Mirror Sewing", default=True,
        description="Sewing, puckering, topstitching and body attachments on one side also act on the mirrored side, "
                    "for pieces that are linked as mirror images or edited symmetrically")
    bpy.types.NODE_HT_header.append(_header)


def unregister():
    bpy.types.NODE_HT_header.remove(_header)
    del bpy.types.Scene.designblender_mirror_sewing
