# SPDX-License-Identifier: Apache-2.0
"""Cut and sew a gothic suit for the Male mannequin and export five Sansar garments."""

import argparse
import copy
from dataclasses import dataclass, replace
from importlib import import_module
import math
from pathlib import Path
import sys
import time

import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

import silver
import light_silver
import weave

# Use the package that owns the registered Blender operators.
operator = getattr(bpy.types, "DESIGNBLENDER_OT_add_layer_inside", None)
__package__ = operator.__module__.rsplit(".", 2)[0] if operator else "designblender"
designblender = import_module(__package__)
from . import api
from .blender import (button_mesh, fabric_look, fabric_maps, fold_tools, hardware_mesh, outfit, shape_object,
                      starter_tools, state, store, surface_parts, trim_mesh)
from .core import (attachments, buttons, cloth_scale, curves, document, drape, editing, fabrics, folding, hardware, lines,
                   mirroring, pins, puckering, sewing, starter_jacket, starters,
                   stitches, tacks, trims)
from .core.document import Guide, Interfacing, Placement, Span
from examples.outfit_common import (close_ring, current, empty_folder, facing, fitted_frame, front_view,
                                    require, save_scene, wear_together, wrap)


# Size and origin of the torso guide used to cut the sample.
TORSO = .653991353
BASE = Vector((0, .024903442, .914111783))


def suit_frame(placement):
    context = bpy.context
    if placement == "cursor":
        # Keep the waist at the cursor for all five cuts.
        scale = starter_tools._body_scale(context)
        return context.scene.cursor.matrix @ Matrix.Translation((0, 0, -1.053 * scale)), scale
    if placement != "guides":
        raise ValueError("Use guides or cursor")
    return fitted_frame(starter_tools, TORSO, BASE)


def resize(g, scale):
    if scale == 1:
        return
    shape_object.scale_pattern(g, scale, {guide.id: np.eye(4) for guide in g.guides})
    # Cut the notions to match, too.
    for p in g.pieces:
        for b in p.buttons:
            b.diameter *= scale
        for h in p.buttonholes:
            h.length *= scale
        for edge in p.outline:
            if edge.pucker:
                edge.pucker = replace(edge.pucker, width=edge.pucker.width * scale,
                                      density=edge.pucker.density / scale)
    for t in g.trims:
        t.width *= scale
    for row in g.stitches:
        row.length *= scale
        row.thickness *= scale
        row.gap *= scale


def start(kind, name, placement, **measurements):
    frame, scale = suit_frame(placement)
    if placement == "cursor":
        # Stand-in guides travel with the cut. No landmarks on the body are needed.
        g = starters.draft(kind, **measurements)
        guides = starter_jacket.plain_guides(TORSO / .60)
        offset = BASE - Vector(guides[0].location)
        for guide in guides:
            guide.location = tuple(Vector(guide.location) + offset)
        starters.place_on_human_guides(g, kind, guides, -1)
        bpy.context.scene.designblender.garment = None
    else:
        values = {k: v if k == "shaping" else v * scale for k, v in measurements.items()}
        require(api.new_garment(kind, values, placement="guides"))
        root = current()
        g = store.load(root)
        # Keep the starter's wrapped mesh in place while changing its local frame.
        if frame != Matrix.Identity(4):
            inv = np.array(frame.inverted())
            starters.transform_garment_placement(g, inv[:3, 3], inv[:3, :3])
            store.save(root, g)
        resize(g, 1 / scale)
    g.name = name
    return g, frame, scale


@dataclass
class Cut:
    root: bpy.types.Object
    garment: document.Garment


def place(g, frame, scale):
    resize(g, scale)
    if scale < 1:
        # Thin the cloth with the pattern. Keep triangles wide enough
        # for the air gap, which also depends on the whole garment.
        for fabric in g.fabrics:
            fabric.thickness *= scale
        minimum = .004 * cloth_scale.pattern_unit(g.pieces)
        for p in g.pieces:
            if (p.particle_distance or g.particle_distance) < minimum:
                p.particle_distance = minimum
    context = bpy.context
    root = current()
    if root is None:
        root = store.create(context, document.new_garment(g.name))
        context.scene.designblender.garment = root
    shape_object.bind_manual_guides(root, [guide.id for guide in g.guides])
    if frame != Matrix.Identity(4):
        obj = shape_object.find(root)
        if obj:
            points = shape_object.read(obj).positions
        root.matrix_world = frame
        context.view_layer.update()
        if obj:
            shape_object.move(obj, points)
    return Cut(root, g)


def size(g):
    guide = g.guides[0]
    return round(guide.length / (.061 if guide.name == "Waist" else TORSO), 6)


def cloth(g, name, color, bend, *, new=False):
    f = fabrics.add_fabric(g) if new else g.fabrics[0]
    fabrics.set_fabric(g, f.id, name=name, color=color, density=.24, thickness=.00065,
                       stretch_warp=3200, stretch_weft=2600, shear=110, friction=.29,
                       bend_warp=bend, bend_weft=bend, buckling=0.)
    return f.id


def move(g, piece, index, dx=0, dy=0):
    point = piece.outline[index].start
    x, y = piece.points[point]
    editing.set_point_position(g, point, (x + dx, y + dy))


def stitch(g, edges, offset=.003):
    stitches.add_stitch(g, [e.id for e in edges], offset=offset, thickness=.0008,
                        length=.003, gap=.001, color=(.045, .043, .052))


def shirt(placement="guides"):
    g, frame, scale = start("shirt", "High collar shirt", placement,
                            length=.535, hem_girth=.795, ease=.063, neck_girth=.478, shaping=.8)
    # Sleeveless under the coat. Keep the buttoned stand and take off the fall.
    editing.delete_pieces(g, [p.id for p in g.pieces if p.name.endswith(("Sleeve", "Cuff", "Collar"))])
    g.particle_distance = .02
    cloth(g, "Poplin", (.012, .011, .016), .000024)
    damask = cloth(g, "Damask", (.034, .031, .039), .000032, new=True)
    for p in g.pieces:
        if p.name.endswith("Stand"):
            for i in ((3, 4) if p.name.startswith("Left") else (1, 2)):
                move(g, p, i, dy=.016)
            p.placement.location = (.004, -.003, -.005) if p.name.startswith("Left") else (-.004, .001, -.005)
            p.fabric = damask
            p.particle_distance = .011
        for b in p.buttons + p.buttonholes:
            b.color = (.022, .019, .026)
    for row in g.stitches:
        row.color = (.035, .03, .04)
    return place(g, frame, scale)


def trousers(placement="guides"):
    g, frame, scale = start("trousers", "Straight trousers", placement,
                            waist_girth=.806, hip_girth=.902, ease=.054, hem_girth=.444)
    g.particle_distance = .023
    cloth(g, "Twill", (.014, .013, .018), .000114)
    for p in g.pieces:
        p.layer = 1
        stitch(g, p.outline[:1], .016)
    # Slanted side pockets. Keep the front coordinates so the patches can
    # follow the same bend around each thigh before sewing.
    left, right = g.pieces[:2]
    pocket = starters._patch_pocket(g, left, (-.074, .416), .103, tilt=.65)
    pocket.layout.position = (-.38, -.05)
    other, = mirroring.mirror_copy(g, [pocket.id])
    other.layout.position = (.38, -.05)
    sewing.add_seam(g, [Span(e.id) for e in other.outline[:-1]],
                    [Span(e.id) for e in right.lines[-1].edges])
    for side, front, patch in ((-1, left, pocket), (1, right, other)):
        # Layer order is between the garments. The internal pocket
        # stitches and the starting bend keep each patch on the outside.
        patch.layer = 1
        patch.placement = copy.copy(front.placement)
        patch.placement.location = tuple(map(float, np.add(front.placement.location, (side * .008, -.012, 0))))
        patch.particle_distance = .013
        trims.add_trim(g, [patch.outline[-1].id], width=.004, color=(.01, .009, .014))
    for row in g.stitches:
        row.color = (.042, .039, .048)
    return place(g, frame, scale)


def place_trousers(root, g):
    # Open the top around the tucked shirt, blending back into the
    # starter's leg placement by the hip. Only the starting pose changes.
    mesh, xyz, _ = shape_object.starting_shape(root, g)
    frame = np.array(root.matrix_world)
    scale = size(g)
    xyz = (xyz - frame[:3, 3]) @ frame[:3, :3] / scale
    spread = np.clip((xyz[:, 2] - 1.01) / .08, 0, 1)
    xyz[:, :2] *= 1 + spread[:, None] * (.22, .42)
    for i, patch in enumerate(g.pieces[4:]):
        source = mesh.triangles[mesh.triangle_piece == i]
        own = mesh.vertex_piece == mesh.pieces.index(patch.id)
        hit, weights = drape._locate(mesh.rest, source, mesh.rest[own])
        if (hit < 0).any():
            raise ValueError("Pocket extends past the front")
        points = np.einsum('ij,ijk->ik', weights, xyz[source[hit]])
        points[:, :2] *= 1.045
        xyz[own] = points
    shape_object.show(root, mesh, xyz * scale @ frame[:3, :3].T + frame[:3, 3])


def lapel(g, front, edge, corners, name, angle, fabric):
    # Draft the outline in its worn position. Reflect it across the roll
    # line for cutting, then turn it back over the front in 3D.
    a, b = editing.edge_curve(front, edge)[[0, -1]]
    tangent = (b - a) / np.linalg.norm(b - a)
    points = np.array([a, b, *corners])
    cut = a + (points - a) @ (2 * np.outer(tangent, tangent) - np.eye(2))
    flap, _ = starters._build_piece(g, name, np.stack((cut, np.roll(cut, -1, axis=0)), axis=1),
                                     keep_origin=True)
    flap.placement = copy.copy(front.placement)
    flap.fabric = fabric
    flap.layer = front.layer
    flap.particle_distance = .012
    flap.interfacing = Interfacing(1.6, 5.)
    seam = sewing.add_seam(g, [Span(edge.id)], [Span(flap.outline[0].id)])
    folding.set_fold(g, [seam.id], math.radians(angle), "valley")
    # Pad stitch near the broad end, so the facing still lies down
    # when the receiving solver ignores the crease.
    weights = np.array([.25, .23, .52])
    tacks.add(g, flap.id, weights @ cut[:3], front.id, weights @ points[:3])
    return flap


def turn_facings(root, g):
    mesh, xyz, _ = shape_object.starting_shape(root, g)
    xyz = starter_jacket.starting_positions(g, mesh, xyz, mesh.pieces)
    folds = [s.id for s in g.seams if s.fold.angle > 2]
    folds.extend(line.id for p in g.pieces for line in p.lines if line.fold.angle > 2)
    for item in folds:
        turn = folding.Turn(g, mesh, xyz, [item])
        xyz = turn.shape(folding.signed(g, item), turn.gap)
    # Bring the shoulders and turned lapels under the collar together.
    for guide in g.guides:
        if guide.name == "Jacket":
            panels = [i for i, pid in enumerate(mesh.pieces) if g.piece(pid).placement.guide == guide.id]
            own = np.isin(mesh.vertex_piece, panels)
            xyz[own] -= .67 * starter_jacket.shoulder_bend(guide, xyz[own])
    shape_object.show(root, mesh, xyz)
    # Reset starts with the lapels open. Leave room between their tips.
    for p in g.pieces:
        if p.name.endswith("Revers"):
            dx = .074 * size(g) * (1 if p.name.startswith("Left") else -1)
            offset = root.matrix_world.to_3x3() @ Vector((dx, 0, 0))
            p.placement.location = tuple(Vector(p.placement.location) + offset)
    store.save(root, g)
    fold_tools.install(bpy.context, root, folds, already_folded=True)


def waistcoat(placement="guides"):
    g, frame, scale = start("shirt", "Double breasted waistcoat", placement,
                            length=.545, hem_girth=.858, ease=.09, neck_girth=.495,
                            shaping=.8, shoulder_width=.381)
    editing.delete_pieces(g, [p.id for p in g.pieces if "Collar" in p.name or
                              p.name.endswith(("Sleeve", "Cuff"))])
    g.particle_distance = .018
    cloth(g, "Charcoal", (.041, .039, .048), .000092)
    satin = cloth(g, "Satin", (.03, .029, .035), .000115, new=True)
    left, right, back, yoke = g.pieces
    for p in g.pieces:
        p.layer = 2
        p.interfacing = Interfacing(1.3, 2.4)
    # Widen both button bands, plunge the neckline and cut two points.
    buttons.delete(g, [b.id for p in g.pieces for b in buttons.items(p)])
    stitches.delete_stitches(g, [s.id for s in g.stitches])
    centers = []
    for side, p in ((1, left), (-1, right)):
        def index(i):
            return i if side > 0 else -i % 8

        origin = np.array([p.points[p.outline[index(6)].start][0], .2725])
        centers.append(origin)

        def point(x, y):
            return origin + (side*x, -y)

        neck = p.outline[5 if side > 0 else 2]
        editing.set_curved(g, neck.id, False)
        for i, x, y in ((7, -.061, .253), (6, .002, .221), (0, -.061, .495), (1, .046, .545)):
            editing.set_point_position(g, p.outline[index(i)].start, point(x, y))
        hem = p.outline[1 if side > 0 else 6]
        editing.set_curved(g, hem.id, False)
        p.placement.location = (0, -.046 if side > 0 else -.034, .029)
        stitch(g, [p.outline[i] for i in (6, 7, 0, 1)])
        # Cut the gorge into the satin facing, below the coat collar.
        corners = [point(.094, .14), point(.069, .125), point(.102, .116), point(.123, .04)]
        flap = lapel(g, p, neck, corners if side > 0 else corners[::-1],
                      p.name.replace("Front", "Lapel"), 153, satin)
        stitch(g, flap.outline[1:])
        # Mark the princess line from the front armhole to the hip.
        line = [point(.14, .156), point(.098, .383), point(.114, .505)]
        lines.add_line(g, p.id, editing.to_table(p, line))
        stitch(g, p.lines[-1].edges, 0)
    for p in (back, yoke):
        p.placement.location = (0, .068, .03 if p is back else .036)
    for x in (-.038, .038):
        for y in np.linspace(-.274, -.48, 6):
            b = buttons.add(g, right.id, centers[1] + (x, y), diameter=.015, color=(.64, .62, .59))
            h = buttons.add(g, left.id, centers[0] + (x, y), buttonhole=True,
                            length=.016, color=(.013, .012, .015))
            buttons.fasten(g, [b.id], [h.id])
    arrange(g, [[right, back, left], [g.pieces[-1], yoke, g.pieces[-2]]])
    return place(g, frame, scale)


def belt(placement="guides"):
    frame, scale = suit_frame(placement)
    g = document.new_garment("Girdle")
    g.particle_distance = .013
    cloth(g, "Calfskin", (.012, .01, .013), .00054)
    # Center the band at the waist so the eyelets clear the waistcoat points.
    g.guides.append(Guide(g.new_id("guide"), "Waist", (0, .005, 1.023),
                          (1, 0, 0, 0), .061, .202, .202))
    for i, name in enumerate(("Buckle band", "Left belt", "Back belt", "Right belt")):
        x = i * .26
        p = editing.add_rectangle(g, name, (x - .116, 0), (x + .116, .061))
        wrap(g, p, i * math.pi / 2, 3)
        stitch(g, [p.outline[0], p.outline[2]], .004)
        if i == 0:
            # End the raised piping beside the buckle, before the coat overlaps.
            trims.add_trim(g, spans=[Span(p.outline[k].id, .27, .73) for k in (0, 2)],
                           width=.003, color=(.014, .012, .015))
    close_ring(g, g.pieces)
    # Hold the lower edge too so it cannot draw in under a wider waist.
    edges = [p.outline[k].id for p in g.pieces for k in (0, 2)]
    attachments.add_attachment(g, edges, "waist").width = .021
    bpy.context.scene.designblender.garment = None
    return place(g, frame, scale)


def check_belt(root):
    """The band should rise from hem to hem even under the small rings."""
    g = store.load(root)
    guide = g.guides[0]
    up = Quaternion(guide.rotation) @ Vector((0, 0, 1))
    shape = shape_object.read(shape_object.find(root))
    piece = g.pieces[0]
    faces = shape.triangles[shape.vertex_piece[shape.triangles[:, 0]] == shape.pieces.index(piece.id)]
    for part in piece.hardware:
        line = np.array([(part.position[0], y) for y in np.linspace(-.5, .5, 13) * guide.length])
        hits, weights = drape._locate(shape.rest, faces, line)
        heights = np.sum(weights * (shape.positions[faces[hits]] @ up), axis=1)
        if (hits < 0).any() or (np.diff(heights) <= 0).any() or np.ptp(heights) < .8 * guide.length:
            raise RuntimeError(f"Check the belt for a fold at {part.name} {part.position}")


def collar(g, left, back, right, leather):
    # Walk from the top of the left roll to the top of the right roll.
    neck = [Span(left.outline[4].id, 1, 0), Span(back.outline[5].id, 1, 0),
            Span(back.outline[4].id, 1, 0), Span(right.outline[4].id)]
    front_length = sewing.side_length(g, neck[:1])
    back_length = sewing.side_length(g, neck[1:2])

    # Drop just 5.2 mm from center back to the shoulder. Continue straight
    # along the tangent so the ends stand up as the neck curves forward.
    width, drop = .11527, .0052
    base = np.array([(0, 0), (width/3, 0), (2*width/3, -drop/3), (width, -drop)])
    base *= back_length / curves.length(base)
    along = curves.tangent(base, 1.)
    up = np.array([-along[1], along[0]])
    roll = base[-1] + front_length * along
    point = roll + .010 * along + .038 * up
    shoulder = base[-1] + .066 * up
    height = .074 / math.cos(math.radians(6))
    half = [base, np.array([base[-1], roll]), np.array([roll, point]),
            np.array([point, point + (-.036, .014), shoulder + (.042, -.0105), shoulder]),
            np.array([shoulder, shoulder + (-.042, .0105), (.047, height), (0, height)])]
    mirror = [edge[::-1] * (-1, 1) for edge in reversed(half)]
    outline = mirror[-2:] + half + mirror[:-2]
    piece, _ = starters._build_piece(g, "Turned-up collar", outline, symmetric=True, keep_origin=True)
    piece.fabric = g.default_fabric
    piece.layer = 4
    piece.interfacing = Interfacing(2, 24)
    piece.particle_distance = .013

    # The linked fronts and symmetric pieces repeat the marks on the other side.
    for edge in (piece.outline[1], back.outline[4]):
        lines.add_notch(g, edge.id, 1 - .005 / back_length)
        lines.add_notch(g, edge.id, 0.)
    lines.add_notch(g, piece.outline[0].id, .020 / front_length)
    lines.add_notch(g, left.outline[4].id, 1 - .020 / front_length)
    sewing.add_seam(g, [Span(e.id) for e in piece.outline[:4]], neck)
    # Leave both short ends free above the revers.
    stitch(g, piece.outline[4:], .009)
    bind(g, piece.outline[4:], leather)

    axis = next(guide for guide in g.guides if guide.name == "Neck")
    origin = Vector(axis.location) + Quaternion(axis.rotation) @ Vector((0, 0, axis.length))
    guide = Guide(g.new_id("guide"), "Collar", tuple(origin), axis.rotation, height, .102, .102)
    g.guides.append(guide)
    piece.placement = Placement(guide=guide.id, around=math.pi/2, height=.082)
    return piece


def bind(g, edges, leather, width=.006):
    trims.add_trim(g, [e.id for e in edges], kind="binding", name="Kid binding",
                   width=width, color=(.011, .009, .012), fabric=leather)


def shape_sides(g, left, right, back):
    # Match the skirts from hem to high hip. Ease the extra length
    # above the hip into the back, keeping the gathers off the hem.
    sides = {left.outline[1].id, right.outline[1].id}
    sewing.delete_seams(g, [s.id for s in g.seams if s.a[0].edge in sides])
    for piece, hip, waist in ((back, (.27, -.454), (.224, -.21)),
                              (left, (.135, -.467), (.089, -.223))):
        editing.set_point_position(g, piece.outline[1].start, hip)
        point, upper = editing.split_edge(g, piece.outline[1].id, .48)
        editing.set_point_position(g, point, waist)
        editing.set_handles(g, piece.outline[1].id, (0, .121), (0, -.104))
        editing.set_handles(g, upper, (0, .105), (-.041, -.099))
    for front, edges in ((left, reversed(back.outline[-2:])), (right, back.outline[1:3])):
        for a, b in zip(front.outline[1:3], edges):
            sewing.add_seam(g, [Span(a.id)], [Span(b.id, 1, 0) if front is left else Span(b.id)])
        puckering.set_puckering(g, [front.outline[2].id], width=.30, density=55, strength=1, variation=.24)


def jacket(placement="guides"):
    g, frame, scale = start("hooded_jacket", "Cutaway coat", placement,
                            length=.662, band_width=.06, chest_girth=.954, hem_girth=.862, ease=.14, cuff_girth=.20,
                            shoulder_width=.43, sleeve_length=.506, armhole_depth=.216, neck_width=.216)
    g.particle_distance = .023
    sewing.delete_seams(g, [s.id for s in g.seams if s.zipper])
    editing.delete_pieces(g, [p.id for p in g.pieces if p.name.endswith(("Band", "Hood"))])
    left, right, back, sleeve, other_sleeve, cuff, other_cuff = g.pieces
    cloth(g, "Broadcloth", (.009, .008, .011), .00016)
    leather = g.fabrics[1].id
    fabrics.set_fabric(g, leather, name="Calfskin", color=(.011, .01, .013), bend_warp=.00032,
                       bend_weft=.00032, thickness=.00065, friction=.29, shear=140,
                       stretch_warp=3200, stretch_weft=3000, buckling=0.)
    rib = cloth(g, "Pintucks", (.014, .013, .017), .00032, new=True)
    fabrics.set_fabric(g, rib, shear=310)
    straps = fabrics.duplicate_fabric(g, leather)
    straps.name = "Straps"
    for p in g.pieces:
        p.layer = 4
        if p.name.endswith("Sleeve"):
            p.fabric = rib
            # Keep the sleeve cap away from the inner armhole while sewing.
            p.placement.height += .25
        if p.name.endswith("Cuff"):
            p.fabric = straps.id
            p.particle_distance = .013
            p.interfacing = Interfacing(1.5, 4)
            stitch(g, [p.outline[0], p.outline[2]], .007)
            bind(g, [p.outline[0]], leather, .009)
    for i in (0, 1):
        move(g, cuff, i, dy=-.132)
    for i in range(4):
        move(g, cuff, i, .029 if i in (1, 2) else -.029)
    # Turn 90 mm back over a 102 mm cuff. The clasps go on the exposed back.
    crease = lines.add_line(g, cuff.id, [(cuff.outline[1].id, 90/192),
                                         (cuff.outline[3].id, 102/192)])
    folding.set_fold(g, [crease], math.radians(165), "valley")
    guides = {guide.id: guide for guide in g.guides}
    for side, arm, band in ((1, sleeve, cuff), (-1, other_sleeve, other_cuff)):
        tube = guides[arm.placement.guide]
        ring = guides[band.placement.guide]
        rotation = Quaternion(ring.rotation)
        axis = rotation @ Vector((0, 0, 1))
        across = rotation @ Vector((0, 1, 0))
        # Unbunch the sleeve above the cuff without running the hem
        # onto the hand. Keep the stand-in guides close at the cursor.
        advance = .027
        if placement == "guides":
            reach = (Vector(ring.location) - Vector(tube.location)).dot(axis)
            advance = max(advance, min(.085, .49 - reach))
        ring.location = tuple(Vector(ring.location) + advance * axis + .019 * side * across)
        # Tip both open cuffs towards the fingers for Reset.
        ring.rotation = tuple(rotation @ Quaternion((1, 0, 0), -side * math.radians(7)))
        ring.start_radius = ring.end_radius = .085
    # Take out the rib knit fullness at the sleeve hem.
    for i in (0, 1):
        x, y = sleeve.points[sleeve.outline[i].start]
        move(g, sleeve, i, math.copysign(.132, x) - x, -.046)
    # Keep a straight edge for the closures, then sweep back to the hip.
    editing.set_point_position(g, left.outline[0].start, (.073, -.445))
    editing.set_curved(g, left.outline[4].id, False)
    editing.set_point_position(g, left.outline[5].start, (-.084, .206))
    editing.split_edge(g, left.outline[5].id, .43)
    editing.set_point_position(g, left.outline[6].start, (-.084, -.005))
    point, skirt = editing.split_edge(g, left.outline[6].id, .46)
    editing.set_point_position(g, point, (-.074, -.222))
    editing.set_curved(g, skirt, True)
    editing.set_handles(g, skirt, (.005, -.114), (-.083, .068))
    back.placement.location = (0, .096, .039)
    roll_mark = .025 / curves.length(editing.edge_curve(left, left.outline[5]))
    lines.add_notch(g, left.outline[5].id, roll_mark)
    flaps = []
    for side, p in ((1, left), (-1, right)):
        p.placement.location = (0, -.058, .039)
        p.interfacing = Interfacing(1.2, 2.5)
        bind(g, p.outline[6:], leather)
        stitch(g, p.outline[6:], .009)
        stitch(g, [p.outline[0]], .004)
        tip = (side * .036, .157)
        flap = lapel(g, p, p.outline[5], [tip], p.name.replace("Front", "Revers"), 155, g.default_fabric)
        lines.add_notch(g, flap.outline[0].id, roll_mark)
        flap.interfacing = Interfacing(2, 24)
        tacks.add(g, flap.id, (side * -.188, .155), p.id, (side * .020, .155))
        flaps.append(flap)
        bind(g, flap.outline[1:], leather)
        stitch(g, flap.outline[1:], .009)
    neck = collar(g, left, back, right, leather)
    shape_sides(g, left, right, back)
    arrange(g, [[right, back, left], [other_sleeve, neck, sleeve],
                [other_cuff, *flaps, cuff]])
    return place(g, frame, scale)


def arrange(g, rows):
    for p in g.pieces:
        p.layout = document.Layout((0, 0))
    starters._arrange_layout(g, rows)


def apply(cut):
    root, g = cut.root, cut.garment
    if state.root(bpy.context) != root:
        raise ValueError("Select the garment created for this cut before applying it")
    require(api.set_garment_json(document.dumps(g)))
    root.name = g.name
    if g.name == "Straight trousers":
        place_trousers(root, g)
    # Reset rolls sleeves and bends trousers using world-space guides.
    if root.matrix_world != Matrix.Identity(4):
        frame = np.array(root.matrix_world)
        starters.move_guides(g, frame[:3, 3], frame[:3, :3])
        shape_object.bind_manual_guides(root, [guide.id for guide in g.guides])
        store.save(root, g)
    if any(s.fold.angle > 2 for s in g.seams):
        turn_facings(root, g)
    return root


def fittings(root, meshes):
    g = store.load(root)
    if any(p.buttons for p in g.pieces):
        root.designblender_button_sides = 10
    factor = size(g)
    pieces = {p.name: p for p in g.pieces}

    def mount(p, name, xy, grams, angle=0, lift=.0008, scale=(1, 1, 1), side="front"):
        key = hardware_mesh.link_mesh(root, g, meshes[name])
        point = tuple(float(v) * factor for v in xy)
        return hardware.add(g, p.id, key, point, name, rotation=float(angle), weight=grams, side=side,
                            scale=tuple(v * factor for v in scale), lift=lift * factor)

    def row(p, name, start, end, count, grams, **options):
        step = (np.asarray(end) - start) / (count - 1)
        first = mount(p, name, start, grams, **options)
        hardware.copy_along(g, first.id, count - 1, start=np.add(start, step) * factor,
                            end=np.multiply(end, factor))

    if "Left Collar Stand" in pieces:
        stand = pieces["Left Collar Stand"]
        # Keep the drop threaded through the brooch on the same stand.
        center, angle = (-.225, .055), -.30
        mount(stand, "Brooch", center, 7., angle, lift=.006, scale=(.66,)*3)
        drop = center + silver.rotate((0, -.020), angle)
        mount(stand, "Drop", drop, 0., angle, lift=.007, scale=(.49,)*3)
    if "Left Pocket" in pieces:
        p = pieces["Front Left"]
        # Run both swags around the pocket so the whole chain sits on
        # one panel. Fit each group of three links to its share of the arc.
        for controls in (((33, 470), (80, 215), (-150, 222), (-127, 430)),
                         ((44, 470), (111, 179), (-180, 177), (-130, 430))):
            curve = np.array(controls) * .001
            count = round(curves.length(curve) / .021)
            path = curves.evaluate(curve, curves.fraction_to_t(curve, np.linspace(0, 1, count+1)))
            for a, b in zip(path, path[1:]):
                mount(p, "Links", (a+b)/2, .65, math.atan2(*(b-a)[::-1]), lift=.002,
                      scale=(float(np.linalg.norm(b-a))/.021, 1, 1))
    if "Left Lapel" in pieces:
        # A thin shank carries the weight under each working metal button.
        p = pieces["Right Front"]
        for button in p.buttons:
            mount(p, "Button", np.divide(button.position, factor), 1.8, lift=0)
    if "Buckle band" in pieces:
        mount(pieces["Buckle band"], "Cartouche", (0, 0), 21., lift=.006, scale=(1, .86, 1))
        for i in range(3):
            mount(pieces["Buckle band"], "Eyelet", (.056+i*.02, 0), .34, scale=(.56,)*3)
    if "Left Revers" in pieces:
        p = pieces["Left Front"]
        row(p, "Frog", (-.020, .043), (-.005, -.204), 8, 2.2, angle=.16, lift=.003)
        mount(p, "Epaulette", (.029, .2565), 0., angle=-.30, lift=.002)
        row(p, "Stud", (-.005, .267), (.063, .246), 4, .68, lift=.005)
        row(pieces["Left Cuff"], "Clasp", (-.04, -.141), (-.04, -.090), 3, 2.8, lift=.002, side="back")
        for name in ("Left Revers", "Right Revers"):
            flap = pieces[name]
            a, b, c = [np.asarray(flap.points[e.start]) / factor for e in flap.outline]
            mount(flap, "Eyelet", .12*a+.07*b+.81*c, .78, side="back")
            row(flap, "Stud", .29*a+.075*b+.635*c, .57*a+.075*b+.355*c, 3, .47, side="back")
    store.save(root, g)
    surface_parts.refresh(root)
    if "Left Lapel" in pieces:
        key = pieces["Right Front"].buttons[0].id
        metal = root[button_mesh._MATERIALS][key].node_tree.nodes.get("Principled BSDF")
        metal.inputs["Metallic"].default_value = .92
        metal.inputs["Roughness"].default_value = .24


def support(root):
    # Let the shoulders settle before adding the strap weight and
    # pinning the fronts. Leave the frog closures open.
    g = store.load(root)
    scale = size(g)
    # Refit the loops between the lapel roll and the bend at the hip.
    frogs = [h for h in g.pieces[0].hardware if h.name == "Frog"]
    positions = np.linspace((-.050, -.027), (-.042, -.192), 8)
    for h, xy in zip(frogs, positions):
        hardware.set_part(g, h.id, position=tuple(float(v) * scale for v in xy), rotation=.08,
                          scale=(.73 * scale, .81 * scale, .81 * scale))
    # Refit the clasps clear of the rolled binding after turning the cuffs.
    cuff = next(p for p in g.pieces if p.name == "Left Cuff")
    clasps = [h for h in cuff.hardware if h.name == "Clasp"]
    for h, y in zip(clasps, weave.STRAPS):
        hardware.set_part(g, h.id, position=(h.position[0], y*scale), scale=(.89*scale, .78*scale, .89*scale))
    for side, p in zip((1, -1), g.pieces[:2]):
        # Firm up the fronts to carry the loops without curling the binding.
        p.interfacing = Interfacing(1.5, 15)
        for h in p.hardware:
            if h.name == "Epaulette":
                h.weight = 3.5
        for x, y, goal in ((-.059, .098, (.114, -.096, 1.43)),
                           (-.057, -.036, (.107, -.139, 1.301)),
                           (-.057, -.115, (.103, -.133, 1.218)),
                           (-.058, -.21, (.108, -.128, 1.115))):
            pins.add(g, p.id, (side*x*scale, y*scale), hold="body",
                     target=(side*goal[0]*scale, goal[1]*scale, goal[2]*scale), radius=.006*scale)
    store.save(root, g)


def cast_frogs(root):
    # Give each linked pair its own casting before sewing. Export needs the
    # garment document, including all the mesh links, exactly as it settled.
    g = store.load(root)
    for h in g.pieces[0].hardware:
        if h.name == "Frog":
            casting = hardware_mesh.mesh_for(root, h).copy()
            casting.designblender_light_mesh = casting.designblender_light_mesh.copy()
            hardware.set_part(g, h.id, mesh=hardware_mesh.link_mesh(root, g, casting))
    store.save(root, g)


def under_frog(cloth, half):
    """Clip the front to the rectangle under one half of the casting."""
    low, high = half.min(axis=0), half.max(axis=0)
    xy = cloth[:, :, :2]
    near = ((xy.max(axis=1) >= low) & (xy.min(axis=1) <= high)).all(axis=1)
    for triangle in cloth[near]:
        polygon = list(triangle)
        for axis in (0, 1):
            for bound, sign in ((low[axis], 1), (high[axis], -1)):
                clipped = []
                for a, b in zip(polygon, polygon[1:] + polygon[:1]):
                    inside = sign * (a[axis] - bound) >= 0
                    if inside:
                        clipped.append(a)
                    if inside != (sign * (b[axis] - bound) >= 0):
                        clipped.append(a + (b - a) * ((bound - a[axis]) / (b[axis] - a[axis])))
                polygon = clipped
        yield from polygon


def bend_frog(blank, faces, points, margin):
    # Two planes meet at the mount. The highest point above either plane
    # is a corner of a clipped cloth triangle, even between braid vertices.
    x, _, z = np.asarray(points).T
    rise = z + margin - blank[:, 2].min()
    # Keep the middle down unless a steep roll needs more than a 3:1 slope.
    center = np.max(rise - 3 * abs(x), initial=0.)
    fitted = blank.copy()
    fitted[:, 2] += center
    for sign in (-1, 1):
        end = sign * x > 0
        slope = np.max((rise[end] - center) / abs(x[end]), initial=0.)
        ramp = slope * np.maximum(sign * blank[:, 0], 0.)
        # Level off beyond the last face that needs the slope. Cutting
        # through that face would lower the braid between its vertices.
        peak = np.max(rise[end] - center, initial=0.)
        heights = ramp[faces]
        cap = np.max(heights[heights.min(axis=1) < peak], initial=peak)
        fitted[:, 2] += np.minimum(ramp, cap)
    return fitted


def bend_frogs(g, shape, objects):
    # Start fresh so the braid can also come down after sewing again.
    blank = np.asarray(silver.frog().vertices) * .001
    light = np.asarray(light_silver.frog().vertices) * .001
    halves = [np.vstack(((0, 0), blank[sign * blank[:, 0] > 0, :2])) for sign in (-1, 1)]
    partners = buttons.image_ids(g)
    owners = shape.vertex_piece[shape.triangles[:, 0]]
    left = g.pieces[0]
    row = [h for h in left.hardware if h.name == "Frog"]
    if not row or len({objects[h.id].data for h in row}) != len(row):
        raise ValueError("Use the fitted coat with one casting per frog pair")
    for h in row:
        mesh = objects[h.id].data
        for casting, pattern in ((mesh, blank), (mesh.designblender_light_mesh, light)):
            if casting and not np.array_equal([v.co[:2] for v in casting.vertices], pattern[:, :2].astype(np.float32)):
                raise ValueError("Use the original frog pattern to refit the braid")
    for h in row:
        points = []
        for piece, item in ((left, h), hardware.find(g, partners[h.id])):
            # A sleeve above the frog can obstruct it but must never raise it.
            matrix = np.asarray(objects[item.id].matrix_world)
            local = (shape.positions - matrix[:3, 3]) @ np.linalg.inv(matrix[:3, :3]).T
            cloth = local[shape.triangles[owners == shape.pieces.index(piece.id)]]
            for half in halves:
                points.extend(under_frog(cloth, half))

        mesh = objects[h.id].data
        for casting, pattern in ((mesh, blank), (mesh.designblender_light_mesh, light)):
            if casting is None:
                continue
            faces = np.array([t.vertices[:] for t in casting.loop_triangles])
            fitted = bend_frog(pattern, faces, points, .0025 * size(g) / h.scale[2])
            casting.vertices.foreach_set("co", fitted.ravel())
            casting.update()


def fit_frogs(root, belt=None):
    """Shape the braid over both settled fronts and check the whole coat."""
    check_frogs(root, belt, fit=True)


def check_frogs(root, belt=None, *, fit=False):
    def crosses(obj):
        for mesh in (obj.data, obj.data.designblender_light_mesh):
            if mesh:
                part = BVHTree.FromPolygons([obj.matrix_world @ v.co for v in mesh.vertices],
                                            [t.vertices[:] for t in mesh.loop_triangles], all_triangles=True)
                if hits := coat.overlap(part):
                    return hits

    surface_parts.refresh(root)
    if belt is not None:
        surface_parts.refresh(belt)
    bpy.context.view_layer.update()
    shape = shape_object.read(shape_object.find(root))
    coat = BVHTree.FromPolygons(shape.positions.tolist(), shape.triangles.tolist(), all_triangles=True)
    if belt is not None and crosses(trim_mesh.find(belt)):
        raise RuntimeError("The belt piping crosses the coat")
    g = store.load(root)
    objects = {o[hardware_mesh.MARK]: o for o in hardware_mesh.instances(root)}
    if fit:
        bend_frogs(g, shape, objects)
    for p, h in hardware_mesh.items(g):
        if h.name == "Frog" and (hits := crosses(objects[h.id])):
            owner = shape.vertex_piece[shape.triangles[hits[0][0], 0]]
            hit = g.piece(shape.pieces[owner])
            raise RuntimeError(f"Move the frog at {h.position} on {p.name} clear of {hit.name}")


def decorate(root, images):
    for f in store.load(root).fabrics:
        mat = fabric_look.ensure(root, f)
        swatch = images.get(f.name, images["Wool"])
        for slot, path in swatch.items():
            image = fabric_look.open_image(str(path), data=slot != "texture")
            fabric_maps.set_image(mat, slot, image)
        fabric_maps.strength(mat, "normal").default_value = .72
        fabric_look.set_width(mat, weave.CUFF_LENGTH if f.name == "Straps" else .104)
        shader = fabric_look.node(mat, fabric_look.SURFACE)
        shader.inputs["Specular IOR Level"].default_value = .5 if f.name in ("Calfskin", "Straps") else .2


def studio(folder, samples=16, views=None):
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.render.resolution_x = scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -1.14
    scene.view_settings.look = 'AgX - Medium High Contrast'
    scene.world = bpy.data.worlds.new("Studio")
    scene.world.color = (.085, .085, .095)

    def finish(obj, name, color, rough):
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = (*color, 1)
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (*color, 1)
        shader.inputs["Roughness"].default_value = rough
        obj.data.materials.clear()
        obj.data.materials.append(mat)

    finish(scene.designblender.body, "Black lacquer", (.009, .012, .016), .27)
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, -.001))
    floor = bpy.context.object
    floor.hide_set(True)
    finish(floor, "Slate", (.09, .095, .11), .85)
    bpy.ops.mesh.primitive_plane_add(size=8)
    wall = bpy.context.object
    wall.hide_set(True)
    finish(wall, "Backdrop", (.112, .121, .139), .92)

    def add(data):
        obj = bpy.data.objects.new(data.name, data)
        scene.collection.objects.link(obj)
        obj.hide_set(True)
        return obj

    softboxes = []
    for name, pos, energy, width, height in (
            ("Silk", (-1.6, -2.1, 2.7), 260, 1.4, 2.4),
            ("Strip", (1.8, -1, 1.75), 102, .52, 2.1),
            ("Edge", (.45, 1.1, 2.55), 205, 2.1, .45)):
        lamp = bpy.data.lights.new(name, 'AREA')
        lamp.shape = 'RECTANGLE'
        lamp.energy, lamp.size, lamp.size_y = energy, width, height
        softboxes.append((add(lamp), Vector(pos)))

    def aim(obj, pos, target):
        obj.location = pos
        obj.rotation_euler = (Vector(target) - pos).to_track_quat('-Z', 'Y').to_euler()

    for name, angle, target, width in (
            ("back", 180, (0, 0, .93), 2.02),
            ("side", 90, (0, 0, .93), 2.02),
            ("front", 0, (0, 0, .93), 2.02),
            ("collar", 18, (0, 0, 1.51), .57),
            ("lapels", 0, (0, 0, 1.435), .51),
            ("cuff", 39, (.45, -.02, 1.11), .34),
            ("frogs", 25, (.085, -.085, 1.25), .47),
            ("waist", 57, (.112, -.045, 1.167), .43),
            ("portrait", 23, (0, 0, 1.275), 1.01)):
        if views and name not in views:
            continue
        turn = Quaternion((0, 0, 1), math.radians(angle))
        for lamp, point in softboxes:
            aim(lamp, turn @ point, (0, 0, 1.21))
        wall.location = turn @ Vector((0, 1.65, 1.2))
        wall.rotation_euler = (math.pi/2, 0, math.radians(angle))
        camera = bpy.data.cameras.new(name)
        camera.type = 'ORTHO'
        camera.ortho_scale = width
        scene.camera = add(camera)
        aim(scene.camera, Vector(target) + turn @ Vector((0, -5, .32)), target)
        scene.render.filepath = str(folder / (name + ".png"))
        bpy.ops.render.render(write_still=True)


def reset_layer():
    """Resew the active garment in the sample from the inside out."""
    context = bpy.context
    root = state.root(context)
    if root is None or not root.designblender_wear_order:
        raise ValueError("Choose a garment in the saved outfit")
    g = store.load(root)
    state.selection.clear()
    state.selection.update(p.id for p in g.pieces)
    if bpy.ops.designblender.reset_placement() != {'FINISHED'}:
        raise RuntimeError("Could not reset the garment")
    if g.name == "Straight trousers":
        place_trousers(root, g)
    for other, _ in outfit.choices(context.scene, root):
        if other != root:
            inside = other.designblender_wear_order < root.designblender_wear_order
            outfit.choose(root, other, "STILL" if inside else "IGNORE")


def start_sewing():
    reply = api.simulate("Normal", max_steps=2)
    if not reply["result"] or reply["result"]["state"] != "step_limit":
        require(reply)


def restart(path, names):
    # Exercise the saved contact records without moving the exported pose on disk.
    bpy.ops.wm.open_mainfile(filepath=str(path))
    scene = bpy.context.scene
    coat = bpy.data.objects[names[-1]]
    scene.designblender.garment = coat
    worn = [(root.name, mode) for root, mode in outfit.choices(scene, coat)]
    if worn != [(name, "STILL") for name in names[:-1]] + [(coat.name, "SIMULATE")]:
        raise RuntimeError("Check the saved wearing order and Keep Still settings")
    start_sewing()
    require(api.check())
    fit_frogs(coat, bpy.data.objects[names[-2]])
    print("Restarted the coat over the four saved garments", flush=True)
    # Also try the flat cuts over their settled inner garments.
    for name in (names[-1], names[2], names[1]):
        bpy.ops.wm.open_mainfile(filepath=str(path))
        bpy.context.scene.designblender.garment = bpy.data.objects[name]
        reset_layer()
        start_sewing()
        print(f"Reset and started sewing {name}", flush=True)


def build(folder):
    empty_folder(folder)
    require(api.use_body(mannequin="male"))
    meshes = silver.make()
    images = weave.make(folder)
    garments = {}
    for make in (shirt, trousers, waistcoat, belt, jacket):
        start_time = time.monotonic()
        print(f"Cutting {make.__name__}", flush=True)
        root = apply(make())
        garments[make.__name__] = root
        wear_together(garments.values(), outfit)
        fittings(root, meshes)
        decorate(root, images)
        result = require(api.simulate("Normal", timeout_s=1800))
        if make == belt:
            check_belt(root)
        if make == jacket:
            print(f"Sewn in {result['steps']} steps", flush=True)
            support(root)
            cast_frogs(root)
            result = require(api.simulate("Normal", timeout_s=1800))
            fit_frogs(root, garments["belt"])
        elapsed = time.monotonic() - start_time
        print(f"{root.name} settled in {result['steps']} steps, {elapsed:.1f} seconds", flush=True)

    for i, (name, root) in enumerate(garments.items(), 1):
        bpy.context.scene.designblender.garment = root
        require(api.check())
        path = folder / f"{i:02d}-{name}.glb"
        result = require(api.export_sansar(path, facing=facing()))
        print(f"{path.name} has {result['particles']} particles", flush=True)
        surface_parts.refresh(root)

    studio(folder)
    front_view()
    scene = folder / "gothic-suit.blend"
    save_scene(scene)
    restart(scene, [root.name for root in garments.values()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    started = time.monotonic()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if not operator:
        designblender.register()
    try:
        build(args.output.expanduser().resolve())
        print(f"Built the suit in {time.monotonic() - started:.1f} seconds", flush=True)
    finally:
        if not operator:
            designblender.unregister()
