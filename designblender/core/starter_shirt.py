# SPDX-License-Identifier: Apache-2.0
"""A button-front shirt with a yoke, a collar and stand, and long sleeves with cuffs.

Patterns are drawn as seen from the front of the cloth, in meters, with the
origin where the shoulder meets the neck: +Y up, and X zero at the center.
"""

from dataclasses import replace
import math

import numpy as np

from . import (
    body_guides, buttons, checks, curves, document, fabrics, folding, mirroring, picking, placement, sewing, stitches, tacks,
)
from .document import Guide, Interfacing, Placement, Span
from .editing import edge_curve
from .starter_jacket import _around
from .starters import (
    MANUAL_PLACEMENT, StarterError, _arc_curves, _arrange_layout, _bisect_scalar, _build_piece, _check_nonnegative,
    _check_positive, _cubic_from_tangents, _edge_lengths, _max_torso_girth, _patch_pocket, _place_pockets, _set_garment_defaults,
    _slice_closed_loops, _unit, placement_blocked, prepare_body_clearance,
)

_COLLAR_FLARE = 0.11  # extra length at the collar's outer edge
_NECK_LIMIT = 0.7  # deepest neckline as a fraction of the distance to the underarm
_FLIP = np.array([-1.0, 1.0])


# --- Drafting -----------------------------------------------------------------


def _flipped(outline):
    """The mirrored outline, still counterclockwise. Edge k becomes edge n - 1 - k."""
    return [curves.reverse(c * _FLIP) for c in reversed(outline)]


def _sector(arc_length, radius, height, *, widening):
    """A point at `arc_length` along and `height` above the bottom of a bent band."""
    if widening:
        angle, r = arc_length / radius, radius + height
        return np.array([r * math.sin(angle), r * math.cos(angle) - radius])
    angle, r = arc_length / radius, radius - height
    return np.array([r * math.sin(angle), radius - r * math.cos(angle)])


def _sector_arc(a0, a1, radius, height, *, widening):
    """The band's line at `height` between two arc lengths, as a cubic."""
    sign = -1 if widening else 1
    center = (0, sign * radius)
    angles = [sign * (a / radius - math.pi / 2) for a in (a0, a1)]
    return _arc_curves(center, radius - sign * height, *angles, max_step=math.inf)[0]


def _cut_at_height(curve, y):
    """Split a rising curve where it passes height `y`."""
    t = _bisect_scalar(lambda t: float(curves.evaluate(curve, t)[1]), y, 0.0, 1.0)
    return curves.split(curve, t)


def _necklines(neck, run, drop, depth):
    """Share the collar seam between the fronts and the yoke."""
    half_neck = 0.19 * neck
    across = _unit((-drop, -run))

    def neckline(low):
        """From the shoulder to the center, square to both."""
        return _cubic_from_tangents((half_neck, 0.0), across, 0.56 * low, (0.0, -low), (-1, 0), 0.56 * half_neck)

    # On square shoulders share more of the neckline with the yoke.
    # A deep scoop in front alone pulls the stand down over the placket.
    yoke_line = -max(drop + 0.3 * depth, 1.6 * drop)
    level = 0.34 * run - drop
    back_low = max(0.055 * neck, min(0.115 * neck, level, -0.8 * yoke_line))
    back_neck = neckline(back_low)
    wanted = neck / 2 - curves.length(back_neck)
    front_low = _bisect_scalar(lambda d: curves.length(neckline(d)), wanted, 0.5 * half_neck, 3 * half_neck)
    return neckline(front_low), back_neck, yoke_line


def _shirt_size(length, neck):
    return 0.5 * (length / 0.72 + neck / 0.40)  # 1 for an adult


def _cuff_height(size, shortest):
    return min(0.06 * size, 0.2 * shortest)


def draft_shirt(
    chest_girth=0.92,
    hem_girth=0.98,
    length=0.72,
    shoulder_width=0.42,
    neck_girth=0.40,
    armhole_depth=0.22,
    sleeve_length=0.60,
    cuff_girth=0.23,
    ease=0.12,
    sleeve_difference=0.0,
    pockets=False,
    shoulder_drop=None,
    arm_lift=0.0,
    shaping=0.0,
    forearm_slope=0.0,
):
    """Draft on a stand-in body. `neck_girth` is the finished collar.

    `arm_lift` runs from the usual sleeve (0) to arms straight out (1).
    `shaping` blends from a straight shirt to a fitted waist and sleeves.
    `forearm_slope` is the room needed on each side per meter above the cuff.
    """
    chest = _check_positive(chest_girth, "Chest girth") + _check_nonnegative(ease, "Ease")
    hem = _check_positive(hem_girth, "Hem girth") + 0.5 * ease
    length = _check_positive(length, "Length")
    shoulder = _check_positive(shoulder_width, "Shoulder width")
    neck = _check_positive(neck_girth, "Neck girth")
    depth = _check_positive(armhole_depth, "Armhole depth")
    sleeve = _check_positive(sleeve_length, "Sleeve length")
    shortest = _check_positive(sleeve - abs(sleeve_difference) / 2, "Shorter sleeve length")
    cuff = _check_positive(cuff_girth, "Cuff girth")
    if _check_nonnegative(arm_lift, "Arm lift") > 1:
        raise StarterError("Arm lift must be between 0 and 1")
    if _check_nonnegative(shaping, "Shaping") > 1:
        raise StarterError("Shaping must be between 0 and 1")
    # Keep the relaxed cut under raised arms and on the pocket shirt.
    # The stiff patch pulls a fitted front sideways below the chest.
    shaping = 0.0 if pockets else min(shaping, 1 - arm_lift)
    forearm_slope = _check_nonnegative(forearm_slope, "Forearm slope")

    size = _shirt_size(length, neck)
    half_chest, half_hem, half_shoulder = chest / 4, hem / 4, shoulder / 2
    half_neck = 0.19 * neck
    overlap = 0.017 * size  # the button band reaches this far past the center
    if half_shoulder < half_neck + 0.05 * shoulder:
        raise StarterError("Shoulder width must be wider than the neck")
    drop = (0.34 * (half_shoulder - half_neck) if shoulder_drop is None
            else _check_nonnegative(shoulder_drop, "Shoulder drop"))
    under = -(drop + depth)
    if half_chest < half_neck + 0.02 * size or half_shoulder > 1.35 * half_chest:
        raise StarterError("Chest girth is too narrow for these shoulders")
    rise = 0.09 * length  # the hem curves up at the sides
    if -under > 0.8 * (length - rise):
        raise StarterError("Armhole depth is too deep for this garment length")

    neck_point, tip = np.array([half_neck, 0.0]), np.array([half_shoulder, -drop])
    underarm, side = np.array([half_chest, under]), np.array([half_hem, rise - length])
    slope = _unit(tip - neck_point)
    across = np.array([slope[1], -slope[0]])  # square to the shoulder, down into the cloth
    armhole_front = _cubic_from_tangents(
        underarm, (-1, 0), max(0.6 * (half_chest - half_shoulder) + 0.06 * depth, 0.24 * depth), tip, -across, 0.45 * depth)
    armhole_back = _cubic_from_tangents(
        underarm, (-1, 0), max(0.5 * (half_chest - half_shoulder), 0.18 * depth), tip, -across, 0.45 * depth)
    # Limit the flare below the waist to keep the button band straight.
    # The shared side seam comes in by 3/4 of the inset at its midpoint.
    height = under - side[1]
    inset = min(0.030 * size, 0.1 * height, 0.25 * min(half_chest, half_hem)) * shaping
    side_up = np.array([side, side + [-inset, 0.35 * height], underarm + [-inset, -0.35 * height], underarm])

    front_neck, back_neck, yoke_line = _necklines(neck, half_shoulder - half_neck, drop, depth)
    front_low = -front_neck[-1, 1]
    if front_low > _NECK_LIMIT * -under:
        raise StarterError("Neck girth is too large for this armhole depth")

    def shirt_tail(bottom, start):
        return _cubic_from_tangents((start, bottom), (1, 0), 0.5 * (half_hem - start), side, (1, 0), 0.45 * (half_hem - start))

    garment = document.new_garment("Shirt")
    garment.default_fabric = garment.fabrics[0].id

    # The wearer's left front, with the buttonholes. X runs toward the wearer's left.
    front = [
        np.array([[-overlap, -length], [0.25 * half_hem, -length]]),
        shirt_tail(-length, 0.25 * half_hem),
        side_up, armhole_front,
        np.array([tip, neck_point]),
        front_neck,
        np.array([[0.0, -front_low], [-overlap, -front_low]]),
        np.array([[-overlap, -front_low], [-overlap, -length]]),
    ]
    left_front, left_shift = _build_piece(garment, "Left Front", front, notches=[(3, 0.35)])
    right_front, right_shift = _build_piece(garment, "Right Front", _flipped(front), notches=[(4, 0.65)])

    # Back and yoke, seen from behind: X runs toward the wearer's right.
    lower, upper = _cut_at_height(armhole_back, yoke_line)
    half_yoke = float(lower[-1][0])
    # The front has to travel over the chest. Keep the curved tails level
    # in wear without changing the matching side seams.
    back_length = 0.952 * length
    tail = shirt_tail(-back_length, 0.25 * half_hem)
    across_back = np.array([[half_yoke, yoke_line], [-half_yoke, yoke_line]])
    back = [np.array([[-0.25 * half_hem, -back_length], [0.25 * half_hem, -back_length]]), tail, side_up, lower,
            across_back, *_flipped([tail, side_up, lower])]
    # One front mark, two back marks. The back armhole continues over the yoke.
    lower_fraction = curves.length(lower) / curves.length(armhole_back)
    marks = [(3, 0.47), (3, 0.53), (5, 0.47), (5, 0.53)]
    back_piece, _ = _build_piece(garment, "Back", back, notches=[(0, 0.5), *marks], symmetric=True)
    shoulder_up = np.array([tip, neck_point])
    yoke = [curves.reverse(across_back), upper, shoulder_up, back_neck, *_flipped([upper, shoulder_up, back_neck])]
    yoke_piece, _ = _build_piece(garment, "Yoke", yoke, symmetric=True)

    # One-piece sleeves. X runs toward the wearer's back on the left arm.
    to_crown = [curves.length(armhole_front), curves.length(armhole_back)]
    cuff_height = _cuff_height(size, shortest)
    half_wrist = cuff / 2
    marks = [(2, 0.47 * lower_fraction), (2, 0.53 * lower_fraction), (3, 0.65)]
    fullness = 1.01 - 0.01 * arm_lift
    taper = 0.4 - 0.2 * arm_lift  # less room for a bent elbow on a straight arm

    def make_sleeve(name, length, mirror):
        reach = length - cuff_height
        # A raised arm needs the length underneath. Flatten the cap and
        # let the same armhole seam give it more width instead.
        gap = reach - min((0.60 - 0.45 * arm_lift) * depth, 0.4 * reach)

        def cap_side(width):
            return _cubic_from_tangents((-width, gap), (1, 0), 0.42 * width, (0.0, reach), (1, 0), 0.46 * width)

        def underarm_up(width):
            # Keep both handles outside the line from the cuff past the
            # forearm. If even the underarm falls short, keep the full sleeve.
            slope = (width - half_wrist) / gap
            take_in = 0.
            if slope >= forearm_slope:
                take_in = min(0.2 * shaping, slope, max(0., taper - forearm_slope))
            return _cubic_from_tangents((-half_wrist, 0), (take_in - taper, 1), 0.34 * gap,
                                        (-width, gap), (-take_in, 1), 0.34 * gap)

        front, back = [_bisect_scalar(lambda w: curves.length(cap_side(w)), fullness * t, 0.2 * t, 1.2 * t)
                       for t in to_crown]
        outline = [
            np.array([[-half_wrist, 0.0], [half_wrist, 0.0]]),
            underarm_up(back) * _FLIP, cap_side(back) * _FLIP,
            curves.reverse(cap_side(front)), curves.reverse(underarm_up(front)),
        ]
        if mirror:
            outline = [curve * _FLIP for curve in outline]
        return _build_piece(garment, name, outline, notches=marks)[0]

    left_sleeve = make_sleeve("Left Sleeve", sleeve + sleeve_difference / 2, False)
    if sleeve_difference:
        right_sleeve = make_sleeve("Right Sleeve", sleeve - sleeve_difference / 2, True)
    else:
        right_sleeve, = mirroring.mirror_copy(garment, [left_sleeve.id])
    cuff_outline = [np.array(line, float) for line in (
        [[-half_wrist, 0], [half_wrist, 0]], [[half_wrist, 0], [half_wrist, cuff_height]],
        [[half_wrist, cuff_height], [-half_wrist, cuff_height]], [[-half_wrist, cuff_height], [-half_wrist, 0]])]
    left_cuff, cuff_shift = _build_piece(garment, "Left Cuff", cuff_outline)
    right_cuff = garment.piece(mirroring.mirror_copy(garment, [left_cuff.id])[0].id)
    right_cuff.name = "Right Cuff"

    # The stand narrows toward its top, the collar widens toward its edge, so
    # the collar turned down goes around the outside of the stand.
    stand_height = 0.035 * size
    stand_radius = stand_height / 0.035  # the top is 3.5 % shorter than the neckline
    top = neck * (1 - 0.035)
    half = neck / 2
    # Keep the straight center-back seam at the origin of both halves.
    bent = dict(widening=False)
    stand = [
        _sector_arc(-overlap - half, -half, stand_radius, 0, **bent),
        _sector_arc(-half, 0, stand_radius, 0, **bent),
        np.array([_sector(0, stand_radius, h, **bent) for h in (0, stand_height)]),
        _sector_arc(0, -half, stand_radius, stand_height, **bent),
    ]
    corner, low = _sector(-half, stand_radius, stand_height, **bent), _sector(-overlap - half, stand_radius, 0, **bent)
    turn = -half / stand_radius
    along = np.array([math.cos(turn), math.sin(turn)])
    down = np.array([along[1], -along[0]])
    stand.append(_cubic_from_tangents(corner, _unit(-along + 0.7 * down), 0.5 * overlap,
                                      low, down, 0.6 * stand_height))
    left_stand, _ = _build_piece(garment, "Left Collar Stand", stand, keep_origin=True)
    right_stand, _ = _build_piece(garment, "Right Collar Stand", _flipped(stand), keep_origin=True)

    # A short spread collar leaves the neckline free to sew under its points.
    fall, point = 0.033 * size, 0.034 * size
    half_top = top / 2 - 0.012 * size  # free stand ends beside the front button
    collar_radius = fall / _COLLAR_FLARE
    wide = dict(widening=True)
    end = _sector(half_top, collar_radius, 0, **wide)
    turn = half_top / collar_radius
    out, up = np.array([math.cos(turn), -math.sin(turn)]), np.array([math.sin(turn), math.cos(turn)])
    tip_point = end + point * up - 0.48 * point * out
    middle_back = np.array([0.0, fall])
    outer = _cubic_from_tangents(tip_point, _unit(-0.97 * out - 0.26 * up), 0.35 * half_top, middle_back, (-1, 0), 0.45 * half_top)
    collar = [_sector_arc(-half_top, half_top, collar_radius, 0, **wide), np.array([end, tip_point]), outer,
              *_flipped([np.array([end, tip_point]), outer])]
    collar_piece, _ = _build_piece(garment, "Collar", collar, symmetric=True)

    _sew(garment)
    _add_buttons(garment, size, front_low, length, left_shift, right_shift,
                 stand_height, stand_radius, half, half_wrist, cuff_height, cuff_shift)
    # Short threads under the collar keep the tips and back turned down
    # while the shoulder seams draw in. Both ends move with the cloth.
    for way, panel in ((1, left_stand), (-1, right_stand)):
        for distance in (0.029 * size, half - 0.025 * size):
            a = _sector(-way * (half - distance) * 0.965, collar_radius, 0.025 * size, **wide)
            a[1] += _neck_height(collar_piece)
            b = _sector(distance - half, stand_radius, 0.010 * size, **bent) * [way, 1]
            tacks.add(garment, collar_piece.id, a, panel.id, b, length=0.004 * size)
    _topstitch(garment, size)

    _set_garment_defaults(garment, "Cotton Poplin", color=(0.55, 0.66, 0.80))
    fabrics.set_fabric(garment, garment.default_fabric, name="Cotton Poplin")
    if not shaping:
        # Keep the straight shirt's original drape. A sharp fold in the
        # extra cloth at the side can trap the seam at Preview spacing.
        garment.fabrics[0].use_mean_bend()
    garment.particle_distance = round(min(max(0.021 * size, 0.002), 0.25), 4)
    fine = round(min(0.0095 * size, garment.particle_distance), 5)
    for piece in (collar_piece, left_stand, right_stand):
        fabrics.set_piece(garment, [piece.id], particle_distance=fine)
        piece.interfacing = Interfacing(stretch=3.0, bending=70.0)
    for piece in (left_cuff, right_cuff):
        fabrics.set_piece(garment, [piece.id], particle_distance=round(1.5 * fine, 5))
        piece.interfacing = Interfacing(stretch=2.0, bending=20.0)
    for piece in (left_front, right_front, back_piece, yoke_piece):
        piece.interfacing = Interfacing(stretch=1.5, bending=4.0)

    last_row = [right_stand, left_stand]
    if pockets:
        # Keep the pocket on the flatter part of the chest, clear of the armhole.
        span = min(half_hem, half_chest, curves.bounds(armhole_front)[0][0])
        width = min(0.11 * size, 0.54 * span, 0.65 * (length - rise + under))
        if width < 0.07 * size:
            raise StarterError("The front is too narrow or short for a chest pocket")
        top = min(0.63 * under, -front_low - 0.025 * size)
        # As the front settles over the shoulder, the armhole side drops.
        tilt = 0.5 * math.atan2(drop, half_shoulder - half_neck)
        # Center the whole tilted patch, including the part below the opening.
        center = np.array([0.51 * span - 0.55 * width * math.sin(tilt), top]) - left_shift
        pocket = _patch_pocket(garment, left_front, center, width, tilt=tilt)
        pocket.interfacing = Interfacing(stretch=1.5, bending=8.0)
        # A flared front bends below the pocket. Give the patch a finer mesh
        # when the side seam flares by more than one mesh spacing.
        if half_hem - half_chest > garment.particle_distance:
            fabrics.set_piece(garment, [pocket.id], particle_distance=left_cuff.particle_distance)
        last_row.append(pocket)
    _arrange_layout(garment, [[right_front, back_piece, left_front], [yoke_piece, right_sleeve, left_sleeve],
                              [collar_piece, right_cuff, left_cuff], last_row])
    place(garment, _stand_in(half_shoulder, neck, size, sleeve), facing_y=1)
    document.validate(garment)
    return garment


def _named(garment):
    return {piece.name: piece for piece in garment.pieces}


def collar_seam(garment):
    """The seam that the collar turns down at, or None."""
    owners = garment.edge_owners()
    for seam in garment.seams:
        names = {owners[span.edge][0].name for span in seam.a + seam.b}
        if names == {"Collar", "Left Collar Stand", "Right Collar Stand"}:
            return seam
    return None


def _sew(garment):
    """Sew matching edges front to front. Each pair walks the same way."""
    by = _named(garment)

    def span(name, edge, start=0.0, end=1.0):
        return Span(by[name].outline[edge].id, start, end)

    def sew(a, b):
        return sewing.add_seam(garment, [span(*x) for x in a], [span(*x) for x in b])

    back, rev = "Back", (1.0, 0.0)
    # Left front edges: 0 hem, 1 tail, 2 side, 3 armhole, 4 shoulder, 5 neck, 6 band top, 7 front.
    # The right front counts the other way around. Back: 2 and 6 side, 3 and 5 armhole, 4 yoke line.
    # Yoke: 0 back, 1 and 6 armhole, 2 and 5 shoulder, 3 and 4 neck.
    sew([("Left Front", 2)], [(back, 6, *rev)])
    sew([("Right Front", 5, *rev)], [(back, 2)])
    sew([("Left Front", 4, *rev)], [("Yoke", 5)])
    sew([("Right Front", 3)], [("Yoke", 2, *rev)])
    sew([("Yoke", 0)], [(back, 4, *rev)])
    # Sleeve: 0 wrist, 1 back underarm, 2 back cap, 3 front cap, 4 front underarm.
    sew([("Left Front", 3)], [("Left Sleeve", 3, *rev)])
    sew([(back, 5, *rev), ("Yoke", 6, *rev)], [("Left Sleeve", 2)])
    sew([("Right Front", 4, *rev)], [("Right Sleeve", 3, *rev)])
    sew([(back, 3), ("Yoke", 1)], [("Right Sleeve", 2)])
    for side in ("Left", "Right"):
        sew([(f"{side} Sleeve", 1)], [(f"{side} Sleeve", 4, *rev)])
        sew([(f"{side} Sleeve", 0)], [(f"{side} Cuff", 2, *rev)])
        sew([(f"{side} Cuff", 1)], [(f"{side} Cuff", 3, *rev)])
    # Left stand: 0 and 1 neck, 2 center back, 3 top, 4 rounded end. The right one counts back.
    left, right = "Left Collar Stand", "Right Collar Stand"
    sew([("Left Front", 6, *rev), ("Left Front", 5, *rev), ("Yoke", 4, *rev)], [(left, 0), (left, 1)])
    sew([("Yoke", 3, *rev), ("Right Front", 2, *rev), ("Right Front", 1, *rev)], [(right, 3), (right, 4)])
    sew([(left, 2)], [(right, 2, *rev)])
    half_collar = _edge_lengths(by['Collar'])[0] / 2
    portion = min(1.0, half_collar / _edge_lengths(by[left])[3])
    seam = sew([(left, 3, portion, 0.0), (right, 1, 1.0, 1.0 - portion)], [("Collar", 0)])
    base, height, top = _edge_lengths(by[left])[1:4]
    fall = _fall(by['Collar'])
    taper = math.asin((base - top) / (math.pi * height))
    flare = math.asin(min(0.9, _COLLAR_FLARE * top / (math.pi * fall)))
    # Match the turn to the drafted flare, without stretching the outer edge.
    seam.fold = document.Fold(math.pi - flare + taper, "valley")


def _add_buttons(garment, size, front_low, length, left_shift, right_shift,
                 stand_height, stand_radius, half, half_wrist, cuff_height, cuff_shift):
    by = _named(garment)
    wide, slit = 0.0115 * size, 0.0145 * size
    paired = []
    # Fasten down to the start of the curved tail so the fronts hang together.
    first, last = -front_low - 0.075 * length, -0.90 * length
    for y in np.linspace(first, last, 6):
        button = buttons.add(garment, by["Right Front"].id, tuple(np.array([0.0, y]) - right_shift), diameter=wide)
        hole = buttons.add(garment, by["Left Front"].id, tuple(np.array([0.0, y]) - left_shift), buttonhole=True,
                           rotation=math.pi / 2, length=slit)
        paired.append((button, hole))
    at = _sector(-half, stand_radius, 0.45 * stand_height, widening=False)
    button = buttons.add(garment, by["Right Collar Stand"].id, tuple(at * _FLIP), diameter=wide)
    hole = buttons.add(garment, by["Left Collar Stand"].id, tuple(at), buttonhole=True, length=slit)
    paired.append((button, hole))
    for button, hole in paired:
        buttons.fasten(garment, {button.id}, {hole.id})
    cuff = by["Left Cuff"]
    buttons.add(garment, cuff.id, tuple(np.array([half_wrist - 0.012 * size, 0.5 * cuff_height]) - cuff_shift), diameter=wide)


def _topstitch(garment, size):
    by = _named(garment)
    thread = dict(color=(0.62, 0.71, 0.83), thickness=0.0004 * size, length=0.0026 * size, gap=0.0009 * size)

    def sew(name, edges, offset, label):
        stitches.add_stitch(garment, [by[name].outline[e].id for e in edges], label, offset=offset * size, **thread)

    sew("Collar", [1, 2, 3, 4], 0.006, "Collar Edge")
    sew("Left Front", [7], 0.003, "Front Edge")
    sew("Left Front", [7], 0.031, "Placket")
    sew("Left Front", [0, 1], 0.008, "Hem")
    sew("Right Front", [6, 7], 0.008, "Hem")
    sew("Back", [0, 1, 7], 0.008, "Hem")
    sew("Yoke", [0], 0.0025, "Yoke")
    for side in ("Left", "Right"):
        sew(f"{side} Cuff", [0], 0.006, "Cuff Edge")


# --- Measuring and placing ----------------------------------------------------


def _left(facing_y):
    """The wearer's left."""
    return np.array([-float(facing_y), 0.0, 0.0])


def _stand_in(half_shoulder, neck, size, sleeve):
    """Guides of a plain body facing +Y, for a shirt that has none to fit."""
    upright = (1.0, 0.0, 0.0, 0.0)
    guides = [Guide("guide-1", "Torso", (0.0, 0.0, 0.84 * size), upright, 0.62 * size, 0.19 * size, 0.2 * size),
              Guide("guide-2", "Neck", (0.0, 0.0, 1.46 * size), upright, 0.1 * size, neck / math.tau, neck / math.tau)]
    for i, (name, way) in enumerate((("Left Arm", 1), ("Right Arm", -1)), 3):
        axis = np.array([way * 0.66, 0.0, -0.75])
        guides.append(Guide(f"guide-{i}", name, (way * 0.9 * half_shoulder, 0.0, 1.4 * size),
                            body_guides._limb_rotation(axis), sleeve, 0.1 * size, 0.08 * size))
    return guides


def _neck_loop(vertices, triangles, z, near):
    """The body's outline around `near` (x, y) at height z, or None."""
    loops = _slice_closed_loops(vertices, triangles, np.array([0.0, 0.0, 1.0]), float(z), 1e-9)
    around = [loop for loop in loops if np.linalg.norm((loop.min(axis=0) + loop.max(axis=0))[:2] / 2 - near) < np.ptp(loop, axis=0).max()]
    return max(around, key=len) if around else None


def _girth(loop):
    return float(np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1).sum())


def _neck_slices(neck, vertices, triangles):
    """(height, loop) up the neck from its base."""
    near = np.array(neck.location[:2])
    result = []
    for z in neck.location[2] + neck.length * np.linspace(-0.2, 0.9, 23):
        loop = _neck_loop(vertices, triangles, z, near)
        if loop is not None:
            result.append((float(z), loop))
    return result


def _waist_girth(torso, vertices, triangles):
    """Widest waist section, only when the whole band has a clear outline."""
    widest = 0.
    for z in torso.location[2] + torso.length * np.linspace(0.28, 0.45, 5):
        loops = _slice_closed_loops(vertices, triangles, np.array([0., 0., 1.]), z, 1e-9 * torso.length)
        waist = next((p for p in loops if picking.contains(np.vstack((p, p[0]))[:, :2], torso.location[:2])), None)
        if waist is None:
            return None
        # Ignore arms to either side. Another shell across the torso could
        # extend beyond the waist, regardless of how finely it was meshed.
        lo, hi = waist[:, 0].min(), waist[:, 0].max()
        if any(p is not waist and p[:, 0].max() >= lo and p[:, 0].min() <= hi for p in loops):
            return None
        widest = max(widest, _girth(waist))
    return widest


def _forearm_slope(arms, body, cuff, height, size):
    """Steepest line from the cuff seam that clears both forearms."""
    slope = 0.
    for arm in arms:
        axis = placement.rotation_matrix(arm.rotation)[:, 2]
        for part in np.linspace(0.25, 0.85, 13):
            above = (1 - part) * arm.length - height
            if above <= 0:
                break
            at = np.asarray(arm.location) + part * arm.length * axis
            section = _around(body, at, axis, 0.25 * arm.length)
            if not section:
                return 0.4  # Keep the relaxed sleeve if a section is missing.
            slope = max(slope, (section[0] + 0.003 * size - cuff) / (2 * above))
    return float(slope)


def _fit_guides(guides):
    by = {g.name: g for g in guides}
    if not {"Torso", "Neck", "Left Arm", "Right Arm"} <= by.keys():
        raise StarterError("Shirt needs a torso, a neck and two arms to fit")
    return by


def _arm_lift(slope):
    """Blend in a lower cap from 45 degrees out to horizontal."""
    below_horizontal = math.asin(min(1.0, slope))
    lift = max(0.0, 1 - below_horizontal / (math.pi / 4))
    return lift ** 2 * (3 - 2 * lift)


def _extra_reach(slope):
    """Extra length for a tall cap within 30 degrees of horizontal."""
    return 0.1 * max(0.0, 1 - 2 * slope)


def measurements(guides, tshirt, vertices=None, triangles=None):
    """Shirt measurements for a fitted body, starting from the T-shirt's."""
    by = _fit_guides(guides)
    torso, neck = by["Torso"], by["Neck"]
    arms = [by["Left Arm"], by["Right Arm"]]
    size = tshirt["ease"] / 0.08
    clear = body_guides.CLEARANCE_FRACTION * 1.7 * size
    girth = math.tau * max(neck.start_radius - clear, 0.6 * neck.start_radius)
    slices = _neck_slices(neck, vertices, triangles) if vertices is not None else []
    if slices:
        girth = min(_girth(loop) for _, loop in slices)
    collar = girth + 0.055 * size
    if slices:
        # A circular placement must clear the widest part of an oval neck.
        radius = min(np.linalg.norm((loop - (loop.min(0) + loop.max(0)) / 2)[:, :2], axis=1).max()
                     for _, loop in slices)
        collar = max(collar, math.tau * 1.10 * radius + 0.023 * size)
    wide = max(abs(a.location[0] - torso.location[0]) for a in arms) * 2
    wrist = math.tau * float(np.mean([max(a.end_radius - clear, 0.4 * a.end_radius) for a in arms]))
    cuff = min(wrist, 0.22 * size) + 0.03 * size
    sleeve_ease = 0.028 * size
    if vertices is not None:
        # Measure the last few centimeters of forearm under the closed cuff.
        girths = []
        for a in arms:
            axis = placement.rotation_matrix(a.rotation)[:, 2]
            for part in np.linspace(0.90, 1.0, 5):
                at = np.asarray(a.location) + part * a.length * axis
                section = _around((vertices, triangles), at, axis, 0.25 * a.length)
                if section:
                    girths.append(section[0])
        if girths:
            forearm = max(girths)
            cuff = forearm + min(0.30 * forearm, 0.05 * size)
            # A slim arm needs less extra length to go around the elbow.
            sleeve_ease = min(sleeve_ease, max(0., forearm - 0.135 * size))
    # Stop at the armholes. A loop wider than the distance between the
    # arm guides runs around the arms too, even if we clip off its ends.
    upper = _max_torso_girth(vertices, triangles, torso.location[2] + 0.65 * torso.length,
                             torso.location[2] + 0.76 * torso.length, torso.location[0], samples=6, max_width=wide)
    chest = max(tshirt["chest_girth"], upper or 0.)
    slopes = [abs(placement.rotation_matrix(a.rotation)[2, 2]) for a in arms]
    # Both sleeves share the armhole shape. Keep room for the lower arm.
    raised = _arm_lift(max(slopes))
    # Bring the seam back to the joint as both arms come up.
    shoulder = max(1.1 * wide, 0.42 * chest)
    shoulder += raised * (wide - shoulder)
    shoulder = min(max(shoulder, 0.38 * collar * 1.35 + 0.1 * size), 0.5 * chest)
    run = shoulder / 2 - 0.19 * collar
    drop = 0.34 * run
    if vertices is not None:
        # Cut through the surface so a broad face counts even without a vertex here.
        points = vertices - neck.location

        def height(x):
            normal = np.array([1., 0., 0.])
            tops = (loop[:, 2].max() for at in (-x, x)
                    for loop in _slice_closed_loops(points, triangles, normal, at, 1e-9 * size))
            return max((z for z in tops if z < 0.45 * neck.length), default=None)

        inner, outer = height(0.19 * collar + 0.08 * run), height(shoulder / 2 - 0.23 * run)
        if outer is None:  # The seam can reach beyond the edge of a narrow form.
            outer = height(shoulder / 2 - 0.5 * run)
        if inner is not None and outer is not None:
            # On a square shoulder the seam may extend beyond the flat top.
            # Share that drop between the shoulder and the sleeve cap.
            tip = height(shoulder / 2)
            if tip is not None:
                outer = min(outer, (inner + tip) / 2)
            drop = min(0.55 * run, max(0.0, inner - outer))
    # Keep the seam just below the arm. A deep armhole can trap a fold
    # between the sleeve and the side when the arms hang close to the body.
    underarm = max(neck.location[2] - a.location[2] + 1.1 * a.start_radius for a in arms)
    nominal = 0.9 * tshirt["armhole_depth"]
    depth = max(underarm - drop, nominal - 0.015 * size, min(nominal, underarm))
    # Carry the extra width for a high armhole down to the last button.
    # The draft adds all of Ease at the chest and only half at the hem.
    extra = 4 * max(0, nominal - depth) * (1 - raised)
    ease = 0.095 * size + extra
    # With a low cap the opening wraps the upper arm more directly.
    depth += raised * (max(underarm - drop, 0.75 * nominal) - depth)
    if raised:
        # Leave room for the front scoop, including rounding in the redo fields.
        front_neck, _, _ = _necklines(collar, run, drop, depth)
        depth = max(depth, -front_neck[-1, 1] / _NECK_LIMIT - drop + 0.001 * size)

    # Keep room below the last button. Allow for the flare over the hips
    # before taking in a narrow waist.
    hem = max(tshirt["hem_girth"], chest + 0.08 * size + 0.5 * extra)
    shaping = 0.0
    # The higher arm needs the room to reach, even with a tall shared cap.
    lift = _arm_lift(min(slopes))
    if vertices is not None and lift < 0.99:
        waist = _waist_girth(torso, vertices, triangles)
        if waist is not None:
            spare = chest - waist - (hem - chest)
            shaping = (1 - lift) * min(1.0, max(0.0, (spare / size - 0.02) / 0.04))

    # Lowering both caps already gives the underarms more length. Only
    # the higher arm needs extra reach for the part the cap can't cover.
    sleeve_ease *= 1 - 0.5 * raised
    shoulder_z = neck.location[2] - max(drop, 0.30 * run)
    shared = _extra_reach(max(slopes))
    lengths = [a.length + max(0, shoulder_z - a.location[2]) * slope + a.length * (_extra_reach(slope) - shared)
               for a, slope in zip(arms, slopes)]
    length = 1.1 * torso.length
    sleeve = float(np.mean(lengths)) + sleeve_ease
    difference = float(lengths[0] - lengths[1]) if abs(lengths[0] - lengths[1]) > .005 * size else 0.0
    forearm_slope = 0.
    if shaping:
        height = _cuff_height(_shirt_size(length, collar), sleeve - abs(difference) / 2)
        forearm_slope = _forearm_slope(arms, (vertices, triangles), cuff, height, size)
    return {
        "chest_girth": chest,
        "hem_girth": hem,
        "shaping": float(shaping),
        "length": length,
        "shoulder_width": shoulder,
        "shoulder_drop": float(drop),
        "neck_girth": collar,
        "armhole_depth": float(depth),
        "arm_lift": float(raised),
        "sleeve_length": sleeve,
        "sleeve_difference": difference,
        "forearm_slope": forearm_slope,
        "cuff_girth": cuff,
        "ease": float(ease),
    }


def _collar_seat(neck, radius, height, fall, facing_y, vertices, triangles):
    """(center, tilt) of the neckline ring around the body's neck.

    It sits as low as it can without touching the body, lower in front.
    """
    front = np.array([0.0, float(facing_y), 0.0])
    base = np.array(neck.location, float)
    plain = base + [0.0, 0.0, 0.3 * neck.length], math.radians(18)
    if vertices is None:
        return plain
    reach = 2.2 * radius
    corners = vertices[triangles]
    near = (np.linalg.norm(corners[:, :, :2] - base[:2], axis=2).min(axis=1) < reach) & (
        np.abs(corners[:, :, 2] - base[2]).min(axis=1) < neck.length + reach)
    body = vertices, triangles[near]
    turn = np.linspace(0, math.tau, 48, endpoint=False)
    count = len(turn)
    ring = [(0.0, radius), (height, 0.965 * radius), (1.08 * height, 1.03 * radius),
            (height - 0.95 * fall, radius + 0.4 * fall)]
    faces = []
    for row in range(len(ring) - 1):
        for k in range(count):
            a, b = row * count + k, row * count + (k + 1) % count
            faces += [(a, b, a + count), (b, b + count, a + count)]
    faces = np.array(faces)
    side = np.cross(front, [0.0, 0.0, 1.0])
    slices = _neck_slices(neck, vertices, triangles)
    centers = [(loop.min(0) + loop.max(0)) / 2 for z, loop in slices
               if 0.35 * neck.length <= z - base[2] <= 0.85 * neck.length]
    angles = (10, 15, 20, 25, 30, 5, 0)
    if len(centers) >= 2:
        lean = centers[-1] - centers[0]
        # A steeper tilt can put a shoulder stitch through a collar point.
        preferred = min(15, math.degrees(math.atan2(float(lean @ front), lean[2])))
        angles = sorted(angles, key=lambda a: abs(a - preferred))
    for z, loop in slices:
        # Leave room below the stand for the shoulder seams to draw in
        # without trapping the turned collar against a broad chest.
        if z < neck.location[2] + 0.3 * neck.length:
            continue
        middle = (loop.min(axis=0) + loop.max(axis=0)) / 2
        if np.linalg.norm((loop - middle)[:, :2], axis=1).max() > 1.02 * radius:
            continue  # still on the shoulders
        for degrees in angles:
            tilt = math.radians(degrees)
            axis = math.sin(tilt) * front + math.cos(tilt) * np.array([0.0, 0.0, 1.0])
            ahead = np.cross(axis, side)
            ahead *= math.copysign(1.0, float(ahead @ front))
            points = np.concatenate([
                middle + h * axis + r * (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * ahead) for h, r in ring])
            if not checks.check_surface_crossings(points, faces, *body).count:
                return middle, tilt
    return plain


def place(garment, guides, facing_y=1, vertices=None, triangles=None):
    """Put the pieces around the body: the collar on the neck, the rest close below it.

    `vertices` and `triangles` are the body's surface, if there is one.
    """
    fitted = [
        Guide(garment.new_id("guide"), g.name, tuple(map(float, g.location)), tuple(map(float, g.rotation)),
              float(g.length), float(g.start_radius), float(g.end_radius))
        for g in guides if g.name in body_guides.GUIDE_NAMES
    ]
    given = _fit_guides(fitted)
    garment.guides = fitted
    torso, neck = given["Torso"], given["Neck"]
    by = _named(garment)
    front, up, left = np.array([0.0, float(facing_y), 0.0]), np.array([0.0, 0.0, 1.0]), _left(facing_y)

    stand, collar = by["Left Collar Stand"], by["Collar"]
    lengths = _edge_lengths(stand)
    neckline, overlap, height = 2 * lengths[1], lengths[0], lengths[2]
    radius = neckline / math.tau
    fall = _fall(collar)
    center, tilt = _collar_seat(neck, radius, height, fall, facing_y, vertices, triangles)
    axis = math.sin(tilt) * front + math.cos(tilt) * up
    turned = body_guides.matrix_to_quat(np.column_stack([left, np.cross(axis, left), axis]))
    slack = 0.03 * radius  # the collar starts this far above its stand

    def cone(name, middle, start, end, slant):
        guide = Guide(garment.new_id("guide"), name, tuple(map(float, middle)), turned,
                      math.sqrt(max(slant ** 2 - (end - start) ** 2, 1e-12)), start, end)
        garment.guides.append(guide)
        return guide

    top = 2 * lengths[3] / math.tau
    stand_guide = cone("Collar Stand", center, radius, top, height)
    rise = math.sqrt(max(height ** 2 - (radius - top) ** 2, 0.0))
    # Before the fold draws the collar onto the stand, keep its upright
    # placement above the head so the open seam is clear of the chin.
    start = center + (rise + slack) * axis
    if vertices is not None:
        start[2] = vertices[:, 2].max() + radius
    collar_guide = cone("Collar", start, top, (1 + _COLLAR_FLARE) * top, fall)

    def on_cone(piece, guide, around, origin):
        """Keep the band's original cone chart after centering its pattern."""
        piece.placement = Placement(guide=guide.id, around=around)
        step = 1e-5 * guide.start_radius
        points = placement.positions(garment, piece, np.array([origin, np.add(origin, (step, 0.0))]))
        at, along = placement.closest_on_guide(guide, points[0])
        _, tx, ty, _ = placement.guide_frame(guide, at, along)
        tangent = _unit(points[1] - points[0])
        piece.placement = Placement(guide=guide.id, around=at, height=along,
                                    tilt=math.atan2(float(tangent @ ty), float(tangent @ tx)))

    ahead = math.pi / 2 if np.cross(axis, left) @ front > 0 else -math.pi / 2
    # Start both halves on the same line at center back. A slightly gentler
    # bend brings the wearer's left around the outside at the button.
    gap = max(2 * fabrics.find_fabric(garment, garment.default_fabric).thickness,
              0.05 * stand.particle_distance)
    by["Right Collar Stand"].placement = Placement(guide=stand_guide.id, around=ahead + math.pi)
    stand.placement = Placement(guide=stand_guide.id, around=ahead + math.pi, wrap=radius / (radius + gap / 2))
    on_cone(collar, collar_guide, ahead + math.pi, np.array([0.0, -_neck_height(collar)]))

    def highest(piece):
        return max(p[1] for p in piece.points.values())

    back, yoke = by["Back"], by["Yoke"]
    width = np.ptp([p[0] for p in back.points.values()])
    # A wide torso guide can put the side stitches across the sleeves.
    # Roll both halves around the ribs, leaving two mesh intervals open.
    # A raised sleeve cap needs the wider space between the panels.
    arms = [given["Left Arm"], given["Right Arm"]]
    close_fit = vertices is not None and not any(
        _extra_reach(abs(placement.rotation_matrix(a.rotation)[2, 2])) for a in arms)
    if close_fit:
        r = max(1.06 * width, width + 2 * garment.particle_distance) / math.pi
        wrap = 1.0
    else:
        r = max(torso.start_radius, torso.end_radius, 1.06 * width / math.pi)
        wrap = min(1.0, (2.25 * r / width) ** 4)
    barrel = Guide(garment.new_id("guide"), "Shirt", torso.location, torso.rotation, torso.length, r, r)
    garment.guides.append(barrel)
    shoulder = center[2] - torso.location[2]
    front_angle = math.atan2(front[1], front[0])
    # Keep the same bend as the back where the chest allows it.
    depth = 0.0
    front_guide = barrel
    if vertices is not None:
        close = ((np.abs(vertices[:, 0] - torso.location[0]) < 0.65 * r)
                 & (vertices[:, 2] < center[2]) & (vertices[:, 2] > center[2] - 1.1 * torso.length))
        if close.any():
            # Leave space for the tips to swing over the closing neckline.
            depth = max(2.2 * radius, r if close_fit else 0.6 * r,
                        np.max((vertices[close] - torso.location) @ front) + 0.09 * r)
            # A deep waist needs a gentler bend to keep the sides forward.
            bend = r if close_fit and depth <= r else max(1.55 * r, 2 * depth)
            origin = np.array(torso.location) + (depth - bend) * front
            front_guide = Guide(garment.new_id("guide"), "Placket", tuple(origin), torso.rotation, torso.length, bend, bend)
            garment.guides.append(front_guide)
    # Lower the fronts to clear the tilted stand. On a shared cylinder a
    # drop of more than one mesh interval pulls the short side stitches
    # uphill and can pinch the sleeve. Start the sides level in that case.
    yoke_gap = 0.1 * radius
    drop = 0.5 * math.tan(tilt) * depth
    if close_fit and depth == r and drop > garment.particle_distance:
        drop = yoke_gap
    for name, sign in (("Left Front", 1), ("Right Front", -1)):
        piece = by[name]
        line = max(sign * -p[0] for p in piece.points.values()) - overlap
        offset = 0.05 * radius * front if sign > 0 else np.zeros(3)
        piece.placement = Placement(guide=front_guide.id, around=front_angle + sign * line / front_guide.start_radius,
                                    height=shoulder - highest(piece) - drop, location=tuple(offset))
    _place_pockets(garment, by)
    for piece in (yoke, back):
        piece.placement = Placement(guide=barrel.id, around=front_angle + math.pi,
                                    height=shoulder - highest(piece), wrap=wrap)
        shoulder -= np.ptp([p[1] for p in piece.points.values()]) + yoke_gap

    if close_fit:
        # The side seam ends at the bottom of the armhole on the back.
        underarm = r * math.sin(back.points[back.outline[2].end][0] / r)
    for side, guide in zip(("Left", "Right"), arms if facing_y < 0 else reversed(arms)):
        sleeve, cuff = by[f"{side} Sleeve"], by[f"{side} Cuff"]
        rotation = placement.rotation_matrix(guide.rotation)
        out = left if side == "Left" else -left
        outward = out + 0.9 * up
        local = rotation.T @ outward
        around = math.atan2(local[1], local[0])
        turn = None
        slide = 0.
        if vertices is not None:
            axis = rotation[:, 2]
            if close_fit:
                # Wrap most of the sleeve under the arm. Leave the edges
                # short of the side seam, even with extra ease.
                width = np.ptp([p[0] for p in sleeve.points.values()])
                limit = width / (0.65 * math.tau)
                if guide.start_radius > limit:
                    # Move past the back by up to one mesh interval. More
                    # would pull the cuff too far down the wrist.
                    inset = underarm - abs(guide.location[0] - torso.location[0])
                    slide = min(garment.particle_distance, max(0., inset))
                    # Other starters measure the arm from its fitted guide.
                    guide = replace(guide, id=garment.new_id("guide"), name=sleeve.name, start_radius=limit)
                    garment.guides.append(guide)
            # Split the offset of a bent arm between the elbow and wrist.
            wrist = np.asarray(guide.location) + 0.95 * guide.length * axis
            section = _around((vertices, triangles), wrist, axis, 0.25 * guide.length)
            if section:
                loop = section[1]
                delta = (loop.min(0) + loop.max(0)) / 2 - wrist
                guide.location = tuple(guide.location + 0.5 * delta)
            # Leave room for the bend at the wrist, even with a close-fitting cuff.
            opening = max(_edge_lengths(cuff)[0], 0.50 * guide.length)
            guide.end_radius = min(guide.end_radius, 1.32 * opening / math.tau)
            # Swing the cap clear of the shoulder about the wrist. Translating
            # the whole sleeve would leave its seam across the forearm.
            across = _unit(np.cross(axis, outward))
            top = np.cross(across, axis)
            tilted = _unit(axis - (0.10 * guide.start_radius + slide) / guide.length * top)
            turn = np.column_stack([np.cross(across, tilted), across, tilted]) @ np.column_stack([top, across, axis]).T
        sleeve.placement, cuff.placement = _arm(guide, sleeve, cuff, around, turn,
                                                shirt=garment if close_fit and not slide else None)
        sleeve.placement.height += slide
        cuff.placement.height += slide
    document.validate(garment)


def _arm(guide, sleeve, cuff, around, turn, *, old=False, shirt=None):
    crown = max(p[1] for p in sleeve.points.values())
    wrist = min(p[1] for p in sleeve.points.values())
    high_cuff = max(p[1] for p in cuff.points.values())
    # Clear the armpit without gravity. Start the cuff near the wrist.
    gap = 0.01 * guide.length
    end = guide.length + gap
    if old:
        gap, end = 0.03 * guide.length, 0.99 * guide.length
    at_wrist = end - (crown - wrist + 2 * high_cuff)
    shoulder = 0.02 * guide.length
    start = min(shoulder, at_wrist)
    if turn is not None and not old:
        # A long sleeve may need to slide clear of the yoke. Stop at
        # the shoulder unless the sides wrap back underneath the arm.
        slope = abs(placement.rotation_matrix(guide.rotation)[2, 2])
        close = min(shoulder, at_wrist + guide.length * _extra_reach(slope))
        # Beyond two thirds of a turn the sleeve edges can catch the
        # side seam. Limit the extra slide to that much cloth.
        width = np.ptp([p[0] for p in sleeve.points.values()])
        under = max(0.0, width - math.tau * guide.start_radius * 2 / 3)
        slide = min(0.12 * guide.length, 0.7 * guide.start_radius) * _arm_lift(slope)
        start = max(close, start + min(slide, under))

    def wrap(piece, at):
        lo, hi = picking.piece_bounds(piece)
        slope = (guide.end_radius - guide.start_radius) / guide.length
        r = guide.start_radius + slope * at
        fraction = min(1.0, 0.85 * math.tau * r / float(hi[0] - lo[0]))
        return Placement(guide=guide.id, around=around, height=float(at), tilt=math.pi, wrap=fraction)

    arm = wrap(sleeve, start + crown)
    if turn is not None:
        pivot = np.asarray(guide.location) + guide.length * placement.rotation_matrix(guide.rotation)[:, 2]
        origin = placement.guide_frame(guide, around, arm.height)[0]
        arm.rotation = body_guides.matrix_to_quat(turn)
        arm.location = tuple((turn - np.eye(3)) @ (origin - pivot))
    band = wrap(cuff, start + crown - wrist + gap + high_cuff)
    if shirt is None or arm.wrap == 1.0 or band.height >= guide.length:
        return arm, band

    # When the sleeve is wide enough to hit the wrap limit, its inside seam
    # can fold flat as the sides close. If the corners clear the shirt, take
    # up slack towards the wrist without swinging the cap farther out.
    barrel = next((g for g in shirt.guides if g.name == "Shirt"), None)
    if barrel is not None:
        corners = placement.positions(shirt, replace(sleeve, placement=arm), list(sleeve.points.values()))
        if np.min(np.abs(corners[:, 0] - barrel.location[0])) > barrel.start_radius:
            shift = min(shirt.particle_distance, guide.length - band.height)
            arm.height += shift
            band.height += shift
    return arm, band


def starting_sleeves(garment, mesh, positions):
    """Refit untouched sleeves from before sew-first on the simulation copy."""
    by = _named(garment)
    if 'Collar' not in by or 'Yoke' not in by:
        return positions
    guides = {g.id: g for g in garment.guides}
    result = positions
    for side in ('Left', 'Right'):
        pair = by.get(side + ' Sleeve'), by.get(side + ' Cuff')
        if any(p is None or p.state != 'active' or p.id not in mesh.pieces or not p.placement for p in pair):
            continue
        arm, cuff = (p.placement for p in pair)
        guide = guides.get(arm.guide)
        if not guide or cuff.guide != guide.id or guide.name not in ('Left Arm', 'Right Arm'):
            continue
        turn = placement.rotation_matrix(arm.rotation)
        old = _arm(guide, *pair, arm.around, turn, old=True)
        if any(replace(p.placement, location=q.location, rotation=q.rotation) != q
               or not np.allclose(p.placement.location, q.location, rtol=0, atol=1e-9)
               or not np.allclose(p.placement.rotation, q.rotation, rtol=0, atol=1e-9)
               for p, q in zip(pair, old)):
            continue
        rows = [mesh.vertex_piece == mesh.pieces.index(p.id) for p in pair]
        if any(not np.allclose(positions[own], placement.positions(garment, p, mesh.rest[own]),
                               rtol=0, atol=2e-7) for p, own in zip(pair, rows)):
            continue
        if result is positions:
            result = positions.copy()
        for p, own, new in zip(pair, rows, _arm(guide, *pair, arm.around, turn, shirt=garment)):
            result[own] = placement.positions(garment, replace(p, placement=new), mesh.rest[own])
    return result


def _fall(collar):
    """The collar's height at the center back."""
    ys = [p[1] for p in collar.points.values() if abs(p[0]) < 1e-9]
    return max(ys) - _neck_height(collar)


def _neck_height(collar):
    edge = collar.outline[0]
    return float(curves.evaluate(edge_curve(collar, edge), 0.5)[1])


def folds(garment):
    """The fold lines that start folded: the collar over its stand."""
    seam = collar_seam(garment)
    return [seam.id] if seam is not None else []


def _clear_panels(garment, mesh, positions, skin, guide):
    """Keep the two fronts and pocket together, and each sleeve with its cuff."""
    panels = [p for p in garment.pieces if p.placement.guide == guide.id]
    ids = [mesh.pieces.index(p.id) for p in panels]
    own = np.isin(mesh.vertex_piece, ids)
    moving = np.isin(mesh.triangle_piece, ids)
    if guide.name == 'Placket':
        around = sum(p.placement.around for p in panels if p.name.endswith(' Front')) / 2
        name = 'fronts'
    else:
        # A low sleeve can cross the back even after both clear the body.
        if not checks.check_cloth_crossings(positions, mesh.triangles, moving=moving).count:
            return
        around = panels[0].placement.around
        name = 'sleeve'
    step = 0.025 * guide.start_radius * placement.guide_frame(guide, around, 0)[3]
    start = positions[own]
    for distance in range(17):
        delta = distance * step
        positions[own] = start + delta
        if not placement_blocked(mesh, positions, moving, skin, 0.008 * guide.length):
            if guide.name == 'Placket':
                guide.location = tuple(map(float, guide.location + delta))
            else:
                for piece in panels:
                    piece.placement.location = tuple(map(float, piece.placement.location + delta))
            return
    raise StarterError(f"Cannot clear the shirt {name}. " + MANUAL_PLACEMENT)


def seat_collar(garment, mesh, vertices=None, triangles=None):
    """Return the folded start, raising the collar just enough to clear.

    Accept either a prepared clearance surface or its vertices and triangles.
    The upright collar can meet a chin even when the turned-down collar fits.
    Test the folded shape, keeping the stand and collar together.
    """
    positions = np.empty((len(mesh.rest), 3))
    for i, pid in enumerate(mesh.pieces):
        piece = garment.piece(pid)
        own = mesh.vertex_piece == i
        positions[own] = placement.positions(garment, piece, mesh.rest[own])
    skin = prepare_body_clearance(vertices, triangles) if vertices is not None else None
    if skin is not None:
        placket = next((g for g in garment.guides if g.name == 'Placket'), None)
        if placket is not None:
            _clear_panels(garment, mesh, positions, skin, placket)
        sleeves = {p.placement.guide for p in garment.pieces if p.name.endswith(' Sleeve')}
        for guide in garment.guides:
            if guide.id in sleeves:
                _clear_panels(garment, mesh, positions, skin, guide)
        vertices, triangles = skin.verts, skin.tris
    ids = folds(garment)
    angle = folding.signed(garment, ids[0])
    collar = {p.id for p in garment.pieces if 'Collar' in p.name}
    indices = [i for i, pid in enumerate(mesh.pieces) if pid in collar]
    own = np.isin(mesh.vertex_piece, indices)
    moving = np.isin(mesh.triangle_piece, indices)
    faces = mesh.triangles[moving]
    # After checking the surface, one vertex per connected panel detects
    # a panel entirely inside the closed body.
    samples = [np.flatnonzero(mesh.vertex_piece == i)[0] for i in indices]
    height = max(g.length for g in garment.guides if g.name == 'Collar Stand')
    turn = folding.Turn(garment, mesh, positions, ids)
    folded = [turn.shape(angle, extra) for extra in (0, turn.gap)]
    folded = [shape for shape in folded if not checks.check_cloth_crossings(shape, faces).count]
    if not folded:
        raise StarterError("The collar and stand cross. Adjust the neckline or mesh spacing")
    for rise in np.linspace(0, 1.5 * height, 16):
        delta = np.array([0.0, 0.0, rise])
        for shape in folded:
            target = shape.copy()
            target[own] += delta
            if checks.check_cloth_crossings(target, mesh.triangles, moving=moving).count:
                continue
            if vertices is not None and (checks.check_surface_crossings(target, faces, vertices, triangles).count
                                         or checks.check_body_penetration(vertices, triangles, target[samples]).count):
                continue
            for guide in garment.guides:
                if guide.name in ('Collar Stand', 'Left Collar Stand', 'Collar'):
                    guide.location = tuple(map(float, np.asarray(guide.location) + delta))
            return target
    raise StarterError("The folded collar has no room. Adjust the neckline or placement")
