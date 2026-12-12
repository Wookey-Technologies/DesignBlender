# SPDX-License-Identifier: Apache-2.0
"""Drafting and placement for the Hooded Jacket starter.

Numpy only, no bpy. Pieces are drawn as seen from outside the garment: a left
piece is the one on the wearer's left. Every piece is placed on a guide, so the
whole jacket can be turned and moved with its guides.
"""

import math

import numpy as np

from . import body_guides, curves, document, fabrics, measure, mirroring, picking, placement, sewing, starters
from .document import Guide, Placement, Span
from .starters import StarterError, _build_piece, _check_nonnegative, _check_positive, _cubic_from_tangents

_MIRROR = np.array([-1.0, 1.0])
_CUFF_RATIO = 1.45
_HEM_RATIO = 0.98
_BENDS = (0.5, 0.25)

# Standing body used when no guides fit. Garment frame, meters: front toward +Y.
_PLAIN_GUIDES = (
    ("Torso", (0.0, 0.0, -0.36), (0.0, 0.0, 1.0), 0.60, 0.19, 0.20),
    ("Neck", (0.0, 0.0, 0.24), (0.0, 0.0, 1.0), 0.05, 0.12, 0.10),
    ("Left Arm", (0.18, 0.0, 0.12), (0.68, 0.0, -0.73), 0.44, 0.10, 0.07),
    ("Right Arm", (-0.18, 0.0, 0.12), (-0.68, 0.0, -0.73), 0.44, 0.10, 0.07),
    ("Left Leg", (0.09, 0.0, -0.36), (0.0, 0.0, -1.0), 0.75, 0.12, 0.09),
    ("Right Leg", (-0.09, 0.0, -0.36), (0.0, 0.0, -1.0), 0.75, 0.12, 0.09),
)


def default_measurements(scale=1.0):
    """Proportional measurements in meters; 1.0 is a 1.7 m body."""
    s = _check_positive(scale, "Scale", minimum=1e-3)
    return {
        "chest_girth": 0.94 * s, "hem_girth": 0.96 * s, "length": 0.64 * s,
        "shoulder_width": 0.42 * s, "neck_width": 0.18 * s, "armhole_depth": 0.24 * s,
        "sleeve_length": 0.56 * s, "cuff_girth": 0.20 * s, "band_width": 0.06 * s,
        "hood_height": 0.35 * s, "hood_depth": 0.24 * s, "ease": 0.16 * s,
    }


# --- Drafting -----------------------------------------------------------------


def _solve_width(curve, target, low, high):
    """The width at which `curve(width)` has the wanted length."""
    if not curves.length(curve(low)) <= target <= curves.length(curve(high)):
        raise StarterError("The sleeve or hood does not fit these measurements")
    return starters._bisect_scalar(lambda w: curves.length(curve(w)), target, low, high, steps=40)


def _body_half(half_hem, half_chest, half_shoulder, half_neck, length, armhole, neck_drop, scoop):
    """Hem, side, armhole, shoulder and neck of one half, from the center line outward."""
    slope = 0.30 * (half_shoulder - half_neck)
    tip = np.array([half_shoulder, length - slope])
    under = np.array([half_chest, length - slope - armhole])
    neck = np.array([half_neck, length])
    center = np.array([0.0, length - neck_drop])
    along = (neck - tip) / np.linalg.norm(neck - tip)
    down = np.array([along[1], -along[0]])  # square to the shoulder, into the piece
    down = down if down[1] < 0 else -down
    inset = half_chest - half_shoulder
    return [
        np.array([[0.0, 0.0], [half_hem, 0.0]]),
        _cubic_from_tangents((half_hem, 0.0), (0.0, 1.0), 0.35 * under[1], under, (0.0, 1.0), 0.35 * under[1]),
        _cubic_from_tangents(under, (-1.0, 0.0), max(0.75 * inset, 0.0) + scoop, tip, -down, 0.5 * armhole),
        np.array([tip, neck]),
        _cubic_from_tangents(neck, down, 0.55 * neck_drop, center, (-1.0, 0.0), 0.58 * half_neck),
    ]


def _cap(width, under, top):
    """Half a sleeve cap, from the underarm at x = -width up to the shoulder."""
    return _cubic_from_tangents((-width, under), (1.0, 0.0), 0.40 * width, (0.0, top), (1.0, 0.0), 0.42 * width)


def _hood_side(neck, height, depth):
    """Neck, back, crown and face edges of a hood side, with the face toward -X."""
    rise = 0.16 * neck

    def neck_edge(width):
        return _cubic_from_tangents((0.0, 0.0), (1.0, -0.22), 0.36 * width, (width, rise), (1.0, 0.42), 0.34 * width)

    width = _solve_width(neck_edge, neck, 0.6 * neck, 1.1 * neck)
    back = np.array([0.97 * depth, 0.60 * height])
    face = np.array([-0.06 * depth, 0.93 * height])
    return [
        neck_edge(width),
        _cubic_from_tangents((width, rise), (0.10, 1.0), 0.18 * height, back, (0.02, 1.0), 0.14 * height),
        _cubic_from_tangents(back, (-0.02, 1.0), 0.28 * height, face, (-1.0, -0.16), 0.52 * depth),
        _cubic_from_tangents(face, (-0.02, -1.0), 0.30 * height, (0.0, 0.0), (0.10, -1.0), 0.30 * height),
    ]


def draft_jacket(
    chest_girth=0.94, hem_girth=0.96, length=0.64, shoulder_width=0.42, neck_width=0.18,
    armhole_depth=0.24, sleeve_length=0.56, cuff_girth=0.20, band_width=0.06,
    hood_height=0.35, hood_depth=0.24, ease=0.16, pockets=False,
):
    """Draft a zipped jacket with a three-panel hood, sleeves, cuffs and a hem band.

    `length` and `sleeve_length` include the bands. Girths are of the body; the
    ease is added to the chest and hem, and to neither band.
    """
    for label, value in (
        ("Chest girth", chest_girth), ("Hem girth", hem_girth), ("Length", length),
        ("Shoulder width", shoulder_width), ("Neck width", neck_width), ("Armhole depth", armhole_depth),
        ("Sleeve length", sleeve_length), ("Cuff girth", cuff_girth), ("Band width", band_width),
        ("Hood height", hood_height), ("Hood depth", hood_depth),
    ):
        _check_positive(value, label)
    ease = _check_nonnegative(ease, "Ease")
    s = length / 0.64
    half_chest, half_neck = 0.25 * (chest_girth + ease), 0.5 * neck_width
    half_hem, half_shoulder = 0.25 * (hem_girth + ease), 0.5 * shoulder_width
    body_length = length - band_width
    if half_shoulder <= half_neck + 0.02 * s:
        raise StarterError("Shoulder width must be wider than neck width")
    if half_chest <= half_shoulder:
        raise StarterError("Shoulder width is too wide for this chest girth")
    if armhole_depth + 0.12 * s >= body_length:
        raise StarterError("Armhole depth is too deep for this garment length")

    block = (half_hem, half_chest, half_shoulder, half_neck, body_length, armhole_depth)
    front_half = _body_half(*block, 0.50 * neck_width, 0.05 * armhole_depth)
    back_half = _body_half(*block, 0.13 * neck_width, 0.0)

    garment = document.new_garment("Hooded Jacket")

    def add(name, outline, **options):
        piece, _ = _build_piece(garment, name, outline, **options)
        return piece

    # Edges: 0 hem, 1 side, 2 armhole, 3 shoulder, 4 neck, 5 center front.
    front = [*front_half, np.array([front_half[4][-1], (0.0, 0.0)])]
    left, shift = _build_piece(garment, "Left Front", front, notches=[(2, 0.4)])
    mirror = [left.id]
    if pockets:
        # The side stays between its hem and underarm widths.
        span = min(half_hem, half_chest)
        room = min(front_half[1][-1, 1], front_half[4][-1, 1])
        width = min(0.16 * s, 0.58 * span, 0.64 * room)
        if 0.58 * span < 0.08 * s:
            girth = "Chest Girth" if half_chest <= half_hem else "Hem Girth"
            raise StarterError(f"The front is too narrow for pockets. Increase {girth} or reduce Length")
        if width < 0.08 * s:
            raise StarterError("The front is too short for pockets. Reduce Armhole Depth or increase Length")
        center = np.array([0.43 * span, 0.18 * room + 1.1 * width]) - shift
        pocket = starters._patch_pocket(garment, left, center, width)
        mirror.append(pocket.id)
    right = mirroring.mirror_copy(garment, mirror)[0]
    # Edges: 0 hem, 1 side, 2 armhole, 3 shoulder, 4 and 5 neck, 6 shoulder, 7 armhole, 8 side.
    hem = np.array([[-half_hem, 0.0], [half_hem, 0.0]])
    back = add("Back", [hem, *back_half[1:], *(curves.reverse(c * _MIRROR) for c in back_half[:0:-1])],
               notches=[(0, 0.5), (2, 0.36), (2, 0.42), (7, 0.58), (7, 0.64)], symmetric=True)

    # One-piece sleeve. Seen from outside a left sleeve, the front is at -X.
    cap_height = 0.50 * armhole_depth
    sleeve = sleeve_length - band_width
    under = sleeve - cap_height
    if under < 0.04 * s:
        raise StarterError("Sleeve length is too short for the armhole depth")
    widths = []
    for half in (front_half, back_half):
        arm = 1.015 * curves.length(half[2])
        widths.append(_solve_width(lambda w: _cap(w, under, sleeve), arm, 0.3 * arm, arm))
    wrist = min(0.5 * _CUFF_RATIO * cuff_girth, 0.9 * min(widths))
    # Edges: 0 hem, 1 back underarm, 2 back cap, 3 front cap, 4 front underarm.
    left_sleeve = add("Left Sleeve", [
        np.array([[-wrist, 0.0], [wrist, 0.0]]),
        np.array([[wrist, 0.0], [widths[1], under]]),
        _cap(widths[1], under, sleeve) * _MIRROR,
        curves.reverse(_cap(widths[0], under, sleeve)),
        np.array([[-widths[0], under], [-wrist, 0.0]]),
    ], notches=[(2, 0.42), (2, 0.48), (3, 0.55)], center_x=True)
    right_sleeve = mirroring.mirror_copy(garment, [left_sleeve.id])[0]

    # Bands are cut shorter than the edges they gather in.
    def band(name, width, **options):
        w, h = 0.5 * width, 0.5 * band_width
        return add(name, [np.array(c) for c in (
            [(-w, -h), (w, -h)], [(w, -h), (w, h)], [(w, h), (-w, h)], [(-w, h), (-w, -h)])], **options)

    left_cuff = band("Left Cuff", cuff_girth, center_x=True)
    right_cuff = mirroring.mirror_copy(garment, [left_cuff.id])[0]
    hem_band = band("Hem Band", _HEM_RATIO * hem_girth, notches=[(2, 0.5)], symmetric=True)

    # Three-panel hood. The neck edge takes the whole neckline, front to front.
    front_neck, back_neck = curves.length(front_half[4]), curves.length(back_half[4])
    gusset = 0.40 * hood_depth
    neck_gusset = min(0.80 * gusset, 1.2 * back_neck)
    left_hood = add("Left Hood", _hood_side(front_neck + back_neck - 0.5 * neck_gusset, hood_height, hood_depth))
    right_hood = mirroring.mirror_copy(garment, [left_hood.id])[0]
    run = sum(curves.length(starters.edge_curve(left_hood, e)) for e in left_hood.outline[1:3])
    a, b = 0.5 * neck_gusset, 0.5 * gusset
    tall = math.sqrt(run * run - (b - a) ** 2)
    # Edges: 0 neck, 1 and 3 long sides, 2 face.
    strip = add("Center Hood", [np.array(c) for c in (
        [(-a, 0.0), (a, 0.0)], [(a, 0.0), (b, tall)], [(b, tall), (-b, tall)], [(-b, tall), (-a, 0.0)])],
        symmetric=True)

    def whole(piece, edge, flip=False):
        return Span(piece.outline[edge].id, *((1.0, 0.0) if flip else (0.0, 1.0)))

    def sew(a, b):
        return sewing.add_seam(garment, a, b)

    part = 0.5 * neck_gusset / back_neck  # of each back neck half, sewn to the center panel
    sides = ((left, left_sleeve, left_cuff, left_hood, 8, 7, 6, 5),
             (right, right_sleeve, right_cuff, right_hood, 1, 2, 3, 4))
    for front, arm, cuff, hood, side, armhole, shoulder, neck in sides:
        flip = neck == 5  # these back edges run the other way
        sew([whole(front, 1)], [whole(back, side, flip)])
        sew([whole(front, 3)], [whole(back, shoulder, flip)])
        sew([whole(arm, 4)], [whole(arm, 1, True)])
        sew([whole(arm, 3)], [whole(front, 2, True)])
        sew([whole(arm, 2)], [whole(back, armhole, flip)])
        sew([whole(arm, 0)], [whole(cuff, 2, True)])
        sew([whole(cuff, 3)], [whole(cuff, 1, True)])
        edge = back.outline[neck].id
        rest = Span(edge, 1.0, part) if neck == 5 else Span(edge, 0.0, 1.0 - part)
        sew([whole(hood, 0)], [whole(front, 4, True), rest])
        sew([whole(hood, 1), whole(hood, 2)], [whole(strip, 3, True) if hood is left_hood else whole(strip, 1)])
    sew([whole(strip, 0)], [Span(back.outline[5].id, part, 0.0), Span(back.outline[4].id, 1.0, 1.0 - part)])
    sew([whole(hem_band, 2, True)], [whole(left, 0), whole(back, 0), whole(right, 0, True)])
    zipper = sew([whole(hem_band, 1), whole(right, 5, True)], [whole(hem_band, 3, True), whole(left, 5, True)])
    sewing.set_zipper(garment, [zipper.id], width=0.006 * s, color=(0.55, 0.56, 0.58))

    _arrange(garment, strip, left_hood, right_hood)
    starters._set_garment_defaults(garment, "Jersey Knit", color=(0.16, 0.25, 0.33))
    fabrics.set_fabric(garment, garment.default_fabric, name="Sweatshirt Fleece", density=0.30,
                       stretch_warp=900.0, stretch_weft=700.0, shear=90.0,
                       bend_warp=2.0e-5, bend_weft=1.6e-5, thickness=0.0010)
    rib = fabrics.add_fabric(garment, "Jersey Knit")
    fabrics.set_fabric(garment, rib.id, name="Rib Knit", density=0.32, stretch_warp=500.0, stretch_weft=350.0,
                       bend_warp=1.5e-5, bend_weft=1.2e-5, thickness=0.0010, color=(0.10, 0.16, 0.21))
    fabrics.set_piece(garment, [left_cuff.id, hem_band.id], fabric=rib.id)
    garment.particle_distance = round(0.025 * s, 4)
    place(garment, plain_guides(s))
    # Without a fitted body the pieces stand free, so they move with the garment.
    return starters.prepare_for_save(garment)


def is_band_gather(garment, seam, length_a, length_b):
    """Recognize complete rib joins that still have the drafted take-up."""
    if seam.zipper or any({s.start, s.end} != {0., 1.} for s in seam.a + seam.b):
        return False
    owners = garment.edge_owners()
    for short, long, rib, cloth in ((seam.a, seam.b, length_a, length_b), (seam.b, seam.a, length_b, length_a)):
        if len(short) != 1 or rib >= cloth:
            continue
        band, edge = owners[short[0].edge]
        if len(band.outline) != 4 or edge != band.outline[2] or not any(
                f.id == band.fabric and f.name.startswith("Rib Knit") for f in garment.fabrics):
            continue
        panels = [owners[s.edge][0] for s in long]
        if any(s.edge != p.outline[0].id for s, p in zip(long, panels)):
            continue
        # The ends meet each other on a cuff and the front zipper on the hem.
        # A similar length ratio on an unrelated strip isn't a jacket gather.
        ends = {band.outline[1].id, band.outline[3].id}
        join = next((s for s in garment.seams if s.enabled and ends <= {e.edge for e in s.a + s.b}), None)
        if not join:
            continue
        counts = [len(p.outline) for p in panels]
        if counts == [5] and not join.zipper and len(join.a) == len(join.b) == 1:
            return math.isclose(cloth, _CUFF_RATIO * rib)
        if counts == [6, 9, 6] and join.zipper:
            # Both the fitted and the manual draft use 16 cm of ease per 6 cm of rib.
            height = curves.length(starters.edge_curve(band, band.outline[1]))
            return math.isclose(cloth, rib / _HEM_RATIO + height * (0.16 / 0.06), rel_tol=1e-7)
    return False


def _arrange(garment, strip, left_hood, right_hood):
    """Lay the pattern out with the hood above the body pieces it joins."""
    by_name = {p.name: p for p in garment.pieces}
    starters._arrange_layout(garment, [
        [left_hood, strip, right_hood],
        [by_name[n] for n in ("Right Front", "Back", "Left Front")],
        [by_name[n] for n in ("Right Sleeve", "Left Sleeve")],
        [by_name[n] for n in ("Right Cuff", "Hem Band", "Left Cuff")],
        [p for p in garment.pieces if p.name.endswith(" Pocket")],
    ])


# --- Measuring a body ---------------------------------------------------------


def _loops(body, point, axis):
    """Closed sections of the body through a point."""
    if body is None:
        return []
    verts, tris = body
    size = float(np.linalg.norm(np.ptp(verts, axis=0)))
    return starters._slice_closed_loops(verts, tris, np.asarray(axis, float), float(np.dot(axis, point)), 1e-11 * size)


def _around(body, point, axis, reach):
    """Length and points of the section that surrounds a point, or None."""
    found = [(float(np.linalg.norm(loop.mean(axis=0) - point)), loop) for loop in _loops(body, point, axis)]
    found = [item for item in found if item[0] <= reach]
    if not found:
        return None
    loop = min(found, key=lambda item: item[0])[1]
    return float(np.linalg.norm(np.roll(loop, -1, axis=0) - loop, axis=1).sum()), loop


class _Frame:
    """Landmarks of a standing body, from its fitted guides and surface."""

    def __init__(self, guides, facing_y, body):
        by_name = {g.name: g for g in guides}
        missing = [n for n in ("Torso", "Neck", "Left Arm", "Right Arm") if n not in by_name]
        if missing:
            raise StarterError(f"Fitted human guides need a {missing[0]} guide")
        self.body = body
        self.front = np.array([0.0, float(facing_y), 0.0])
        self.left = np.cross(self.front, (0.0, 0.0, -1.0))
        self.torso, self.neck = by_name["Torso"], by_name["Neck"]
        arms = sorted((by_name["Left Arm"], by_name["Right Arm"]), key=lambda g: -np.dot(g.location, self.left))
        self.arms = [(g, placement.rotation_matrix(g.rotation)[:, 2]) for g in arms]
        self.crotch = self.torso.location[2]
        self.shoulder = self.crotch + self.torso.length
        self.s = self.torso.length / 0.60
        self.center = np.array([self.torso.location[0], self.torso.location[1], 0.0])
        self._head()

    def _head(self):
        """Top, middle, half width and depth of the head."""
        s, base = self.s, self.neck.location[2] + self.neck.length
        middle, top = np.array(self.neck.location), base + 0.23 * s
        half, depth = 0.078 * s, 0.20 * s
        if self.body is not None:
            verts = self.body[0]
            head = verts[(verts[:, 2] > base + 0.04 * s) & (np.abs(verts[:, 0] - middle[0]) < 0.30 * s)]
            if len(head) > 3:
                low, high = head.min(axis=0), head.max(axis=0)
                middle, top = 0.5 * (low + high), float(high[2])
                half, depth = 0.5 * float(high[0] - low[0]), float(high[1] - low[1])
        self.head_top, self.head_half, self.head_depth = top, half, depth
        self.head = np.array([middle[0], middle[1], top - 0.5 * depth])

    def neck_base(self, apart):
        """Highest point beside the neck, this far out from the middle."""
        if self.body is not None:
            verts = self.body[0]
            beside = (np.abs(np.abs((verts - self.head) @ self.left) - apart) < 0.02 * self.s)
            below_ears = self.neck.location[2] + self.neck.length + 0.02 * self.s
            z = verts[beside & (verts[:, 2] < below_ears), 2]
            if len(z):
                return float(z.max())
        return self.shoulder

    def wrist(self, side):
        """Middle of the wrist, its girth and its furthest point from the middle."""
        guide, axis = self.arms[side]
        point = np.array(guide.location) + 0.97 * guide.length * axis
        section = _around(self.body, point, axis, 0.15 * self.s)
        if section is None:
            return point, math.tau * 0.45 * guide.end_radius, 0.5 * guide.end_radius
        girth, loop = section
        middle = 0.5 * (loop.min(axis=0) + loop.max(axis=0))
        return middle, girth, float(np.linalg.norm(loop - middle, axis=1).max())

    def torso_section(self, z):
        """Girth and half width of the middle of the body at a height."""
        point = np.array([self.center[0], self.center[1], z])
        parts = [loop for loop in _loops(self.body, point, (0.0, 0.0, 1.0))
                 if abs(loop[:, 0].mean() - point[0]) < 0.16 * self.s]
        radius = max(self.torso.start_radius, self.torso.end_radius)
        if not parts:
            return math.tau * 0.80 * radius, 0.92 * radius
        points = np.concatenate(parts)
        near = points[np.linalg.norm(points[:, :2] - point[:2], axis=1) <= 1.05 * radius]
        points = near if len(near) > 3 else points
        section = points[:, :2] - point[:2]
        hull = section[measure._hull_2d(section)]
        girth = float(np.linalg.norm(np.roll(hull, -1, axis=0) - hull, axis=1).sum())
        return girth, float(np.linalg.norm(hull, axis=1).max())


def measurements(guides, vertices=None, triangles=None):
    """Jacket measurements in meters for a body with fitted human guides."""
    body = None if vertices is None or triangles is None else (np.asarray(vertices, float), np.asarray(triangles, int))
    f = _Frame(guides, 1, body)
    s, torso = f.s, f.torso
    z_hem = f.crotch + 0.06 * torso.length
    chest = max(f.torso_section(z)[0] for z in f.crotch + torso.length * np.linspace(0.50, 0.72, 5))
    hem = max(f.torso_section(z)[0] for z in np.linspace(z_hem, z_hem + 0.10 * torso.length, 4))
    belly = max(f.torso_section(z)[0] for z in f.crotch + torso.length * np.linspace(0.15, 0.50, 6))
    necks = [_around(body, (f.neck.location[0], f.neck.location[1], z), (0.0, 0.0, 1.0), 0.12 * s)
             for z in f.shoulder + s * np.linspace(0.02, 0.10, 5)]
    neck = min((n[0] for n in necks if n is not None), default=0.36 * s)
    neck_width = neck / math.pi + 0.065 * s
    span = float(np.dot(np.subtract(f.arms[0][0].location, f.arms[1][0].location), f.left))
    shoulder = max(span + 0.03 * s, neck_width + 0.16 * s)
    chest = max(chest, belly, 2.0 * shoulder)
    wrist = max(f.wrist(i)[1] for i in (0, 1))
    reach = min(g.length for g, _ in f.arms)
    return {
        "chest_girth": chest, "hem_girth": max(hem, 0.80 * chest),
        "length": f.shoulder + 0.02 * s - z_hem,
        "shoulder_width": shoulder, "neck_width": neck_width,
        "armhole_depth": max(0.235 * s, 2.2 * min(g.start_radius for g, _ in f.arms) * 0.95),
        "sleeve_length": 1.04 * reach + 0.02 * s,
        "cuff_girth": max(1.12 * wrist, 0.12 * s), "band_width": 0.06 * s,
        "hood_height": f.head_top - f.shoulder + 0.055 * s,
        "hood_depth": max(1.18 * f.head_depth, 0.22 * s), "ease": 0.16 * s,
    }


# --- Placement ----------------------------------------------------------------


def plain_guides(scale):
    """Guides of a simple standing body around the garment's own origin."""
    return [Guide(f"guide-{i}", name, tuple(scale * v for v in where),
                  (1.0, 0.0, 0.0, 0.0) if name in ("Torso", "Neck") else body_guides._limb_rotation(axis),
                  scale * length, scale * r0, scale * r1)
            for i, (name, where, axis, length, r0, r1) in enumerate(_PLAIN_GUIDES, 1)]


def _size(piece):
    low, high = picking.piece_bounds(piece)
    return high - low


def place(garment, guides, facing_y=1, vertices=None, triangles=None):
    """Arrange the jacket clear of a body using its fitted human guides."""
    body = None if vertices is None or triangles is None else (np.asarray(vertices, float), np.asarray(triangles, int))
    f = _Frame(guides, facing_y, body)
    s, up = f.s, np.array([0.0, 0.0, 1.0])
    piece = {p.name: p for p in garment.pieces}
    garment.guides = [Guide(garment.new_id("guide"), g.name, tuple(map(float, g.location)), tuple(map(float, g.rotation)),
                            float(g.length), float(g.start_radius), float(g.end_radius)) for g in guides]
    front = math.atan2(f.front[1], f.front[0])
    left = front + 0.5 * math.pi

    def guide(name, origin, axes, length, start, end=None):
        rotation = body_guides.matrix_to_quat(np.column_stack(axes))
        item = Guide(garment.new_id("guide"), name, tuple(float(v) for v in origin), rotation,
                     float(length), float(start), float(start if end is None else end))
        garment.guides.append(item)
        return item.id

    level = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), up)

    # Body pieces stand around the torso, hems level and shoulders just above the body.
    lift = 0.035 * s
    body_height = _size(piece["Back"])[1]
    z_hem = f.shoulder + lift - body_height
    zs = np.linspace(z_hem, f.crotch + 0.62 * f.torso.length, 8)
    width = _size(piece["Back"])[0]
    radius = max(max(f.torso_section(z)[1] for z in zs) + 0.020 * s, 1.04 * 2.0 * width / math.tau)
    jacket = guide("Jacket", (f.center[0], f.center[1], z_hem), level, body_height, radius)
    gap = 0.006 * s
    for name, sign in (("Left Front", 1.0), ("Right Front", -1.0)):
        size = _size(piece[name])
        piece[name].placement = Placement(
            guide=jacket, around=front + sign * (0.5 * size[0] + gap) / radius, height=0.5 * size[1])
    piece["Back"].placement = Placement(guide=jacket, around=front + math.pi, height=0.5 * body_height)
    starters._place_pockets(garment, piece)

    band = piece["Hem Band"]
    length, tall = _size(band)
    z_band = z_hem - 0.010 * s - 0.5 * tall
    hem_radius = max(max(f.torso_section(z)[1] for z in (z_band - 0.5 * tall, z_band, z_band + 0.5 * tall)) + 0.015 * s,
                     (length + 2.0 * gap) / math.tau)
    hem = guide("Hem Band", (f.center[0], f.center[1], z_band - 0.5 * tall), level, tall, hem_radius)
    band.placement = Placement(guide=hem, around=front + math.pi, height=0.5 * tall)

    # Sleeves and cuffs wrap the arms from above; their seams close underneath.
    for side, name in enumerate(("Left", "Right")):
        arm, axis = f.arms[side]
        top = up - float(up @ axis) * axis
        if np.linalg.norm(top) < 1e-3:
            top = f.left * (1.0 if side == 0 else -1.0)
        top /= np.linalg.norm(top)
        axes = (top, np.cross(axis, top), axis)
        sleeve, cuff = piece[f"{name} Sleeve"], piece[f"{name} Cuff"]
        tall = _size(sleeve)[1]
        tube = guide(f"{name} Sleeve", arm.location, axes, arm.length, arm.start_radius, arm.end_radius)
        # Start down the arm, far enough to stay out of the body pieces.
        edge = np.concatenate([starters.edge_curve(sleeve, e) for e in sleeve.outline])
        for start in s * np.arange(0.02, 0.30, 0.01):
            sleeve.placement = Placement(guide=tube, height=start + 0.5 * tall, tilt=math.pi)
            away = placement.positions(garment, sleeve, edge)[:, :2] - f.center[:2]
            if np.linalg.norm(away, axis=1).min() > radius + 0.010 * s:
                break
        wrist, _, reach = f.wrist(side)
        wide, tall_cuff = _size(cuff)
        ring = max(reach + 0.020 * s, arm.end_radius + 0.020 * s, 1.06 * wide / math.tau)
        from_shoulder = float(np.dot(wrist - np.array(arm.location), axis))
        middle = from_shoulder - 0.5 * tall_cuff
        origin = wrist + (middle - 0.5 * tall_cuff - from_shoulder) * axis
        loop = guide(f"{name} Cuff", origin, axes, tall_cuff, ring)
        cuff.placement = Placement(guide=loop, height=0.5 * tall_cuff, tilt=math.pi)

    # The hood starts as an open box around the head: flat sides, and the center
    # panel bent over the crown. Its seams all close toward the middle.
    side, strip = piece["Left Hood"], piece["Center Hood"]
    depth, height = _size(side)
    run = _size(strip)[1]
    apart = max(f.head_half + 0.020 * s, 0.5 * _size(strip)[0] + 0.020 * s)
    top = max(f.head_top + 0.030 * s, f.neck_base(apart) + 0.015 * s + height)
    # Far enough back for the face edges to stay inside the front pieces.
    reach = math.sqrt(max(radius ** 2 - apart ** 2, 0.0)) - 0.015 * s - 0.5 * depth
    middle = f.head + min(-0.06 * depth, reach - float((f.head - f.center) @ f.front)) * f.front
    walls = guide("Hood Sides", (middle[0], middle[1], top - height), level, height, apart)
    for name, around in (("Left Hood", left), ("Right Hood", left + math.pi)):
        piece[name].placement = Placement(guide=walls, around=around, height=0.5 * height, wrap=0.0)
    bend = run / math.pi
    center = np.array([middle[0], middle[1], top - bend]) - 0.5 * _size(strip)[0] * f.left
    crown = guide("Hood Crown", center, (up, f.front, f.left), _size(strip)[0], bend)
    strip.placement = Placement(guide=crown, around=math.radians(50.0) - 0.5 * run / bend,
                                height=0.5 * _size(strip)[0], tilt=-0.5 * math.pi)
    document.validate(garment)


def jacket_guides(garment):
    """The fitted jacket cylinders, including numbered guides after a merge."""
    return {g.id: g for g in garment.guides if g.name == "Jacket" or g.name.startswith("Jacket ")}


def _distance_set(guide, place):
    # Distance moves the panel along its normal. The automatic clearance
    # adjustment can instead push a shoulder up or sideways around the body.
    if not any(place.location):
        return False
    normal = placement.guide_frame(guide, place.around, place.height)[3]
    return np.allclose(place.location, (place.location @ normal) * normal, rtol=0, atol=1e-10)


def shoulder_groups(garment, mesh, piece_ids):
    """Find selected fronts with sewn patches and their back on the same jacket guide."""
    selected = set(piece_ids)
    guides = jacket_guides(garment)
    if not guides:
        return
    panels = {}
    for i, pid in enumerate(mesh.pieces):
        place = garment.piece(pid).placement
        if (pid in selected and place and place.guide in guides and place.wrap == 1 and place.tilt == 0
                and math.isclose(place.height, 0.5 * guides[place.guide].length)
                and np.allclose(place.rotation, (1., 0., 0., 0.))):
            panels[i] = place

    # Use the sewing to keep two jackets apart even if they share a guide.
    patches, joined = {}, {i: set() for i in panels}
    for chain in mesh.chains:
        a, b = mesh.vertex_piece[[chain.a[0], chain.b[0]]]
        if a not in panels or b not in panels or panels[a].guide != panels[b].guide:
            continue
        if chain.gap:
            patches[a], patches[b] = b, a
        else:
            joined[a].add(b)
            joined[b].add(a)
    for i, place in panels.items():
        fronts = joined[i].intersection(patches)
        if i in patches or len(fronts) != 2 or abs(math.cos(place.around)) > 1e-7:
            continue
        a, b = sorted(fronts)
        if abs(math.remainder(panels[a].around + panels[b].around - 2 * place.around, math.tau)) > 1e-7:
            continue
        guide = guides[place.guide]
        if any(_distance_set(guide, panels[k]) for k in (i, a, b)):
            continue
        if any(abs(math.remainder(panels[k].around - panels[patches[k]].around, math.tau)) > 1e-7 for k in fronts):
            continue
        yield guide, (i, a, b, patches[a], patches[b])


def shoulder_bend(guide, points):
    """Displacement towards the jacket's middle in the upper quarter of the guide."""
    _, normal, up = placement.rotation_matrix(guide.rotation).T
    delta = points - guide.location
    amount = np.clip(4 * (delta @ up / guide.length - 0.75), 0, 1)
    return (amount * (delta @ normal))[:, None] * normal


def starting_bend(guide, placed, current):
    """Recognize an untouched shoulder when the paper pattern changes size."""
    bend = shoulder_bend(guide, placed)
    return next((f for f in _BENDS if np.allclose(current, placed - f * bend, rtol=0, atol=2e-7)), None)


def _blocked(mesh, result, moving, skin, margin):
    """Check each moving patch with its boundary triangles, then against all cloth."""
    from . import checks
    for piece in np.unique(mesh.triangle_piece[moving]):
        faces = mesh.triangles[moving & (mesh.triangle_piece == piece)]
        rows, local = np.unique(faces, return_inverse=True)
        points = result[rows]
        low, high = points.min(0) - margin, points.max(0) + margin
        nearby = np.flatnonzero(((skin.t_min <= high) & (skin.t_max >= low)).all(1))
        blocked, _ = starters._piece_body_overlap_info(points, local.reshape(-1, 3), skin, nearby, margin)
        if blocked:
            return True
    return checks.check_cloth_crossings(result, mesh.triangles, moving=moving).count > 0


def close_shoulders(garment, mesh, positions, skin, group, *, lift_hood=False):
    """Bring the shoulders together before gravity pulls the jacket down."""
    jacket, pieces = group
    rows = np.isin(mesh.vertex_piece, pieces)
    bend = shoulder_bend(jacket, positions[rows])
    result = positions.copy()
    shifts = []
    if lift_hood:
        # Only a fresh draft needs its hood raised. Reset already uses the raised guides.
        guides = {g.name: g for g in garment.guides}
        sides, crown = guides["Hood Sides"], guides["Hood Crown"]
        up = placement.rotation_matrix(jacket.rotation)[:, 2]
        top = jacket.location @ up + jacket.length + 0.05 * guides["Torso"].length + sides.length
        for guide, depth in ((sides, sides.length), (crown, crown.start_radius)):
            shift = max(0., top - depth - guide.location @ up) * up
            shifts.append((guide, shift))
            for i, pid in enumerate(mesh.pieces):
                if garment.piece(pid).placement.guide == guide.id:
                    result[mesh.vertex_piece == i] += shift

    # A broad back may need a gentler bend or the entire starting guide.
    for fraction in _BENDS:
        result[rows] = positions[rows] - fraction * bend
        changed = (result != positions).any(axis=1)
        moving = changed[mesh.triangles].any(axis=1)
        if _blocked(mesh, result, moving, skin, 0.25 * garment.particle_distance):
            continue
        for guide, shift in shifts:
            guide.location = tuple(map(float, guide.location + shift))
        return result
    return positions


def _sleeve_groups(garment):
    """Find starter sleeves through their seams, including in merged garments."""
    guides = {g.id: g for g in garment.guides}
    owners = garment.edge_owners()
    neighbors = {p.id: set() for p in garment.pieces}
    for seam in garment.seams:
        a = {owners[s.edge][0].id for s in seam.a}
        b = {owners[s.edge][0].id for s in seam.b}
        for own, other in ((a, b), (b, a)):
            for pid in own:
                neighbors[pid].update(other - {pid})
    for sleeve in garment.pieces:
        if sleeve.name not in ("Left Sleeve", "Right Sleeve") or sleeve.placement is None:
            continue
        side = sleeve.name.split()[0]
        joined = [garment.piece(pid) for pid in neighbors[sleeve.id]]
        cuff = next((p for p in joined if p.name == f"{side} Cuff"), None)
        back = next((p for p in joined if p.name == "Back"), None)
        if cuff is None or back is None or cuff.placement is None or back.placement is None:
            continue
        tube, ring, torso = (guides.get(p.placement.guide) for p in (sleeve, cuff, back))
        if (tube is not None and ring is not None and torso is not None
                and tube.name.startswith(sleeve.name) and ring.name.startswith(cuff.name)
                and torso.name.startswith("Jacket") and len(sleeve.outline) == 5 and len(cuff.outline) == 4):
            yield sleeve, cuff, tube, ring, torso


def starting_positions(garment, mesh, positions, piece_ids):
    """Roll starter sleeves and cuffs nearly closed, including on Reset.

    This is an arrangement of the mesh. The flat pattern and its rest lengths
    stay unchanged. Keeping the underarm edges close avoids pulling a seam
    straight through the arm during sewing.
    """
    result = positions.copy()
    piece_ids = set(piece_ids)
    for sleeve, cuff, tube, ring, torso in _sleeve_groups(garment):
        # A changed placement uses the ordinary placement controls on Reset.
        selected = {p.id for p in (sleeve, cuff) if p.id in piece_ids
                    and math.isclose(p.placement.tilt, math.pi)
                    and math.isclose(p.placement.wrap, 1.0)
                    and abs(p.placement.around) < 1e-8
                    and np.allclose(p.placement.location, 0.0)
                    and np.allclose(p.placement.rotation, (1.0, 0.0, 0.0, 0.0))}
        if not selected:
            continue
        axes = placement.rotation_matrix(tube.rotation)
        top, across, axis = axes.T
        height = _size(cuff)[1]
        scale = height / 0.06
        if sleeve.id not in mesh.pieces or cuff.id not in mesh.pieces:
            continue
        own = mesh.vertex_piece == mesh.pieces.index(sleeve.id)
        rest = mesh.rest[own]
        base = placement.positions(garment, sleeve, rest)
        hem = starters.edge_curve(sleeve, sleeve.outline[0])
        back = starters.edge_curve(sleeve, sleeve.outline[1])
        front = starters.edge_curve(sleeve, sleeve.outline[4])
        low, under, high = hem[0, 1], back[-1, 1], rest[:, 1].max()
        level = np.clip((rest[:, 1] - low) / (under - low), 0.0, 1.0)
        left = hem[:, 0].min() * (1 - level) + min(front[0, 0], back[-1, 0]) * level
        right = hem[:, 0].max() * (1 - level) + max(front[0, 0], back[-1, 0]) * level
        radius = (right - left) / math.tau + 0.012 * scale
        angle = (math.pi - (rest[:, 0] - left) / (right - left) * math.tau) * 0.98
        start = max(0.10 * scale, float(((base - tube.location) @ axis).min()))
        end = float(np.dot(np.subtract(ring.location, tube.location), axis)) - 0.012 * scale
        if end <= start:
            raise StarterError("There is no room for the sleeve before the cuff; increase Sleeve Length")
        radial = radius[:, None] * (np.cos(angle)[:, None] * top + np.sin(angle)[:, None] * across)
        torso_axis = placement.rotation_matrix(torso.rotation)[:, 2]
        # Rolling changes the sleeve's inner edge. Leave room for the body panels.
        for shoulder in np.linspace(start, max(start, end - 0.04 * scale), 25):
            along = shoulder + (high - rest[:, 1]) / (high - low) * (end - shoulder)
            rolled = tube.location + along[:, None] * axis + radial
            offset = rolled - torso.location
            offset -= (offset @ torso_axis)[:, None] * torso_axis
            if np.linalg.norm(offset, axis=1).min() > torso.start_radius + 0.010 * scale:
                break
        else:
            raise StarterError("There is no room for the rolled sleeve beside the jacket; increase Sleeve Length")
        if sleeve.id in selected:
            result[own] = rolled

        own = mesh.vertex_piece == mesh.pieces.index(cuff.id)
        rest = mesh.rest[own]
        top, across, axis = placement.rotation_matrix(ring.rotation).T
        width = _size(cuff)[0]
        angle = -rest[:, 0] / width * (math.tau - 0.006 * scale / ring.start_radius)
        along = cuff.placement.height - rest[:, 1]
        if cuff.id in selected:
            result[own] = (ring.location + along[:, None] * axis + ring.start_radius *
                           (np.cos(angle)[:, None] * top + np.sin(angle)[:, None] * across))
    return result
