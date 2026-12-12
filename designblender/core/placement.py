# SPDX-License-Identifier: Apache-2.0
"""Where pieces start in 3D, from their Placement."""

import math
from dataclasses import replace

import numpy as np

from .body_guides import matrix_to_quat

# Radii and slant distances at or below this are treated as reaching the apex.
MIN_RADIUS = 1e-6  # m


class PlacementError(ValueError):
    """The piece cannot be placed. The message says why."""


def rotation_matrix(quaternion):
    w, x, y, z = np.asarray(quaternion, float) / np.linalg.norm(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def positions(garment, piece, rest):
    """Positions in world space on a guide, or in the garment's frame when free."""
    placement = piece.placement
    if placement is None:
        raise PlacementError(f"{piece.name} is not placed in 3D yet")
    rest = np.asarray(rest, dtype=float)
    if placement.guide is None:
        flat = np.column_stack([rest, np.zeros(len(rest))])
        return flat @ rotation_matrix(placement.rotation).T + placement.location

    guide = next((g for g in garment.guides if g.id == placement.guide), None)
    if guide is None:
        raise PlacementError(
            f"{piece.name} is placed on missing guide {placement.guide}; "
            "choose another guide or clear it"
        )
    # The copy's translation records the separation at the guide origin.
    # Carry that part around the bend while keeping the shared translation.
    from . import layers
    offset = 0.
    if placement.wrap and garment.seams:
        stack = layers._stacks(garment, [p.id for p in garment.pieces])[piece.id]
        base = next(p.placement for p in garment.pieces if p.id in stack)
        if base and base != placement and replace(base, location=placement.location) == placement:
            normal = rotation_matrix(placement.rotation) @ guide_frame(guide, placement.around, placement.height)[3]
            offset = np.subtract(placement.location, base.location) @ normal
    return _place_on_guide(guide, placement, rest, piece.name, offset)


def move_origin(garment, piece, origin, angle):
    """Keep placement and artwork on the cloth when its own frame changes.

    `origin` and `angle` are the new frame in the old one. This is exact off a
    guide, and for a piece wrapped around a cylinder.
    """
    from . import graphics
    graphics.reframe(piece, origin, angle)
    placement = piece.placement
    if placement is None:
        return
    if placement.guide is None:
        rotation = rotation_matrix(placement.rotation)
        c, s = math.cos(angle), math.sin(angle)
        placement.location = tuple(float(v) for v in rotation @ (*origin, 0.0) + placement.location)
        placement.rotation = matrix_to_quat(rotation @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))
        return
    guide = next((g for g in garment.guides if g.id == placement.guide), None)
    if guide is None:
        return
    c, s = math.cos(placement.tilt), math.sin(placement.tilt)
    u, v = origin[0] * c - origin[1] * s, origin[0] * s + origin[1] * c
    slope = (guide.end_radius - guide.start_radius) / guide.length
    radius = guide.start_radius + slope * placement.height
    if radius > MIN_RADIUS:
        placement.around = float(placement.around + u / radius)
        placement.height = float(placement.height + v / math.hypot(1.0, slope))
    placement.tilt = math.remainder(placement.tilt + angle, math.tau)


def guide_frame(guide, around, height):
    """World origin, around tangent, upward tangent and normal on a guide."""
    slope = (guide.end_radius - guide.start_radius) / guide.length
    radius = guide.start_radius + slope * height
    inv_sec = 1.0 / math.hypot(1.0, slope)
    sin_b = slope * inv_sec
    cos_a, sin_a = math.cos(around), math.sin(around)
    rot = rotation_matrix(guide.rotation)
    return (rot @ np.array([radius * cos_a, radius * sin_a, height]) + guide.location,
            rot @ np.array([-sin_a, cos_a, 0.0]),
            rot @ np.array([sin_b * cos_a, sin_b * sin_a, inv_sec]),
            rot @ np.array([inv_sec * cos_a, inv_sec * sin_a, -sin_b]))


def _place_on_guide(guide, placement, rest, piece_name, offset=0.):
    """Roll 2D pattern points onto a cylinder or cone guide without stretching."""
    slope = (guide.end_radius - guide.start_radius) / guide.length
    radius = guide.start_radius + slope * placement.height
    if radius <= MIN_RADIUS:
        raise PlacementError(
            f"{piece_name} reaches the apex of guide {guide.name}; "
            "move it along the guide or widen the guide"
        )

    cos_t, sin_t = math.cos(placement.tilt), math.sin(placement.tilt)
    u = rest[:, 0] * cos_t - rest[:, 1] * sin_t
    v = rest[:, 0] * sin_t + rest[:, 1] * cos_t

    inv_sec = 1.0 / math.hypot(1.0, slope)  # cos of cone half-angle
    sin_b = slope * inv_sec                 # signed sin of cone half-angle

    # Flat-development curvature gamma (0 on a cylinder) and normal curvature
    # kappa along t_x (0 when flat). Both remain finite across the cylinder
    # and flat limits, so one formula handles every wrap and taper smoothly.
    gamma = sin_b / radius
    kappa = placement.wrap * inv_sec / radius
    omega = math.hypot(kappa, gamma)

    gv = 1.0 + gamma * v
    if np.any(gv <= abs(gamma) * MIN_RADIUS):
        raise PlacementError(
            f"{piece_name} reaches the apex of guide {guide.name}; "
            "move it along the guide or shorten the piece"
        )

    q = np.hypot(gamma * u, gv)
    if abs(gamma) > 1e-12:
        arc = np.arctan2(abs(gamma) * u, gv) / abs(gamma)
    else:
        arc = u / gv
    angle = omega * arc
    cx = q * arc * np.sinc(angle / math.pi)
    half_bend = 0.5 * q * arc * arc * np.sinc(0.5 * angle / math.pi) ** 2
    cy = (2.0 * v + gamma * (u * u + v * v)) / (q + 1.0) - gamma * half_bend
    cn = -kappa * half_bend
    if offset:
        # Change in the unit normal from the origin to each point of the wrap.
        factor = offset * kappa / q
        cx, cy, cn = cx + factor * cx, cy - factor * gamma * half_bend, cn + factor * cn

    world_origin, *frame = guide_frame(guide, placement.around, placement.height)
    basis = np.array(frame) @ rotation_matrix(placement.rotation).T
    return np.column_stack([cx, cy, cn]) @ basis + world_origin + placement.location


def closest_on_guide(guide, point):
    """Return (around, height) on `guide`'s surface nearest to a world point."""
    local = rotation_matrix(guide.rotation).T @ (np.asarray(point, dtype=float) - guide.location)
    around = math.atan2(float(local[1]), float(local[0]))
    rho = math.hypot(float(local[0]), float(local[1]))
    z = float(local[2])
    slope = (guide.end_radius - guide.start_radius) / guide.length
    height = (z + slope * (rho - guide.start_radius)) / (1.0 + slope * slope)
    if guide.start_radius + slope * height < 0.0:
        height = -guide.start_radius / slope
    return around, height


def section_problems(panels, center, direction, radius, *, section="chosen body section"):
    """Check that panel samples surround the intended body section.

    Supply whole panels for coverage, or just opening edges for a neckline or
    waistband. The section is chosen by the caller, never guessed from body
    proportions. Distances are relative to its radius; no world axis is used.
    """
    center, axis = np.asarray(center, float), np.asarray(direction, float)
    if not math.isfinite(radius) or radius <= 0.0 or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0.0:
        raise PlacementError("A body section needs a positive radius and a direction")
    axis = axis / np.linalg.norm(axis)
    radial = []
    problems = []
    for points in panels:
        rel = np.asarray(points, float) - center
        along = rel @ axis
        near = np.abs(along) <= 0.5 * radius
        if not np.any(near):
            problems.append(f"Cloth does not reach the {section}")
            continue
        offset = rel[near].mean(axis=0)
        offset -= float(offset @ axis) * axis
        radial.append(offset)
    if len(radial) >= 2:
        # A surrounding set cannot all lie in one open half-plane. Two panels
        # need nearly opposite centers; more panels must enclose the axis.
        e1 = radial[0] / max(float(np.linalg.norm(radial[0])), radius * 1e-9)
        e2 = np.cross(axis, e1)
        angles = np.sort(np.arctan2(np.asarray(radial) @ e2, np.asarray(radial) @ e1))
        gap = float(np.diff(np.r_[angles, angles[0] + math.tau]).max())
        limit = 1.25 * math.pi if len(radial) == 2 else math.pi + 1e-6
        if gap > limit or any(np.linalg.norm(r) < 0.1 * radius for r in radial):
            problems.append(f"Cloth panels are on the same side of the {section}")
    elif not problems:
        problems.append(f"Not enough cloth panels to surround the {section}")
    return list(dict.fromkeys(problems))
