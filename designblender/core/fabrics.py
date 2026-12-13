# SPDX-License-Identifier: Apache-2.0
"""Fabric presets and editing operations for fabrics and piece properties.

Each editing function checks document and mesher limits before changing
anything, and raises EditError on bad input while leaving the garment intact.
"""

import math
from dataclasses import replace

import numpy as np

from . import cloth_scale, curves, editing, meshing
from .document import Fabric
from .editing import EditError
from .fabric_presets import PRESETS

PIECE_STATES = ("active", "frozen", "off")

_UNSET = object()

_POSITIVE_FABRIC_FIELDS = ("density", "stretch_warp", "stretch_weft", "shear", "thickness")


# --- Helpers ------------------------------------------------------------------


def find_fabric(garment, fabric_id):
    """Return the fabric with `fabric_id`, or raise EditError."""
    for fabric in garment.fabrics:
        if fabric.id == fabric_id:
            return fabric
    raise EditError(f"Fabric {fabric_id!r} does not exist")


def _unused_name(garment, base):
    used = {f.name for f in garment.fabrics}
    if base not in used:
        return base
    number = 2
    while f"{base} {number}" in used:
        number += 1
    return f"{base} {number}"


def _loop_area(piece, edges):
    runs = [curves.flatten(editing.edge_curve(piece, edge), 1e-3) for edge in edges]
    loop = np.concatenate([run[:-1] for run in runs])
    x, y = loop.T
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _check_spacing(spacing, pieces):
    if not math.isfinite(spacing) or spacing <= 0:
        raise EditError("Particle distance must be more than zero")
    if spacing <= meshing.MERGE_DISTANCE:
        raise EditError(f"Particle distance must be more than {meshing.MERGE_DISTANCE * 1000:g} mm to mesh.")
    for piece in pieces:
        area = _loop_area(piece, piece.outline)
        if area / spacing**2 > meshing.MAX_PIECE_VERTICES:
            raise EditError(meshing.spacing_message(piece.name, area))


def _preset_values(garment, preset):
    if preset not in PRESETS:
        raise EditError(f"Unknown fabric preset {preset!r}")
    values = PRESETS[preset].copy()
    values["thickness"] *= cloth_scale.pattern_unit(garment.pieces)
    return values


# --- Fabric operations --------------------------------------------------------


def add_fabric(garment, preset="Cotton Poplin"):
    """Add a new fabric from `PRESETS` with an unused name."""
    values = _preset_values(garment, preset)
    fabric = Fabric(id=garment.new_id("fabric"), name=_unused_name(garment, preset), **values)
    garment.fabrics.append(fabric)
    from . import colorways
    colorways.sync(garment)
    return fabric


def add_saved_fabric(garment, name, values):
    """Add a new fabric with the `set_fabric` values it was saved with."""
    fabric = Fabric(id="", name=_unused_name(garment, name))
    set_fabric(replace(garment, fabrics=[fabric]), fabric.id, **values)
    fabric.id = garment.new_id("fabric")
    garment.fabrics.append(fabric)
    from . import colorways
    colorways.sync(garment)
    return fabric


def duplicate_fabric(garment, fabric_id):
    """Copy an existing fabric under an unused name."""
    source = find_fabric(garment, fabric_id)
    fabric = replace(source, id=garment.new_id("fabric"), name=_unused_name(garment, source.name))
    garment.fabrics.append(fabric)
    from . import colorways
    colorways.sync(garment)
    return fabric


def apply_preset(garment, fabric_id, preset):
    """Overwrite an existing fabric's properties and color from a preset."""
    fabric = find_fabric(garment, fabric_id)
    values = _preset_values(garment, preset)
    fabric.legacy_bend = None
    for field, value in values.items():
        setattr(fabric, field, value)


def delete_fabric(garment, fabric_id):
    """Delete a fabric and return its pieces to the garment's default fabric."""
    fabric = find_fabric(garment, fabric_id)
    if fabric.id == garment.default_fabric:
        raise EditError("Cannot delete the default fabric")
    for piece in garment.pieces:
        if piece.fabric == fabric.id:
            piece.fabric = None
    for trim in garment.trims:
        if trim.fabric == fabric.id:
            trim.fabric = None
    garment.fabrics.remove(fabric)
    from . import colorways
    colorways.sync(garment)


def set_default_fabric(garment, fabric_id):
    """Make an existing fabric the garment's default."""
    fabric = find_fabric(garment, fabric_id)
    garment.default_fabric = fabric.id


def set_fabric(
    garment,
    fabric_id,
    *,
    name=_UNSET,
    density=_UNSET,
    stretch_warp=_UNSET,
    stretch_weft=_UNSET,
    shear=_UNSET,
    bend_warp=_UNSET,
    bend_weft=_UNSET,
    buckling=_UNSET,
    legacy_bend=None,
    friction=_UNSET,
    thickness=_UNSET,
    color=_UNSET,
):
    """Change properties of an existing fabric after checking all limits."""
    fabric = find_fabric(garment, fabric_id)
    updates = {}
    if name is not _UNSET:
        if not name.strip():
            raise EditError("Fabric name cannot be empty")
        updates["name"] = name

    values = {
        "density": density,
        "stretch_warp": stretch_warp,
        "stretch_weft": stretch_weft,
        "shear": shear,
        "thickness": thickness,
        "bend_warp": bend_warp,
        "bend_weft": bend_weft,
        "buckling": buckling,
        "friction": friction,
    }
    for field, val in values.items():
        if val is _UNSET:
            continue
        if field == "buckling" and (isinstance(val, bool) or not isinstance(val, (int, float)) or not 0 <= val <= 1):
            raise EditError("Buckling must be between 0 and 1")
        val = float(val)
        positive = field in _POSITIVE_FABRIC_FIELDS
        if not math.isfinite(val) or (val <= 0 if positive else val < 0):
            limit = "must be more than zero" if positive else "must not be negative"
            raise EditError(f"{field.replace('_', ' ').capitalize()} {limit}")
        updates[field] = val

    if color is not _UNSET:
        rgb = tuple(float(c) for c in color)
        if len(rgb) != 3 or not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in rgb):
            raise EditError("Color components must be between 0 and 1")
        updates["color"] = rgb

    if updates.keys() & {"bend_warp", "bend_weft", "buckling"}:
        updates["legacy_bend"] = None
    if legacy_bend is not None:
        if (not isinstance(legacy_bend, (list, tuple)) or len(legacy_bend) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in legacy_bend)):
            raise EditError("Invalid saved bend values")
        updates["legacy_bend"] = tuple(legacy_bend)
        if not replace(fabric, **updates).original_bend():
            raise EditError("Saved bend values do not match the fabric")
    for field, val in updates.items():
        setattr(fabric, field, val)


# --- Garment and piece operations ---------------------------------------------


def set_garment_particle_distance(garment, particle_distance):
    """Set the garment's default particle distance after checking every piece using it."""
    spacing = float(particle_distance)
    affected = [p for p in garment.pieces if p.particle_distance is None]
    _check_spacing(spacing, affected)
    garment.particle_distance = spacing


def set_piece(
    garment,
    piece_ids,
    *,
    name=_UNSET,
    fabric=_UNSET,
    grain=_UNSET,
    print_x=_UNSET,
    print_y=_UNSET,
    print_angle=_UNSET,
    particle_distance=_UNSET,
    state=_UNSET,
):
    """Change properties on the given pieces.

    A shape-linked partner receives the same fabric and particle distance, and
    the mirrored grain angle (-grain, since shape-linked partners mirror across
    local Y). If both pieces of a pair are passed, the first one decides the
    grain angle.

    `state` is NOT copied to a shape-linked partner: freezing or turning off a
    piece is a per-piece 3D simulation control (for example, freezing one side
    while fitting the other), not part of the shared pattern shape. `name` is
    also kept per piece, as is the placement of the fabric print.
    """
    targets = [garment.piece(pid) for pid in dict.fromkeys(piece_ids)]
    if not targets:
        return

    if name is not _UNSET and not name.strip():
        raise EditError("Piece name cannot be empty")
    if fabric is not _UNSET and fabric is not None:
        find_fabric(garment, fabric)
    if grain is not _UNSET:
        grain = float(grain)
        if not math.isfinite(grain):
            raise EditError("Grain angle must be a finite number")
    if state is not _UNSET and state not in PIECE_STATES:
        raise EditError(f"Piece state must be one of {', '.join(PIECE_STATES)}")
    placement = {}
    for field, value in (('print_x', print_x), ('print_y', print_y), ('print_angle', print_angle)):
        if value is not _UNSET:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise EditError("Print position and angle must be finite numbers")
            placement[field] = math.remainder(value, math.tau) if field == 'print_angle' else float(value)

    linked = []
    seen = set()
    for piece in targets:
        link = editing.linked_partner(garment, piece)
        for item in (piece, link[1]) if link else (piece,):
            if item.id not in seen:
                seen.add(item.id)
                linked.append(item)

    if particle_distance is not _UNSET:
        if particle_distance is None:
            _check_spacing(garment.particle_distance, linked)
        else:
            particle_distance = float(particle_distance)
            _check_spacing(particle_distance, linked)

    for piece in targets:
        for field, value in placement.items():
            setattr(piece, field, value)
        if name is not _UNSET:
            piece.name = name
        if state is not _UNSET:
            piece.state = state
    if state is not _UNSET:
        from . import buttons
        buttons.reconcile(garment)

    if fabric is not _UNSET:
        for piece in linked:
            piece.fabric = fabric
    if particle_distance is not _UNSET:
        for piece in linked:
            piece.particle_distance = particle_distance
    if grain is not _UNSET:
        done = set()
        angle = math.remainder(grain, math.tau)
        mirrored = -angle
        for piece in targets:
            if piece.id in done:
                continue
            piece.grain = angle
            done.add(piece.id)
            link = editing.linked_partner(garment, piece)
            if link:
                link[1].grain = mirrored
                done.add(link[1].id)


def pattern_uv(points, grain):
    """Pattern meters along weft (U) and warp (V), seen from the front."""
    return np.asarray(points) @ editing._rotation(grain)


def print_frame(piece):
    """Repeat origin and direction in the piece's own frame, before image scaling."""
    # Bake inputs may supply only a grain. A deleted piece has no frame.
    return (getattr(piece, 'print_x', 0.), getattr(piece, 'print_y', 0.),
            getattr(piece, 'grain', 0.) + getattr(piece, 'print_angle', 0.))


def print_uv(points, frame):
    """Meters in the fabric image. The origin moves with the print."""
    x, y, angle = frame
    return pattern_uv(np.asarray(points) - (x, y), angle)


def match_print(garment, seam_id, move='b', fraction=.5):
    """Align the repeat and its direction at the same fraction of each sewn side."""
    from . import zippers
    seam = next((s for s in garment.seams if s.id == seam_id), None)
    if seam is None or move not in ('a', 'b') or not 0 <= fraction <= 1:
        raise EditError("Choose a seam, a side and a position along the seam")
    sides = [zippers.side_points(garment, side, [fraction], strict=True)[0] for side in (seam.a, seam.b)]
    (fixed, a, ta, _), (moving, b, tb, _) = sides if move == 'b' else reversed(sides)
    if fixed == moving:
        raise EditError("Choose a seam between two different pieces")
    source, target = garment.piece(fixed), garment.piece(moving)
    # Use the tangent in sewing order, even when an edge is walked backwards.
    angle = (source.grain + source.print_angle
             + math.atan2(tb[1], tb[0]) - math.atan2(ta[1], ta[0]))
    origin = b - editing._rotation(angle) @ print_uv(a, print_frame(source))
    set_piece(garment, [moving], print_x=origin[0], print_y=origin[1], print_angle=angle - target.grain)
    return moving
