# SPDX-License-Identifier: Apache-2.0
"""Fabric presets and editing operations for fabrics and piece properties.

The preset numbers below are typical starting values for each kind of cloth,
not measurements of one specific fabric.

Each editing function checks document and mesher limits before changing
anything, and raises EditError on bad input while leaving the garment intact.
"""

import copy
import math

import numpy as np

from . import curves, editing, meshing
from .document import Fabric
from .editing import EditError

PIECE_STATES = ("active", "frozen", "off")

_UNSET = object()

_POSITIVE_FABRIC_FIELDS = ("density", "stretch_warp", "stretch_weft", "shear", "thickness")
_NONNEGATIVE_FABRIC_FIELDS = ("bend_warp", "bend_weft", "friction")

# Typical starting values in SI units (kg/m^2, N/m, N m, dimensionless, m) and
# linear RGB. Not measurements of one specific cloth.
PRESETS = {
    "Cotton Poplin": {
        "density": 0.12,
        "stretch_warp": 3000.0,
        "stretch_weft": 3000.0,
        "shear": 25.0,
        "bend_warp": 6e-6,
        "bend_weft": 5e-6,
        "friction": 0.30,
        "thickness": 0.0004,
        "color": (0.82, 0.80, 0.76),
    },
    "Linen": {
        "density": 0.16,
        "stretch_warp": 4000.0,
        "stretch_weft": 3500.0,
        "shear": 25.0,
        "bend_warp": 1.2e-5,
        "bend_weft": 1e-5,
        "friction": 0.35,
        "thickness": 0.0005,
        "color": (0.64, 0.56, 0.42),
    },
    "Silk Satin": {
        "density": 0.09,
        "stretch_warp": 2500.0,
        "stretch_weft": 2000.0,
        "shear": 12.0,
        "bend_warp": 3e-6,
        "bend_weft": 2e-6,
        "friction": 0.20,
        "thickness": 0.0003,
        "color": (0.76, 0.66, 0.58),
    },
    "Chiffon": {
        "density": 0.04,
        "stretch_warp": 1500.0,
        "stretch_weft": 1500.0,
        "shear": 6.0,
        "bend_warp": 1e-6,
        "bend_weft": 1e-6,
        "friction": 0.25,
        "thickness": 0.0003,
        "color": (0.70, 0.65, 0.78),
    },
    "Wool Suiting": {
        "density": 0.26,
        "stretch_warp": 3000.0,
        "stretch_weft": 2500.0,
        "shear": 30.0,
        "bend_warp": 1.2e-5,
        "bend_weft": 9e-6,
        "friction": 0.35,
        "thickness": 0.0006,
        "color": (0.10, 0.11, 0.13),
    },
    "Denim": {
        "density": 0.40,
        "stretch_warp": 6000.0,
        "stretch_weft": 4500.0,
        "shear": 80.0,
        "bend_warp": 4.5e-5,
        "bend_weft": 3e-5,
        "friction": 0.40,
        "thickness": 0.0010,
        "color": (0.06, 0.11, 0.26),
    },
    "Jersey Knit": {
        "density": 0.18,
        "stretch_warp": 400.0,
        "stretch_weft": 250.0,
        "shear": 60.0,
        "bend_warp": 3e-6,
        "bend_weft": 2.5e-6,
        "friction": 0.35,
        "thickness": 0.0006,
        "color": (0.28, 0.36, 0.42),
    },
    "Leather": {
        "density": 0.70,
        "stretch_warp": 8000.0,
        "stretch_weft": 8000.0,
        "shear": 2000.0,
        "bend_warp": 1.5e-4,
        "bend_weft": 1.5e-4,
        "friction": 0.50,
        "thickness": 0.0012,
        "color": (0.18, 0.08, 0.04),
    },
}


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


def _piece_area(piece):
    runs = [curves.flatten(editing.edge_curve(piece, edge), 1e-3) for edge in piece.outline]
    loop = np.concatenate([run[:-1] for run in runs])
    x, y = loop.T
    return 0.5 * abs(float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)))


def _check_spacing(spacing, pieces):
    if not math.isfinite(spacing) or spacing <= 0:
        raise EditError("Particle distance must be more than zero")
    if spacing <= meshing.MERGE_DISTANCE:
        raise EditError("Particle distance is too small to mesh")
    for piece in pieces:
        if _piece_area(piece) / spacing**2 > meshing.MAX_PIECE_VERTICES:
            raise EditError(f"{piece.name}: the particle distance is too small for its size")


def _preset_values(preset):
    if preset not in PRESETS:
        raise EditError(f"Unknown fabric preset {preset!r}")
    return PRESETS[preset]


# --- Fabric operations --------------------------------------------------------


def add_fabric(garment, preset="Cotton Poplin"):
    """Add a new fabric from `PRESETS` with an unused name."""
    values = _preset_values(preset)
    fabric = Fabric(id=garment.new_id("fabric"), name=_unused_name(garment, preset), **values)
    garment.fabrics.append(fabric)
    return fabric


def duplicate_fabric(garment, fabric_id):
    """Copy an existing fabric under an unused name."""
    source = find_fabric(garment, fabric_id)
    fabric = copy.deepcopy(source)
    fabric.id = garment.new_id("fabric")
    fabric.name = _unused_name(garment, source.name)
    garment.fabrics.append(fabric)
    return fabric


def apply_preset(garment, fabric_id, preset):
    """Overwrite an existing fabric's properties and color from a preset."""
    fabric = find_fabric(garment, fabric_id)
    values = _preset_values(preset)
    for field, value in values.items():
        setattr(fabric, field, value)
    return fabric


def delete_fabric(garment, fabric_id):
    """Delete a fabric and return its pieces to the garment's default fabric."""
    fabric = find_fabric(garment, fabric_id)
    if fabric.id == garment.default_fabric:
        raise EditError("Cannot delete the default fabric")
    for piece in garment.pieces:
        if piece.fabric == fabric.id:
            piece.fabric = None
    garment.fabrics.remove(fabric)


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
        "friction": friction,
    }
    for field in _POSITIVE_FABRIC_FIELDS:
        val = values[field]
        if val is _UNSET:
            continue
        val = float(val)
        if not math.isfinite(val) or val <= 0:
            raise EditError(f"{field.replace('_', ' ').capitalize()} must be more than zero")
        updates[field] = val + 0.0
    for field in _NONNEGATIVE_FABRIC_FIELDS:
        val = values[field]
        if val is _UNSET:
            continue
        val = float(val)
        if not math.isfinite(val) or val < 0:
            raise EditError(f"{field.replace('_', ' ').capitalize()} must not be negative")
        updates[field] = val + 0.0

    if color is not _UNSET:
        rgb = tuple(float(c) + 0.0 for c in color)
        if len(rgb) != 3 or not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in rgb):
            raise EditError("Color components must be between 0 and 1")
        updates["color"] = rgb

    for field, val in updates.items():
        setattr(fabric, field, val)
    return fabric


# --- Garment and piece operations ---------------------------------------------


def set_garment_particle_distance(garment, particle_distance):
    """Set the garment's default particle distance after checking every piece using it."""
    spacing = float(particle_distance) + 0.0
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
    also kept per piece.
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
            particle_distance = float(particle_distance) + 0.0
            _check_spacing(particle_distance, linked)

    for piece in targets:
        if name is not _UNSET:
            piece.name = name
        if state is not _UNSET:
            piece.state = state

    if fabric is not _UNSET:
        for piece in linked:
            piece.fabric = fabric
    if particle_distance is not _UNSET:
        for piece in linked:
            piece.particle_distance = particle_distance
    if grain is not _UNSET:
        done = set()
        angle = math.remainder(grain, math.tau) + 0.0
        mirrored = math.remainder(-angle, math.tau) + 0.0
        for piece in targets:
            if piece.id in done:
                continue
            piece.grain = angle
            done.add(piece.id)
            link = editing.linked_partner(garment, piece)
            if link:
                link[1].grain = mirrored
                done.add(link[1].id)


def simulated_fabric(garment):
    """Return `(dominant_fabric, mixed)` for the garment's non-off pieces.

    Matches how `solver.cloth_input` chooses one fabric by largest area.
    """
    used = {}
    for piece in garment.pieces:
        if piece.state == "off":
            continue
        fid = piece.fabric or garment.default_fabric
        used[fid] = used.get(fid, 0.0) + _piece_area(piece)
    if not used:
        return find_fabric(garment, garment.default_fabric), False
    chosen = max(used, key=used.get)
    return find_fabric(garment, chosen), len(used) > 1
