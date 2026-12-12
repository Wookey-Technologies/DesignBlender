# SPDX-License-Identifier: Apache-2.0
"""Drape and stretch every built-in fabric the way textile labs do.

Run with Blender --background --factory-startup --python tests/measure_fabric_drape.py
Add `-- lab`, `-- drape`, `-- order` or `-- stretch` for one part. See docs/fabrics.md.
"""
from dataclasses import replace
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from designblender import solver
from designblender.blender import fabric_swatch
from designblender.blender.delaunay import cdt
from designblender.core import document, editing, fabrics, meshing

RADIUS, PLATE = fabric_swatch.RADIUS, fabric_swatch.PLATE
ORDER = ("Crepe de Chine", "Jersey Knit", "Cotton Poplin", "Denim", "Canvas", "Leather")
STARTS = ("flat", "waves", "waves 2", "hanging", "hanging with waves")

# Weight (g/m2), average bend (uN m), shear (N/m), measured drape coefficient (%)
# and folds of fabrics in the Leeds thesis named in docs/fabrics.md. Bend, shear
# and some coefficients were read from its charts, so they are approximate.
LAB = {
    "Interlock K1": (260, 2, 35, 12, 15),
    "Interlock K2": (197, 2.5, 50, 12, 15),
    "Viscose W1": (152, 5, 38, 27, 8),
    "Plain W2": (108, 3.7, 42, 30, 8),
    "Plain W4": (105, 6, 42, 35, 8),
    "Cotton W5": (250, 29, 100, 80, 3),
    "Twill W3": (158, 68, 200, 86, 3),
}


def coefficient(points, triangles):
    """Shadow of the hanging ring, as a share of the same ring lying flat."""
    cells, size = 600, 2.2 * RADIUS
    shadow = np.zeros((cells, cells), bool)
    for corners in (points[:, :2][triangles] / size + .5) * cells:
        low, high = np.floor(corners.min(0)).astype(int), np.ceil(corners.max(0)).astype(int) + 1
        x, y = np.meshgrid(*(np.arange(a, b) + .5 for a, b in zip(low, high)))
        (ax, ay), (bx, by), (cx, cy) = corners
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-9:
            continue
        u = ((bx - x) * (cy - y) - (by - y) * (cx - x)) / area
        v = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) / area
        shadow[low[1]:high[1], low[0]:high[0]] |= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    step = size / cells
    squared = ((np.arange(cells) + .5 - cells / 2) * step) ** 2
    outside = squared[:, None] + squared[None, :] > PLATE ** 2
    return np.count_nonzero(shadow & outside) * step ** 2 / (math.pi * (RADIUS ** 2 - PLATE ** 2))


def folds(rest, points):
    """Count the waves around the hem."""
    hem = np.linalg.norm(rest, axis=1) > RADIUS - .001
    angle = np.arctan2(rest[hem, 1], rest[hem, 0])
    order = np.argsort(angle)
    out = np.interp(np.radians(np.arange(-180, 180)), angle[order],
                    np.linalg.norm(points[hem, :2], axis=1)[order], period=math.tau)
    out = np.convolve(np.r_[out[-4:], out, out[:4]], np.ones(9) / 9, "valid")
    above = out > out.mean()
    return 0 if np.ptp(out) < .002 else int(np.sum(above & ~np.roll(above, 1)))


def starting_shape(fabric, start, spacing):
    if start not in STARTS:
        raise ValueError(f"Unknown starting shape: {start}")
    data = fabric_swatch.swatch(fabric, spacing=spacing, seed=2 if start == "waves 2" else 1)
    if start in ("flat", "hanging"):
        data.positions[:, 2] = 0
    if start in ("hanging", "hanging with waves"):
        # Tilt the free radius down, keeping its length (a 3-4-5 triangle).
        radius = np.linalg.norm(data.rest, axis=1)
        overhang = np.where(data.locked, 0, radius - PLATE)
        data.positions[:, :2] *= (1 - .4 * overhang / (PLATE + overhang))[:, None]
        data.positions[:, 2] -= .8 * overhang
    return data


def drape(fabric, start="waves", spacing=fabric_swatch.SPACING):
    if start == "waves":
        rest, points, triangles = fabric_swatch.drape(fabric, spacing=spacing)
    else:
        data = starting_shape(fabric, start, spacing)
        rest, points, triangles = data.rest, fabric_swatch.settle(data), data.triangles
    return 100 * coefficient(points, triangles), folds(rest, points)


def bending_length(fabric):
    """Centimeters of cloth that its own weight bends a fixed amount."""
    return 100 * ((fabric.bend_warp + fabric.bend_weft) / 2 / (fabric.density * 9.81)) ** (1 / 3)


STRIP_LOAD = 9.81  # N/m: keeps even the softest knit below the solver's strain limit


def stretch(fabric, grain, load=STRIP_LOAD):
    """Percent that a 5 by 20 cm strip stretches under `load` N/m hung from its end."""
    g = document.new_garment("Strip")
    g.fabrics, g.default_fabric, g.particle_distance = [fabric], fabric.id, .01
    editing.add_rectangle(g, "Strip", (0, 0), (.05, .2))
    g.pieces[0].grain = grain
    g.fabrics = [replace(fabric, thickness=min(fabric.thickness, .001))]
    mesh = meshing.build(g, cdt)
    low, high = mesh.rest[:, 1].min(), mesh.rest[:, 1].max()
    data, _ = solver.cloth_input(g, mesh, np.insert(mesh.rest, 1, 0, axis=1))
    data.locked = mesh.rest[:, 1] > high - 1e-6
    end = mesh.rest[:, 1] < low + 1e-6
    data.point_masses = np.where(end, load * .05 / 9.81 / end.sum(), 0)
    session = solver.backend().start(data)
    try:
        for _ in range(360):
            session.step(1 / 120)
        points = session.positions()
    finally:
        session.close()
    return 100 * (high - points[end, 2].mean()) / (high - low) - 100


def presets():
    return [fabrics.add_fabric(document.new_garment("Presets"), name) for name in fabrics.PRESETS]


def main():
    part = sys.argv[-1] if sys.argv[-1] in ("lab", "drape", "order", "stretch") else None
    if part in (None, "order"):
        print("| Start | " + " | ".join(ORDER) + " |")
        for start in STARTS:
            values = [drape(fabrics.add_fabric(document.new_garment("Drape"), name), start)[0] for name in ORDER]
            print(f"| {start} | " + " | ".join(f"{dc:.2f}" for dc in values) + " |", flush=True)
            if not np.all(np.diff(values) > 0):
                raise AssertionError(f"Unexpected drape order from {start}")
    if part in (None, "lab"):
        print("| Lab fabric | Bending length (cm) | Lab drape (%) | Drape (%) | Lab folds | Folds |")
        for name, (weight, bend, shear, wanted, waves) in LAB.items():
            fabric = document.Fabric("fabric-1", name, density=weight / 1000, stretch_warp=2000, stretch_weft=2000,
                                     shear=shear, bend_warp=bend * 1e-6, bend_weft=bend * 1e-6)
            found, count = drape(fabric)
            print(f"| {name} | {bending_length(fabric):.1f} | {wanted} | {found:.0f} | {waves} | {count} |", flush=True)
    if part in (None, "drape"):
        print("| Fabric | Bending length (cm) | Drape (%) | Folds |")
        for fabric in presets():
            found, count = drape(fabric)
            print(f"| {fabric.name} | {bending_length(fabric):.1f} | {found:.1f} | {count} |", flush=True)
    if part in (None, "stretch"):
        print("| Fabric | Warp stretch (%) | Weft stretch (%) | Expected |")
        for fabric in presets():
            found = [stretch(fabric, grain) for grain in (0, math.pi / 2)]
            load = STRIP_LOAD + fabric.density * 9.81 * .2 / 2
            wanted = [100 * load / value for value in (fabric.stretch_warp, fabric.stretch_weft)]
            print(f"| {fabric.name} | {found[0]:.1f} | {found[1]:.1f} | {wanted[0]:.1f} / {wanted[1]:.1f} |", flush=True)


if __name__ == "__main__":
    main()
