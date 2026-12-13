# SPDX-License-Identifier: Apache-2.0
"""Zipper hardware on the visible cloth surface."""
from . import surface_parts
from ..core import meshing, sewing, zippers
from .delaunay import cdt

MARK = 'designblender_zipper'
_HAS = 'designblender_has_zipper'
_MATERIALS = 'designblender_zipper_materials'
_COLORS = 'designblender_zipper_colors'
_SLOTS = 'designblender_zipper_slots'
NAME = 'Zippers'
ROUGHNESS = .3
SHARED = False

from .surface_parts import refresh, moved, _surface, _tick, _restore, _dirty, _active


def find(root):
    return surface_parts.find(root, MARK)


def _remove(root):
    import sys
    surface_parts.remove(root, sys.modules[__name__])


def items(garment):
    return [(s.id, s.zipper.color, 'Zipper') for s in garment.seams if s.zipper is not None]


def geometry(garment, surface, cache):
    # Cache the full pairing, not positions or Closed. Drags and draping reuse it.
    spacing = getattr(surface, 'spacing_scale', 1.)
    key = (garment.particle_distance, spacing, tuple(surface[0]),
           repr([(p.id, p.points, p.outline, p.lines, p.state, p.particle_distance) for p in garment.pieces]),
           repr([(s.id, s.a, s.b, s.enabled) for s in garment.seams]))
    saved = cache.get('pairing')
    stops = seam_ends = None
    try:
        mesh = saved[1] if saved and saved[0] == key else meshing.build(
            garment, cdt, surface[0], spacing_scale=spacing)
        cache['pairing'] = key, mesh
        seam_ends = mesh.seam_ends
        stops = {s.id: float(s.zipper.closed == 1) for s in garment.seams if s.zipper is not None}
        for chain in sewing.sewn_runs(garment, mesh):
            stops[chain.seam] = max(stops.get(chain.seam, 0), float(chain.fractions[-1]))
    except meshing.MeshError:
        pass  # Keep hardware on the old drape while the pattern is being repaired.
    return zippers.hardware(garment, surface, stops, seam_ends)
