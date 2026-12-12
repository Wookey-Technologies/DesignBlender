# SPDX-License-Identifier: Apache-2.0
"""Open small overlaps and touching seam junctions as a simulation starts.

Only the solver's input changes. The pattern, placement and 3D shape stay.
"""

from ..core import seam_clearance


def prepare(entries, bodies):
    """Use the active run's prepared (name, cloth, keep still) entries."""
    for _, data, still in entries:
        if not still:
            data.positions = seam_clearance.separate(
                data.positions, data.rest, data.triangles, data.seams,
                gaps=[s.gap for s in data.seam_info], unit=data.working_unit(), locked=data.locked,
                obstacles=_obstacles(data, entries, bodies))


def _obstacles(data, entries, bodies):
    """Read only when points need to move."""
    for surface in bodies:
        yield surface.positions, surface.triangles
    for _, other, _ in entries:
        if other is not data:
            yield other.positions, other.triangles
