# SPDX-License-Identifier: Apache-2.0
"""Turn the regions between lines drawn on a body into sewn flat pieces."""

from dataclasses import dataclass

import numpy as np

from . import body_lines, body_mesh, body_seams, curves, document, editing, surface_pattern, surface_relax
from .body_surface import SurfaceError, cut, label_faces

WHOLE = "The chosen region has no edge. Draw a line around the body part first, so that the cloth has an opening"


@dataclass
class Regions:
    cut: object
    labels: np.ndarray   # region of each cut triangle
    runs: dict           # line ID: runs with traces

    def at(self, surface, spot):
        """The region under a spot of the uncut surface."""
        faces = np.flatnonzero(self.cut.parent == spot[0])
        if len(faces) == 1:
            return int(self.labels[faces[0]])
        p = self.cut.vertices[self.cut.triangles[faces]]
        normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        inside = [((np.cross(p[:, (k + 1) % 3] - p[:, k], spot[1] - p[:, k]) * normal).sum(axis=1)
                   / np.maximum((normal**2).sum(axis=1), 1e-30)) for k in range(3)]
        return int(self.labels[faces[int(np.argmax(np.min(inside, axis=0)))]])


def regions(surface, drawing, plane, cdt):
    found = body_lines.traces(drawing, surface, plane)
    result = cut(surface, body_lines.all_traces(found), cdt)
    return Regions(result, label_faces(result.triangles, result.edges), found)


def picked(surface, drawing, plane, found):
    """Regions that become cloth: {region: the pick that chose it}."""
    result = {}
    for pick in drawing.picks:
        spot = body_lines.spot(surface, pick.place)
        result[found.at(surface, spot)] = pick
        if pick.mirror and plane is not None:
            result.setdefault(found.at(surface, body_lines.image(surface, spot, plane)), pick)
    return result


def toggle(surface, drawing, plane, found, spot, mirror):
    """Choose the region under a spot as cloth, or leave it out again."""
    region = found.at(surface, spot)
    chosen = picked(surface, drawing, plane, found)
    if region in chosen:
        drawing.picks.remove(chosen[region])
        return False
    drawing.picks.append(body_lines.Pick(body_lines.place(surface, spot), mirror and plane is not None))
    return True


def make(surface, drawing, plane, cdt, room, max_stretch):
    """Cut at the drawn lines and use Pattern from Faces to flatten the cloth."""
    found = regions(surface, drawing, plane, cdt)
    chosen = picked(surface, drawing, plane, found)
    if not chosen:
        raise SurfaceError("Choose at least one region with Choose Cloth")
    mesh = found.cut
    keep = np.isin(found.labels, list(chosen))
    # A closed tube needs a deliberate opening, rather than a hidden seam.
    for region in chosen:
        chart = surface_pattern._open(mesh.triangles, np.flatnonzero(found.labels == region), mesh.edges)
        if not chart.boundary:
            raise SurfaceError(WHOLE)
        if len(chart.boundary) > 1:
            p = mesh.vertices[chart.source[chart.triangles]]
            normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            if np.linalg.norm(normals.sum(axis=0)) < .7 * np.linalg.norm(normals, axis=1).sum():
                raise SurfaceError("This region wraps around the body. Draw a side line joining its openings, then choose the cloth again")
    triangles = body_mesh.improve(mesh.vertices, mesh.triangles[keep], mesh.edges)
    normals = body_mesh.ease_normals(mesh.vertices, triangles, mesh.normals, room)
    try:
        pattern = surface_pattern.build(mesh.vertices, triangles, mesh.edges, room,
                                        max_stretch, normals, smooth_edges=False)
    except SurfaceError as error:
        message = str(error).replace('mark simpler seams', 'draw another line across the curved region')
        message = message.replace('mark more seams', 'draw more dividing lines').replace('select a smaller', 'choose a smaller')
        raise SurfaceError(message) from error
    body_seams.synchronize(pattern, mesh.edges)
    if surface_pattern._seam_error(pattern.charts) > .005:
        surface_relax.relax(pattern.positions, pattern.charts, max_stretch)
        if not all(surface_pattern._good_panel(chart, max_stretch) for chart in pattern.charts):
            raise SurfaceError('The sewn regions need more room to flatten. Draw more dividing lines or lower Ease')
        pattern.worst_stretch = max(chart.flat.stretch.max() for chart in pattern.charts)
        areas, errors = [], []
        for chart in pattern.charts:
            p = pattern.positions[chart.source[chart.triangles]]
            areas.extend(np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1))
            errors.extend(chart.flat.stretch)
        pattern.mean_stretch = float(np.average(errors, weights=areas))
    return pattern


def _lengthen(curve, target):
    """Match a sewn edge without moving its ends or its neighboring edges."""
    base = curves.line_to_cubic(curve[[0, -1]])
    offset = (curves.line_to_cubic(curve) if len(curve) == 2 else curve) - base
    if np.linalg.norm(offset) < 1e-12:
        chord = base[-1] - base[0]
        offset[1:3] = np.array([-chord[1], chord[0]]) / 10
    low, high = 0., 1.
    while curves.length(base + high * offset) < target:
        high *= 2
    for _ in range(40):
        middle = (low + high) / 2
        if curves.length(base + middle * offset) < target:
            low = middle
        else:
            high = middle
    return base + (low + high) / 2 * offset


def add_to_garment(garment, pattern, name, world_to_local=None):
    """Make ordinary pieces and match both sides of every new sewn edge."""
    first = len(garment.seams)
    shape = surface_pattern.add_to_garment(garment, pattern, name, .001, world_to_local)
    owners = garment.edge_owners()
    for seam in garment.seams[first:]:
        a, b = [owners[side[0].edge] for side in (seam.a, seam.b)]
        ca, cb = [editing.edge_curve(piece, edge) for piece, edge in (a, b)]
        la, lb = curves.length(ca), curves.length(cb)
        if abs(la - lb) <= 1e-9:
            continue
        (piece, edge), curve = (a, ca) if la < lb else (b, cb)
        matched = _lengthen(curve, max(la, lb))
        edge.start_handle = tuple(matched[1] - matched[0])
        edge.end_handle = tuple(matched[2] - matched[3])
    document.validate(garment)
    return shape


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('add_to_garment',))
