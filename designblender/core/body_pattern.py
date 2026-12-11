# SPDX-License-Identifier: Apache-2.0
"""Turn the regions between lines drawn on a body into sewn flat pieces."""

import copy
from dataclasses import dataclass
import math

import numpy as np

from . import body_lines, flatten, surface_mesh, surface_pattern, surface_relax
from .body_surface import Surface, SurfaceError, cut, label_faces

MAX_ADDED = 12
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


def _without_tails(cut, rim, shortest):
    """Forget the small ends of lines that run past the line they meet."""
    near = {}
    for a, b in cut.edges:
        near.setdefault(a, set()).add(b)
        near.setdefault(b, set()).add(a)
    edges = set(cut.edges)
    for start in [v for v, others in near.items() if len(others) == 1 and v not in rim]:
        chain, length, v = [], 0., start
        while len(near[v]) == 1 or v != start and len(near[v]) == 2:
            following = next((w for w in near[v] if not chain or w != chain[-1][0]), None)
            if following is None:
                break
            length += float(np.linalg.norm(cut.vertices[v] - cut.vertices[following]))
            chain.append((v, following))
            v = following
            if length > shortest or v in rim:
                break
        if length <= shortest:
            for a, b in chain:
                edges.discard((min(a, b), max(a, b)))
    return edges


def regions(surface, drawing, plane, cdt):
    found = body_lines.traces(drawing, surface, plane)
    result = cut(surface, body_lines.all_traces(found), cdt)
    result.edges = _without_tails(result, set(surface.rim.ravel().tolist()), surface.size * .01)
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


def _path(chart, vertices, targets=None):
    """Vertex numbers along the shortest way between two edges of a region."""
    edges = surface_pattern._bridge(chart, vertices, targets)
    if not edges:
        raise SurfaceError("Two edges of the chosen region touch. Move one of the lines apart")
    if len(edges) == 1:
        return list(edges[0])
    first = next(iter(set(edges[0]) - set(edges[1])))
    path = [first]
    for a, b in edges:
        path.append(b if path[-1] == a else a)
    return path


def _add_line(surface, drawing, plane, found, region, positions, mirror, middle=False):
    """Draw a line through positions, joined to the lines at its ends.

    Returns None when a smooth line would leave the region.
    """
    drawing = copy.deepcopy(drawing)
    names = []
    for k, position in enumerate(positions):
        at = surface.nearest(position)
        if k in (0, len(positions) - 1):
            runs = [(body_lines.nearest_on(run.trace, at[1]), line, run) for line, lines in
                    body_lines.traces(drawing, surface, plane).items() for run in lines]
            (distance, segment, spot), line, run = min(runs, key=lambda item: item[0][0])
            if distance < surface.size * 5e-3:
                names.append(body_lines.insert(drawing, surface, line, run, segment, spot, plane))
                continue
        names.append(body_lines.add_point(drawing, surface, at, plane, middle))
    if len(set(names)) < len(names):
        return None
    name = drawing.new_id()
    drawing.lines[name] = body_lines.Line(names, mirror=mirror and not middle)
    at = body_lines.spots(drawing, surface, plane)
    trace = surface.line([at[n] for n in names])
    n = len(trace.faces)
    for k in {int(n * f) for f in (.15, .3, .5, .7, .85)}:
        if found.at(surface, (int(trace.faces[k]), (trace.points[k] + trace.points[k + 1]) / 2)) != region:
            return None
    return drawing


def _mirrored(surface, plane, found, region, pick):
    """(the region is its own mirror image, a new line in it should be mirrored)"""
    if plane is None:
        return False, False
    faces = np.flatnonzero(found.labels == region)
    middle = found.cut.vertices[found.cut.triangles[faces]].mean(axis=1)
    samples = middle[np.linspace(0, len(middle) - 1, 15).astype(int)]
    same = np.mean([found.at(surface, surface.nearest(plane.image(p))) == region for p in samples]) > .7
    return bool(same), bool(same or pick.mirror)


def _side_line(surface, drawing, plane, found, region, pick, chart):
    """Open a tube: a line between two of its edges, at the side when it is symmetric."""
    vertices = found.cut.vertices
    same, mirror = _mirrored(surface, plane, found, region, pick)
    path = _path(chart, vertices)
    if same:
        def own(loop):
            p = vertices[chart.source[loop]]
            return abs(plane.height(p.mean(axis=0))) < np.ptp(p, axis=0).max() * .1

        first = next(k for k, loop in enumerate(chart.boundary) if path[-1] in chart.source[loop])
        second = next(k for k, loop in enumerate(chart.boundary) if path[0] in chart.source[loop])
        if own(chart.boundary[first]) and own(chart.boundary[second]):
            end = chart.source[chart.boundary[second]]
            target = int(end[np.argmax((vertices[end] - plane.center) @ plane.normal)])
            path = _path(chart, vertices, {target})
    p = vertices[path]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    for inner in (0, 1, 2, 5, 9):
        stops = np.linspace(0, s[-1], inner + 2)
        positions = np.column_stack([np.interp(stops, s, p[:, k]) for k in range(3)])
        result = _add_line(surface, drawing, plane, found, region, positions, mirror)
        if result is not None:
            return result
    raise SurfaceError("Could not add a side line to the chosen region. Draw a line between its two edges")


def _dividing_lines(surface, drawing, plane, found, region, pick):
    """Drawings with one more line across a region that is too curved."""
    mesh = found.cut
    faces = np.flatnonzero(found.labels == region)
    p = mesh.vertices[mesh.triangles[faces]]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    middle = p.mean(axis=1)
    center = area @ middle / area.sum()
    cut_surface = Surface(mesh.vertices, mesh.triangles, nearest=surface.nearest)
    same, mirror = _mirrored(surface, plane, found, region, pick)

    def across(at, side, mirror, middle_line=False):
        ends = [cut_surface.section(at, side=side, sign=sign, barriers=mesh.edges) for sign in (1, -1)]
        if any(e is None for e in ends):
            return None
        whole = np.r_[ends[0][0][::-1], ends[1][0][1:]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(whole, axis=0), axis=1))]
        for inner in (1, 3, 7):
            stops = np.linspace(0, s[-1], inner + 2)
            result = _add_line(surface, drawing, plane, found, region,
                               np.column_stack([np.interp(stops, s, whole[:, k]) for k in range(3)]),
                               mirror, middle_line)
            if result is not None:
                return result
        return None

    if same:
        heights = np.abs((middle - plane.center) @ plane.normal)
        close = np.flatnonzero(heights <= np.quantile(heights, .02))
        k = int(close[np.argmin(np.linalg.norm(middle[close] - center, axis=1))])
        at = int(faces[k]), middle[k] - plane.height(middle[k]) * plane.normal
        yield across(at, plane.normal, False, True)
        own = (middle - plane.center) @ plane.normal > 0
        center = area[own] @ middle[own] / area[own].sum()
    k = int(np.argmin(np.linalg.norm(middle - center, axis=1)))
    at = int(faces[k]), middle[k]
    normal = cut_surface.normal(at)
    cloud = (middle - center) * np.sqrt(area)[:, None]
    _, _, axes = np.linalg.svd(cloud - (cloud @ normal)[:, None] * normal, full_matrices=False)
    for side in axes[:2]:
        yield across(at, side, mirror)


@dataclass
class Result:
    drawing: object
    pattern: surface_pattern.SurfacePattern
    sides: int = 0       # side lines added to open tubes
    divisions: int = 0   # lines added to keep the stretch low


def _charts(positions, triangles, edges, limit):
    charts = []
    labels = label_faces(triangles, edges)
    for region in range(int(labels.max()) + 1):
        chart = surface_pattern._open(triangles, np.flatnonzero(labels == region), edges)
        chart.boundary.sort(key=lambda loop: -np.linalg.norm(
            positions[chart.source[loop]] - positions[chart.source[np.roll(loop, 1)]], axis=1).sum())
        chart.flat = flatten.flatten(positions[chart.source], chart.triangles, accuracy=min(.001, limit / 10))
        charts.append(chart)
    if any(c.flat.stretch.max() > .001 for c in charts):
        surface_relax.relax(positions, charts, limit)
    return charts


def _excess(charts, limit):
    return [0. if surface_pattern._safe_flat(c, limit) else
            float(c.flat.stretch.max()) + c.flat.flipped for c in charts]


def _upright(chart, positions, grain):
    """Turn a flat piece so that the main direction of the cloth points up."""
    solid, flat = positions[chart.source], chart.flat.points
    flat = flat - flat.mean(axis=0)
    gradient = np.linalg.lstsq(solid - solid.mean(axis=0), flat, rcond=None)[0]
    _, spread, axes = np.linalg.svd(solid - solid.mean(axis=0), full_matrices=False)
    direction = axes[0] if spread[0] > 1.5 * spread[1] else grain
    along = (direction if direction @ grain >= 0 else -direction) @ gradient
    if np.linalg.norm(along) < .1:
        along = np.linalg.svd(flat, full_matrices=False)[2][0]
    angle = math.pi / 2 - math.atan2(along[1], along[0])
    c, s = math.cos(angle), math.sin(angle)
    chart.flat.points = flat @ np.array([[c, s], [-s, c]])


def make(surface, drawing, plane, cdt, room, max_stretch, *, add_lines=True):
    """Flatten every chosen region, `room` meters away from the body.

    Tubes get side lines, and regions too curved for `max_stretch` are
    divided. The returned drawing includes those lines.
    """
    drawing = copy.deepcopy(drawing)
    result = Result(drawing, None)
    while True:
        if len(drawing.lines) > 200:
            raise SurfaceError("Too many lines")
        found = regions(surface, drawing, plane, cdt)
        chosen = picked(surface, drawing, plane, found)
        if not chosen:
            raise SurfaceError("Choose at least one region with the Choose Cloth tool")
        mesh = found.cut
        opened = None
        for region, pick in chosen.items():
            faces = np.flatnonzero(found.labels == region)
            chart = surface_pattern._open(mesh.triangles, faces, mesh.edges)
            if not chart.boundary:
                raise SurfaceError(WHOLE)
            if len(chart.boundary) > 1 and not _flat_with_holes(chart, mesh.vertices, max_stretch):
                opened = _side_line(surface, drawing, plane, found, region, pick, chart)
                break
            rim = len(surface_pattern._edges(chart.triangles))
            if len(chart.source) - rim + len(chart.triangles) + len(chart.boundary) != 2:
                raise SurfaceError("The chosen region goes through a loop in the body. Draw one more line across it")
        if opened is None:
            break
        drawing = opened
        result.sides += 1
        if result.sides > MAX_ADDED:
            raise SurfaceError("The chosen region has too many openings. Draw lines between them")
    result.drawing = drawing
    result.found = found
    keep = np.isin(found.labels, list(chosen))
    positions = mesh.vertices + room * mesh.normals
    fixed = {v for e in mesh.edges for v in e}
    positions, triangles = surface_mesh.coarsen(positions, mesh.triangles[keep], fixed)
    edges = {e for e in mesh.edges}
    charts = _charts(positions, triangles, edges, max_stretch)
    result.charts = charts
    grain = np.linalg.svd(positions[np.unique(triangles)] - positions[np.unique(triangles)].mean(axis=0),
                          full_matrices=False)[2][0]
    for chart in charts:
        _upright(chart, positions, grain)
    stretch = np.concatenate([c.flat.stretch for c in charts])
    p = [positions[c.source[c.triangles]] for c in charts]
    area = np.concatenate([np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) for q in p])
    result.pattern = surface_pattern.SurfacePattern(
        charts, positions, surface_pattern._paired(charts), float(stretch.max()),
        float(stretch @ area / area.sum()), smooth_edges=False, edge_width=surface.spacing)
    return result


def _flat_with_holes(chart, vertices, limit):
    """Whether a region with a hole lies flat as it is, like a patch around a tail."""
    p = vertices[chart.source[chart.triangles]]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    if np.linalg.norm(normal.sum(axis=0)) < .7 * np.linalg.norm(normal, axis=1).sum():
        return False
    try:
        flat = flatten.flatten(vertices[chart.source], chart.triangles, accuracy=.001)
    except flatten.FlattenError:
        return False
    return surface_pattern._safe_flat(surface_pattern.Chart(
        chart.source, chart.triangles, chart.faces, chart.boundary, flat), limit)
