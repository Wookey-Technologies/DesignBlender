# SPDX-License-Identifier: Apache-2.0
"""Garment lines drawn on a body, kept apart from the garment document.

Lines share points, so moving a point where lines meet moves them all and
keeps regions closed. A place remembers the mesh vertices around it, so the
lines follow a new pose. A point name starting with ~ means its mirror image.
"""

from dataclasses import asdict, dataclass, field
import json

import numpy as np

from .body_surface import SurfaceError, Trace

IMAGE = "~"


@dataclass
class Place:
    """A spot on the body that survives a new pose."""
    vertices: list
    weights: list
    count: int        # vertices in the mesh it was made on
    position: list    # used when the mesh has changed


@dataclass
class Point:
    place: Place
    corner: bool = False
    middle: bool = False  # stays on the mirror plane


@dataclass
class Line:
    points: list
    closed: bool = False
    mirror: bool = False


@dataclass
class Pick:
    """A place inside a region that becomes cloth."""
    place: Place
    mirror: bool = False


@dataclass
class Drawing:
    points: dict = field(default_factory=dict)
    lines: dict = field(default_factory=dict)
    picks: list = field(default_factory=list)
    next_id: int = 1

    def new_id(self):
        self.next_id += 1
        return str(self.next_id - 1)


def dumps(drawing):
    return json.dumps(asdict(drawing))


def loads(text):
    raw = json.loads(text)
    return Drawing(
        {k: Point(Place(**p["place"]), p["corner"], p["middle"]) for k, p in raw["points"].items()},
        {k: Line(**line) for k, line in raw["lines"].items()},
        [Pick(Place(**p["place"]), p["mirror"]) for p in raw["picks"]], raw["next_id"])


class Plane:
    def __init__(self, center, normal):
        self.center = np.asarray(center, float)
        self.normal = np.asarray(normal, float) / np.linalg.norm(normal)

    def height(self, p):
        return float((np.asarray(p, float) - self.center) @ self.normal)

    def image(self, p):
        return np.asarray(p, float) - 2 * self.height(p) * self.normal


def place(surface, spot):
    w = np.clip(surface.weights(spot), 0, 1)
    return Place([int(v) for v in surface.triangles[spot[0]]], [float(v) for v in w / w.sum()],
                 len(surface.vertices), [float(v) for v in spot[1]])


def spot(surface, at):
    if at.count == len(surface.vertices):
        return surface.nearest(np.array(at.weights) @ surface.vertices[at.vertices])
    return surface.nearest(np.array(at.position))


def on_plane(surface, at, plane):
    """The nearest spot where the body meets the mirror plane."""
    found = at
    for _ in range(30):
        height = plane.height(found[1])
        if abs(height) < surface.size * 1e-7:
            return found
        moved = surface.nearest(found[1] - height * plane.normal)
        if abs(plane.height(moved[1])) > abs(height) * .9:
            # A wall facing the plane: walk along the surface instead.
            normal = surface.normal(found)
            side = np.cross(plane.normal, normal)
            if np.linalg.norm(side) < 1e-6:
                break
            downhill = -np.sign(height) * (plane.normal - normal * (plane.normal @ normal))
            slope = max(float(np.linalg.norm(downhill)), 1e-3)
            moved = surface.nearest(found[1] + downhill / slope * abs(height) / slope)
        found = moved
    return found


def image(surface, at, plane):
    return surface.nearest(plane.image(at[1]))


def spots(drawing, surface, plane=None):
    """Where every point, and every mirrored point, is on the surface."""
    mirrored = {name.lstrip(IMAGE) for line in drawing.lines.values() if line.mirror for name in line.points}
    mirrored |= {name[1:] for line in drawing.lines.values() for name in line.points if name[0] == IMAGE}
    result = {}
    for name, point in drawing.points.items():
        at = spot(surface, point.place)
        if plane is not None and name in mirrored:
            if point.middle:
                at = on_plane(surface, at, plane)
                result[IMAGE + name] = at
            else:
                result[IMAGE + name] = image(surface, at, plane)
        result[name] = at
    return result


def flip(name):
    return name[1:] if name[0] == IMAGE else IMAGE + name


@dataclass
class Run:
    """One connected curve: a line, its image, or both joined at the plane."""
    names: list
    closed: bool
    sources: list         # for each part between points: (part of the line, mirrored)
    trace: Trace = None


def runs(drawing, line_id, plane):
    line = drawing.lines[line_id]
    names = list(line.points)
    if len(names) < 2:
        return []
    middle = [drawing.points[n.lstrip(IMAGE)].middle for n in names]
    ours = [(i, False) for i in range(len(names) - (not line.closed))]
    if not line.mirror or plane is None or all(middle):
        return [Run(names, line.closed, ours)]
    other = [flip(n) for n in names]
    theirs = [(i, True) for i, _ in ours]
    if line.closed or not (middle[0] or middle[-1]):
        return [Run(names, line.closed, ours), Run(other, line.closed, theirs)]
    if middle[0] and middle[-1]:
        return [Run(names + other[-2:0:-1], True, ours + theirs[::-1])]
    if middle[0]:
        return [Run(other[:0:-1] + names, False, theirs[::-1] + ours)]
    return [Run(names + other[-2::-1], False, ours + theirs[::-1])]


def trace_line(drawing, surface, line_id, at, plane=None):
    """The runs of one line, with their traces on the surface."""
    result = []
    for run in runs(drawing, line_id, plane):
        if len(run.names) > 1:
            corners = [k for k, n in enumerate(run.names) if drawing.points[n.lstrip(IMAGE)].corner]
            run.trace = surface.line([at[n] for n in run.names], corners, run.closed)
            result.append(run)
    return result


def traces(drawing, surface, plane=None):
    at = spots(drawing, surface, plane)
    return {line_id: trace_line(drawing, surface, line_id, at, plane) for line_id in drawing.lines}


def add_point(drawing, surface, at, plane=None, middle=False, corner=False):
    """Add a point; `middle` puts it on the mirror plane."""
    if middle:
        at = on_plane(surface, at, plane)
    name = drawing.new_id()
    drawing.points[name] = Point(place(surface, at), corner, middle)
    return name


def nearest_on(trace, position):
    """(distance, segment, spot) of the closest place on a trace."""
    a, d = trace.points[:-1], np.diff(trace.points, axis=0)
    t = np.clip(((position - a) * d).sum(axis=1) / np.maximum((d**2).sum(axis=1), 1e-30), 0, 1)
    points = a + t[:, None] * d
    distance = np.linalg.norm(points - position, axis=1)
    k = int(distance.argmin())
    return float(distance[k]), k, (int(trace.faces[k]), points[k])


def insert(drawing, surface, line_id, run, segment, at, plane=None):
    """Put a new point on a line, on the given segment of one of its runs.

    Returns the name to use for it at `at`, which may be a mirror image.
    """
    for name, knot in zip(run.names + run.names[:1], run.trace.knots):
        if np.linalg.norm(run.trace.points[knot] - at[1]) < surface.size * 1e-4:
            return name
    part = int(np.searchsorted(run.trace.knots, segment, side="right")) - 1
    index, mirrored = run.sources[part]
    line = drawing.lines[line_id]
    middle = plane is not None and line.mirror and len(line.points) > 1 and all(
        drawing.points[n.lstrip(IMAGE)].middle for n in line.points)
    name = add_point(drawing, surface, image(surface, at, plane) if mirrored else at, plane, middle)
    line.points.insert(index + 1, name)
    return flip(name) if mirrored else name


def remove_point(drawing, name):
    """Remove a point. Lines left without a length go too."""
    name = name.lstrip(IMAGE)
    for line_id, line in list(drawing.lines.items()):
        line.points = [n for n in line.points if n.lstrip(IMAGE) != name]
        if len(line.points) < (3 if line.closed else 2):
            line.closed = False
        if len(line.points) < 2:
            del drawing.lines[line_id]
    clean(drawing)


def remove_line(drawing, line_id):
    del drawing.lines[line_id]
    clean(drawing)


def clean(drawing):
    used = {n.lstrip(IMAGE) for line in drawing.lines.values() for n in line.points}
    drawing.points = {k: p for k, p in drawing.points.items() if k in used}


def all_traces(found):
    return [run.trace for lines in found.values() for run in lines]
