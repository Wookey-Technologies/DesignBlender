# SPDX-License-Identifier: Apache-2.0
"""Finds pieces, edges, internal lines and seams under the pointer on 3D cloth."""

import json
from dataclasses import dataclass

import bpy
import numpy as np
from bpy.app.handlers import persistent
from mathutils import Vector

from ..core import cloth_lines, document, measure, placement
from . import cloth_drag, hidden_pieces, shape_object, store, surface_parts

_REACH = 8  # pixels
_MAX_LAYERS = 64

_views = {}  # root's session_uid -> View


class View:
    """One garment's cloth as it is shown now. Rebuilt only when it changes."""

    def __init__(self):
        self.cache, self.key, self.garment, self.text = {}, None, None, None
        self.fresh = False
        self.version = 0  # counts poses, for whoever keeps something made from one

    def update(self, context, root):
        source = surface_parts._source(root)
        if source is None or source.mode != "OBJECT":
            return None
        text, hidden = root[store.PROPERTY], hidden_pieces.hidden(root)
        changed = self.text != text
        if changed:
            self.garment, self.text = document.loads(text), text
        cloth = shape_object.find(root)
        stamp = cloth.data.get(shape_object._TOPOLOGY) if cloth is not None else None
        version = source.session_uid, source.data.session_uid, hidden, stamp
        if self.fresh and not changed and self.key[:4] == version:
            return self
        if self.key is not None and self.key[3] != stamp:
            self.cache = {}  # fitting changes flat positions and nothing else
        surface = surface_parts._surface(source, context.evaluated_depsgraph_get(), both=source != cloth, cache=self.cache)
        if surface is None or not len(surface[1]):
            return None
        pieces, owners, flat, self.corners = surface
        self.vertices, self.back = surface.vertices, surface.back
        key = (*version, id(flat))
        if changed or key != self.key:
            self.pieces, self.owners, self.flat, self.face_piece = pieces, owners, flat, surface.face_piece
            made = cloth.data.get(shape_object._PATTERN) if cloth is not None else None
            self.pattern = json.loads(made) if made else {}
            self.lines = cloth_lines.ClothLines(self.garment, pieces, owners, flat, self.pattern)
            self.key = key
        self.root, self.source = root.session_uid, source.session_uid
        self.watched = {root.session_uid, source.session_uid, source.data.session_uid}
        self.samples = self.lines.positions(self.corners)
        self.fresh, self.version = True, self.version + 1
        return self

    def triangles(self, piece):
        """3D corners of a piece's cloth, as a flat list of points."""
        return self.corners[self.owners == self.pieces.index(piece)].reshape(-1, 3) if piece in self.pieces else np.empty((0, 3))


def view(context, root):
    """The garment's View, or None while it has no cloth in this 3D view."""
    source = surface_parts._source(root)
    if source is None or not source.visible_get() or not source.visible_in_viewport_get(context.space_data):
        return None
    return _views.setdefault(root.session_uid, View()).update(context, root)


@dataclass(frozen=True)
class Target:
    """Something a click can select."""

    root: str  # the garment's object
    kind: str  # "piece", "edge", "line" or "seam"
    id: str
    piece: str
    visible: bool


def _surfaces(context, origin, direction, owners, stop=np.inf, *, step=1e-5):
    """What a ray meets, nearest first: (distance, root name, piece ID), or None for both on other objects.

    Passes through the garment's own buttons, thread and trims, and through
    objects drawn only as wires or bounds.
    """
    graph, viewport = context.evaluated_depsgraph_get(), context.space_data
    start, found = origin, []
    for _ in range(_MAX_LAYERS):
        hit, point, _, face, obj, matrix = context.scene.ray_cast(graph, start, direction)
        if not hit:
            break
        distance = (point - origin).dot(direction)
        if distance > stop:
            break
        if cloth_drag.visible_hit(obj, matrix, viewport, graph):
            owner = owners.get(obj)
            if owner is not None:
                root, cloth = owner
                if (cloth is not None and 0 <= face < len(cloth.face_piece)
                        and 0 <= cloth.face_piece[face] < len(cloth.pieces)):
                    found.append((distance, root.name, cloth.pieces[cloth.face_piece[face]]))
            elif obj.display_type not in {"WIRE", "BOUNDS"}:
                found.append((distance, None, None))
        after = point + direction * step
        if after == start:
            break
        start = after
    return found


def _clip(view3d, points):
    matrix = np.array(view3d.perspective_matrix)
    return points @ matrix[:, :3].T + matrix[:, 3]


def _pixels(region, view3d, points):
    """Screen positions and which points lie between the clipping planes."""
    clip = _clip(view3d, points)
    w = clip[:, 3]
    front = (w > 0) & (np.abs(clip[:, 2]) <= w)
    screen = clip[:, :2] / np.where(front, w, 1)[:, None]
    return (screen + 1) / 2 * (region.width, region.height), front


def screen_paths(region, view3d, points):
    """Visible runs of a polyline, and whether each includes the true start or end."""
    clip = _clip(view3d, points)
    size = region.width, region.height
    if (np.abs(clip[:, :3]) <= clip[:, 3:]).all():
        yield (clip[:, :2] / clip[:, 3:] + 1) * .5 * size, True, True
        return
    rows, pixels, limits, _ = cloth_lines.project_segments(clip, np.arange(len(clip) - 1), size)
    if not len(rows):
        return
    split = (np.diff(rows) != 1) | (limits[:-1, 1] < 1) | (limits[1:, 0] > 0)
    for group in np.split(np.arange(len(rows)), np.flatnonzero(split) + 1):
        first, last = group[0], group[-1]
        path = np.vstack((pixels[first, 0], pixels[group, 1]))
        yield path, rows[first] == 0 and limits[first, 0] == 0, rows[last] == len(clip) - 2 and limits[last, 1] == 1


def _candidates(region, view3d, views, pointer, reach, top):
    """At a close join prefer the piece under the pointer."""
    near = []
    for root, shown in views:
        clip = _clip(view3d, shown.samples)
        for distance, run, fraction, sample, weight in shown.lines.near(
                clip, (region.width, region.height), pointer, reach):
            near.append((distance, root, shown, run, fraction, sample, weight))
    near.sort(key=lambda row: (round(row[0] / 3), (row[1].name, row[3].piece) != top, row[0]))
    return near


def pick(context, region, view3d, x, y):
    """Everything under a window position, in the order that clicks reach it.

    What can be seen comes first: the nearest seam, its edges and lines, then
    the piece. Cloth farther in follows by depth.
    """
    origin, direction = cloth_drag.ray(region, view3d, x, y)
    direction.normalize()
    owners, views = {}, []
    for root in store.roots(context.scene):
        shown = view(context, root)
        for child in root.children:
            owners[child] = root, None
        if shown is not None:
            owners[surface_parts._source(root)] = root, shown
            views.append((root, shown))
    hits = _surfaces(context, origin, direction, owners)
    top = hits[0][1:] if hits else None

    reach = _REACH * context.preferences.system.ui_scale
    pointer = np.array((x - region.x, y - region.y), float)
    near = _candidates(region, view3d, views, pointer, reach, top)
    result, deeper = {}, []

    def offer(target):
        result.setdefault((target.root, target.kind, target.id), target)

    checked = set()
    for distance, root, shown, run, fraction, sample, weight in near:
        if (root.name, run.edge) in checked:
            continue
        if len(checked) >= 12:
            break
        checked.add((root.name, run.edge))
        place = (1 - weight) * shown.samples[sample] + weight * shown.samples[sample + 1]
        depth, visible = _seen(context, region, view3d, owners, root, shown, run, place)
        found = [Target(root.name, "seam", seam, run.piece, visible) for seam in shown.lines.seams_at(run.edge, fraction)]
        found.append(Target(root.name, "line", run.line, run.piece, visible) if run.line
                     else Target(root.name, "edge", run.edge, run.piece, visible))
        if visible:
            for target in found:
                offer(target)
        else:
            deeper.append((depth - 1e-3, found))
    for index, (distance, root, piece) in enumerate(hits):
        if root is not None:
            target = Target(root, "piece", piece, piece, index == 0)
            if index == 0:
                offer(target)
            else:
                deeper.append((distance, [target]))
    for _, found in sorted(deeper, key=lambda row: row[0]):
        for target in found:
            offer(target)
    return list(result.values())


def _seen(context, region, view3d, owners, root, shown, run, place):
    """Distance to a place on an edge, and whether nothing covers it there.

    The cloth of the edge itself, and what is sewn to it, curves and has
    thickness, so it may lie slightly in front. Other cloth may not: a pocket
    can be a millimeter above the line it covers.
    """
    spacing = shown.garment.piece(run.piece).particle_distance or shown.garment.particle_distance
    point = Vector(place)
    x, y = _pixels(region, view3d, place[None])[0][0]
    origin, direction = cloth_drag.ray(region, view3d, x + region.x, y + region.y)
    direction.normalize()
    spacing /= (root.matrix_world.inverted().to_3x3() @ direction).length
    depth = (point - origin).dot(direction)
    own = {(root.name, piece) for piece in shown.lines.partners(run.edge)}
    for distance, *owner in _surfaces(context, origin, direction, owners, stop=depth - spacing * .05):
        if tuple(owner) not in own or distance < depth - spacing * .5:
            return depth, False
    return depth, True


class EdgePick:
    """A visible place on the active garment. Snap in pixels, sew in flat lengths."""

    def __init__(self, context, root, event, start=None):
        self.place, self.error = None, None
        self.context, self.root = context, root
        x, y = event.mouse_x, event.mouse_y
        found = cloth_drag.view_at(context, x, y)
        if root is None or found is None or found[0] != context.area:
            return
        _, self.region, self.view = found
        source = surface_parts._source(root)
        if source is None:
            return
        try:
            shape_object.check_transform(root)
            shape_object.check_transform(source)
        except placement.PlacementError as error:
            self.error = str(error)
            return
        self.shown = shown = view(context, root)
        if shown is None:
            return
        self.pointer = np.array((x - self.region.x, y - self.region.y))
        self.reach = _REACH * context.preferences.system.ui_scale
        self.owners = {child: (root, None) for child in root.children}
        self.owners[source] = root, shown
        origin, direction = cloth_drag.ray(self.region, self.view, x, y)
        hits = _surfaces(context, origin, direction, self.owners)
        top = hits[0][1:] if hits else None
        near = _candidates(self.region, self.view, [(root, shown)], self.pointer, self.reach, top)
        first = shown.lines.by_edge.get(start[0]) if start else None
        for _, _, _, run, fraction, _, _ in near:
            if start and (not first or (first.piece, first.line) != (run.piece, run.line)):
                continue
            if self._visible(run, self._point((run.edge, fraction))):
                self.place = run.edge, fraction
                break

    def _point(self, place):
        """A chord between samples on a bend can lie just inside the cloth.
        Interpolate in the pattern and put the pick back on the supporting face.
        """
        lines = self.shown.lines
        edge, fraction = place
        run = lines.by_edge[edge]
        along = lines.fractions[run.start:run.stop]
        i = run.start + max(0, np.searchsorted(along, fraction) - 1)
        lo, hi = lines.fractions[i:i + 2]
        weight = (fraction - lo) / (hi - lo)
        faces = lines.triangles[i:i + 2]
        if faces[0] == faces[1] or weight == 0 or weight == 1:
            a, b = self.shown.samples[i:i + 2]
            return a + weight * (b - a)
        flat = self.shown.flat[faces]
        a, b = np.einsum("ni,nij->nj", lines.weights[i:i + 2], flat)
        face, _, bary = measure.nearest_triangle(a + weight * (b - a), flat)
        return bary @ self.shown.corners[faces[face]]

    def _visible(self, run, point):
        # Start at the cloth so a long orthographic ray cannot round away a
        # small gap. Even the same piece can cover this point at a fold.
        screen, front = _pixels(self.region, self.view, point[None])
        if not front[0] or np.linalg.norm(screen[0] - self.pointer) > self.reach:
            return False
        x, y = screen[0]
        _, direction = cloth_drag.ray(self.region, self.view, x + self.region.x, y + self.region.y)
        direction.normalize()
        garment = self.shown.garment
        spacing = garment.piece(run.piece).particle_distance or garment.particle_distance
        step = .001 * spacing / (self.root.matrix_world.inverted().to_3x3() @ direction).length
        start = Vector(point) - direction * step
        # The near plane is z + w = 0 in clip space. Ignore anything closer to the eye.
        matrix = np.array(self.view.perspective_matrix)
        plane = matrix[2] + matrix[3]
        slope = plane[:3] @ direction
        stop = (plane[:3] @ start + plane[3]) / slope if slope > 0 else np.inf
        return not _surfaces(self.context, start, -direction, self.owners, stop=stop, step=step)

    def distance(self, place):
        point = self._point(place)
        screen, front = _pixels(self.region, self.view, point[None])
        return float(np.linalg.norm(screen[0] - self.pointer)) if front[0] else np.inf

    def snap(self, match=None):
        """Prefer a matching length on a tie. Check visibility at the snap itself."""
        if self.place is None:
            return None, False
        lines = self.shown.lines
        run = lines.by_edge[self.place[0]]
        corners = lines.corners[run.piece, run.line]
        points = self.shown.samples[[index for index, _ in corners]]
        screen, front = _pixels(self.region, self.view, points)
        distances = np.linalg.norm(screen - self.pointer, axis=1)
        candidates = [(self.distance(match), match)] if match is not None else []
        candidates.extend((distances[i], corners[i][1]) for i in np.flatnonzero(front & (distances <= self.reach)))
        for distance, place in sorted(candidates, key=lambda row: row[0]):
            if distance <= self.reach and self._visible(lines.by_edge[place[0]], self._point(place)):
                return place, True
        return self.place, False


@persistent
def _changed(scene, depsgraph):
    if not _views:
        return
    updated = {u.id.original.session_uid for u in depsgraph.updates if u.is_updated_geometry or u.is_updated_transform}
    for shown in _views.values():
        if shown.fresh and not updated.isdisjoint(shown.watched):
            shown.fresh = False


@persistent
def _all_changed(*_):
    for shown in _views.values():
        shown.fresh = False


@persistent
def _forget(*_):
    _views.clear()


_HANDLERS = (
    (bpy.app.handlers.depsgraph_update_post, _changed), (bpy.app.handlers.frame_change_post, _all_changed),
    (bpy.app.handlers.undo_post, _all_changed), (bpy.app.handlers.redo_post, _all_changed),
    (bpy.app.handlers.load_pre, _forget),
)


def register():
    for handlers, function in _HANDLERS:
        handlers.append(function)


def unregister():
    for handlers, function in _HANDLERS:
        handlers.remove(function)
    _forget()
