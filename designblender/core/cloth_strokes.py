# SPDX-License-Identifier: Apache-2.0
"""Project a drawn stroke through cloth triangles into the flat pattern."""

from dataclasses import dataclass

import numpy as np

from . import cloth_scale, curves, editing, lines
from .document import piece_edges
from .seam_gaps import MAX_SEAM_GAP

_TOLERANCE = .0001  # 0.1 mm in the flat pattern


@dataclass
class Path:
    piece: str
    flat: np.ndarray
    world: np.ndarray


class Projection:
    """One cloth pose and camera. Triangle crossings preserve folds exactly."""

    def __init__(self, pieces, owners, flat, corners, matrix):
        self.pieces, self.owners, self.flat, self.corners = pieces, owners, flat, corners
        clip = corners @ matrix[:, :3].T + matrix[:, 3]
        self.w = clip[:, :, 3]
        safe = np.where(self.w > 1e-9, self.w, 1)
        self.screen, self.depth = clip[:, :, :2] / safe[..., None], clip[:, :, 2] / safe
        sides = (self.screen[:, 1:] - self.screen[:, :1]).transpose(0, 2, 1)
        det = np.linalg.det(sides)
        self.valid = (self.w > 1e-9).all(axis=1) & (np.abs(det) > 1e-18)
        sides[~self.valid] = np.eye(2)
        self.inverse = np.linalg.inv(sides)

    def trace(self, start, end):
        """Visible parts of a screen segment, in drawing order.

        Intersect every crossed triangle, rather than sampling at pixel steps.
        Perspective weights recover the same flat position as a 3D ray hit.
        """
        if np.linalg.norm(np.subtract(end, start)) < 1e-12:
            return []
        uv = np.einsum('nij,nkj->nki', self.inverse,
                       np.array([start, end])[None] - self.screen[:, :1])
        bary = np.concatenate((1 - uv.sum(axis=2, keepdims=True), uv), axis=2)
        a, delta = bary[:, 0], bary[:, 1] - bary[:, 0]
        moving = np.abs(delta) > 1e-14
        cut = -a / np.where(moving, delta, 1)
        low = np.maximum(0, np.where(delta > 1e-14, cut, -np.inf).max(axis=1))
        high = np.minimum(1, np.where(delta < -1e-14, cut, np.inf).min(axis=1))
        valid = self.valid & ~((~moving) & (a < -1e-10)).any(axis=1) & (high - low > 1e-10)
        rows = np.flatnonzero(valid)
        paths = []
        last = None
        for first, stop, row in self._visible(low, high, rows, a, delta):
            if row is None:
                last = None
                continue
            weights = (a[row] + np.array([first, stop])[:, None] * delta[row]) / self.w[row]
            weights /= weights.sum(axis=1)[:, None]
            flat, world = weights @ self.flat[row], weights @ self.corners[row]
            piece = self.pieces[self.owners[row]]
            if piece is None:
                last = None
                continue
            if last is not None and last.piece == piece and np.linalg.norm(last.flat[-1] - flat[0]) < 1e-7:
                last.flat = np.vstack((last.flat, flat[1]))
                last.world = np.vstack((last.world, world[1]))
            else:
                last = Path(piece, flat, world)
                paths.append(last)
        # Separately stored seam vertices can leave nanometer gaps after float32 storage.
        return join([], [p for p in paths if np.linalg.norm(np.diff(p.flat, axis=0), axis=1).sum() >= editing.MIN_LENGTH])

    def _visible(self, low, high, rows, a, delta):
        cuts = np.unique(np.r_[low[rows], high[rows]])
        depth = (a*self.depth).sum(axis=1)
        slope = (delta*self.depth).sum(axis=1)
        for first, stop in zip(cuts[:-1], cuts[1:]):
            if stop - first < 1e-10:
                continue
            middle = (first + stop)/2
            own = rows[(low[rows] <= middle) & (high[rows] >= middle)]
            if not len(own):
                yield first, stop, None
                continue
            # A body crossing the cloth can change which is in front inside a triangle.
            i, j = np.triu_indices(len(own), 1)
            difference = slope[own[i]] - slope[own[j]]
            moving = np.abs(difference) > 1e-14
            at = (depth[own[j[moving]]] - depth[own[i[moving]]]) / difference[moving]
            splits = np.unique(np.r_[first, at[(at > first) & (at < stop)], stop])
            for start, end in zip(splits[:-1], splits[1:]):
                row = own[np.argmin(depth[own] + (start+end)/2*slope[own])]
                yield start, end, row


def join(paths, following):
    """Append another screen segment, joining continuous flat paths."""
    for path in following:
        if paths and paths[-1].piece == path.piece and np.linalg.norm(paths[-1].flat[-1] - path.flat[0]) < 1e-7:
            paths[-1].flat = np.vstack((paths[-1].flat, path.flat[1:]))
            paths[-1].world = np.vstack((paths[-1].world, path.world[1:]))
        else:
            paths.append(Path(path.piece, path.flat.copy(), path.world.copy()))
    return paths


def _simplify(points):
    """Keep bends within 0.1 mm, including narrow folds between clicks."""
    keep, pending = {0, len(points) - 1}, [(0, len(points) - 1)]
    while pending:
        a, b = pending.pop()
        if b - a < 2:
            continue
        step, away = points[b] - points[a], points[a+1:b] - points[a]
        along = np.clip(away @ step / max(step @ step, 1e-30), 0, 1)
        distance = np.linalg.norm(away - along[:, None] * step, axis=1)
        index = int(np.argmax(distance))
        if distance[index] > _TOLERANCE:
            mid = a + 1 + index
            keep.add(mid)
            pending.extend(((a, mid), (mid, b)))
    return points[sorted(keep)]


def _attachment(piece, position):
    best = None
    holes = {e.id for line in piece.lines if line.hole for e in line.edges}
    for edge in piece_edges(piece):
        if edge.id in holes:
            continue
        curve = editing.edge_curve(piece, edge)
        t, _, distance = curves.nearest(curve, position)
        if distance <= .00025 and (best is None or distance < best[0]):
            best = distance, edge.id, float(curves.t_to_fraction(curve, t))
    return (best[1], best[2]) if best else None


def _sewn(garment, a, b):
    if a is None or b is None:
        return False
    def includes(spans, place):
        return any(s.edge == place[0] and min(s.start, s.end) - 1e-6 <= place[1] <= max(s.start, s.end) + 1e-6 for s in spans)
    return any(s.enabled and ((includes(s.a, a) and includes(s.b, b)) or (includes(s.b, a) and includes(s.a, b)))
               for s in garment.seams)


def pattern_paths(garment, paths, world_to_local=None):
    """Plan internal lines, refusing jumps across unsewn cloth or hidden folds."""
    result, ends, previous = [], [], None
    for path in paths:
        piece = garment.piece(path.piece)
        points = _simplify(path.flat)
        if np.linalg.norm(np.diff(points, axis=0), axis=1).sum() < editing.MIN_LENGTH:
            continue
        start, end = _attachment(piece, points[0]), _attachment(piece, points[-1])
        places = list(map(tuple, editing.to_table(piece, points)))
        places[0], places[-1] = start or places[0], end or places[-1]
        if result and not _sewn(garment, ends[-1], start):
            raise editing.EditError("The line leaves the cloth or crosses an unsewn edge. Turn the garment and draw each visible part")
        if previous is not None:
            gap = path.world[0] - previous.world[-1]
            if world_to_local is not None:
                gap = world_to_local[:3, :3] @ gap
            unit = cloth_scale.pattern_unit(garment.pieces)
            allowed = MAX_SEAM_GAP * unit
            outline = {e.id for p in garment.pieces for e in p.outline}
            if ends[-1][0] not in outline or start[0] not in outline:
                fabrics = {f.id: f for f in garment.fabrics}
                allowed += max(fabrics[p.fabric or garment.default_fabric].thickness for p in garment.pieces) + .0015 * unit
            if np.linalg.norm(gap) > allowed + 1e-7:
                raise editing.EditError("The line crosses an open seam. Close the sewing or draw each piece separately")
        result.append((piece.id, places))
        ends.append(end)
        previous = path
    if not result:
        raise editing.EditError("Draw the line across visible cloth")
    plans, shapes = [], []
    for pid, places in result:
        piece, _, curves = lines._check_line(garment, pid, places, internal=True)
        points = np.array([c[0] for c in curves] + [curves[-1][-1]])
        link = editing.linked_partner(garment, piece)
        image = link[1].id if link else pid if piece.symmetry is not None else None
        if any(other == image and points.shape == shape.shape
               and (np.allclose(points, shape * (-1, 1), atol=_TOLERANCE, rtol=0)
                    or np.allclose(points[::-1], shape * (-1, 1), atol=_TOLERANCE, rtol=0))
               for other, shape in shapes):
            continue
        plans.append((pid, places))
        shapes.append((pid, points))
    return plans


def add_line(garment, piece_id, places):
    """Add a traced line, allowing its ends to meet internal sewing lines too."""
    piece, specs, shape = lines._check_line(garment, piece_id, places, internal=True)
    return lines._insert_line(garment, piece, shape, False, specs)


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('add_line',))
