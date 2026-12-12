# SPDX-License-Identifier: Apache-2.0
"""Folds placed cloth along an internal line or a seam, in 3D.

The cloth beyond the line turns about it like a hinge, bringing along
everything sewn to it. Angles are signed like the solver's: positive is
mountain, negative is valley, zero is flat and half a turn lies flat on itself.
"""

import math
from dataclasses import dataclass

import numpy as np

from . import checks, cloth_scale, document, lines, sewing
from .editing import EditError

FOLDED = math.radians(3)  # tolerance for recognizing authored folds with layer clearance


class FoldError(EditError):
    """The cloth cannot fold here. The message says why."""


@dataclass
class Crease:
    """One fold line as it lies on the mesh."""

    item: str  # internal line or seam ID
    still: np.ndarray  # vertices along the crease, on the cloth that stays
    moving: np.ndarray  # the same places on the cloth that folds
    still_faces: list  # for each stretch, the triangle on either side
    moving_faces: list
    side: int  # 1 if the folding cloth is left of the crease, seen from the front
    spacing: float  # m, a typical stretch


@dataclass
class Hinge:
    """Everything needed to fold one connected part of a garment."""

    creases: list
    vertices: np.ndarray  # those that turn
    pieces: list  # indices of the pieces they belong to


def _edges_to_faces(triangles):
    faces = {}
    for f, tri in enumerate(triangles.tolist()):
        for k in range(3):
            faces[tri[k], tri[(k + 1) % 3]] = f
    return faces


def _runs(garment, mesh, item):
    """(left vertices, right vertices) along each unbroken run of a crease."""
    for piece in garment.pieces:
        for line in piece.lines:
            if line.id != item:
                continue
            if line.hole:
                raise FoldError("Holes cannot fold")
            if line.closed:
                raise FoldError("A closed line cannot fold. Use a line that crosses the piece")
            if piece.id not in mesh.pieces:
                raise FoldError(f"Place {piece.name} in 3D first")
            path = []
            for edge in line.edges:
                path += mesh.edge_vertices[edge.id][bool(path):].tolist()
            return [(path, path)]
    for seam in garment.seams:
        if seam.id == item:
            if not seam.enabled:
                raise FoldError("Turn the seam on before folding along it")
            runs = [(c.a.tolist(), c.b.tolist()) for c in mesh.chains if c.seam == item]
            if not runs:
                raise FoldError("Place both sides of the seam in 3D first")
            return runs
    raise FoldError(f"Unknown fold line {item}")


def _regions(triangles, cuts):
    """Label the triangles connected without passing a cut edge."""
    parent = list(range(len(triangles)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for f, tri in enumerate(triangles.tolist()):
        for k in range(3):
            edge = tuple(sorted((tri[k], tri[(k + 1) % 3])))
            if edge in cuts:
                continue
            if edge in owner:
                parent[find(f)] = find(owner[edge])
            owner[edge] = f
    return np.array([find(f) for f in range(len(triangles))], dtype=int)


def hinges(garment, mesh, items, *, other_side=False):
    """Split the cloth at the fold lines `items` and choose what turns.

    The smaller side folds, with everything sewn to it, unless `other_side`.
    Lines that fold parts sewn together, such as both halves of a cuff, turn
    as one. Returns a list of Hinge.
    """
    items = list(dict.fromkeys(items))
    if not items:
        raise FoldError("Select a fold line or a seam first")
    faces = _edges_to_faces(mesh.triangles)
    runs = [(item, a, b) for item in items for a, b in _runs(garment, mesh, item)]
    cuts = {tuple(sorted(pair)) for _, a, b in runs for path in (a, b) for pair in zip(path, path[1:])}
    region = _regions(mesh.triangles, cuts)

    sides = []  # per run: (left regions, right regions, left faces, right faces)
    for item, a, b in runs:
        if a is b or a == b:
            left = [faces.get((p, q)) for p, q in zip(a, a[1:])]
            right = [faces.get((q, p)) for p, q in zip(a, a[1:])]
        else:
            left = [faces.get((p, q), faces.get((q, p))) for p, q in zip(a, a[1:])]
            right = [faces.get((p, q), faces.get((q, p))) for p, q in zip(b, b[1:])]
        if not left or None in left or None in right:
            raise FoldError("A fold line must cross the piece from edge to edge")
        sides.append(({int(region[f]) for f in left}, {int(region[f]) for f in right}, left, right))

    # Cloth parts are joined by every other seam.
    links = {}
    for chain in mesh.chains:
        if chain.seam in items:
            continue
        # A corner on the crease touches both sides. Follow whole stretches.
        for k in range(len(chain.a) - 1):
            ends = []
            for path in (chain.a, chain.b):
                p, q = int(path[k]), int(path[k + 1])
                f = faces.get((p, q), faces.get((q, p)))
                if f is not None:
                    ends.append(int(region[f]))
            if len(ends) == 2 and ends[0] != ends[1]:
                links.setdefault(ends[0], set()).add(ends[1])
                links.setdefault(ends[1], set()).add(ends[0])

    def spread(start):
        seen, waiting = set(start), list(start)
        while waiting:
            for other in links.get(waiting.pop(), ()):
                if other not in seen:
                    seen.add(other)
                    waiting.append(other)
        return seen

    corners = mesh.rest[mesh.triangles]
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
    weight = {int(r): float(area[region == r].sum()) for r in np.unique(region)}
    name = {int(r): garment.piece(mesh.pieces[int(mesh.triangle_piece[np.flatnonzero(region == r)[0]])]).name
            for r in weight}

    # Runs whose parts are sewn together turn as one.
    flaps = [(spread(left), spread(right)) for left, right, _, _ in sides]
    groups, done = [], set()
    for i in range(len(runs)):
        if i in done:
            continue
        pair = [set(flaps[i][0]), set(flaps[i][1])]
        members, flipped = [i], {i: False}
        done.add(i)
        grown = True
        while grown:
            grown = False
            for j in range(len(runs)):
                if j in done:
                    continue
                for flip in (False, True):
                    first, second = flaps[j][::-1] if flip else flaps[j]
                    if first & pair[0] and second & pair[1]:
                        pair[0] |= first
                        pair[1] |= second
                        members.append(j)
                        flipped[j] = flip
                        done.add(j)
                        grown = True
                        break
        groups.append((pair, members, flipped))

    result = []
    for (first, second), members, flipped in groups:
        both = first & second
        if both:
            direct = set().union(*(sides[j][0] | sides[j][1] for j in members))
            if both & direct and not (both - direct):
                raise FoldError("A fold line must cross the piece from edge to edge")
            names = ", ".join(sorted({name[r] for r in both - direct}))
            raise FoldError(f"{names} is sewn to both sides of this fold. Select its fold line too")
        size = [sum(weight[r] for r in part) for part in (first, second)]
        turn_first = (size[0] < size[1] * (1 - 1e-6)) != bool(other_side)
        moving = first if turn_first else second
        mask = np.isin(region, list(moving))
        vertices = np.unique(mesh.triangles[mask])
        creases = []
        for j in members:
            item, a, b = runs[j]
            left_turns = turn_first != flipped[j]
            mine, other = (a, b) if left_turns else (b, a)
            _, _, left, right = sides[j]
            mine_faces, other_faces = (left, right) if left_turns else (right, left)
            line = np.array(other)
            p, q = int(line[0]), int(line[1])
            # The cloth that stays decides which way the crease runs.
            still_left = faces.get((p, q)) == other_faces[0]
            step = np.linalg.norm(np.diff(mesh.rest[line], axis=0), axis=1)
            creases.append(Crease(item, line, np.array(mine), other_faces, mine_faces,
                                  -1 if still_left else 1, float(np.median(step))))
        shared = np.unique(np.concatenate([c.still for c in creases if np.array_equal(c.still, c.moving)]
                                          or [np.empty(0, int)]))
        vertices = np.setdiff1d(vertices, shared)
        result.append(Hinge(creases, vertices, sorted(np.unique(mesh.vertex_piece[vertices]).tolist())))
    return result


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-30)


def _normals(positions, triangles):
    a, b, c = positions[triangles].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _along(values):
    """Spread per-stretch values to the points between them."""
    return np.concatenate([values[:1], values[:-1] + values[1:], values[-1:]])


def _frame(crease, mesh, positions):
    """Crease points, tangents, normals and the way into the folding cloth."""
    points = positions[crease.still]
    steps = np.diff(points, axis=0)
    if (np.linalg.norm(steps, axis=1) < 1e-9).any():
        raise FoldError("The cloth is crumpled at this fold. Use Reset in the Placement panel first")
    tangent = _unit(_along(_unit(steps)))
    normal = _along(_unit(_normals(positions, mesh.triangles[crease.still_faces])))
    normal = _unit(normal - np.einsum('ij,ij->i', normal, tangent)[:, None] * tangent)
    return points, tangent, normal, crease.side * np.cross(normal, tangent)


def measured(crease, mesh, positions):
    """The signed angle of the cloth at the crease, as it is now."""
    _, tangent, normal, inward = _frame(crease, mesh, positions)
    own = _unit(_normals(positions, mesh.triangles[crease.moving_faces]))
    middle = [_unit(x[:-1] + x[1:]) for x in (normal, inward)]
    # Folding toward the front turns the flap's front normal away from the flap.
    front, into = (np.einsum('ij,ij->i', own, x) for x in middle)
    return math.atan2(float(into.sum()), float(front.sum()))


def _lift(angle, gap, reach):
    """Extra distance from the cloth below, so layers folded flat keep a gap."""
    if abs(angle) <= math.pi / 2:
        return 0.0
    return max(0.0, gap - reach * math.sin(abs(angle)))


def current(crease, mesh, positions, authored, gap):
    """The angle the crease was folded to.

    `authored` is its signed fold angle in the document. Cloth folded flat
    stands a little off the cloth below, so the angle beside the crease falls
    short of it.
    """
    angle = measured(crease, mesh, positions)
    if abs(angle) < 1e-9:
        return 0.0
    low = high = abs(authored)
    if _lift(authored, gap, crease.spacing / 2):
        low = min(low, math.atan2(gap, crease.spacing / 2 * math.cos(authored)))
    if abs(authored) > FOLDED and angle * authored > 0 and low - FOLDED < abs(angle) < high + FOLDED:
        return authored
    return angle


def _feet(hinge, mesh, positions):
    """The crease, stretch and fraction each turning vertex hangs from."""
    owner = np.zeros(len(hinge.vertices), int)
    index, part = np.zeros(len(owner), int), np.zeros(len(owner))
    best = np.full(len(owner), np.inf)
    pieces = mesh.vertex_piece[hinge.vertices]
    own_lines = {}  # a piece with its own fold line hangs from that
    for c, crease in enumerate(hinge.creases):
        own_lines.setdefault(int(mesh.vertex_piece[crease.moving[0]]), []).append(c)
    for c, crease in enumerate(hinge.creases):
        piece = int(mesh.vertex_piece[crease.moving[0]])
        flat = pieces == piece
        loose = ~np.isin(pieces, list(own_lines))
        for mask, points, line in ((flat, mesh.rest, crease.moving), (loose, positions, crease.still)):
            ids = np.flatnonzero(mask)
            if not len(ids):
                continue
            p = points[hinge.vertices[ids]]
            a, d = points[line[:-1]], np.diff(points[line], axis=0)
            length = np.maximum((d * d).sum(axis=1), 1e-30)
            for start in range(0, len(ids), 512):
                rows = ids[start:start + 512]
                offset = p[start:start + 512, None] - a[None]
                t = np.clip(np.einsum('ijk,jk->ij', offset, d) / length, 0, 1)
                distance = np.linalg.norm(offset - t[:, :, None] * d, axis=2)
                k = distance.argmin(axis=1)
                found = distance[np.arange(len(k)), k]
                better = found < best[rows]
                rows, k = rows[better], k[better]
                owner[rows], index[rows] = c, k
                part[rows] = t[np.flatnonzero(better), k]
                best[rows] = found[better]
    return owner, index, part, best


def _nested(hinge, mesh, positions, frames, way):
    """How far each crease point lies outside the innermost parallel crease."""
    result = []
    for c, crease in enumerate(hinge.creases):
        points, _, normal, _ = frames[c]
        inside = np.zeros(len(points))
        for other, (line, *_) in enumerate(frames):
            if other == c:
                continue
            offset = line[None] - points[:, None]
            near = np.linalg.norm(offset, axis=2)
            k = near.argmin(axis=1)
            step = offset[np.arange(len(k)), k]
            height = way[c] * np.einsum('ij,ij->i', step, normal)
            close = near.min(axis=1) < 3 * crease.spacing
            inside = np.maximum(inside, np.where(close, height, 0))
        result.append(inside)
    return result


class Fold:
    """A fold ready to be shown at any angle."""

    def __init__(self, garment, mesh, positions, hinge, authored, gap):
        """`authored` maps fold line IDs to their signed angle in the document."""
        self.hinge, self.mesh, self.gap = hinge, mesh, gap
        self.start = np.asarray(positions, float)
        self.frames = [_frame(c, mesh, self.start) for c in hinge.creases]
        angles = [current(c, mesh, self.start, authored.get(c.item, 0.0), gap) for c in hinge.creases]
        self.angles = np.array(angles)
        self.angle = float(np.mean(angles))
        owner, index, part, distance = _feet(hinge, mesh, self.start)
        self.owner, self.index, self.part = owner, index, part
        blend = []
        # An open seam closes while its cloth folds.
        open_by = [self.start[c.moving] - self.start[c.still] for c in hinge.creases]
        for k in range(5):
            values = np.empty((len(owner), 3))
            for c in range(len(hinge.creases)):
                own = owner == c
                line = self.frames[c][k] if k < 4 else open_by[c]
                values[own] = (line[index[own]] * (1 - part[own])[:, None]
                               + line[index[own] + 1] * part[own][:, None])
            blend.append(values)
        self.foot = blend[0]
        self.tangent = _unit(blend[1])
        self.normal = _unit(blend[2] - np.einsum('ij,ij->i', blend[2], self.tangent)[:, None] * self.tangent)
        inward = np.cross(self.normal, self.tangent)
        self.inward = np.array([c.side for c in hinge.creases])[owner][:, None] * inward
        self.reach = np.array([c.spacing / 2 for c in hinge.creases])[owner]
        self.ramp = np.minimum(1.0, distance / self.reach)
        self.round = np.where(np.array([not np.array_equal(c.still, c.moving) for c in hinge.creases])[owner],
                              1.0, self.ramp)
        self.open = blend[4]
        offset = self.start[hinge.vertices] - self.foot - self.open
        self.t, b, n = (np.einsum('ij,ij->i', offset, x) for x in (self.tangent, self.inward, self.normal))
        before = np.array(angles)[owner]
        lift = np.array([_lift(a, gap, c.spacing / 2) for a, c in zip(angles, hinge.creases)])[owner]
        n = n + np.sign(before) * lift * self.ramp
        c, s = np.cos(before), np.sin(before)
        # The shape of the flap when it is flat with the cloth that stays.
        self.b, self.n = c * b - s * n, s * b + c * n

    def positions(self, angle, extra=0.0):
        """The whole garment with this flap at `angle`, `extra` further away."""
        angles = np.broadcast_to(angle, self.angles.shape)
        ways = np.where(angles > 0, -1.0, 1.0)  # a valley goes toward the front
        angle, way = angles[self.owner], ways[self.owner]
        c, s = np.cos(angle), -np.sin(angle)
        b, n = c * self.b - s * self.n, s * self.b + c * self.n
        nested = _nested(self.hinge, self.mesh, self.start, self.frames, ways)
        shift = np.zeros(len(b))
        for k, inside in enumerate(nested):
            own = self.owner == k
            i, f = self.index[own], self.part[own]
            shift[own] = inside[i] * (1 - f) + inside[i + 1] * f
        shift = way * (shift + extra) * self.round
        b = b + s * shift
        n = n + (1 - c) * shift
        lift = np.array([_lift(a, self.gap, x.spacing / 2)
                         for a, x in zip(angles, self.hinge.creases)])[self.owner]
        n = n + way * lift * self.ramp
        result = self.start.copy()
        still_open = np.maximum(0.0, 1 - abs(angle - self.angles[self.owner]) / math.radians(30))
        result[self.hinge.vertices] = (self.foot + still_open[:, None] * self.open + self.t[:, None] * self.tangent
                                       + b[:, None] * self.inward + n[:, None] * self.normal)
        return result


def clearance(garment, mesh):
    """The distance kept between layers folded flat: the cloth and a little air."""
    fabrics = {f.id: f for f in garment.fabrics}
    thickness = max(fabrics[garment.piece(p).fabric or garment.default_fabric].thickness for p in mesh.pieces)
    return thickness * 1.5 + .001 * cloth_scale.mesh_unit(mesh)


# --- The fold angles in the document ------------------------------------------


def find(garment, item):
    """The internal line or seam with this ID, or None."""
    return next((x for group in (garment.seams, *(p.lines for p in garment.pieces)) for x in group
                 if x.id == item), None)


def signed(garment, item):
    """The fold angle the document asks for, signed."""
    fold = find(garment, item).fold
    return -fold.angle if fold.direction == "valley" else fold.angle


def with_images(garment, items):
    """`items` and the lines mirrored from them, which always fold alike."""
    seams = {seam.id for seam in garment.seams}
    mine = [item for item in items if item not in seams]
    return list(dict.fromkeys([*items, *(line.id for _, line in lines._targets(garment, mine, "lines"))]))


def set_fold(garment, items, angle=None, direction=None):
    """Set the fold angle (0 to pi radians) or direction of internal lines and seams."""
    for item in items:
        found = find(garment, item)
        if found is None:
            raise EditError(f"Unknown fold line {item}")
        new = (found.fold.angle if angle is None else angle, direction or found.fold.direction)
        if isinstance(found, document.InternalLine):
            lines.set_fold(garment, [item], *new)
            continue
        sewing.set_fold(garment, [item], angle=new[0], direction=new[1])


# --- Folding without passing through anything ---------------------------------


class Turn:
    """Folds cloth step by step and stops where it would pass through something."""

    STEP = math.radians(10)

    def __init__(self, garment, mesh, positions, items, *, other_side=False, body=None):
        """`body` is (positions, triangles) of the body, if there is one."""
        self.garment, self.mesh = garment, mesh
        self.start = np.asarray(positions, float)
        self.hinges = hinges(garment, mesh, items, other_side=other_side)
        turning = np.concatenate([h.vertices for h in self.hinges])
        if len(np.unique(turning)) != len(turning):
            raise FoldError("One of these lines folds the other. Fold them one at a time")
        authored = {item: signed(garment, item) for item in items}
        self.gap = clearance(garment, mesh)
        self.folds = [Fold(garment, mesh, self.start, h, authored, self.gap) for h in self.hinges]
        self.angles = np.concatenate([f.angles for f in self.folds])
        self.moving = np.isin(mesh.triangles, turning).any(axis=1)
        edges = np.concatenate([mesh.triangles[self.moving][:, [k, (k + 1) % 3]] for k in range(3)])
        self.edges = np.unique(np.sort(edges, axis=1), axis=0)
        reach = max((np.linalg.norm(self.start[f.hinge.vertices] - f.foot, axis=1).max(initial=0)
                     for f in self.folds), default=self.gap)
        self.step = min(self.STEP, self.gap / max(reach, self.gap))
        self.body = self._near(body) if body is not None else None
        groups = checks._vertex_groups(len(self.start), mesh.chains)
        self.sewn = np.unique(groups, return_inverse=True)[1]  # points sewn to each other
        self.positions = self.start
        self.blocker = self._crossing(self.start)  # what the cloth passes through, if anything

    @property
    def angle(self):
        """The mean angle for the drag handle and label."""
        return float(np.mean(self.angles))

    def finished(self, angle):
        return bool(np.all(np.abs(self.angles - angle) <= 1e-9))

    def _near(self, body):
        """The part of the body that the turning cloth can reach."""
        points, triangles = body
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for fold in self.folds:
            reach = np.linalg.norm(self.start[fold.hinge.vertices] - fold.foot, axis=1).max(initial=0) + 10 * self.gap
            low = np.minimum(low, fold.foot.min(axis=0) - reach)
            high = np.maximum(high, fold.foot.max(axis=0) + reach)
        corners = points[triangles]
        near = (corners.max(axis=1) >= low).all(axis=1) & (corners.min(axis=1) <= high).all(axis=1)
        return points, triangles[near]

    def _crossing(self, positions):
        found = checks.check_cloth_crossings(positions, self.mesh.triangles, moving=self.moving)
        if found.count:
            faces = found.detail["face_pairs"][0]
            face = faces[1] if self.moving[faces[0]] else faces[0]
            return self.garment.piece(self.mesh.pieces[int(self.mesh.triangle_piece[face])]).name
        if self.body is not None and len(self.body[1]) and checks.check_surface_crossings(
                positions, self.mesh.triangles[self.moving], *self.body).count:
            return "the body"
        return None

    def shape(self, angle, extra=0.0):
        """The whole garment folded to `angle`, whatever is in the way."""
        result = self.start.copy()
        angles = np.broadcast_to(angle, self.angles.shape)
        start = 0
        for fold in self.folds:
            own = fold.hinge.vertices
            end = start + len(fold.angles)
            result[own] = fold.positions(angles[start:end], extra)[own]
            start = end
        # Points sewn together must match exactly, or they look like a crossing.
        count = np.bincount(self.sewn)
        middle = np.stack([np.bincount(self.sewn, result[:, k]) for k in range(3)], axis=1) / count[:, None]
        away = np.linalg.norm(result - middle[self.sewn], axis=1)
        apart = np.zeros(len(count))
        np.maximum.at(apart, self.sewn, away)
        close = (apart < 1e-6)[self.sewn]
        result[close] = middle[self.sewn[close]]
        return result

    def _swept(self, before, after):
        """Check the surfaces swept out by cloth edges between two nearby angles.

        This also catches a thin obstacle between two clear preview shapes.
        Angular steps limit the curved path's departure from these facets.
        """
        n = len(before)
        a, b = self.edges.T
        faces = np.concatenate([np.column_stack([a, b, b + n]), np.column_stack([a, b + n, a + n])])
        points = np.concatenate([before, after])
        corners = points[faces]
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
        faces = faces[area > 1e-14]
        if not len(faces):
            return None
        fixed = np.flatnonzero(~self.moving)
        found = checks.check_surface_crossings(points, faces, before, self.mesh.triangles[fixed])
        if found.count:
            face = fixed[found.detail['face_pairs'][0, 1]]
            return self.garment.piece(self.mesh.pieces[int(self.mesh.triangle_piece[face])]).name
        if self.body is not None and len(self.body[1]) and checks.check_surface_crossings(points, faces, *self.body).count:
            return 'the body'
        return None

    def _try(self, angle, before=None):
        """(positions, what they pass through). Looks for room further out."""
        first = None
        for extra in (0, 1, 2, 4, 8):
            positions = self.shape(angle, extra * self.gap)
            crossing = self._crossing(positions)
            if crossing is None and before is not None:
                crossing = self._swept(before, positions)
            first = first or (positions, crossing)
            if crossing is None:
                return positions, None
            if np.all(np.abs(angle) <= math.pi / 2):
                break  # moving out only helps cloth folded back on itself
        return first

    def to(self, angle, *, max_steps=None):
        """Fold toward the signed `angle`. Returns what stopped it, or None.

        An existing crossing must be cleared before folding.
        """
        if not math.isfinite(angle):
            raise FoldError('Use a finite fold angle')
        angle = min(max(float(angle), -math.pi), math.pi)
        if self.blocker is not None:
            return self.blocker
        steps = 0
        while not self.finished(angle) and (max_steps is None or steps < max_steps):
            step = np.clip(angle - self.angles, -self.step, self.step)
            positions, crossing = self._try(self.angles + step, self.positions)
            if crossing is not None and self.blocker is None:
                clear, blocked = 0.0, 1.0
                before = self.positions
                while (blocked - clear) * np.max(np.abs(step)) > math.radians(1):
                    middle = (clear + blocked) / 2
                    trial, met = self._try(self.angles + middle * step, before)
                    if met is None:
                        clear, self.positions = middle, trial
                    else:
                        blocked = middle
                self.angles += clear * step
                return crossing
            self.angles, self.positions, self.blocker = self.angles + step, positions, crossing
            steps += 1
        return self.blocker


def refold(garment, mesh, positions, items, body=None, *, other_side=False):
    """Fold flat pieces again at `items`, to the angles in the document.

    Returns (positions, completed items, {stopped item: reason}). A stopped
    fold keeps the angle it reached; callers must match its authored angle.
    """
    waiting = [[item] for item in items if find(garment, item) is not None and signed(garment, item)]
    done, stopped = [], {}
    while waiting:
        ids = waiting.pop(0)
        angle = signed(garment, ids[0])
        try:
            turn = Turn(garment, mesh, positions, ids, body=body, other_side=other_side)
        except FoldError as error:
            # Sewn layers may need their hinges together. Independent folds
            # must retain the order in which they were authored.
            together = [i for i, group in enumerate(waiting) if signed(garment, group[0]) == angle]
            if not together:
                stopped.update(dict.fromkeys(ids, str(error)))
                continue
            group = ids + [item for i in together for item in waiting[i]]
            try:
                turn = Turn(garment, mesh, positions, group, body=body, other_side=other_side)
            except FoldError as error:
                stopped.update(dict.fromkeys(ids, str(error)))
                continue
            ids = group
            waiting = [group for i, group in enumerate(waiting) if i not in together]
        # Nobody watches this fold, so only where it ends matters.
        folded, crossing = turn.positions, turn.blocker
        if crossing is None:
            folded, crossing = turn._try(angle)
            # A jump straight to the final angle can put a whole flap inside
            # the body without crossing a single surface triangle there.
            if crossing is None and body is not None:
                moving = np.concatenate([hinge.vertices for hinge in turn.hinges])
                if checks.check_body_penetration(*body, folded[moving]).count:
                    crossing = 'the body'
        if crossing is not None and turn.blocker is None:
            crossing = turn.to(angle)
            folded = turn.positions
        positions = folded
        if crossing is None:
            done += ids
        else:
            stopped.update(dict.fromkeys(ids, crossing))
    return positions, done, stopped


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), shared=('set_fold',))
