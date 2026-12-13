# SPDX-License-Identifier: Apache-2.0
"""Turns a garment's pattern pieces into one triangle mesh.

Sewn edges get matching samples: both sides of a seam are cut at the same
fractions of their length and each stretch between cuts gets the same number of
segments, so vertices pair up one to one.

The constrained Delaunay function is passed in, so this module does not need
Blender. It is called as `cdt(points, edges)` and returns `(points, triangles,
sources)`, where `sources[i]` lists the input points merged into output point i.
"""

import math
from dataclasses import dataclass

import numpy as np

from . import cloth_scale, curves
from .document import piece_edges
from .editing import edge_curve

# Cuts closer together than this are the same cut, in meters.
MERGE_DISTANCE = 1e-5
MAX_CUTS_PER_EDGE = 1000
MAX_PIECE_VERTICES = 200_000


class MeshError(ValueError):
    """The pattern cannot be meshed. The message names the piece or seam."""


def spacing_message(name, area, spacing_scale=1.):
    """Minimum spacing for the point budget, rounded up in scene units."""
    minimum = math.ceil(math.sqrt(area / MAX_PIECE_VERTICES) * 1e9) / 1e6
    if spacing_scale != 1.:
        distance = math.ceil(minimum / spacing_scale * 1000) / 1000
        return (f"{name}: effective spacing must be at least {minimum:.9g} mm. "
                f"At {spacing_scale:.0%} Particle Spacing, set the garment's Particle Distance "
                f"to at least {distance:g} mm.")
    return f"{name}: use a particle distance of at least {minimum:.9g} mm for a piece this size."


@dataclass
class SeamChain:
    """Vertex pairs along one unbroken stretch of a seam."""

    seam: str
    a: np.ndarray
    b: np.ndarray
    fractions: np.ndarray | None = None  # position along the whole seam, including breaks
    gap: float = 0  # interior joins keep their two cloth surfaces apart


@dataclass
class GarmentMesh:
    pieces: list  # piece IDs; the arrays below index into this
    rest: np.ndarray  # (n, 2) position in the piece's own frame, meters
    vertex_piece: np.ndarray  # (n,)
    triangles: np.ndarray  # (m, 3) counterclockwise seen from the front
    triangle_piece: np.ndarray  # (m,)
    chains: list  # SeamChain
    edge_vertices: dict  # edge ID -> vertices from its start to its end
    pattern: dict | None = None  # material landmarks for carrying a drape
    seam_ends: dict | None = None  # span ends along each paired walk, for hardware
    spacing_scale: float = 1.  # simulation spacing relative to the garment default


def build(garment, cdt, pieces=None, *, piece_mesher=None, match_breaks=True, spacing_scale=1.):
    """Mesh every piece that is not off, and pair up the enabled seams.

    `pieces` limits this to some piece IDs. Seams to other pieces are left out.
    A spacing scale leaves explicit piece distances and cut tolerances alone.
    Disable break matching only to recover the layout of older saved cloth.
    """
    if not math.isfinite(spacing_scale) or spacing_scale <= 0:
        raise MeshError("Particle spacing must be positive")
    pieces = [p for p in garment.pieces
              if p.state != "off" and (pieces is None or p.id in pieces)]
    outlines = _Edges(garment, pieces, spacing_scale)
    seams = [
        s for s in garment.seams
        if s.enabled and all(span.edge in outlines.curve for span in s.a + s.b)
    ]
    sides = [(s.id, _Side(s.a, outlines), _Side(s.b, outlines)) for s in seams]
    if match_breaks:
        _match_breaks(sides, outlines)
    _cut_where_lines_touch(pieces, outlines)
    for elastic in garment.elastics:
        for span in elastic.spans:
            if span.edge in outlines.cuts:
                outlines.cut(span.edge, span.start)
                outlines.cut(span.edge, span.end)
    _share_cuts(sides, outlines)
    counts = _segment_counts(sides, outlines)

    rest, vertex_piece, triangles, triangle_piece = [], [], [], []
    edge_vertices = {}
    total = 0
    for index, piece in enumerate(pieces):
        points, faces, on_edges = (piece_mesher or _mesh_piece)(piece, outlines, counts, cdt)
        rest.append(points)
        vertex_piece.append(np.full(len(points), index))
        triangles.append(faces + total)
        triangle_piece.append(np.full(len(faces), index))
        edge_vertices.update((k, v + total) for k, v in on_edges.items())
        total += len(points)

    chains = []
    for seam_id, a, b in sides:
        chains += _pair(seam_id, a, b, outlines, counts, edge_vertices)
    mesh = GarmentMesh(
        [p.id for p in pieces],
        np.concatenate(rest) if rest else np.empty((0, 2)),
        np.concatenate(vertex_piece) if rest else np.empty(0, int),
        np.concatenate(triangles) if rest else np.empty((0, 3), int),
        np.concatenate(triangle_piece) if rest else np.empty(0, int),
        chains,
        edge_vertices,
        spacing_scale=spacing_scale,
    )
    from . import drape
    mesh.pattern = drape.pattern(garment)
    mesh.seam_ends = {sid: (a.ends, b.ends) for sid, a, b in sides
                      if len(a.spans) > 1 or len(b.spans) > 1}
    _surface_seams(garment, mesh)
    _separate_sewn_edges(mesh, np.array([p.layer for p in pieces]))
    return mesh


def _surface_seams(garment, mesh):
    if not mesh.chains:
        return
    edges = {}
    for tri in mesh.triangles:
        for a, b in zip(tri, np.roll(tri, -1)):
            key = tuple(sorted((a, b)))
            edges[key] = edges.get(key, 0) + 1
    fabrics = {f.id: f for f in garment.fabrics}
    thickness = max((fabrics[garment.piece(pid).fabric or garment.default_fabric].thickness
                     for pid in mesh.pieces), default=0)
    gap = thickness + .0015 * cloth_scale.mesh_unit(mesh)
    for chain in mesh.chains:
        if any(edges.get(tuple(sorted((a, b)))) == 2 for side in (chain.a, chain.b)
               for a, b in zip(side, side[1:])):
            chain.gap = gap


def _separate_sewn_edges(mesh, layers):
    """Keep distinct interior edges distinct when their ends are sewn together."""
    # The same diagonal can also run across a corner of two joined layers.
    if not any(c.seam.startswith('layer-')
               or (mesh.vertex_piece[c.a] == mesh.vertex_piece[c.b]).any()
               or (layers[mesh.vertex_piece[c.a]] != layers[mesh.vertex_piece[c.b]]).any()
               for c in mesh.chains):
        return
    parent = np.arange(len(mesh.rest))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for chain in mesh.chains:
        if chain.gap:
            continue
        for a, b in zip(chain.a, chain.b):
            parent[root(b)] = root(a)
    owners = {}
    sewn = np.zeros(len(parent), bool)
    for chain in mesh.chains:
        sewn[chain.a] = sewn[chain.b] = True
    # Only edges with a sewn end can meet another edge.
    for i in np.flatnonzero(sewn[mesh.triangles].any(axis=1)):
        tri = mesh.triangles[i]
        if len({root(v) for v in tri}) < 3:
            continue
        for a, b in zip(tri, np.roll(tri, -1)):
            owners.setdefault(tuple(sorted((int(a), int(b)))), []).append(i)
    groups = {}
    for edge in owners:
        groups.setdefault(tuple(sorted(root(v) for v in edge)), []).append(edge)
    # An internal line may be just one segment between two sewn points.
    # Keep the pairings fixed, but let unsewn creases gain a midpoint.
    fixed = {tuple(sorted((a, b))) for chain in mesh.chains for ids in (chain.a, chain.b)
             for a, b in zip(ids, ids[1:])}
    split = {}
    rest, pieces = list(mesh.rest), list(mesh.vertex_piece)
    for edges in groups.values():
        total = sum(len(owners[e]) for e in edges)
        for edge in reversed(edges):
            if total <= 2:
                break
            if len(owners[edge]) != 2 or edge in fixed:
                continue
            split[edge] = len(rest)
            rest.append(mesh.rest[list(edge)].mean(axis=0))
            pieces.append(mesh.vertex_piece[edge[0]])
            total -= 2
    if not split:
        return
    for key, ids in mesh.edge_vertices.items():
        path = [ids[0]]
        for a, b in zip(ids, ids[1:]):
            edge = tuple(sorted((a, b)))
            if edge in split:
                path.append(split[edge])
            path.append(b)
        if len(path) != len(ids):
            mesh.edge_vertices[key] = np.array(path)
    # Subdivide both faces of each edge, keeping the front winding.
    faces, face_pieces = [], []
    for tri, piece in zip(mesh.triangles, mesh.triangle_piece):
        parts = [list(tri)]
        cuts = [tuple(sorted((a, b))) for a, b in zip(tri, np.roll(tri, -1))]
        for edge in cuts:
            if edge not in split:
                continue
            middle = split[edge]
            updated = []
            for face in parts:
                for i in range(3):
                    a, b, c = face[i], face[(i + 1) % 3], face[(i + 2) % 3]
                    if tuple(sorted((a, b))) == edge:
                        updated.extend(([a, middle, c], [middle, b, c]))
                        break
                else:
                    updated.append(face)
            parts = updated
        faces.extend(parts)
        face_pieces.extend([piece] * len(parts))
    mesh.rest, mesh.vertex_piece = np.asarray(rest), np.asarray(pieces)
    mesh.triangles, mesh.triangle_piece = np.asarray(faces, int), np.asarray(face_pieces, int)


# --- Cutting edges ------------------------------------------------------------


class _Edges:
    """Curves, lengths and cut positions of every edge being meshed."""

    def __init__(self, garment, pieces, spacing_scale=1.):
        self.curve, self.length, self.cuts, self.spacing, self.ends = {}, {}, {}, {}, {}
        self.piece_spacing, self.owner = {}, {}
        self.pleat_axis = {}
        self.spacing_scale = spacing_scale
        self.unit = garment.particle_distance / 0.01
        self.merge_distance = MERGE_DISTANCE * self.unit
        for piece in pieces:
            spacing = piece.particle_distance or garment.particle_distance * spacing_scale
            # Resolve narrow folded strips even after the particle distance grows.
            folds = []
            fold_ends = set()
            for line in piece.lines:
                if line.fold.angle < math.pi - 1e-6 or line.hole:
                    continue
                a, b = (np.array(piece.points[p]) for p in (line.edges[0].start, line.edges[-1].end))
                axis = b - a
                length = np.linalg.norm(axis)
                if length > self.merge_distance:
                    folds.append((a, axis / length))
                    fold_ends.update((line.edges[0].start, line.edges[-1].end))
            for i, (a, axis) in enumerate(folds):
                for b, other in folds[:i]:
                    if abs(axis @ other) < 1 - 1e-9:
                        continue
                    distance = abs(np.cross(b - a, axis))
                    if distance > self.merge_distance:
                        spacing = min(spacing, distance)
                        # Inserting a pleat can move the first edge to the
                        # opposite hem. Keep the rows across the first fold.
                        self.pleat_axis.setdefault(piece.id, (-other[1], other[0]))
            self.piece_spacing[piece.id] = spacing
            for edge in piece_edges(piece):
                curve = edge_curve(piece, edge)
                length = curves.length(curve)
                if length <= self.merge_distance:
                    raise MeshError(f"{piece.name}: {edge.id} has no length")
                self.curve[edge.id] = curve
                self.owner[edge.id] = piece.id
                self.length[edge.id] = length
                self.cuts[edge.id] = [0.0, 1.0]
                # A free folded end also needs a midpoint: a neighboring seam
                # can join its roots before the first simulation step.
                self.spacing[edge.id] = (min(spacing, length / 2)
                                         if edge in piece.outline and {edge.start, edge.end} & fold_ends
                                         else spacing)
                self.ends[edge.id] = (edge.start, edge.end)

    def find(self, edge, position):
        """Index of the cut at a position, or None."""
        cuts = self.cuts[edge]
        i = min(range(len(cuts)), key=lambda k: abs(cuts[k] - position))
        return i if abs(cuts[i] - position) * self.length[edge] <= self.merge_distance else None

    def cut(self, edge, position):
        """Add a cut unless there is one already. Return whether it was new."""
        if self.find(edge, position) is not None:
            return False
        cuts = self.cuts[edge]
        if len(cuts) >= MAX_CUTS_PER_EDGE:
            raise MeshError(f"{edge}: its seams overlap in a way that cannot be matched")
        cuts.append(position)
        cuts.sort()
        return True


class _Side:
    """One side of a seam as positions from 0 to 1 along all of its spans."""

    def __init__(self, spans, edges):
        self.spans = spans
        lengths = [abs(s.end - s.start) * edges.length[s.edge] for s in spans]
        self.length = sum(lengths)
        if min(lengths) <= edges.merge_distance:
            raise MeshError(f"{spans[0].edge}: a sewn section has no length")
        ends = np.cumsum(lengths) / self.length
        self.ends = [*ends[:-1].tolist(), 1.0]
        self.starts = [0.0, *self.ends[:-1]]
        for span in spans:
            edges.cut(span.edge, span.start)
            edges.cut(span.edge, span.end)

    def cuts(self, edges):
        """Every cut on this side, as positions along the side."""
        for span, low, high in zip(self.spans, self.starts, self.ends):
            slack = edges.merge_distance / edges.length[span.edge]
            for cut in edges.cuts[span.edge]:
                part = (cut - span.start) / (span.end - span.start)
                if -slack <= part <= 1 + slack:
                    yield low + min(max(part, 0.0), 1.0) * (high - low)

    def break_tolerance(self, i, edges):
        """Allow a small fraction of a sample, even beside a short span."""
        left, right = self.spans[i].edge, self.spans[i + 1].edge
        if edges.owner[left] == edges.owner[right]:
            return 0.
        spacing = min(edges.spacing[left], edges.spacing[right]) / self.length
        return .05 * min(spacing, self.ends[i] - self.starts[i], self.ends[i + 1] - self.ends[i])

    def cut(self, position, edges):
        """Cut the edge or edges at a position along this side."""
        new = False
        for span, low, high in zip(self.spans, self.starts, self.ends):
            part = (position - low) / (high - low)
            if 0.0 <= part <= 1.0:
                new |= edges.cut(span.edge, span.start + part * (span.end - span.start))
        return new

    def stretches(self, edges):
        """(edge, cut index, reversed, start, end) between neighboring cuts."""
        for span, low, high in zip(self.spans, self.starts, self.ends):
            first, last = edges.find(span.edge, span.start), edges.find(span.edge, span.end)
            cuts = edges.cuts[span.edge]
            backward = first > last
            steps = range(first - 1, last - 1, -1) if backward else range(first, last)

            def along(cut):
                return low + (cut - span.start) / (span.end - span.start) * (high - low)

            for i in steps:
                near, far = (i + 1, i) if backward else (i, i + 1)
                yield span.edge, i, backward, along(cuts[near]), along(cuts[far])


def _nearby_breaks(a, b, edges):
    """Compare the original spans before moving either end of a short piece."""
    i = j = 0
    while i + 1 < len(a.spans) and j + 1 < len(b.spans):
        x, y = a.ends[i], b.ends[j]
        limit = min(a.break_tolerance(i, edges), b.break_tolerance(j, edges))
        # Uniform scaling can move an exact match a few ulps past the limit.
        if limit and abs(x - y) <= limit + 1e-12:
            yield i, j, (x + y) / 2
            i += 1
            j += 1
        elif x < y:
            i += 1
        else:
            j += 1


def _match_breaks(sides, edges):
    """Avoid sewing a sliver of the panel to the opposite band.

    A walk can also be sewn to a backing. Use the same fractions on every
    copy, or sharing a cut through the backing will keep moving it.
    """
    changes = {}
    for _, a, b in sides:
        for i, j, fraction in _nearby_breaks(a, b, edges):
            changes.setdefault(a, {})[i] = fraction
            changes.setdefault(b, {})[j] = fraction
    if not changes:
        return

    def walk(side):
        return tuple((s.edge, s.start, s.end) for s in side.spans)

    shared = {}
    for side, cuts in changes.items():
        key = walk(side)
        shared.setdefault(key, {}).update(cuts)
        reverse = tuple((edge, end, start) for edge, start, end in reversed(key))
        shared.setdefault(reverse, {}).update((len(key) - 2 - i, 1 - f) for i, f in cuts.items())
    for _, a, b in sides:
        for side in (a, b):
            for i, fraction in shared.get(walk(side), {}).items():
                side.ends[i] = side.starts[i + 1] = fraction


def _cut_where_lines_touch(pieces, edges):
    """Cut edges where the end of an internal edge lies on them."""
    for piece in pieces:
        ends = {p for line in piece.lines for e in line.edges for p in (e.start, e.end)}
        for edge in piece_edges(piece):
            for point in ends - {edge.start, edge.end}:
                t, _, distance = curves.nearest(edges.curve[edge.id], piece.points[point])
                if distance <= edges.merge_distance:
                    edges.cut(edge.id, float(curves.t_to_fraction(edges.curve[edge.id], t)))


def _share_cuts(sides, edges):
    """Copy cuts across seams until both sides of every seam agree."""
    changed = True
    while changed:
        changed = False
        for _, a, b in sides:
            for source, target in ((a, b), (b, a)):
                for position in list(source.cuts(edges)):
                    changed |= target.cut(position, edges)


def _matched_stretches(seam_id, a, b, edges):
    ours, theirs = list(a.stretches(edges)), list(b.stretches(edges))
    if len(ours) != len(theirs):
        raise MeshError(f"{seam_id}: its two sides could not be matched")
    return zip(ours, theirs)


def _segment_counts(sides, edges):
    """Segments for each stretch between cuts, equal across seams."""
    parent = {(e, i): (e, i) for e, cuts in edges.cuts.items() for i in range(len(cuts) - 1)}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for seam_id, a, b in sides:
        for ours, theirs in _matched_stretches(seam_id, a, b, edges):
            parent[root(ours[:2])] = root(theirs[:2])
    most = {}
    for edge, i in parent:
        cuts = edges.cuts[edge]
        length = (cuts[i + 1] - cuts[i]) * edges.length[edge]
        wanted = max(1, round(round(length / edges.spacing[edge], 9)))
        key = root((edge, i))
        most[key] = max(most.get(key, 1), wanted)
    # A dart or pleat tip pairs with itself and is omitted from the seam chain.
    # Leave two other points even when the particle distance exceeds its depth.
    for _, a, b in sides:
        ends = [{edges.ends[s.edge][int(t)] for s in side.spans
                 for t in (s.start, s.end) if t in (0, 1)} for side in (a, b)]
        stretches = list(a.stretches(edges))
        if ends[0] & ends[1] and sum(most[root(s[:2])] for s in stretches) < 2:
            most[root(stretches[0][:2])] = 2
    return {key: most[root(key)] for key in parent}


def _pair(seam_id, a, b, edges, counts, edge_vertices):
    """Join matched stretches into chains that are unbroken on both sides."""
    offsets = {}

    def vertices(stretch):
        edge, i, backward = stretch[:3]
        if edge not in offsets:
            steps = [counts[edge, k] for k in range(len(edges.cuts[edge]) - 1)]
            offsets[edge] = np.concatenate([[0], np.cumsum(steps)])
        part = edge_vertices[edge][offsets[edge][i]:offsets[edge][i + 1] + 1]
        return part[::-1] if backward else part

    chains = []
    for ours, theirs in _matched_stretches(seam_id, a, b, edges):
        x, y = vertices(ours), vertices(theirs)
        fractions = np.linspace(ours[3], ours[4], len(x))
        if chains and chains[-1][0][-1] == x[0] and chains[-1][1][-1] == y[0]:
            chains[-1][0].extend(x[1:])
            chains[-1][1].extend(y[1:])
            chains[-1][2].extend(fractions[1:])
        else:
            chains.append((list(x), list(y), list(fractions)))
    result = []
    for x, y, fractions in chains:
        x, y = np.array(x), np.array(y)
        apart = x != y  # the tip of a dart is one vertex on both sides
        if apart.any():
            result.append(SeamChain(seam_id, x[apart], y[apart], np.array(fractions)[apart]))
    return result


# --- Meshing one piece --------------------------------------------------------


def _sample_piece(piece, edges, counts):
    # JSON key order must not change the mesh when a garment is saved.
    point_ids = sorted(piece.points)
    points = [piece.points[p] for p in point_ids]
    index = {p: i for i, p in enumerate(point_ids)}
    samples = {}  # edge ID -> indices into points
    for edge in piece_edges(piece):
        cuts = edges.cuts[edge.id]
        fractions = np.concatenate([
            np.linspace(cuts[i], cuts[i + 1], counts[edge.id, i] + 1)[1:]
            for i in range(len(cuts) - 1)
        ])[:-1]
        curve = edges.curve[edge.id]
        inner = curves.evaluate(curve, curves.fraction_to_t(curve, fractions))
        ids = range(len(points), len(points) + len(inner))
        points.extend(map(tuple, inner))
        samples[edge.id] = [index[edge.start], *ids, index[edge.end]]
    # Work at the default particle distance, including the CDT's fixed epsilon.
    # Rounding removes arithmetic noise from applying and undoing a size.
    points = np.round(np.array(points, dtype=float) / edges.unit, 12)
    segments = np.array([pair for s in samples.values() for pair in zip(s, s[1:])])

    loops = [points[_loop(piece.outline, samples)]]
    loops += [points[_loop(line.edges, samples)] for line in piece.lines if line.hole]
    spacing = round(edges.piece_spacing[piece.id] / edges.unit, 12)
    area = abs(_signed_area(loops[0]))
    if area / spacing**2 > MAX_PIECE_VERTICES:
        scale = 1. if piece.particle_distance else edges.spacing_scale
        raise MeshError(spacing_message(piece.name, area * edges.unit**2, scale))

    return points, segments, samples, loops, spacing


def _mesh_piece(piece, edges, counts, cdt):
    points, segments, samples, loops, spacing = _sample_piece(piece, edges, counts)

    # Align the grid with a straight side, independently of grain edits.
    # A single segment may just be a facet of a curved hem. Keep the
    # existing particle layout when there is no sample along that side.
    frame = None
    first = piece.outline[0]
    axis = edges.pleat_axis.get(piece.id)
    if (axis is None and len(samples[first.id]) > 2
            and all(curves.is_line(edges.curve[e.id]) for e in piece.outline)):
        axis = np.subtract(piece.points[first.end], piece.points[first.start])
        if _signed_area(loops[0]) < 0:
            axis = -axis  # A mirrored hem still has the cloth above it.
    if axis is not None and (axis[1] != 0 or axis[0] < 0):
        x, y = axis / np.linalg.norm(axis)
        frame = np.array([[x, -y], [y, x]])
        points = np.round(points @ frame, 11)
        loops = [np.round(loop @ frame, 11) for loop in loops]

    fixed = len(points)
    inside = _interior_points(loops, points, segments, spacing)
    smoothing_passes = 2 if len(inside) else 0
    for step in range(smoothing_passes + 1):
        everything = np.concatenate([points, inside])
        out, faces, sources = cdt(everything, segments)
        out, faces = np.asarray(out, float).reshape(-1, 2), np.asarray(faces, int).reshape(-1, 3)
        where = np.full(len(everything), -1)
        for i, merged in enumerate(sources):
            where[list(merged)] = i
        faces = faces[_inside(loops, out[faces].mean(axis=1))]
        if step < smoothing_passes:
            inside = _smooth(out, faces)[where[fixed:]]

    if frame is not None:
        out = out @ frame.T
    return _finish_piece(piece, edges, samples, where, out, faces)


def _finish_piece(piece, edges, samples, where, out, faces):
    _check_outline(piece, samples, where, faces)
    a, b, c = out[faces[:, 0]], out[faces[:, 1]], out[faces[:, 2]]
    doubled = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    faces[doubled < 0] = faces[doubled < 0][:, ::-1]

    used = np.unique(faces)  # drops points outside the cloth
    compact = np.full(len(out), -1)
    compact[used] = np.arange(len(used))
    on_edges = {edge: compact[where[ids]] for edge, ids in samples.items()}
    for edge, ids in on_edges.items():
        if (ids < 0).any():
            raise MeshError(f"{piece.name}: internal line edge {edge} leaves the cloth")
    return out[used] * edges.unit, compact[faces], on_edges


def _loop(path, samples):
    return [i for edge in path for i in samples[edge.id][:-1]]


def _signed_area(loop):
    x, y = loop.T
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _inside(loops, points):
    """Inside the first loop and outside the others, by even-odd crossings."""
    result = np.ones(len(points), bool)
    for k, loop in enumerate(loops):
        a, b = loop, np.roll(loop, -1, axis=0)
        odd = np.zeros(len(points), bool)
        for (x0, y0), (x1, y1) in zip(a, b):
            if y0 != y1:
                spans = (points[:, 1] >= y0) != (points[:, 1] >= y1)
                x = x0 + (points[:, 1] - y0) / (y1 - y0) * (x1 - x0)
                odd ^= spans & (points[:, 0] < x)
        result &= odd if k == 0 else ~odd
    return result


def _interior_points(loops, points, segments, spacing):
    """A triangular grid, leaving room beside the outline and lines."""
    low, high = loops[0].min(axis=0), loops[0].max(axis=0)
    row = spacing * math.sqrt(3) / 2
    rows = np.arange(low[1] + row / 2, high[1], row)
    columns = np.arange(low[0] - spacing / 2, high[0] + spacing, spacing)
    x, y = np.meshgrid(columns, rows)
    x[1::2] += spacing / 2
    grid = np.column_stack([x.ravel(), y.ravel()])
    keep = _inside(loops, grid)
    for i, j in segments:
        a, d = points[i], points[j] - points[i]
        near = keep & (np.abs(grid - (a + d / 2)).max(axis=1) < np.hypot(*d) / 2 + spacing)
        offset = grid[near] - a
        along = np.clip(offset @ d / (d @ d), 0, 1) if d @ d > 0 else np.zeros(len(offset))
        gap = offset - along[:, None] * d
        keep[near] = np.hypot(gap[:, 0], gap[:, 1]) > 0.6 * spacing
    return grid[keep]


def _smooth(points, faces):
    """Move each point to the average of its neighbors."""
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    total, count = np.zeros_like(points), np.zeros(len(points))
    for i, j in ((0, 1), (1, 0)):
        np.add.at(total, pairs[:, i], points[pairs[:, j]])
        np.add.at(count, pairs[:, i], 1)
    return np.where(count[:, None] > 0, total / np.maximum(count, 1)[:, None], points)


def _check_outline(piece, samples, where, faces):
    """The outline must come through meshing unchanged, or seams would break."""
    present = set(map(tuple, np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)))
    seen = set()
    for edge in piece.outline:
        ids = where[samples[edge.id]]
        for a, b in zip(ids, ids[1:]):
            if (min(a, b), max(a, b)) not in present:
                raise MeshError(
                    f"{piece.name}: the outline crosses itself or an internal line near {edge.id}")
        if seen & set(ids[:-1].tolist()):
            raise MeshError(f"{piece.name}: the outline touches itself near {edge.id}")
        seen |= set(ids[:-1].tolist())
