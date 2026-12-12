# SPDX-License-Identifier: Apache-2.0
"""Small folds in the flat pattern. Only the material and texture baker use them."""

from dataclasses import dataclass, replace
import zlib

import numpy as np

from . import curves, editing, lines, mirror_sewing, polylines, sewing
from .document import Pucker, Span, _check_pucker, piece_edges


def targets(garment, ids, mirror=False):
    """Expand internal lines to their edges, optionally following Mirror Sewing."""
    wanted = lines.expand_selection(garment, ids)
    if mirror:
        wanted = set(mirror_sewing.with_images(garment, wanted, include_edges=True))
    return [s for s in garment.seams if s.id in wanted] + [
        e for p in garment.pieces for e in piece_edges(p) if e.id in wanted]


def set_puckering(garment, ids, enabled=True, *, mirror=False, **changes):
    """Change only the requested settings, in every size."""
    selected = targets(garment, ids, mirror)
    if not selected:
        raise editing.EditError('Select edges, an internal line or a seam')
    if type(enabled) is not bool:
        raise editing.EditError('Puckering must be on or off')
    if changes.keys() - {'width', 'strength', 'density', 'variation'}:
        raise editing.EditError('Unknown puckering setting')
    values = []
    for item in selected:
        value = replace(item.pucker or Pucker(), **changes) if enabled else None
        problems = []
        _check_pucker(value, item.id, problems.append)
        if problems:
            raise editing.EditError(problems[0])
        values.append(value)
    for item, value in zip(selected, values):
        item.pucker = value


@dataclass
class _Band:
    """A section of one walk, measured in meters from its matching end."""
    seed: str
    settings: Pucker
    curve: np.ndarray
    span: Span
    start: float
    end: float
    length: float
    count: int
    boundaries: tuple

    @property
    def pitch(self):
        return self.length / self.count

    @property
    def width(self):
        return min(self.settings.width, self.length * 4)


def _boundaries(piece):
    """Walk each cut with cloth on the left, including the rims of holes."""
    for i, edges in enumerate([piece.outline, *(line.edges for line in piece.lines if line.hole)]):
        loop = lines._path(piece, edges)
        positive = polylines._cross(loop[:-1], loop[1:]).sum() > 0
        yield loop if positive == (i == 0) else loop[::-1]


def _free_runs(path, covered):
    """Continuous edge settings outside the spans controlled by whole seams."""
    runs = []
    previous = None
    for edge in path:
        start = 0.
        for low, high in sorted(covered.get(edge.id, [])) + [(1., 1.)]:
            if edge.pucker and start < low:
                if not runs or previous != edge.start or start or runs[-1][0] != edge.pucker:
                    runs.append((edge.pucker, []))
                runs[-1][1].append(Span(edge.id, start, low))
                previous = edge.end if low == 1 else None
            start = max(start, high)
    # On a closed line a run can straddle the first point.
    if len(runs) > 1 and previous == path[0].start and runs[0][0] == runs[-1][0]:
        first = runs[0][1][0]
        if first.edge == path[0].id and first.start == 0:
            runs[0][1][:0] = runs.pop()[1]
    return runs


def bands(garment):
    """Collect affected pieces. Both seam sides share fold numbers and jitter."""
    if not any(s.enabled and s.pucker for s in garment.seams) and not any(
            e.pucker for p in garment.pieces for e in piece_edges(p)):
        return {}
    owners = garment.edge_owners()
    result, covered, boundaries = {}, {}, {}

    def walk(seed, settings, *sides):
        if not settings.strength:
            return
        stops = [np.cumsum([0., *(sewing.span_length(owners, s) for s in side)]) for side in sides]
        length = sum(stop[-1] for stop in stops) / len(sides)
        count = max(1, round(round(min(length * settings.density, 100000), 9)))
        for side, stop in zip(sides, stops):
            for span, start, end in zip(side, stop, stop[1:]):
                piece, edge = owners[span.edge]
                if end > start and piece.state != 'off':
                    if piece.id not in boundaries:
                        boundaries[piece.id] = tuple(_boundaries(piece))
                    band = _Band(seed, settings, editing.edge_curve(piece, edge), span,
                                 start, end, stop[-1], count, boundaries[piece.id])
                    result.setdefault(piece.id, []).append(band)

    for seam in garment.seams:
        if not seam.enabled:
            continue
        spans = seam.a + seam.b
        settings = seam.pucker
        if not settings:
            # Selecting both sewn edges with the same settings also matches them.
            settings = owners[spans[0].edge][1].pucker
            if not settings or not all(owners[s.edge][1].pucker == settings for s in spans):
                continue
        walk(seam.id, settings, seam.a, seam.b)
        for span in spans:
            covered.setdefault(span.edge, []).append(sorted((span.start, span.end)))
    for piece in garment.pieces:
        for path in [piece.outline, *(line.edges for line in piece.lines)]:
            for settings, spans in _free_runs(path, covered):
                walk(spans[0].edge, settings, spans)
    return result


def _folds(band):
    """Sample the cubic by length, including partial and reversed spans."""
    pitch = band.pitch
    rng = np.random.Generator(np.random.PCG64(zlib.crc32(band.seed.encode())))
    first, stop = int(band.start / pitch), min(int(band.end / pitch) + 1, band.count)
    rng.bit_generator.advance(first * 6)
    noise = rng.uniform(-1, 1, (stop - first, 6)) * band.settings.variation
    along = (np.arange(first, stop) + .5 + .32 * noise[:, 0]) * pitch
    take = (along >= band.start) & (along < band.end)
    f = (along[take] - band.start) / (band.end - band.start)
    span = band.span
    t = curves.fraction_to_t(band.curve, span.start + (span.end - span.start) * f)
    centers = curves.evaluate(band.curve, t)
    tangent = curves.derivative(band.curve, t) * np.sign(span.end - span.start)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-30)
    return zip(centers, tangent, noise[take])


def _clip(support, center, extent, x, y, cuts):
    """Block rays that re-enter cloth across a vent or a hole."""
    start, end = cuts
    near = ((np.minimum(start, end) <= center + extent) &
            (np.maximum(start, end) >= center - extent)).all(axis=1)
    a, b = start[near] - center, end[near] - center
    # Only a cut facing away from the fold can lead back onto cloth.
    # Leave the fold continuous at its own edge for filtered sampling.
    length = np.linalg.norm(b - a, axis=1)
    area = polylines._cross(b, a)
    for i in np.flatnonzero(area > .05 * length):
        ax, ay = a[i]
        bx, by = b[i]
        left, right = x * ay - y * ax, bx * y - by * x
        # Stop just before the far lip so its height gradient stays flat.
        support[(left >= 0) & (right >= 0) & (left + right >= area[i] - 2 * length[i])] = 0


def _stamp(height, weight, center, tangent, pitch, width, strength, noise, cuts):
    """A pinched ridge with two shallower valleys. It can bend and fan out."""
    _, size, reach, power, lean, bend = noise
    radius = pitch * (.55 + .18 * size)
    depth = width * (.74 + .26 * reach)
    extent = np.abs(tangent) * (radius * 2.6) + np.abs(tangent[::-1]) * depth
    left, bottom = np.maximum(0, np.floor(center - extent).astype(int))
    right, top = np.minimum(height.shape[::-1], np.ceil(center + extent).astype(int) + 1)
    if right <= left or top <= bottom:
        return
    x = np.arange(left, right, dtype=np.float32) - float(center[0])
    y = np.arange(bottom, top, dtype=np.float32)[:, None] - float(center[1])
    u, v = map(float, tangent)
    side = (y * u - x * v) / depth
    across = side**2
    along = (x * u + y * v) / radius
    # The center stays at the same stitch on both sides. Away from it
    # the cloth opens up and one end of the fold can pull further.
    along -= .68 * lean * side + 1.1 * bend * across
    along /= .84 + .55 * across
    support = np.maximum(0, 1 - along**2) * np.maximum(0, 1 - across)
    _clip(support, center, extent, x, y, cuts)
    pinch = np.exp(-110 * across)
    amplitude = strength * min(radius, depth * .45)
    ridge = (.16 + .115 * power + .06 * side * bend) * support**3 * (1 - 4 * along**2)
    area = np.s_[bottom:top, left:right]
    height[area] += amplitude * (ridge * (1 - .58 * pinch) - .043 * pinch * support)
    weight[area] += support**2


def _bounds(band):
    t = curves.fraction_to_t(band.curve, [band.span.start, band.span.end])
    low, high = curves.bounds(curves.subcurve(band.curve, *t))
    margin = band.width + 2 * band.pitch
    return low - margin, high + margin


@dataclass
class Crop:
    paths: list
    low: np.ndarray
    size: np.ndarray
    step: float

    @property
    def limited(self):
        return any(min(b.pitch, b.width) < 2 * self.step for b in self.paths)


def _crop(paths):
    bounds = [_bounds(b) for b in paths]
    low, high = np.min(bounds, axis=0)[0], np.max(bounds, axis=0)[1]
    extent = high - low
    step = min(min(b.pitch / 24, b.width / 30) for b in paths)
    step = max(step, max(extent) / 8192, np.sqrt(extent.prod()) / 2048)
    size = np.ceil(extent / step).astype(int) + 4
    return Crop(paths, low - 2 * step, size, step)


def crops(paths):
    """Separate distant bands if the empty space would cost us folds."""
    if not paths:
        return []
    whole = _crop(paths)
    if not whole.limited or len(paths) == 1:
        return [whole]
    # Keep overlapping folds in one height field. Split only at empty strips.
    bounds = np.array([_bounds(b) for b in paths])
    for axis in (0, 1):
        order = bounds[:, 0, axis].argsort()
        starts, ends = bounds[order, :, axis].T
        gaps = starts[1:] - np.maximum.accumulate(ends)[:-1]
        if gaps.max() > 0:
            groups = np.split(order, np.flatnonzero(gaps > 0) + 1)
            return [crop for group in groups for crop in crops([paths[i] for i in group])]
    return [whole]


def relief(paths):
    """Return lower corner, extent in meters and a local tangent normal image.

    Make a cropped image, independent of mesh spacing or UV packing. Build
    height first so a corner, crossing or closed path has no normal cut.
    """
    crop = paths if isinstance(paths, Crop) else _crop(paths)
    low, size, step = crop.low, crop.size, crop.step
    loops = [(loop - low) / step - .5 for loop in crop.paths[0].boundaries]
    cuts = np.concatenate([p[:-1] for p in loops]), np.concatenate([p[1:] for p in loops])
    height = np.zeros(size[::-1], np.float32)
    weight = np.zeros_like(height)
    for band in crop.paths:
        pitch = float(band.pitch / step)
        width = band.width / step
        if min(pitch, width) < 2:
            continue
        for center, tangent, noise in _folds(band):
            _stamp(height, weight, (center - low) / step - .5, tangent, pitch, float(width),
                   band.settings.strength, noise, cuts)
    height /= np.maximum(1, weight)
    dy, dx = np.gradient(height)
    normal = np.stack((-dx, -dy, np.ones_like(height)), axis=-1)
    normal /= np.sqrt(1 + dx**2 + dy**2)[..., None]
    return low, size * step, normal
