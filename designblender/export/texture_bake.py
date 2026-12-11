# SPDX-License-Identifier: Apache-2.0
"""Pattern-space color baking. Pixels are bottom-up, in linear RGB until encoded."""

from dataclasses import dataclass, field
import math
import struct
import zlib

import numpy as np

from ..core import fabrics, graphics, stitches

SIZES = (1024, 2048, 4096)
MARGIN = 4


def to_linear(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def to_srgb(rgb):
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)


class Image:
    """Linear samples; artwork uses premultiplied mipmaps to keep clear edges clean."""

    def __init__(self, pixels, artwork=False):
        pixels = np.array(pixels, dtype=np.float32, copy=True)
        if artwork:
            pixels[..., :3] *= pixels[..., 3:4]
        self.levels = [pixels]
        while max(pixels.shape[:2]) > 1:
            pixels = _half(_half(pixels, 0), 1)
            self.levels.append(pixels)

    def sample(self, uv, derivative, repeat):
        h, w = self.levels[0].shape[:2]
        footprint = np.linalg.norm(derivative * (w, h), axis=1).max()
        lod = np.clip(math.log2(max(1, footprint)), 0, len(self.levels) - 1)
        low = int(lod)
        result = _bilinear(self.levels[low], uv, repeat)
        if low + 1 < len(self.levels) and lod > low:
            result += (_bilinear(self.levels[low + 1], uv, repeat) - result) * (lod - low)
        return result


def _half(pixels, axis):
    n = pixels.shape[axis]
    count = max(1, n // 2)
    width = n / count
    starts = np.arange(count) * width
    first = np.floor(starts).astype(int)
    shape = list(pixels.shape)
    shape[axis] = count
    result = np.zeros(shape, np.float32)
    weight_shape = [1, 1, 1]
    weight_shape[axis] = count
    for offset in range(4):
        index = first + offset
        weights = np.maximum(0, np.minimum(starts + width, index + 1) - np.maximum(starts, index)) / width
        result += np.take(pixels, np.minimum(index, n - 1), axis=axis) * weights.reshape(weight_shape)
    return result


def _bilinear(pixels, uv, repeat):
    h, w = pixels.shape[:2]
    xy = uv * (w, h) - 0.5
    low = np.floor(xy).astype(np.int64)
    weight = (xy - low).astype(np.float32)
    result = np.zeros((len(uv), 4), np.float32)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        x, y = low[:, 0] + dx, low[:, 1] + dy
        if repeat:
            valid = np.ones(len(uv), bool)
            x, y = x % w, y % h
        else:
            valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        factor = (weight[:, 0] if dx else 1 - weight[:, 0]) * (weight[:, 1] if dy else 1 - weight[:, 1])
        result += pixels[y, x] * (factor * valid)[:, None]
    return result


@dataclass
class Look:
    color: tuple
    image: Image | None = None
    mapping: np.ndarray = field(default_factory=lambda: np.eye(3))
    graphics: list = field(default_factory=list)  # (Graphic, Image), in drawing order
    roughness: float = 0.8
    thread: stitches.Segments | None = None


def _capsule(a, b, radius):
    arm = b - a
    angle = math.atan2(arm[1], arm[0])
    normal = radius * np.array([-math.sin(angle), math.cos(angle)])
    return [(a - normal, b - normal), (b + normal, a + normal),
            (b, radius, angle - math.pi / 2, angle + math.pi / 2),
            (a, radius, angle + math.pi / 2, angle + 3 * math.pi / 2)]


def _outside(edge, a, b, radius, keep_tie):
    """Keep boundary intervals outside another capsule, including circular arcs."""
    arm = b - a
    normal = np.array([-arm[1], arm[0]]) / np.linalg.norm(arm)
    cuts = [0., 1.]
    if len(edge) == 2:
        start, delta = edge[0], edge[1] - edge[0]
        slope = delta @ normal
        if abs(slope) > 1e-14:
            cuts.extend((side * radius - (start - a) @ normal) / slope for side in (-1, 1))
        square = delta @ delta
        for center in (a, b):
            middle = -float((start - center) @ delta) / square
            discriminant = middle**2 - ((start - center) @ (start - center) - radius**2) / square
            if discriminant >= -1e-12:
                reach = math.sqrt(discriminant) if discriminant > 1e-12 else 0
                cuts.extend((middle - reach, middle + reach))

        def point(t):
            return start + t * delta

        def interval(low, high):
            return point(low), point(high)
    else:
        center, r, start, end = edge
        angles = []
        direction = math.atan2(normal[1], normal[0])
        for side in (-1, 1):
            cosine = (side * radius - (center - a) @ normal) / r
            if abs(cosine) <= 1 + 1e-12:
                angle = math.acos(math.copysign(1, cosine) if abs(cosine) > 1 - 1e-12 else cosine)
                angles.extend((direction - angle, direction + angle))
        for other in (a, b):
            delta = other - center
            distance = float(np.linalg.norm(delta))
            if distance > 1e-14:
                cosine = (r*r + distance*distance - radius*radius) / (2*r*distance)
                if abs(cosine) <= 1 + 1e-12:
                    angle = math.acos(math.copysign(1, cosine) if abs(cosine) > 1 - 1e-12 else cosine)
                    direction = math.atan2(delta[1], delta[0])
                    angles.extend((direction - angle, direction + angle))
        cuts.extend(((angle - start) % (2 * math.pi)) / (end - start) for angle in angles)

        def point(t):
            angle = start + t * (end - start)
            return center + r * np.array([math.cos(angle), math.sin(angle)])

        def interval(low, high):
            return center, r, start + low * (end - start), start + high * (end - start)

    cuts = sorted({t for t in cuts if 0 <= t <= 1})
    result = []
    for low, high in zip(cuts, cuts[1:]):
        if high - low < 1e-12:
            continue
        p = point((low + high) / 2)
        nearest = a + np.clip((p - a) @ arm / (arm @ arm), 0, 1) * arm
        distance = np.linalg.norm(p - nearest)
        if distance > radius + 1e-10 or (keep_tie and distance >= radius - 1e-10):
            result.append(interval(low, high))
    return result


def _thread_boundary(data, positions, radius):
    """Union connected dash parts; independent dashes retain their drawing order."""
    groups = np.arange(len(positions))
    ends, joined = {}, {}

    def owner(i):
        while groups[i] != i:
            groups[i] = groups[groups[i]]
            i = groups[i]
        return i

    for i, pair in enumerate(positions):
        for p in pair:
            key = (str(data.ids[i]), *p)
            if key in ends:
                a, b = sorted((owner(i), owner(ends[key])))
                groups[b] = a
            else:
                ends[key] = i
    for i in range(len(groups)):
        groups[i] = owner(i)
    for i in np.flatnonzero(groups != np.arange(len(groups))):
        joined.setdefault(int(groups[i]), [int(groups[i])]).append(int(i))
    separate = np.ones(len(groups), bool)
    for members in joined.values():
        separate[members] = False
    indices = np.flatnonzero(separate)
    a, b = positions[indices, 0], positions[indices, 1]
    arm = b - a
    angle = np.arctan2(arm[:, 1], arm[:, 0])
    normal = radius[indices, None] * np.column_stack((-np.sin(angle), np.cos(angle)))
    lines = [np.concatenate((np.stack((a - normal, b - normal), axis=1),
                             np.stack((b + normal, a + normal), axis=1)))]
    line_ids = [np.tile(indices, 2)]
    arcs = [np.concatenate((np.column_stack((b, radius[indices], angle - math.pi / 2, angle + math.pi / 2)),
                            np.column_stack((a, radius[indices], angle + math.pi / 2, angle + 3 * math.pi / 2))))]
    arc_ids = [np.tile(indices, 2)]
    for group, members in joined.items():
        for i in members:
            edges = _capsule(*positions[i], radius[i])
            for j in members:
                if i != j:
                    edges = [part for edge in edges for part in _outside(edge, *positions[j], radius[j], i < j)]
            for edge in edges:
                if len(edge) == 2:
                    lines.append(np.array(edge)[None])
                    line_ids.append([group])
                else:
                    arcs.append(np.array([*edge[0], *edge[1:]])[None])
                    arc_ids.append([group])
    return np.concatenate(lines), np.concatenate(line_ids), np.concatenate(arcs), np.concatenate(arc_ids), groups


def _line_area(a, b, xy):
    """Green's integral of clamp(x, 0, 1) dy inside a pixel's horizontal strip."""
    a = a - xy
    delta = b - xy - a
    dy = np.where(delta[:, 1] != 0, delta[:, 1], 1)
    bottom, top = -a[:, 1] / dy, (1 - a[:, 1]) / dy
    low, high = np.minimum(bottom, top).clip(0, 1), np.maximum(bottom, top).clip(0, 1)
    dx = np.where(delta[:, 0] != 0, delta[:, 0], 1)

    def integral(x):
        cut = (x - a[:, 0]) / dx
        start = np.where(delta[:, 0] > 0, np.maximum(low, cut), low)
        end = np.where(delta[:, 0] < 0, np.minimum(high, cut), high)
        width = np.maximum(0, end - start)
        width = np.where((delta[:, 0] == 0) & (a[:, 0] < x), 0, width)
        return delta[:, 1] * width * (a[:, 0] - x + delta[:, 0] * (start + end) / 2)

    return integral(0) - integral(1)


def _arc_area(arcs, xy, quadrant):
    center, radius, start, end = arcs[:, :2] - xy, arcs[:, 2], arcs[:, 3], arcs[:, 4]
    y = np.column_stack((-center[:, 1], 1 - center[:, 1])) / radius[:, None]
    angle = np.arcsin(y.clip(-1, 1))
    angle = math.pi - angle if quadrant in (1, 2) else angle + (2 * math.pi if quadrant == 3 else 0)
    low = np.maximum(start, angle.min(axis=1))
    high = np.minimum(end, angle.max(axis=1))

    def integral(x):
        cut = np.arccos(((x - center[:, 0]) / radius).clip(-1, 1))
        a = np.maximum(low, 2 * math.pi - cut) if quadrant >= 2 else low
        b = high if quadrant >= 2 else np.minimum(high, cut)
        delta = np.maximum(0, b - a)
        return (radius * (center[:, 0] - x) * 2 * np.cos((a + b) / 2) * np.sin(delta / 2)
                + radius**2 / 2 * (delta + np.cos(a + b) * np.sin(delta)))

    return integral(0) - integral(1)


def thread_layer(data, matrix, offset, shape):
    """Sparse premultiplied linear color and opacity, with analytic texel coverage."""
    if data is None or not len(data.positions):
        return np.empty(0, int), np.empty((0, 3)), np.empty(0)
    positions = data.positions @ matrix + offset
    radius = data.thickness * np.linalg.norm(matrix[0]) / 2
    lines, line_ids, arcs, arc_ids, groups = _thread_boundary(data, positions, radius)
    left = np.floor(positions.min(axis=1)[:, 0] - radius).astype(int)
    # Joined boundaries can contribute anywhere to the left of their own dash part.
    np.minimum.at(left, groups, left.copy())
    keys, areas = [], []
    h, w = shape

    def raster(edges, ids, low, high, area):
        for start in range(0, len(edges), 2048):
            part = slice(start, start + 2048)
            lo, hi = low[part].copy(), high[part].copy()
            lo[:, 0] = left[ids[part]]
            lo = np.maximum(lo, 0)
            hi = np.minimum(hi, (w, h))
            widths = np.maximum(hi - lo, 0)
            count = widths.prod(axis=1)
            own = np.repeat(np.arange(len(lo)), count)
            at = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
            xy = lo[own] + np.column_stack((at % widths[own, 0], at // widths[own, 0]))
            values = area(edges[part][own], xy)
            valid = np.abs(values) > 1e-12
            keys.append(ids[part][own][valid] * (h * w) + xy[valid, 1] * w + xy[valid, 0])
            areas.append(values[valid])

    raster(lines, line_ids, np.floor(lines.min(axis=1)).astype(int), np.ceil(lines.max(axis=1)).astype(int),
           lambda edge, xy: _line_area(edge[:, 0], edge[:, 1], xy))
    extent = arcs[:, 4] - arcs[:, 3]
    arcs[:, 3] %= 2 * math.pi
    arcs[:, 4] = arcs[:, 3] + extent
    for quadrant in range(4):
        for shift in (0, -2 * math.pi):
            a = np.maximum(arcs[:, 3] + shift, quadrant * math.pi / 2)
            b = np.minimum(arcs[:, 4] + shift, (quadrant + 1) * math.pi / 2)
            valid = b > a
            edge, ids = arcs[valid].copy(), arc_ids[valid]
            edge[:, 3], edge[:, 4] = a[valid], b[valid]
            ends = edge[:, None, :2] + edge[:, None, 2:3] * np.stack((np.cos(edge[:, 3:]), np.sin(edge[:, 3:])), axis=-1)
            raster(edge, ids, np.floor(ends.min(axis=1)).astype(int), np.ceil(ends.max(axis=1)).astype(int),
                   lambda edge, xy: _arc_area(edge, xy, quadrant))
    keys = np.concatenate(keys)
    if not len(keys):
        return np.empty(0, int), np.empty((0, 3)), np.empty(0)
    order = np.argsort(keys)
    unique, starts = np.unique(keys[order], return_index=True)
    alpha = np.add.reduceat(np.concatenate(areas)[order], starts).clip(0, 1)
    valid = alpha > 1e-10
    unique, alpha = unique[valid], alpha[valid]
    pixels, groups = unique % (h * w), unique // (h * w)
    order = np.lexsort((groups, pixels))
    pixels, groups, alpha = pixels[order], groups[order], alpha[order]
    pixels, starts, count = np.unique(pixels, return_index=True, return_counts=True)
    own = np.repeat(np.arange(len(pixels)), count)
    opaque = np.where(alpha >= 1 - 1e-10, np.arange(len(alpha)), -1)
    last = np.maximum.reduceat(opaque, starts)
    logs = np.log1p(-np.minimum(alpha, 1 - 1e-15))
    # Each color is weighted by the clear area of all later dashes in that pixel.
    cumulative = np.cumsum(logs)
    weight = alpha * np.exp(cumulative[starts + count - 1][own] - cumulative)
    weight[np.arange(len(alpha)) < last[own]] = 0
    ink = np.add.reduceat(data.color[groups] * weight[:, None], starts)
    opacity = -np.expm1(np.add.reduceat(logs, starts))
    return pixels, ink, opacity


def colors(look, piece, points, step):
    """Evaluate centers in the piece's local meters; step is meters per atlas pixel."""
    rgb = np.broadcast_to(np.asarray(look.color, np.float32), (len(points), 3)).copy()
    if look.image is not None:
        basis = fabrics.pattern_uv(np.eye(2), piece.grain) @ look.mapping[:2, :2].T
        uv = fabrics.pattern_uv(points, piece.grain) @ look.mapping[:2, :2].T + look.mapping[:2, 2]
        rgb *= look.image.sample(uv, basis * step, True)[:, :3]
    for graphic, image in look.graphics:
        uv = graphics.uv(graphic, points)
        inside = ((uv > 0) & (uv < 1)).all(axis=1)
        if not inside.any():
            continue
        basis = graphics.uv(graphic, np.eye(2)) - graphics.uv(graphic, np.zeros((2, 2)))
        rgba = image.sample(uv[inside], basis * step, False)
        rgb[inside] = rgb[inside] * (1 - rgba[:, 3:4]) + rgba[:, :3]
    return rgb


def pixels_per_cm(rest, corner_uvs, size):
    a, b, c = rest[0]
    uv = corner_uvs[0]
    transform = np.linalg.solve(np.array([b - a, c - a]), uv[1:] - uv[0])
    return float(np.linalg.norm(transform[0]) * size / 100)


def _mask(triangles, low, shape):
    mask = np.zeros(shape, bool)
    for tri in triangles - low:
        start = np.maximum(0, np.ceil(tri.min(axis=0) - 0.5).astype(int))
        end = np.minimum(shape[::-1], np.floor(tri.max(axis=0) - 0.5).astype(int) + 1)
        if np.any(end <= start):
            continue
        x = np.arange(start[0], end[0]) + 0.5
        y = np.arange(start[1], end[1])[:, None] + 0.5
        inside = np.ones((len(y), len(x)), bool)
        area = np.linalg.det(np.array([tri[1] - tri[0], tri[2] - tri[0]]))
        for a, b in zip(tri, np.roll(tri, -1, axis=0)):
            cross = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
            inside &= cross * np.sign(area) >= -1e-7
        mask[start[1]:end[1], start[0]:end[0]] |= inside
    return mask


def _extend(pixels, mask):
    for _ in range(MARGIN):
        filled = mask.copy()
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            target = (slice(max(0, dy), mask.shape[0] + min(0, dy)),
                      slice(max(0, dx), mask.shape[1] + min(0, dx)))
            source = (slice(max(0, -dy), mask.shape[0] - max(0, dy)),
                      slice(max(0, -dx), mask.shape[1] - max(0, dx)))
            take = mask[source] & ~filled[target]
            pixels[target][take] = pixels[source][take]
            filled[target] |= take
        mask = filled
    return mask


def _fill_gaps(atlas, covered):
    """Spread nearby colors into the gaps, which distant views blend into piece edges."""
    size = len(atlas) // 2
    color = np.zeros((size, size, 3), np.float32)
    weight = np.zeros((size, size), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            mask = covered[dy::2, dx::2]
            color[mask] += atlas[dy::2, dx::2][mask]
            weight += mask
    found = weight > 0
    if not found.any():
        return
    color[found] /= weight[found][:, None]
    if not found.all():
        _fill_gaps(color, found)
    for dy in (0, 1):
        for dx in (0, 1):
            empty = ~covered[dy::2, dx::2]
            atlas[dy::2, dx::2][empty] = color[empty]


def bake(pieces, rest, triangle_piece, corner_uvs, looks, size):
    """Return an opaque sRGB uint8 atlas without allocating garment-sized float buffers."""
    if size not in SIZES:
        raise ValueError("Choose a texture size of 1024, 2048 or 4096.")
    atlas = np.zeros((size, size, 3), np.uint8)
    covered = np.zeros((size, size), bool)
    for index, (piece, look) in enumerate(zip(pieces, looks)):
        own = triangle_piece == index
        uv = corner_uvs[own] * size
        local = rest[own]
        if not len(uv):
            continue
        low = np.maximum(0, np.floor(uv.min(axis=(0, 1))).astype(int) - MARGIN)
        high = np.minimum(size, np.ceil(uv.max(axis=(0, 1))).astype(int) + MARGIN)
        w, h = high - low
        mask = _mask(uv, low, (h, w))
        pixels = np.zeros((h, w, 3), np.uint8)
        transform = np.linalg.solve(uv[0, 1:] - uv[0, 0], local[0, 1:] - local[0, 0])
        step = float(np.linalg.norm(transform[0]))
        matrix = np.linalg.inv(transform)
        thread, ink, opacity = thread_layer(look.thread, matrix, uv[0, 0] - local[0, 0] @ matrix - low, (h, w))
        mask.ravel()[thread] = True
        for row in range(0, h, 64):
            ys, xs = np.nonzero(mask[row:row + 64])
            points = (np.column_stack((xs, ys + row)) + low + 0.5 - uv[0, 0]) @ transform + local[0, 0]
            rgb = colors(look, piece, points, step)
            first, last = np.searchsorted(thread, (row * w, (row + 64) * w))
            at = thread[first:last]
            target = np.searchsorted((ys + row) * w + xs, at)
            rgb[target] = rgb[target] * (1 - opacity[first:last, None]) + ink[first:last]
            pixels[ys + row, xs] = np.rint(to_srgb(rgb) * 255).astype(np.uint8)
        filled = _extend(pixels, mask)
        atlas[low[1]:high[1], low[0]:high[0]][filled] = pixels[filled]
        covered[low[1]:high[1], low[0]:high[0]] |= filled
    _fill_gaps(atlas, covered)
    return atlas


def png(pixels):
    """Encode an 8-bit RGB PNG, with file rows running from top to bottom."""
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    h, w = pixels.shape[:2]
    compressor = zlib.compressobj()
    parts = [compressor.compress(b'\0' + row.tobytes()) for row in pixels[::-1]]
    parts.append(compressor.flush())
    header = struct.pack('>2I5B', w, h, 8, 2, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', b''.join(parts)) + chunk(b'IEND', b'')


def embed(gltf, binary, pixels, roughness):
    binary += b'\0' * (-len(binary) % 4)
    encoded = png(pixels)
    views = gltf.setdefault('bufferViews', [])
    views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(encoded)))
    binary += encoded
    gltf['buffers'][0]['byteLength'] = len(binary)
    gltf['images'] = [dict(bufferView=len(views) - 1, mimeType='image/png')]
    gltf['samplers'] = [dict(wrapS=10497, wrapT=10497, minFilter=9987, magFilter=9729)]
    gltf['textures'] = [dict(source=0, sampler=0)]
    for primitive, value in zip(gltf['meshes'][0]['primitives'], roughness):
        material = gltf['materials'][primitive['material']]
        pbr = material['pbrMetallicRoughness']
        pbr['baseColorFactor'] = [1, 1, 1, 1]
        pbr['baseColorTexture'] = dict(index=0, texCoord=0)
        pbr['roughnessFactor'] = value
        material['alphaMode'] = 'OPAQUE'
    return gltf, binary
