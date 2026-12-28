# SPDX-License-Identifier: Apache-2.0
"""Pattern-space fabric baking. Pixels are bottom-up, in linear RGB until encoded."""

from dataclasses import dataclass, field
import math
import struct
import zlib

import numpy as np

from ..core import fabrics, graphics, puckering, stitches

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
class Instance:
    """One mounting of a shared hardware mesh in the pattern."""
    vertices: np.ndarray
    faces: np.ndarray
    finishes: np.ndarray
    matrix: np.ndarray
    offset: tuple
    bounds: np.ndarray


@dataclass
class Look:
    color: tuple
    image: Image | None = None
    mapping: np.ndarray = field(default_factory=lambda: np.eye(3))
    graphics: list = field(default_factory=list)  # (Graphic, Image), in drawing order
    roughness: float = 0.8
    metallic: float = 0.
    thread: stitches.Segments | None = None
    normal: Image | None = None
    roughness_image: Image | None = None
    opacity: Image | None = None
    normal_strength: float = 1.
    roughness_strength: float = 1.
    opacity_strength: float = 1.
    puckers: list = field(default_factory=list)
    details: list = field(default_factory=list)  # Instances or (triangles, per-face RGB, roughness, metallic)

    def has_normal(self):
        return bool(self.normal or self.puckers or self.details)

    def textured(self):
        return bool(self.image or self.has_normal() or self.roughness_image or self.opacity
                    or self.graphics or (self.thread is not None and len(self.thread.positions)))


def _covered(middle, half, size):
    """Part of a texel inside a band from middle - half to middle + half.

    size holds the texel's two sides as seen across the band, so this is exact
    for any angle.
    """
    def below(x):
        ramp = sum(sign * np.maximum(x + offset @ size.T / 2, 0)**2
                   for sign, offset in ((1, np.array((1, 1))), (-1, np.array((1, -1))),
                                        (-1, np.array((-1, 1))), (1, np.array((-1, -1)))))
        return ramp / (2 * size.prod(axis=1))
    return below(half - middle) - below(-half - middle)


def thread_layer(data, matrix, offset, shape):
    """Return (texels, premultiplied linear color, opacity) of the stitching.

    A stitch covers each texel by its width there times its length there. Thread
    thinner than a texel therefore fades instead of vanishing.
    """
    if data is None or not len(data.positions):
        return np.empty(0, int), np.empty((0, 3)), np.empty(0)
    h, w = shape
    a, b = np.moveaxis(data.positions @ matrix + offset, 1, 0)
    radius = data.thickness * np.linalg.norm(matrix[0]) / 2
    length = np.linalg.norm(b - a, axis=1)
    along = (b - a) / np.maximum(length, 1e-12)[:, None]
    # A bent dash is a chain of segments. Only its two ends are round, which is
    # drawn as a square end of the same area.
    joined = (data.ids[1:] == data.ids[:-1]) & (np.abs(data.positions[1:, 0] - data.positions[:-1, 1]) < 1e-9).all(axis=1)
    dash = np.concatenate(([0], np.cumsum(~joined)))
    cap = radius * math.pi / 4
    start = -np.where(np.concatenate(([False], joined)), 0, cap)
    end = length + np.where(np.concatenate((joined, [False])), 0, cap)
    reach = (radius + 1)[:, None]
    low = np.maximum(np.floor(np.minimum(a, b) - reach), 0).astype(int)
    size = np.maximum(np.minimum(np.ceil(np.maximum(a, b) + reach), (w, h)).astype(int) - low, 0)
    count = size.prod(axis=1)
    keys, areas = [], []
    for first in range(0, len(a), 4096):
        part = np.arange(first, min(first + 4096, len(a)))
        own = np.repeat(part, count[part])
        at = np.arange(len(own)) - np.repeat(np.cumsum(count[part]) - count[part], count[part])
        x, y = low[own, 0] + at % size[own, 0], low[own, 1] + at // size[own, 0]
        d = along[own]
        dx, dy = x + 0.5 - a[own, 0], y + 0.5 - a[own, 1]
        sides = np.maximum(np.abs(d), 1e-4)
        area = (_covered(dy * d[:, 0] - dx * d[:, 1], radius[own], sides)
                * _covered(dx * d[:, 0] + dy * d[:, 1] - (start + end)[own] / 2, (end - start)[own] / 2, sides))
        hit = area > 1e-6
        keys.append((y[hit] * w + x[hit]) * len(a) + dash[own[hit]])
        areas.append(area[hit])
    keys, index = np.unique(np.concatenate(keys), return_inverse=True)
    if not len(keys):
        return np.empty(0, int), np.empty((0, 3)), np.empty(0)
    alpha = np.bincount(index, np.concatenate(areas)).clip(0, 1 - 1e-9)
    # Later dashes lie on top: each color shows through all that follow it.
    texels, starts, count = np.unique(keys // len(a), return_index=True, return_counts=True)
    clear = np.cumsum(np.log1p(-alpha))
    total = clear[starts + count - 1]
    color = data.color[np.unique(dash, return_index=True)[1]][keys % len(a)]
    ink = np.add.reduceat(color * (alpha * np.exp(np.repeat(total, count) - clear))[:, None], starts)
    before = np.concatenate(([0], total[:-1]))
    return texels, ink, 1 - np.exp(total - before)


def _repeat(look, piece, points, step):
    frame = fabrics.print_frame(piece)
    basis = fabrics.pattern_uv(np.eye(2), frame[2]) @ look.mapping[:2, :2].T
    uv = fabrics.print_uv(points, frame) @ look.mapping[:2, :2].T + look.mapping[:2, 2]
    return uv, basis * step, True


def colors(look, piece, points, step, repeat=None):
    """Evaluate centers in the piece's local meters; step is meters per atlas pixel."""
    rgb = np.broadcast_to(np.asarray(look.color, np.float32), (len(points), 3)).copy()
    if look.image is not None:
        rgb *= look.image.sample(*(repeat or _repeat(look, piece, points, step)))[:, :3]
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
    color = np.zeros((size, size, atlas.shape[2]), np.float32)
    weight = np.zeros((size, size), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            mask = covered[dy::2, dx::2]
            np.add(color, atlas[dy::2, dx::2], out=color, where=mask[..., None])
            weight += mask
    found = weight > 0
    if not found.any():
        return
    np.divide(color, weight[..., None], out=color, where=found[..., None])
    if not found.all():
        _fill_gaps(color, found)
    for dy in (0, 1):
        for dx in (0, 1):
            empty = ~covered[dy::2, dx::2]
            atlas[dy::2, dx::2][empty] = color[empty]


def bake(pieces, rest, triangle_piece, corner_uvs, looks, size):
    """Return the color atlas alone for callers that only need RGB."""
    return bake_maps(pieces, rest, triangle_piece, corner_uvs, looks, size)['color'][..., :3]


def _byte(values):
    return np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)


def _relief(paths):
    images = []
    for crop in puckering.crops(paths):
        low, extent, normal = puckering.relief(crop)
        images.append((low, extent, Image(np.dstack((normal, np.ones(normal.shape[:2], np.float32))))))
    return images


def _normals(look, piece, repeat, relief, points, step):
    # The atlas keeps local X and Y. Turn the tangent vector out of the
    # print's frame, including the grain, before writing it to this atlas.
    if look.normal:
        direction = look.normal.sample(*repeat)[:, :3] * 2 - 1
        direction *= look.normal_strength
        direction[:, 2] += 1 - look.normal_strength
        direction[:, :2] = fabrics.pattern_uv(direction[:, :2], -fabrics.print_frame(piece)[2])
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
    else:
        direction = np.zeros((len(points), 3), np.float32)
        direction[:, 2] = 1
    for low, extent, image in relief or ():
        uv = (points - low) / extent
        inside = ((uv >= 0) & (uv <= 1)).all(axis=1)
        if not inside.any():
            continue
        folds = image.sample(uv[inside], np.diag(step / extent), False)[:, :3]
        folds /= np.maximum(np.linalg.norm(folds, axis=1, keepdims=True), 1e-8)
        folds[:, 2] -= 1
        direction[inside] += folds
        direction[inside] /= np.maximum(np.linalg.norm(direction[inside], axis=1, keepdims=True), 1e-8)
    return _byte(direction * .5 + .5)


def _batches(detail):
    # Limit triangle data even for a single very detailed mounting.
    if isinstance(detail, Instance):
        for start in range(0, len(detail.faces), 16384):
            batch = slice(start, start + 16384)
            corners = detail.vertices[detail.faces[batch]] @ detail.matrix + detail.offset
            yield corners, detail.finishes[batch]
    else:
        triangles, finishes = detail
        for start in range(0, len(triangles), 16384):
            batch = slice(start, start + 16384)
            yield triangles[batch], finishes[batch]


def _draw(triangles, finishes, matrix, offset, row, end, w, depth, values):
    """Keep the nearest finish and normal at each sample in the strip."""
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b-a, c-a)
    normal *= np.sign(normal[:, 2:3])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    xy = (triangles[:, :, :2] @ matrix + offset) * 2
    a, b, c = xy.transpose(1, 0, 2)
    u, v = b-a, c-a
    area = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
    start = np.floor(xy.min(axis=1)).clip((0, 2*row), (2*w, 2*end)).astype(int)
    high = np.ceil(xy.max(axis=1)).clip((0, 2*row), (2*w, 2*end)).astype(int)
    extent = high - start
    own = np.flatnonzero((extent > 0).all(axis=1) & (np.abs(area) > 1e-12))
    if not len(own):
        return
    counts = extent[own].prod(axis=1).cumsum()
    for first in range(0, counts[-1], 131072):
        index = np.arange(first, min(first + 131072, counts[-1]))
        group = np.searchsorted(counts, index, side='right')
        i = own[group]
        k = counts[group] - 1 - index
        x = start[i, 0] + k % extent[i, 0]
        y = start[i, 1] + k // extent[i, 0]
        dx, dy = x+.5-a[i, 0], y+.5-a[i, 1]
        s = (dx*v[i, 1] - dy*v[i, 0]) / area[i]
        t = (dy*u[i, 0] - dx*u[i, 1]) / area[i]
        inside = (s >= 0) & (t >= 0) & (s+t <= 1)
        z = ((1-s-t)*triangles[i, 0, 2] + s*triangles[i, 1, 2] + t*triangles[i, 2, 2])[inside]
        at = ((y-2*row)*(2*w) + x)[inside]
        np.maximum.at(depth, at, z)
        visible = depth[at] == z
        ids, samples = i[inside][visible], at[visible]
        values[samples, :5] = finishes[ids]
        values[samples, 5:] = normal[ids]


def _project(details, matrix, offset, mask, pixels, alpha):
    """Draw the topmost fitting at four samples per texel, clipped to its piece."""
    h, w = mask.shape
    spans = []
    for detail in details:
        points = detail.bounds if isinstance(detail, Instance) else detail[0][:, :, :2].reshape(-1, 2)
        if len(points):
            y = points @ matrix[:, 1] + offset[1]
            spans.append((y.min(), y.max(), detail))
    for row in range(0, h, 64):
        end = min(row+64, h)
        active = [detail for low, high, detail in spans if high > row and low < end]
        if not active:
            continue
        depth = np.full((end-row)*4*w, -np.inf)
        values = np.zeros((len(depth), 8), np.float32)
        for detail in active:
            for triangles, finishes in _batches(detail):
                _draw(triangles, finishes, matrix, offset, row, end, w, depth, values)
        covered = np.isfinite(depth).reshape(end-row, 2, w, 2)
        hit = covered.any(axis=(1, 3)) & mask[row:end]
        if not hit.any():
            continue
        samples = values.reshape(end-row, 2, w, 2, 8).transpose(0, 2, 1, 3, 4)[hit]
        average = samples.mean(axis=(1, 2))
        remaining = 1 - covered.mean(axis=(1, 3))[hit, None]
        finish = average[:, :5]
        base = pixels[row:end][hit] / 255.
        base[:, :3] = to_srgb(finish[:, :3] + to_linear(base[:, :3])*remaining)
        if alpha:
            base[:, 3:4] = 1 - (1 - base[:, 3:4])*remaining
        direction = average[:, 5:] + (2*base[:, -5:-2]-1)*remaining
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
        base[:, -5:-2] = .5 + .5*direction
        base[:, -2:] = finish[:, 3:] + base[:, -2:]*remaining
        pixels[row:end][hit] = _byte(base)


def bake_maps(pieces, rest, triangle_piece, corner_uvs, looks, size):
    """Rasterize once and extend all channels across the same seam margins."""
    if size not in SIZES:
        raise ValueError("Choose a texture size of 1024, 2048 or 4096.")
    alpha = any(look.opacity for look in looks)
    normal = any(look.has_normal() for look in looks)
    rough = any(look.roughness_image or look.details for look in looks)
    rgb_size = 4 if alpha else 3
    channels = rgb_size + 3 * normal + 2 * rough
    atlas = np.zeros((size, size, channels), np.uint8)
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
        pixels = np.zeros((h, w, channels), np.uint8)
        transform = np.linalg.solve(uv[0, 1:] - uv[0, 0], local[0, 1:] - local[0, 0])
        step = float(np.linalg.norm(transform[0]))
        matrix = np.linalg.inv(transform)
        offset = uv[0, 0] - local[0, 0] @ matrix - low
        thread, ink, opacity = thread_layer(look.thread, matrix, offset, (h, w))
        mask.ravel()[thread] = True
        relief = _relief(look.puckers)
        for row in range(0, h, 64):
            ys, xs = np.nonzero(mask[row:row + 64])
            points = (np.column_stack((xs, ys + row)) + low + 0.5 - uv[0, 0]) @ transform + local[0, 0]
            repeat = _repeat(look, piece, points, step) if channels > 3 else None
            rgb = colors(look, piece, points, step, repeat)
            first, last = np.searchsorted(thread, (row * w, (row + 64) * w))
            at = thread[first:last]
            target = np.searchsorted((ys + row) * w + xs, at)
            rgb[target] = rgb[target] * (1 - opacity[first:last, None]) + ink[first:last]
            pixels[ys + row, xs, :3] = _byte(to_srgb(rgb))
            if alpha:
                coverage = np.ones(len(points), np.float32)
                if look.opacity:
                    coverage += (look.opacity.sample(*repeat)[:, 0] - 1) * look.opacity_strength
                    coverage[target] += (1 - coverage[target]) * opacity[first:last]
                pixels[ys + row, xs, 3] = _byte(coverage)
            if normal:
                pixels[ys + row, xs, rgb_size:rgb_size+3] = (
                    _normals(look, piece, repeat, relief, points, step) if look.has_normal() else (128, 128, 255))
            if rough:
                value = look.roughness
                if look.roughness_image:
                    value += (look.roughness_image.sample(*repeat)[:, 0] - value) * look.roughness_strength
                pixels[ys + row, xs, -2] = _byte(value)
                pixels[ys + row, xs, -1] = _byte(look.metallic)
        if look.details:
            _project(look.details, matrix, offset, mask, pixels, alpha)
        filled = _extend(pixels, mask)
        atlas[low[1]:high[1], low[0]:high[0]][filled] = pixels[filled]
        covered[low[1]:high[1], low[0]:high[0]] |= filled
    _fill_gaps(atlas, covered)
    result = {'color': atlas[..., :rgb_size]}
    if normal:
        result['normal'] = atlas[..., rgb_size:rgb_size+3]
    if rough:
        # glTF stores roughness in green and metallic in blue.
        packed = np.zeros((size, size, 3), np.uint8)
        packed[..., 1:] = atlas[..., -2:]
        result['roughness'] = packed
    return result


def png(pixels):
    """Encode an 8-bit RGB or RGBA PNG, with file rows running from top to bottom."""
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    h, w = pixels.shape[:2]
    compressor = zlib.compressobj()
    parts = [compressor.compress(b'\0' + row.tobytes()) for row in pixels[::-1]]
    parts.append(compressor.flush())
    header = struct.pack('>2I5B', w, h, 8, 6 if pixels.shape[2] == 4 else 2, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', b''.join(parts)) + chunk(b'IEND', b'')


def finishes(gltf, sections):
    """Give each fabric its plain roughness and metallic. Baked maps replace them."""
    for primitive, look in zip(gltf['meshes'][0]['primitives'], sections):
        pbr = gltf['materials'][primitive['material']]['pbrMetallicRoughness']
        pbr['roughnessFactor'] = look.roughness
        if look.metallic:
            pbr['metallicFactor'] = look.metallic


def embed(gltf, binary, maps, sections):
    """Share the atlases. Each fabric opts into just the maps it uses."""
    views = gltf.setdefault('bufferViews', [])
    sampler = len(gltf.setdefault('samplers', []))
    gltf['samplers'].append(dict(wrapS=10497, wrapT=10497, minFilter=9987, magFilter=9729))
    images, targets = gltf.setdefault('images', []), gltf.setdefault('textures', [])
    textures = {}
    for key, pixels in maps.items():
        binary += b'\0' * (-len(binary) % 4)
        encoded = png(pixels)
        views.append(dict(buffer=0, byteOffset=len(binary), byteLength=len(encoded)))
        binary += encoded
        images.append(dict(bufferView=len(views) - 1, mimeType='image/png'))
        targets.append(dict(source=len(images) - 1, sampler=sampler))
        textures[key] = dict(index=len(targets) - 1, texCoord=0)
    gltf['buffers'][0]['byteLength'] = len(binary)
    finishes(gltf, sections)
    for primitive, look in zip(gltf['meshes'][0]['primitives'], sections):
        material = gltf['materials'][primitive['material']]
        pbr = material['pbrMetallicRoughness']
        pbr['baseColorFactor'] = [1, 1, 1, 1]
        pbr['baseColorTexture'] = textures['color']
        if look.roughness_image or look.details:
            # The blue channel already holds each metallic value. The factor multiplies it.
            if look.metallic or look.details:
                pbr['metallicFactor'] = 1.
            pbr['roughnessFactor'] = 1.
            pbr['metallicRoughnessTexture'] = textures['roughness']
        if look.has_normal():
            material['normalTexture'] = textures['normal']
        material['alphaMode'] = 'MASK' if look.opacity else 'OPAQUE'
    return gltf, binary
