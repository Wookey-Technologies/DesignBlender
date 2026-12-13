# SPDX-FileCopyrightText: 2026 Sansar
# SPDX-License-Identifier: Apache-2.0
"""SCLTHP01 garment payload: encoder, decoder, and validator.

Mirrors LLCloth::PbdGarment byte for byte. Has no Blender dependency so it can
be unit tested with any Python 3 interpreter. Values are rounded to float32
before validation so the checks see exactly what the native decoder will see.
"""

import math
import struct

MAGIC = b"SCLTHP01"
VERSION = 1
MAX_PARTICLES = 50000
MAX_RENDER_VERTICES = 300000
MAX_TRIANGLES = 100000
MAX_PAYLOAD_BYTES = 32 * 1024 * 1024
MIN_REST_CROSS_SQUARED = 1e-15
HEADER_BYTES = 52
PARTICLE_BYTES = 28
RENDER_VERTEX_BYTES = 12
TRIANGLE_BYTES = 24
SEAM_BYTES = 12

FABRIC_FIELDS = ("density", "stretch", "bend", "damping", "thickness", "friction")

# Inclusive validation ranges copied from PbdGarment::validate. "density" and
# "stretch" exclude zero.
FABRIC_LIMITS = {
    "density": (0.0, 100.0, False),
    "stretch": (0.0, 1e9, False),
    "bend": (0.0, 1.0, True),
    "damping": (0.0, 100.0, True),
    "thickness": (0.0001, 0.05, True),
    "friction": (0.0, 1.0, True),
}

_F32 = struct.Struct("<f")


class GarmentError(ValueError):
    """Raised when garment data violates the SCLTHP01 contract."""


def f32(value):
    """Round a Python float to the nearest float32, as the native code stores it."""
    return _F32.unpack(_F32.pack(value))[0]


def _finite3(p):
    return math.isfinite(p[0]) and math.isfinite(p[1]) and math.isfinite(p[2])


def _area2(a, b, c):
    x, y, z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    u, v, w = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    cx, cy, cz = y * w - z * v, z * u - x * w, x * v - y * u
    return cx * cx + cy * cy + cz * cz


def _dist2(a, b):
    x, y, z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    return x * x + y * y + z * z


def is_degenerate_triangle(a, b, c):
    """True for zero-area triangles and slivers (area^2 < 1e-12 * longest_edge^4).

    Matches LLCloth::PbdGarment::validate with a 10x margin on the absolute
    1e-16 threshold for float32 rounding.
    """
    area2 = _area2(a, b, c)
    edge2 = max(_dist2(a, b), _dist2(b, c), _dist2(c, a))
    return area2 < MIN_REST_CROSS_SQUARED or area2 < 1e-12 * edge2 * edge2


class Garment:
    """In-memory garment, with the same fields as LLCloth::PbdGarment.

    rest, arranged: lists of (x, y, z) particle positions in Sansar space
        (Z up, meters). rest defines unstretched lengths and angles; arranged is
        where the garment starts around the reference avatar.
    pins: authored pin weight per particle, 0..1.
    triangles: flat particle indices, three per triangle, counter-clockwise.
    seams: list of (a, b, rest_length) sewing constraints between particles.
    render_particles: particle index per render vertex. UV splits create several
        render vertices for one particle.
    render_triangles: flat render-vertex indices parallel to triangles.
    uvs: flat (u, v) per render vertex, Blender convention (origin bottom left).
    """

    def __init__(self):
        self.rest = []
        self.arranged = []
        self.pins = []
        self.triangles = []
        self.seams = []
        self.render_particles = []
        self.render_triangles = []
        self.uvs = []
        self.density = 0.2
        self.stretch = 15000.0
        self.bend = 0.02
        self.damping = 1.0
        self.thickness = 0.003
        self.friction = 0.3
        self.corner_rest = []  # v2/v4: one material-space point per triangle corner
        self.section_index_counts = []  # v3/v4: ordered material render ranges

    def fabric(self):
        return {name: getattr(self, name) for name in FABRIC_FIELDS}

    def set_fabric(self, values):
        for name in FABRIC_FIELDS:
            if name in values:
                setattr(self, name, float(values[name]))

    def rounded(self):
        """Return a copy with every float rounded to float32."""
        out = Garment()
        out.rest = [(f32(p[0]), f32(p[1]), f32(p[2])) for p in self.rest]
        out.corner_rest = [(f32(p[0]), f32(p[1]), f32(p[2])) for p in self.corner_rest]
        out.section_index_counts = list(self.section_index_counts)
        out.arranged = [(f32(p[0]), f32(p[1]), f32(p[2])) for p in self.arranged]
        out.pins = [f32(w) for w in self.pins]
        out.triangles = [int(i) for i in self.triangles]
        out.seams = [(int(a), int(b), f32(length)) for a, b, length in self.seams]
        out.render_particles = [int(i) for i in self.render_particles]
        out.render_triangles = [int(i) for i in self.render_triangles]
        out.uvs = [f32(u) for u in self.uvs]
        for name in FABRIC_FIELDS:
            setattr(out, name, f32(getattr(self, name)))
        return out


def validate(garment):
    """Raise GarmentError with the first contract violation found.

    The checks and their order match PbdGarment::validate; the messages add
    the offending index so creators can locate the problem.
    """
    g = garment
    n = len(g.rest)
    r = len(g.render_particles)
    if n < 3 or n > MAX_PARTICLES:
        raise GarmentError("Garment needs 3..%d simulation particles; it has %d" % (MAX_PARTICLES, n))
    if len(g.arranged) != n or len(g.pins) != n:
        raise GarmentError("Arranged positions and pin weights must have one entry per particle")
    if r < 3 or r > MAX_RENDER_VERTICES:
        raise GarmentError("Garment needs 3..%d render vertices; it has %d" % (MAX_RENDER_VERTICES, r))
    if len(g.uvs) != 2 * r:
        raise GarmentError("Every render vertex needs one UV")
    t3 = len(g.triangles)
    if t3 == 0 or t3 % 3 or t3 // 3 > MAX_TRIANGLES:
        raise GarmentError("Garment needs 1..%d triangles; it has %d" % (MAX_TRIANGLES, t3 // 3))
    if len(g.render_triangles) != t3:
        raise GarmentError("Render triangles must parallel simulation triangles")
    if g.section_index_counts and (not 2 <= len(g.section_index_counts) <= 256
            or any(not isinstance(c, int) or c <= 0 or c % 3 for c in g.section_index_counts)
            or sum(g.section_index_counts) != t3):
        raise GarmentError("Garment sections must partition render triangles (2..256 sections)")
    if g.corner_rest and len(g.corner_rest) != t3:
        raise GarmentError("Corner rest must parallel simulation triangle corners")
    if any(not _finite3(p) or max(abs(v) for v in p) > 100 for p in g.corner_rest):
        raise GarmentError("Invalid corner rest position")
    if len(g.seams) > MAX_PARTICLES:
        raise GarmentError("Garment has more than %d sewing constraints" % MAX_PARTICLES)
    for name in FABRIC_FIELDS:
        low, high, inclusive_low = FABRIC_LIMITS[name]
        # Native limits are float literals (0.0001f, 0.05f): compare in float32.
        low, high = f32(low), f32(high)
        value = getattr(g, name)
        if not math.isfinite(value) or value > high or value < low or (not inclusive_low and value <= low):
            raise GarmentError("Fabric %s=%r is outside the supported range" % (name, value))
    for i in range(n):
        p, q, w = g.rest[i], g.arranged[i], g.pins[i]
        if not _finite3(p) or not _finite3(q):
            raise GarmentError("Particle %d has a non-finite position" % i)
        if max(abs(p[0]), abs(p[1]), abs(p[2]), abs(q[0]), abs(q[1]), abs(q[2])) > 100.0:
            raise GarmentError("Particle %d is more than 100 m from the origin" % i)
        if not math.isfinite(w) or w < 0.0 or w > 1.0:
            raise GarmentError("Particle %d has pin weight %r outside 0..1" % (i, w))
    for i, particle in enumerate(g.render_particles):
        if particle < 0 or particle >= n:
            raise GarmentError("Render vertex %d is bound to missing particle %d" % (i, particle))
    for uv in g.uvs:
        if not math.isfinite(uv):
            raise GarmentError("Garment has a non-finite UV")
    used = [False] * n
    directed = set()
    for i in range(0, t3, 3):
        a, b, c = g.triangles[i], g.triangles[i + 1], g.triangles[i + 2]
        if a < 0 or b < 0 or c < 0 or a >= n or b >= n or c >= n or a == b or b == c or a == c:
            raise GarmentError("Triangle %d has invalid particle indices" % (i // 3))
        # Native code compares in float32; require a 10x margin so the exporter
        # never accepts a triangle the importer could reject.
        corners = g.corner_rest[i:i + 3] if g.corner_rest else (g.rest[a], g.rest[b], g.rest[c])
        if is_degenerate_triangle(*corners):
            raise GarmentError("Triangle %d is degenerate in the rest shape (particles %d, %d, %d)" % (i // 3, a, b, c))
        used[a] = used[b] = used[c] = True
        for j in range(3):
            rv = g.render_triangles[i + j]
            if rv < 0 or rv >= r or g.render_particles[rv] != g.triangles[i + j]:
                raise GarmentError("Render triangle %d does not match its simulation triangle" % (i // 3))
            edge = (g.triangles[i + j], g.triangles[i + (j + 1) % 3])
            if edge in directed:
                raise GarmentError(
                    "Edge between particles %d and %d is used twice in the same direction: "
                    "faces overlap or have inconsistent orientation" % edge)
            directed.add(edge)
    if not all(used):
        raise GarmentError("Particle %d is not part of any triangle" % used.index(False))
    unique = set()
    for a, b, length in g.seams:
        if a < 0 or b < 0 or a >= n or b >= n or a == b:
            raise GarmentError("Seam (%d, %d) references invalid particles" % (a, b))
        if not math.isfinite(length) or length < 0.0 or length > 10.0:
            raise GarmentError("Seam (%d, %d) has rest length %r outside 0..10 m" % (a, b, length))
        key = (min(a, b), max(a, b))
        if key in unique:
            raise GarmentError("Seam (%d, %d) is duplicated" % (a, b))
        unique.add(key)


def encode(garment):
    """Validate and encode a garment. Returns bytes."""
    g = garment.rounded()
    validate(g)
    n, r, t, s = len(g.rest), len(g.render_particles), len(g.triangles) // 3, len(g.seams)
    size = HEADER_BYTES + n * PARTICLE_BYTES + r * RENDER_VERTEX_BYTES + t * TRIANGLE_BYTES + s * SEAM_BYTES
    size += len(g.corner_rest) * 12
    size += 4 * (1 + len(g.section_index_counts)) if g.section_index_counts else 0
    if size > MAX_PAYLOAD_BYTES:
        raise GarmentError("Encoded garment is %d bytes; the limit is %d" % (size, MAX_PAYLOAD_BYTES))
    out = bytearray(MAGIC)
    version = (4 if g.corner_rest else 3) if g.section_index_counts else (2 if g.corner_rest else VERSION)
    out += struct.pack("<5I", version, n, r, t, s)
    out += struct.pack("<6f", *(getattr(g, name) for name in FABRIC_FIELDS))
    particle = struct.Struct("<7f")
    for i in range(n):
        out += particle.pack(*g.rest[i], *g.arranged[i], g.pins[i])
    vertex = struct.Struct("<I2f")
    for i in range(r):
        out += vertex.pack(g.render_particles[i], g.uvs[2 * i], g.uvs[2 * i + 1])
    out += struct.pack("<%dI" % (3 * t), *g.triangles)
    out += struct.pack("<%dI" % (3 * t), *g.render_triangles)
    seam = struct.Struct("<2If")
    for a, b, length in g.seams:
        out += seam.pack(a, b, length)
    for p in g.corner_rest:
        out += struct.pack("<3f", *p)
    if g.section_index_counts:
        out += struct.pack("<%dI" % (1 + len(g.section_index_counts)),
                           len(g.section_index_counts), *g.section_index_counts)
    assert len(out) == size
    return bytes(out)


def is_payload(data):
    return len(data) >= len(MAGIC) and bytes(data[:len(MAGIC)]) == MAGIC


def decode(data):
    """Decode and validate payload bytes. Returns a Garment."""
    data = bytes(data)
    if not is_payload(data) or len(data) < HEADER_BYTES or len(data) > MAX_PAYLOAD_BYTES:
        raise GarmentError("Invalid garment payload header or size")
    version, n, r, t, s = struct.unpack_from("<5I", data, 8)
    expected = HEADER_BYTES + n * PARTICLE_BYTES + r * RENDER_VERTEX_BYTES + t * TRIANGLE_BYTES + s * SEAM_BYTES
    expected += 36 * t if version in (2, 4) else 0
    section_counts = []
    if version in (3, 4):
        if expected + 4 > len(data):
            raise GarmentError("Truncated garment sections")
        count = struct.unpack_from("<I", data, expected)[0]
        if not 2 <= count <= 256 or expected + 4 + count * 4 != len(data):
            raise GarmentError("Invalid garment section count")
        section_counts = list(struct.unpack_from("<%dI" % count, data, expected + 4))
        expected += 4 + count * 4
    if (version not in (VERSION, 2, 3, 4) or n < 3 or n > MAX_PARTICLES or r < 3 or r > MAX_RENDER_VERTICES or t == 0
            or t > MAX_TRIANGLES or s > MAX_PARTICLES or expected != len(data)):
        raise GarmentError("Unsupported garment version or inconsistent payload counts")
    g = Garment()
    g.section_index_counts = section_counts
    g.set_fabric(dict(zip(FABRIC_FIELDS, struct.unpack_from("<6f", data, 28))))
    offset = HEADER_BYTES
    for _ in range(n):
        values = struct.unpack_from("<7f", data, offset)
        g.rest.append(values[0:3])
        g.arranged.append(values[3:6])
        g.pins.append(values[6])
        offset += PARTICLE_BYTES
    for _ in range(r):
        particle, u, v = struct.unpack_from("<I2f", data, offset)
        g.render_particles.append(particle)
        g.uvs.extend((u, v))
        offset += RENDER_VERTEX_BYTES
    g.triangles = list(struct.unpack_from("<%dI" % (3 * t), data, offset))
    offset += 12 * t
    g.render_triangles = list(struct.unpack_from("<%dI" % (3 * t), data, offset))
    offset += 12 * t
    for _ in range(s):
        g.seams.append(struct.unpack_from("<2If", data, offset))
        offset += SEAM_BYTES
    if version in (2, 4):
        for _ in range(3 * t):
            g.corner_rest.append(struct.unpack_from("<3f", data, offset))
            offset += 12
    validate(g)
    return g
