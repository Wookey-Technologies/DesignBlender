# SPDX-License-Identifier: Apache-2.0
"""Generate synthetic SANSAR_cloth v3 GLBs; check just the rules exercised here.

Standard library only. No Blender, Sansar resources, or production exporter.
Run without arguments to regenerate, or --check to verify committed files.
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import struct


FLOAT, USHORT = 5126, 5123
ROOT = Path(__file__).resolve().parent
FIELDS = {
    "root": ("schemaVersion mesh particleCount fabrics pieces",
             "body triangleRestScale seams folds attachments parts layer exporter"),
    "part": ("name node anchor", ""),
    "anchor": ("particles posWeights uWeights vWeights", ""),
    "body": ("kind pose", "id meshSha256 clearance"),
    "fabric": ("name density stretchWarp stretchWeft shear bendWarp bendWeft friction thickness",
               "preset poisson contactDistance damping"),
    "piece": ("name fabric", "grain id layer pressure"),
    "welded": ("name kind particles", "fold id"),
    "stitched": ("name kind pairs", "restLength fold id"),
    "fold": ("name particles fold", "id"),
    "angle": ("angle direction", ""),
    "body_attachment": ("name kind particles", "weights region stiffness maxSlide"),
    "pin_attachment": ("name kind particles", "weights"),
    "elastic_attachment": ("name kind particles relaxed strength", "closed"),
    "layer": ("order category thickness", ""),
    "exporter": ("name version blender", ""),
}
EXPECTED = {
    "minimal.glb": None,
    "full.glb": None,
    "patch.glb": None,
    "diamond_dart.glb": None,
    "invalid_unknown_field.glb": "SANSAR_cloth: unknown field 'particleCounnt'",
    "invalid_fractional_particle.glb": "_SANSAR_PARTICLE[1]: expected an exact integer",
    "invalid_seam_path.glb": "seams[0].particles: 1 -> 3 is not a mesh edge",
    "invalid_dart_tip.glb": "seams[0]: only the first or last pair may be a dart tip, with rest length 0",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fields(obj, schema, path):
    required, optional = (set(s.split()) for s in FIELDS[schema])
    require(isinstance(obj, dict), path + ": expected an object")
    unknown = sorted(set(obj) - required - optional)
    require(not unknown, path + ": unknown field " + repr(unknown[0] if unknown else ""))
    require(required <= set(obj), path + ": missing required field")


def number(value, low, high, path, integer=False):
    require(type(value) in (int, float) and math.isfinite(value), path + ": expected a finite number")
    if integer:
        require(value == int(value), path + ": expected an exact integer")
    require(low <= value <= high, path + ": out of range")
    return value


def edge(a, b):
    return tuple(sorted((a, b)))


def cross_squared(points):
    p, q, r = [tuple(v) + (0,) * (3 - len(v)) for v in points]
    a = [q[i] - p[i] for i in range(3)]
    b = [r[i] - p[i] for i in range(3)]
    return sum((a[(i + 1) % 3] * b[(i + 2) % 3] -
                a[(i + 2) % 3] * b[(i + 1) % 3]) ** 2 for i in range(3))


class GLB:
    def __init__(self):
        self.doc = {"asset": {"version": "2.0"}, "scene": 0,
                    "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
                    "meshes": [{"primitives": []}], "buffers": [{"byteLength": 0}],
                    "bufferViews": [], "accessors": [],
                    "extensionsUsed": ["SANSAR_cloth"]}
        self.binary = bytearray()

    def accessor(self, values, shape="SCALAR", component=FLOAT, target=None, bounds=False):
        self.binary.extend(b"\0" * (-len(self.binary) % 4))
        rows = [(v,) if shape == "SCALAR" else tuple(v) for v in values]
        fmt = "<" + ("f" if component == FLOAT else "H") * len(rows[0])
        data = b"".join(struct.pack(fmt, *row) for row in rows)
        view = {"buffer": 0, "byteOffset": len(self.binary), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.binary.extend(data)
        acc = {"bufferView": len(self.doc["bufferViews"]), "componentType": component,
               "count": len(rows), "type": shape}
        if bounds:
            decoded = [struct.unpack(fmt, struct.pack(fmt, *row)) for row in rows]
            acc["min"] = [min(column) for column in zip(*decoded)]
            acc["max"] = [max(column) for column in zip(*decoded)]
        self.doc["bufferViews"].append(view)
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def encode(self):
        self.doc["buffers"][0]["byteLength"] = len(self.binary)
        js = json.dumps(self.doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
        js += b" " * (-len(js) % 4)
        binary = bytes(self.binary) + b"\0" * (-len(self.binary) % 4)
        return (struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(binary)) +
                struct.pack("<I4s", len(js), b"JSON") + js +
                struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def make(full=False):
    glb = GLB()
    fabric = {"name": "Synthetic cotton", "density": 0.2, "stretchWarp": 15000,
              "stretchWeft": 15000, "shear": 5625, "bendWarp": 0.02,
              "bendWeft": 0.02, "friction": 0.3, "thickness": 0.003}
    ext = {"schemaVersion": 3, "mesh": 0, "particleCount": 6 if full else 4,
           "fabrics": [fabric], "pieces": [{"name": "Left", "fabric": 0}]}
    glb.doc["extensions"] = {"SANSAR_cloth": ext}
    rest = [(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)]
    # Reuse these exact Python values at the shared particles before float32 encoding.
    positions = [(0, 1, 0), (0.1, 1, 0), (0.1, 0.9, 0), (0, 0.9, 0),
                 (0.2, 1, 0), (0.2, 0.9, 0)]
    for piece, ids in enumerate(([0, 1, 2, 3], [1, 4, 5, 2]) if full else ([0, 1, 2, 3],)):
        attrs = {
            "POSITION": glb.accessor([positions[i] for i in ids], "VEC3", target=34962, bounds=True),
            "TEXCOORD_0": glb.accessor([(0, 0), (1, 0), (1, 1), (0, 1)], "VEC2", target=34962),
            "_SANSAR_PARTICLE": glb.accessor(ids, target=34962),
            "_SANSAR_REST": glb.accessor(rest, "VEC2", target=34962),
            "_SANSAR_PIECE": glb.accessor([piece] * 4, target=34962),
        }
        if full:
            attrs["NORMAL"] = glb.accessor([(0, 0, -1)] * 4, "VEC3", target=34962)
        primitive = {"attributes": attrs,
                     "indices": glb.accessor([0, 1, 2, 0, 2, 3], component=USHORT, target=34963)}
        if full:
            primitive["material"] = piece
        glb.doc["meshes"][0]["primitives"].append(primitive)
    if not full:
        return glb
    fabric.update(preset="cotton", poisson=1 / 3, contactDistance=0.002, damping=5)
    ext["fabrics"].append(dict(fabric, name="Synthetic interfacing", stretchWarp=30000,
                               stretchWeft=24000, shear=10000, bendWarp=0.04))
    ext["pieces"][0].update(grain=0, id="piece-left", layer=-1, pressure=2)
    ext["pieces"].append({"name": "Right", "fabric": 1, "grain": math.pi / 4,
                          "id": "piece-right", "layer": 1, "pressure": -2})
    # Synthetic provenance only; no actual body resource or public Sansar ID.
    hash_input = struct.pack("<12f6I", *(v for p in positions[:4] for v in p), 0, 1, 2, 0, 2, 3)
    ext["body"] = {"kind": "stock", "id": "fixture-only-not-a-sansar-body", "pose": "bind",
                   "meshSha256": hashlib.sha256(hash_input).hexdigest(), "clearance": 0.002}
    ext["triangleRestScale"] = glb.accessor([0.9, 1, 1, 1])
    mountain = {"angle": 0.25, "direction": "mountain"}
    ext["seams"] = [
        {"name": "Weld", "kind": "welded", "particles": glb.accessor([1, 2], component=USHORT),
         "fold": mountain, "id": "seam-weld"},
        {"name": "Folded stitches", "kind": "stitched",
         "pairs": glb.accessor([(0, 4), (3, 5)], "VEC2", USHORT),
         "restLength": glb.accessor([0, 0]), "fold": mountain, "id": "seam-folded"},
        {"name": "Fastening and dart tip", "kind": "stitched",
         "pairs": glb.accessor([(3, 4), (2, 2)], "VEC2", USHORT),
         "restLength": glb.accessor([0.002, 0]), "id": "seam-tip"},
    ]
    ext["folds"] = [{"name": "Internal diagonal", "particles": glb.accessor([0, 2], component=USHORT),
                     "fold": {"angle": 0.1, "direction": "valley"}, "id": "fold-diagonal"}]
    ext["attachments"] = [
        {"name": "Supported area", "kind": "body", "particles": glb.accessor([0, 1, 2, 3], component=USHORT),
         "weights": glb.accessor([1, 0.75, 0.5, 0.25]), "region": "upperArms",
         "stiffness": 500000, "maxSlide": 0.01},
        {"name": "User pins", "kind": "pin", "particles": glb.accessor([4, 5], component=USHORT),
         "weights": glb.accessor([1, 0.5])},
        {"name": "Elastic perimeter", "kind": "elastic", "particles": glb.accessor([0, 1, 2, 3], component=USHORT),
         "relaxed": 0.8, "strength": 2, "closed": True},
    ]
    # The diagonal fold bounds the stencil. One small untextured stud.
    tip = glb.accessor([(-.005, -.005, 0), (0, .005, 0), (.005, -.005, 0)], "VEC3", target=34962, bounds=True)
    indices = glb.accessor([0, 1, 2], component=USHORT, target=34963)
    glb.doc["meshes"].append({"primitives": [{"attributes": {"POSITION": tip}, "indices": indices}]})
    glb.doc["nodes"].append({"mesh": 1, "translation": [.075, .975, -.002]})
    glb.doc["scenes"][0]["nodes"].append(1)
    ext["parts"] = [{"name": "Stud", "node": 1, "anchor": {
        "particles": [0, 1, 2], "posWeights": [.25, .5, .25],
        "uWeights": [-10, 10, 0], "vWeights": [0, -10, 10]}}]
    ext["layer"] = {"order": 2, "category": "top", "thickness": 0.003}
    ext["exporter"] = {"name": "Synthetic fixture generator", "version": "1", "blender": "not used"}
    glb.doc["materials"] = [{"pbrMetallicRoughness": {"baseColorFactor": color, "metallicFactor": 0}}
                             for color in ([0.2, 0.5, 0.8, 1], [0.8, 0.5, 0.2, 1])]
    return glb


def decode(data):
    require(28 <= len(data) <= 256 * 1024 * 1024, "GLB: file size")
    require(struct.unpack_from("<4sII", data) == (b"glTF", 2, len(data)), "GLB: header")
    js_size, tag = struct.unpack_from("<I4s", data, 12)
    require(tag == b"JSON" and js_size % 4 == 0 and js_size <= 16 * 1024 * 1024, "GLB: JSON chunk")
    offset = 20 + js_size
    bin_size, tag = struct.unpack_from("<I4s", data, offset)
    require(tag == b"BIN\0" and bin_size % 4 == 0 and offset + 8 + bin_size == len(data), "GLB: BIN chunk")
    glb = GLB()
    glb.doc = json.loads(data[20:offset])
    length = glb.doc["buffers"][0]["byteLength"]
    require(0 <= bin_size - length <= 3, "GLB: buffer length")
    glb.binary = bytearray(data[offset + 8:offset + 8 + length])
    return glb


def check(glb, coverage=None):
    """Fixture structural check, deliberately not a complete glTF/v3 validator."""
    doc = glb.doc
    count = 1 + len(doc["extensions"]["SANSAR_cloth"].get("parts", []))
    require(len(doc["buffers"]) == 1 and len(doc["meshes"]) == len(doc["nodes"]) == count, "container: mesh/node/buffer")
    require(doc["nodes"][0] == {"mesh": 0}, "container: identity garment node")
    require(doc["extensionsUsed"] == ["SANSAR_cloth"] and not doc.get("extensionsRequired"), "container: extension use")
    require(set(doc["extensions"]) == {"SANSAR_cloth"}, "container: unexpected extension")
    ext = doc["extensions"]["SANSAR_cloth"]

    def obj(value, schema, path):
        fields(value, schema, path)
        if coverage is not None:
            coverage.setdefault(schema, set()).update(value)

    def acc(index, shape, component=FLOAT):
        number(index, 0, len(doc["accessors"]) - 1, "accessor index", integer=True)
        a = doc["accessors"][int(index)]
        require(a["type"] == shape and a["componentType"] == component and not a.get("normalized", False), "accessor: type/normalization")
        number(a["count"], 1, 1000000, "accessor count", integer=True)
        number(a["bufferView"], 0, len(doc["bufferViews"]) - 1, "bufferView index", integer=True)
        view = doc["bufferViews"][a["bufferView"]]
        require(view["buffer"] == 0, "bufferView: buffer index")
        count = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[shape]
        fmt = "<" + ("f" if component == FLOAT else "H") * count
        size = struct.calcsize(fmt)
        start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        require(start % (4 if component == FLOAT else 2) == 0, "accessor: alignment")
        require(not view.get("byteStride") and start + a["count"] * size <= view.get("byteOffset", 0) + view["byteLength"] <= len(glb.binary), "accessor: bounds")
        rows = list(struct.iter_unpack(fmt, glb.binary[start:start + a["count"] * size]))
        require(all(math.isfinite(x) for row in rows for x in row), "accessor: non-finite value")
        return [row[0] for row in rows] if shape == "SCALAR" else rows

    obj(ext, "root", "SANSAR_cloth")
    require(ext["schemaVersion"] == 3 and ext["mesh"] == 0, "SANSAR_cloth: version/mesh")
    n = int(number(ext["particleCount"], 1, 50000, "particleCount", integer=True))
    require(1 <= len(ext["fabrics"]) <= 256 and 1 <= len(ext["pieces"]) <= 256, "fabrics/pieces: count")
    if "body" in ext:
        b = ext["body"]
        obj(b, "body", "body")
        require(b["kind"] in ("stock", "custom") and b["pose"] == "bind", "body: kind/pose")
        require(b["kind"] != "stock" or isinstance(b.get("id"), str), "body: stock ID")
        if "meshSha256" in b:
            require(len(b["meshSha256"]) == 64 and all(c in "0123456789abcdefABCDEF" for c in b["meshSha256"]), "body: hash")
        number(b.get("clearance", 0), -math.inf, math.inf, "body.clearance")
    for f in ext["fabrics"]:
        obj(f, "fabric", "fabric")
        for key, low, high in (("density", 0, 10), ("stretchWarp", 0, 1e7), ("stretchWeft", 0, 1e7), ("shear", 0, 1e7)):
            require(number(f[key], low, high, key) > 0, key + ": must be positive")
        for key, low, high, default in (("bendWarp", 0, 1, 0), ("bendWeft", 0, 1, 0),
                                        ("friction", 0, 1, 0), ("thickness", 0.0001, 0.05, 0.003),
                                        ("contactDistance", 0.0001, 0.05, 0.002),
                                        ("poisson", 0, 0.49, 1 / 3), ("damping", 0, 100, 5)):
            number(f.get(key, default), low, high, key)
        require(1 - f.get("poisson", 1 / 3) ** 2 * f["stretchWeft"] / f["stretchWarp"] > 0, "fabric: plane-stress denominator")
    for p in ext["pieces"]:
        obj(p, "piece", "piece")
        number(p["fabric"], 0, len(ext["fabrics"]) - 1, "piece.fabric", integer=True)
        number(p.get("layer", 0), -1000, 1000, "piece.layer", integer=True)
        for key in ("grain", "pressure"):
            number(p.get(key, 0), -math.inf, math.inf, "piece." + key)

    triangles, triangle_pieces, rests = [], [], []
    positions, directed, unique = {}, set(), set()
    primitives = doc["meshes"][0]["primitives"]
    require(1 <= len(primitives) <= 256, "primitives: count")
    vertices = 0
    for prim in primitives:
        require(prim.get("mode", 4) == 4, "primitive: expected TRIANGLES")
        attrs = prim["attributes"]
        data = {key: acc(attrs[key], shape) for key, shape in (
            ("POSITION", "VEC3"), ("TEXCOORD_0", "VEC2"), ("_SANSAR_PARTICLE", "SCALAR"),
            ("_SANSAR_REST", "VEC2"), ("_SANSAR_PIECE", "SCALAR"))}
        if "NORMAL" in attrs:
            data["NORMAL"] = acc(attrs["NORMAL"], "VEC3")
        count = len(data["POSITION"])
        vertices += count
        require(all(len(v) == count for v in data.values()), "attributes: count mismatch")
        for key, limit in (("_SANSAR_PARTICLE", n), ("_SANSAR_PIECE", len(ext["pieces"]))):
            for i, value in enumerate(data[key]):
                number(value, 0, limit - 1, key + "[" + str(i) + "]", integer=True)
        for key in ("POSITION", "_SANSAR_REST"):
            require(all(abs(c) <= 100 for v in data[key] for c in v), key + ": coordinate limit")
        for particle, pos in zip(data["_SANSAR_PARTICLE"], data["POSITION"]):
            bits = struct.pack("<3f", *pos)
            require(positions.setdefault(particle, bits) == bits, "particle: inconsistent POSITION")
        indices = acc(prim["indices"], "SCALAR", USHORT)
        require(len(indices) % 3 == 0, "indices: incomplete triangle")
        for start in range(0, len(indices), 3):
            ids = indices[start:start + 3]
            require(all(i < count for i in ids), "render index: out of range")
            tri = tuple(int(data["_SANSAR_PARTICLE"][i]) for i in ids)
            require(len(set(tri)) == 3, "triangle: repeated particle")
            require(tuple(sorted(tri)) not in unique, "triangle: duplicate particles")
            unique.add(tuple(sorted(tri)))
            for e in zip(tri, tri[1:] + tri[:1]):
                require(e not in directed, "triangle: repeated directed edge")
                directed.add(e)
            pieces = [data["_SANSAR_PIECE"][i] for i in ids]
            require(len(set(pieces)) == 1, "triangle: mixed pieces")
            require(cross_squared([data["POSITION"][i] for i in ids]) >= 1e-20, "triangle: draped cross product")
            triangles.append(tri)
            triangle_pieces.append(pieces[0])
            rests.append([data["_SANSAR_REST"][i] for i in ids])
    require(vertices <= 300000 and 1 <= len(triangles) <= 100000, "mesh: size limit")
    require({p for tri in triangles for p in tri} == set(range(n)), "particles: gaps/unused")
    scales = acc(ext["triangleRestScale"], "SCALAR") if "triangleRestScale" in ext else [1] * len(triangles)
    require(len(scales) == len(triangles), "triangleRestScale: count")
    edges = {}
    for t, (tri, rest, scale) in enumerate(zip(triangles, rests, scales)):
        number(scale, 0.1, 10, "triangleRestScale")
        for s in (1, scale):
            points = [tuple(s * v for v in p) for p in rest]
            longest_squared = max(sum((a - b) ** 2 for a, b in zip(points[i], points[j])) for i, j in ((0, 1), (1, 2), (2, 0)))
            c = cross_squared(points)
            require(c >= 1e-15 and c >= 1e-12 * longest_squared ** 2, "triangle: rest squared cross product")
        for a, b in zip(tri, tri[1:] + tri[:1]):
            edges.setdefault(edge(a, b), []).append(t)

    entries = 0

    def particle_list(index, path, pairs=False):
        nonlocal entries
        values = acc(index, "VEC2" if pairs else "SCALAR", USHORT)
        entries += len(values)
        require(all(0 <= p < n for row in values for p in (row if pairs else (row,))), path + ": particle range")
        return values

    def path_check(ids, path, boundary=False, internal=False, closed=False):
        require(len(ids) >= (3 if closed else 2), path + ": too short")
        segments = list(zip(ids, ids[1:])) + ([(ids[-1], ids[0])] if closed else [])
        for a, b in segments:
            incident = edges.get(edge(a, b), [])
            require(incident, path + ": " + str(a) + " -> " + str(b) + " is not a mesh edge")
            require(not boundary or len(incident) == 1, path + ": expected boundary edge")
            require(not internal or (len(incident) == 2 and len({triangle_pieces[t] for t in incident}) == 1), path + ": expected internal edge of one piece")

    def fold_check(value):
        obj(value, "angle", "fold")
        number(value["angle"], 0, math.pi, "fold.angle")
        require(value["direction"] in ("mountain", "valley"), "fold: direction")

    sewn = set()
    for i, seam in enumerate(ext.get("seams", [])):
        path = "seams[" + str(i) + "]"
        require(seam.get("kind") in ("welded", "stitched"), path + ": kind")
        obj(seam, seam["kind"], path)
        if "fold" in seam:
            fold_check(seam["fold"])
        if seam["kind"] == "welded":
            path_check(particle_list(seam["particles"], path), path + ".particles")
        else:
            pairs = particle_list(seam["pairs"], path, pairs=True)
            lengths = acc(seam["restLength"], "SCALAR") if "restLength" in seam else [0] * len(pairs)
            require(len(lengths) == len(pairs), path + ": restLength count")
            for j, ((a, b), length) in enumerate(zip(pairs, lengths)):
                number(length, 0, math.inf, path + ".restLength")
                require(a != b or (j in (0, len(pairs) - 1) and length == 0), path + ": only the first or last pair may be a dart tip, with rest length 0")
                require(edge(a, b) not in sewn, path + ": duplicate pair")
                sewn.add(edge(a, b))
            require(any(a != b for a, b in pairs), path + ": only dart tips")
            if "fold" in seam:
                for side in zip(*pairs):
                    path_check(list(side), path + ".pairs", boundary=True)
    for f in ext.get("folds", []):
        obj(f, "fold", "folds")
        fold_check(f["fold"])
        path_check(particle_list(f["particles"], "folds"), "folds.particles", internal=True)
    for a in ext.get("attachments", []):
        kind = a.get("kind")
        require(kind in ("body", "pin", "elastic"), "attachment: kind")
        obj(a, kind + "_attachment", "attachment")
        ids = particle_list(a["particles"], "attachment")
        require(len(set(ids)) == len(ids), "attachment: repeated particle")
        if "weights" in a:
            weights = acc(a["weights"], "SCALAR")
            require(len(weights) == len(ids), "attachment: weights count")
            for w in weights:
                number(w, 0, 1, "attachment.weight")
        if kind == "body":
            require(a.get("region", "other") in "neck shoulders upperArms chest waist hips thighs wrists ankles other".split(), "attachment: region")
            number(a.get("stiffness", 500000), 0, math.inf, "attachment.stiffness")
            number(a.get("maxSlide", 0), 0, math.inf, "attachment.maxSlide")
        if kind == "elastic":
            require(number(a["relaxed"], 0.5, 1, "elastic.relaxed") < 1, "elastic.relaxed: must be below 1")
            number(a["strength"], 0, math.inf, "elastic.strength")
            require(type(a.get("closed", False)) is bool, "elastic.closed: expected boolean")
            path_check(ids, "elastic.particles", closed=a.get("closed", False))
    require(entries <= 1000000 and all(len(ext.get(k, [])) <= 4096 for k in ("seams", "folds", "attachments")), "entries: limit")
    for part in ext.get("parts", []):
        obj(part, "part", "parts")
        anchor = part["anchor"]
        obj(anchor, "anchor", "anchor")
        require(part["node"] == 1 and doc["nodes"][1]["mesh"] == 1 and doc["scenes"][0]["nodes"] == [0, 1], "part: node")
        primitive = doc["meshes"][1]["primitives"][0]
        require(len(acc(primitive["attributes"]["POSITION"], "VEC3")) == 3, "part: positions")
        require(acc(primitive["indices"], "SCALAR", USHORT) == [0, 1, 2], "part: indices")
        ids = anchor["particles"]
        require(ids == [0, 1, 2] or (ids == [0, 1, 2, 3] and not ext.get("folds")), "anchor: patch")
        require(min(anchor["posWeights"]) >= 0 and not any(anchor["posWeights"][3:]), "anchor: triangle")
        for key in ("posWeights", "uWeights", "vWeights"):
            require(len(anchor[key]) == len(ids) and abs(sum(anchor[key]) - int(key == "posWeights")) <= 1e-5,
                    "anchor: weights")
    if "layer" in ext:
        layer = ext["layer"]
        obj(layer, "layer", "layer")
        number(layer["order"], -1000, 1000, "layer.order", integer=True)
        number(layer["thickness"], 0, 0.05, "layer.thickness")
        require(layer["category"] in "underwear top bottom dress outer accessory".split(), "layer.category")
    if "exporter" in ext:
        obj(ext["exporter"], "exporter", "exporter")
        require(all(isinstance(v, str) for v in ext["exporter"].values()), "exporter: strings")


def patch():
    """Enlarge the stud and remove the fold so it can span the first square."""
    glb = make(full=True)
    ext = glb.doc["extensions"]["SANSAR_cloth"]
    del ext["folds"]
    glb.doc["nodes"][1]["scale"] = [16, 16, 1]
    # At (0.075, 0.025) the fit weights are proportional to 1/13, 1/7, 1/13, 1/19.
    ext["parts"][0]["anchor"] = {
        "particles": [0, 1, 2, 3], "posWeights": [.25, .5, .25, 0],
        "uWeights": [-80/13, 80/13, 50/13, -50/13], "vWeights": [-50/13, -80/13, 80/13, 50/13]}
    return glb


def dart(pairs):
    """Sew the square's two sides together; its corners 0 and 2 are the tips."""
    glb = make()
    glb.doc["extensions"]["SANSAR_cloth"]["seams"] = [
        {"name": "Diamond dart", "kind": "stitched", "pairs": glb.accessor(pairs, "VEC2", USHORT),
         "fold": {"angle": 0, "direction": "mountain"}}]
    return glb


def fixtures():
    minimal = make()
    unknown = copy.deepcopy(minimal)
    unknown.doc["extensions"]["SANSAR_cloth"]["particleCounnt"] = 4
    fractional = copy.deepcopy(minimal)
    particle_accessor = fractional.doc["meshes"][0]["primitives"][0]["attributes"]["_SANSAR_PARTICLE"]
    view = fractional.doc["bufferViews"][fractional.doc["accessors"][particle_accessor]["bufferView"]]
    struct.pack_into("<f", fractional.binary, view["byteOffset"] + 4, 1.5)
    disconnected = copy.deepcopy(minimal)
    disconnected.doc["extensions"]["SANSAR_cloth"]["seams"] = [
        {"name": "Missing edge", "kind": "welded",
         "particles": disconnected.accessor([1, 3], component=USHORT)}]
    return dict(zip(EXPECTED, (
        minimal, make(full=True), patch(), dart([(0, 0), (1, 3), (2, 2)]), unknown, fractional, disconnected,
        dart([(0, 0), (1, 1), (2, 2)]))))


def self_check(generated, check_only):
    coverage = {}
    for name, original in generated.items():
        data = original.encode()
        if check_only:
            require((ROOT / name).read_bytes() == data, name + ": differs from deterministic generator")
        else:
            (ROOT / name).write_bytes(data)
        glb = decode((ROOT / name).read_bytes())
        expected = EXPECTED[name]
        try:
            check(glb, coverage if name == "full.glb" else None)
        except ValueError as error:
            require(expected == str(error), name + ": unexpected error: " + str(error))
        else:
            require(expected is None, name + ": expected rejection")
        if expected:
            if "unknown" in name:
                del glb.doc["extensions"]["SANSAR_cloth"]["particleCounnt"]
            elif "fractional" in name:
                a = glb.doc["accessors"][glb.doc["meshes"][0]["primitives"][0]["attributes"]["_SANSAR_PARTICLE"]]
                offset = glb.doc["bufferViews"][a["bufferView"]]["byteOffset"]
                struct.pack_into("<f", glb.binary, offset + 4, 1)
            elif "dart" in name:
                a = glb.doc["accessors"][glb.doc["extensions"]["SANSAR_cloth"]["seams"][0]["pairs"]]
                offset = glb.doc["bufferViews"][a["bufferView"]]["byteOffset"]
                struct.pack_into("<H", glb.binary, offset + 6, 3)
            else:
                a = glb.doc["accessors"][glb.doc["extensions"]["SANSAR_cloth"]["seams"][0]["particles"]]
                offset = glb.doc["bufferViews"][a["bufferView"]]["byteOffset"]
                struct.pack_into("<2H", glb.binary, offset, 1, 2)
            check(decode(glb.encode()))
        print(name + ": " + ("PASS" if expected is None else "expected rejection; single repair passes: " + expected))
    for schema, (required, optional) in FIELDS.items():
        require(set((required + " " + optional).split()) <= coverage.get(schema, set()),
                "full.glb: incomplete field coverage for " + schema)
    minimal_ext = generated["minimal.glb"].doc["extensions"]["SANSAR_cloth"]
    for schema, objects in (("root", [minimal_ext]), ("fabric", minimal_ext["fabrics"]), ("piece", minimal_ext["pieces"])):
        require(all(set(obj) == set(FIELDS[schema][0].split()) for obj in objects), "minimal.glb: optional extension field")
    require("NORMAL" in generated["full.glb"].doc["meshes"][0]["primitives"][0]["attributes"], "full.glb: missing optional NORMAL")
    print("Optional-field coverage and required-only minimal fixture: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check files without writing")
    args = parser.parse_args()
    self_check(fixtures(), args.check)
