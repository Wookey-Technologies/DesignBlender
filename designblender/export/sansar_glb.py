# SPDX-FileCopyrightText: 2026 Sansar
# SPDX-License-Identifier: Apache-2.0
"""GLB container, image and render checks for Sansar cloth."""

import json
import struct

EXTENSION = "SANSAR_cloth"
PARTICLE_ATTRIBUTE = "_SANSAR_PARTICLE"

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
MAX_GLB_BYTES = 256 * 1024 * 1024
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_JSON_DEPTH = 64
MAX_IMAGES = 8
MAX_TEXTURE_SIZE = 8192
MAX_TEXTURE_PIXELS = 64 * 1024 * 1024

REPEAT = 10497
TRIANGLES = 4

# Guidance shown when Blender emits a glTF extension that the Sansar cloth
# material cannot represent.
EXTENSION_ADVICE = {
    "KHR_materials_emissive_strength": "set Emission Strength to 1.0 or less",
    "KHR_materials_ior": "set the Principled BSDF IOR to 1.5",
    "KHR_materials_specular": "set Specular IOR Level to 0.5 and Specular Tint to white",
    "KHR_materials_transmission": "set Transmission Weight to 0",
    "KHR_materials_volume": "remove the volume/thickness setup",
    "KHR_materials_clearcoat": "set Coat Weight to 0",
    "KHR_materials_sheen": "set Sheen Weight to 0",
    "KHR_materials_anisotropic": "set Anisotropic to 0",
    "KHR_materials_iridescence": "set Thin Film Thickness to 0",
    "KHR_materials_dispersion": "set Dispersion to 0",
    "KHR_materials_unlit": "use a Principled BSDF instead of an unlit/background shader",
    "KHR_materials_variants": "remove material variants",
    "KHR_texture_transform": "remove Mapping nodes between the UV input and image textures",
    "KHR_draco_mesh_compression": "disable Draco compression",
    "EXT_meshopt_compression": "disable meshopt compression",
    "EXT_texture_webp": "use PNG or JPEG images",
    "KHR_texture_basisu": "use PNG or JPEG images",
    "KHR_lights_punctual": "export only the garment object",
    "KHR_mesh_quantization": "export unquantized geometry",
}


class GlbError(ValueError):
    """Raised when a GLB violates the container or SANSAR_cloth rules."""


def read_glb(data):
    """Split GLB bytes into (json dict, bin bytes). Rejects anything but JSON + one BIN chunk."""
    data = bytes(data)
    if len(data) > MAX_GLB_BYTES:
        raise GlbError("GLB is larger than %d bytes" % MAX_GLB_BYTES)
    if len(data) < 20:
        raise GlbError("File is too small to be a GLB")
    magic, version, length = struct.unpack_from("<3I", data, 0)
    if magic != GLB_MAGIC or version != 2:
        raise GlbError("Not a glTF 2.0 binary (.glb) file")
    if length != len(data):
        raise GlbError("GLB header length %d does not match file size %d" % (length, len(data)))
    offset = 12
    chunks = []
    while offset < length:
        if offset + 8 > length:
            raise GlbError("Truncated GLB chunk header")
        chunk_length, chunk_type = struct.unpack_from("<2I", data, offset)
        offset += 8
        if chunk_length % 4 or offset + chunk_length > length:
            raise GlbError("GLB chunk is misaligned or runs past the end of the file")
        chunks.append((chunk_type, data[offset:offset + chunk_length]))
        offset += chunk_length
    if not chunks or chunks[0][0] != CHUNK_JSON:
        raise GlbError("GLB must start with a JSON chunk")
    if len(chunks) > 2 or (len(chunks) == 2 and chunks[1][0] != CHUNK_BIN):
        raise GlbError("GLB may contain only a JSON chunk and one BIN chunk")
    if len(chunks[0][1]) > MAX_JSON_BYTES:
        raise GlbError("Garment JSON exceeds 16 MB")
    try:
        text = chunks[0][1].decode("utf-8")
        depth, quoted, escaped = 0, False, False
        for char in text:
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char in "[{":
                depth += 1
                if depth > MAX_JSON_DEPTH:
                    raise GlbError("Garment JSON nesting exceeds 64 levels")
            elif char in "]}":
                depth -= 1
        gltf = json.loads(text)
    except (UnicodeDecodeError, ValueError) as error:
        raise GlbError("GLB JSON chunk is not valid UTF-8 JSON: %s" % error)
    if not isinstance(gltf, dict):
        raise GlbError("GLB JSON root must be an object")
    return gltf, (chunks[1][1] if len(chunks) == 2 else b"")


def write_glb(gltf, binary):
    """Serialize (json dict, bin bytes) into GLB bytes with spec padding."""
    text = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(text) + (8 + len(binary) if binary else 0)
    out = bytearray(struct.pack("<3I", GLB_MAGIC, 2, total))
    out += struct.pack("<2I", len(text), CHUNK_JSON) + text
    if binary:
        out += struct.pack("<2I", len(binary), CHUNK_BIN) + binary
    return bytes(out)


def _image_dimensions(data):
    """Read PNG/JPEG dimensions without allocating decoded pixels."""
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        return struct.unpack_from(">2I", data, 16)
    if data[:3] == b"\xff\xd8\xff":
        offset = 2
        while offset < len(data):
            if data[offset] != 0xFF:
                break
            while offset < len(data) and data[offset] == 0xFF:
                offset += 1
            if offset >= len(data):
                break
            marker = data[offset]
            offset += 1
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if marker in (0xD9, 0xDA) or offset + 2 > len(data):
                break
            length = struct.unpack_from(">H", data, offset)[0]
            if length < 2 or offset + length > len(data):
                break
            if marker in (0xC0, 0xC1, 0xC2) and length >= 8:
                height, width = struct.unpack_from(">2H", data, offset + 3)
                return width, height
            offset += length
    raise GlbError("Image is not a readable PNG or JPEG")


def _check_image_budget(gltf, binary):
    images = gltf.get("images", [])
    if len(images) > MAX_IMAGES:
        raise GlbError("Garment exceeds 8 embedded images")
    pixels = 0
    for image in images:
        width, height = _image_dimensions(buffer_view_bytes(gltf, binary, image["bufferView"]))
        if min(width, height) < 1 or max(width, height) > MAX_TEXTURE_SIZE:
            raise GlbError("Image exceeds 8192x8192")
        pixels += width * height
        if pixels > MAX_TEXTURE_PIXELS:
            raise GlbError("Garment exceeds 64 million total texture pixels")


def _index(gltf, collection, value, what):
    items = gltf.get(collection, [])
    if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value >= len(items):
        raise GlbError("%s refers to missing %s %r" % (what, collection, value))
    return items[value]


def buffer_view_bytes(gltf, binary, index):
    view = _index(gltf, "bufferViews", index, "Reference")
    start = view.get("byteOffset", 0)
    return binary[start:start + view["byteLength"]]


def to_gltf(p):
    """Sansar/Blender Z-up position to glTF Y-up."""
    return (p[0], p[2], -p[1])


def _is_identity(node):
    if "matrix" in node:
        identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        return all(abs(a - b) <= 1e-6 for a, b in zip(node["matrix"], identity)) and len(node["matrix"]) == 16
    t = node.get("translation", [0, 0, 0])
    r = node.get("rotation", [0, 0, 0, 1])
    s = node.get("scale", [1, 1, 1])
    return (all(abs(v) <= 1e-6 for v in t) and all(abs(a - b) <= 1e-6 for a, b in zip(r, [0, 0, 0, 1]))
            and all(abs(v - 1) <= 1e-6 for v in s))


def check_render_content(gltf, binary_length):
    """Check the container, render mesh and materials.

    Returns the mesh's first primitive. Raises GlbError listing every problem
    found, so the exporter can show creators everything to fix at once.
    """
    problems = []
    asset = gltf.get("asset", {})
    if asset.get("version") != "2.0":
        problems.append("asset.version must be \"2.0\"")
    for name in gltf.get("extensionsUsed", []):
        if name != EXTENSION:
            advice = EXTENSION_ADVICE.get(name, "remove the feature that produces it")
            problems.append("Unsupported glTF extension %s: %s" % (name, advice))
    for name in gltf.get("extensionsRequired", []):
        if name != EXTENSION and name not in gltf.get("extensionsUsed", []):
            problems.append("Unsupported required glTF extension %s" % name)
    buffers = gltf.get("buffers", [])
    if len(buffers) != 1 or "uri" in buffers[0]:
        problems.append("Garment must store all data in the GLB binary chunk (one buffer, no URI)")
    elif buffers[0].get("byteLength", -1) > binary_length or buffers[0].get("byteLength", -1) < 0:
        problems.append("Buffer length exceeds the GLB binary chunk")
    for i, view in enumerate(gltf.get("bufferViews", [])):
        length = view.get("byteLength", -1)
        if view.get("buffer") != 0 or length < 0 or view.get("byteOffset", 0) < 0 or (
                buffers and view.get("byteOffset", 0) + length > buffers[0].get("byteLength", 0)):
            problems.append("bufferView %d is outside the GLB binary chunk" % i)
        stride = view.get("byteStride")
        if stride is not None and (stride < 4 or stride > 252 or stride % 4):
            problems.append("bufferView %d has invalid byteStride" % i)
    for i, image in enumerate(gltf.get("images", [])):
        if "uri" in image or "bufferView" not in image:
            problems.append("Image %d must be embedded in the GLB (no external or data URI)" % i)
        if image.get("mimeType") not in ("image/png", "image/jpeg"):
            problems.append("Image %d must be PNG or JPEG" % i)
    for i, texture in enumerate(gltf.get("textures", [])):
        if not isinstance(texture.get("source"), int) or not 0 <= texture["source"] < len(gltf.get("images", [])):
            problems.append("Texture %d has no embedded image" % i)
        if "sampler" in texture:
            samplers = gltf.get("samplers", [])
            if not 0 <= texture["sampler"] < len(samplers):
                problems.append("Texture %d refers to a missing sampler" % i)
            else:
                sampler = samplers[texture["sampler"]]
                if sampler.get("wrapS", REPEAT) != REPEAT or sampler.get("wrapT", REPEAT) != REPEAT:
                    problems.append("Texture %d must repeat; Sansar clothing does not support clamped or "
                                    "mirrored textures (image Extension must be Repeat)" % i)
    for name in ("skins", "animations", "cameras"):
        if gltf.get(name):
            problems.append("Garment GLB must not contain %s" % name)
    meshes = gltf.get("meshes", [])
    if not meshes:
        problems.append("Garment GLB needs a cloth mesh")
    for index, mesh in enumerate(meshes):
        if 'weights' in mesh:
            problems.append("Garment mesh must not have morph weights")
        primitives = mesh.get("primitives", [])
        if not 1 <= len(primitives) <= 256:
            problems.append("Garment needs 1..256 material primitives")
        for primitive in primitives:
            if primitive.get("mode", TRIANGLES) != TRIANGLES:
                problems.append("Garment primitive must be triangles")
            if primitive.get("targets"):
                problems.append("Garment mesh must not contain morph targets (shape keys)")
            if "indices" not in primitive:
                problems.append("Garment primitive must be indexed")
            attributes = primitive.get("attributes", {})
            for name in attributes:
                if name.startswith("_") or name in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"):
                    continue
                if name.startswith("COLOR_"):
                    problems.append("Vertex colors (%s) are not supported by Sansar clothing materials" % name)
                elif name.startswith("JOINTS_") or name.startswith("WEIGHTS_"):
                    problems.append("Garment must not be skinned; Sansar computes skinning after fitting")
                else:
                    problems.append("Unsupported vertex attribute %s (use exactly one UV map)" % name)
            for name in (("POSITION", "TEXCOORD_0") if index == 0 else ("POSITION",)):
                if name not in attributes:
                    problems.append("Garment primitive needs %s" % name)
    mesh_nodes = 0
    for i, node in enumerate(gltf.get("nodes", [])):
        if "skin" in node or "camera" in node:
            problems.append("Node %d must not reference a skin or camera" % i)
        if 'weights' in node:
            problems.append("Node %d must not have morph weights" % i)
        if 'mesh' in node and (type(node['mesh']) is not int or not 0 <= node['mesh'] < len(meshes)):
            problems.append("Node %d refers to a missing mesh" % i)
        if not node.get('mesh') and not _is_identity(node):
            problems.append("Node %d has a transform; cloth must be baked to world space" % i)
        if node.get('mesh') == 0:
            mesh_nodes += 1
    if meshes and mesh_nodes != 1:
        problems.append("Exactly one node must instance the garment mesh; found %d" % mesh_nodes)
    materials = gltf.get("materials", [])
    for primitive in (prim for mesh in meshes for prim in mesh.get("primitives", [])):
        if "material" in primitive:
            if not 0 <= primitive["material"] < len(materials):
                problems.append("Primitive refers to a missing material")
            else:
                material = materials[primitive["material"]]
                problems.extend(_material_problems(gltf, material))
                if "TEXCOORD_0" not in primitive["attributes"] and any(
                        key.endswith("Texture") for block in (material, material.get("pbrMetallicRoughness", {}))
                        for key in block):
                    problems.append("A textured part needs TEXCOORD_0")
    if problems:
        raise GlbError("\n".join(problems))
    return meshes[0]["primitives"][0]


def _material_problems(gltf, material):
    problems = []
    name = material.get("name", "material")
    alpha = material.get("alphaMode", "OPAQUE")
    if alpha == "BLEND":
        problems.append("Material %s uses alpha blending; Sansar clothing supports opaque or alpha clip "
                        "(feed alpha through a Math node set to Greater Than/Round, or make it opaque)" % name)
    pbr = material.get("pbrMetallicRoughness", {})
    infos = [pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"), material.get("normalTexture"),
             material.get("occlusionTexture"), material.get("emissiveTexture")]
    for info in infos:
        if info is None:
            continue
        if info.get("texCoord", 0) != 0:
            problems.append("Material %s samples a second UV map; use one UV map" % name)
        if not 0 <= info.get("index", -1) < len(gltf.get("textures", [])):
            problems.append("Material %s refers to a missing texture" % name)
    normal = material.get("normalTexture")
    if normal is not None and abs(normal.get("scale", 1.0) - 1.0) > 1e-6:
        problems.append("Material %s uses normal map strength %r; Sansar supports strength 1.0" % (name, normal["scale"]))
    occlusion = material.get("occlusionTexture")
    if occlusion is not None and not 0.0 <= occlusion.get("strength", 1.0) <= 1.0:
        problems.append("Material %s occlusion strength must be 0..1" % name)
    emissive = (material.get("emissiveTexture") is not None
                or any(v > 0 for v in material.get("emissiveFactor", [0, 0, 0])))
    if emissive and alpha == "MASK":
        problems.append("Material %s combines emission with alpha clip; Sansar has no two-sided emissive "
                        "alpha-clip material" % name)
    return problems
