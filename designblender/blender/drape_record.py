# SPDX-License-Identifier: Apache-2.0
"""The body used for a drape, saved beside the cloth's vertex positions."""

import hashlib

import numpy as np
from mathutils.bvhtree import BVHTree

from ..core import checks, measure
from ..export import body_record

CLOTH_KEY = "designblender_settled_cloth"
_PROPERTY = "designblender_drape_body"
_WITHOUT_BODY = "designblender_draped_without_body"


def cloth_key(document, shape):
    """Detect edits to the pattern, pose or surface after a settled run."""
    digest = hashlib.sha256(document.encode())
    digest.update(repr(shape.pieces).encode())
    for values in (shape.vertex_piece, shape.rest, shape.triangles, shape.positions):
        digest.update(values.tobytes())
    return digest.hexdigest()


def clearance(body, positions):
    """Smallest signed distance from a stored cloth vertex to the body, meters.

    Negative means inside. Use the same edge and angle-weighted vertex
    pseudonormals as the Inside Body check, including at concave corners.
    The BVH is built only when storing a result, never during simulation.
    """
    verts, tris = body.positions, body.triangles
    points = np.asarray(positions, float)
    tree = BVHTree.FromPolygons(verts.tolist(), tris.tolist(), all_triangles=True)
    nearest = np.array([tree.find_nearest(p)[2] for p in points], dtype=int)
    a, b, c = (verts[tris[nearest, k]] for k in range(3))
    closest, features = measure.tri_closest_features(points, a, b, c)
    face_n, edge_n, vertex_n, edges, *_ = checks._body_normals(verts, tris)
    normals = face_n[nearest].copy()
    on_vertex, on_edge = features < 3, (features >= 3) & (features < 6)
    normals[on_vertex] = vertex_n[tris[nearest[on_vertex], features[on_vertex]]]
    normals[on_edge] = edge_n[edges[nearest[on_edge], features[on_edge] - 3]]
    delta = points - closest
    distance = np.linalg.norm(delta, axis=1)
    distance[np.einsum("ij,ij->i", delta, normals) < 0] *= -1
    return float(distance.min())


def write(mesh, body, positions, settled):
    """Hash the prepared collision surface used by the solver, including caps."""
    if body is None:
        restore(mesh, None, draped=True)
        return
    digest = body_record.mesh_sha256(body.positions, body.triangles)
    reference = body_record.REFERENCE_BODIES.get(digest)
    record = dict(kind="stock" if reference is not None else "custom", pose="bind",
                  meshSha256=digest, clearance=clearance(body, positions), settled=settled)
    if reference is not None:
        record["id"] = reference
    # The mesh is replaced on rebuild; the object survives with its materials.
    restore(mesh, record)


def read(mesh):
    """A plain copy of the stored record, or None. Never reads the live body."""
    record = mesh.get(_PROPERTY)
    return record.to_dict() if record is not None else None


def was_draped(mesh):
    """A kept simulation, including a stop before the last seam joined."""
    return _PROPERTY in mesh or _WITHOUT_BODY in mesh


def placement(obj):
    """A new placement, a kept drape, or unknown for unmarked saved cloth."""
    if obj is None:
        return False
    return True if was_draped(obj.data) else None


def clear(mesh):
    for key in (_PROPERTY, _WITHOUT_BODY):
        if key in mesh:
            del mesh[key]


def restore(mesh, record, *, draped=False):
    """Restore a placement preview's saved record along with its shape."""
    clear(mesh)
    if record is not None:
        mesh[_PROPERTY] = record
    elif draped:
        mesh[_WITHOUT_BODY] = True
