# SPDX-License-Identifier: Apache-2.0
"""Keep the starting band frames when continuing a finished drape."""

import hashlib
import re

import numpy as np

from ..core import document
from ..export.body_record import mesh_sha256

_PROPERTY = "designblender_held_frames"


def key(garment, mesh, body):
    # Keep the exact version 19 text, including compact steam grids. Version 20
    # only added print settings, which have no effect on a held band.
    text = document.dumps(garment)
    text = re.sub(r'^ +"print_(?:x|y|angle)": [^,]+,\n', '', text, flags=re.MULTILINE)
    text = text.replace('"schema_version": 20', '"schema_version": 19')
    digest = hashlib.sha256(text.encode())
    digest.update(np.asarray(mesh.rest, dtype="<f8").tobytes())
    digest.update(np.asarray(mesh.vertex_piece, dtype="<u4").tobytes())
    digest.update(mesh_sha256(body.positions, body.triangles).encode())
    return digest.hexdigest()


def read(obj, signature, data):
    """Reuse frames only for the same garment, body and visible drape."""
    record = obj.data.get(_PROPERTY) if obj is not None else None
    if record is None or record["key"] != signature:
        return
    last = np.asarray(record["positions"]).reshape(-1, 3)
    if last.shape != data.positions.shape or not np.allclose(last, data.positions, rtol=0, atol=2e-6):
        return
    references = np.asarray(record["references"]).reshape(-1, 3)
    across = np.asarray(record["across"]).reshape(-1, 3)
    start = 0
    for hold in data.holds:
        end = start + len(hold.vertices)
        hold.reference[:] = references[start:end]
        hold.across[:] = across[start:end]
        start = end


def clear(mesh):
    if _PROPERTY in mesh:
        del mesh[_PROPERTY]


def write(mesh, signature, data, positions):
    if data.holds and signature is not None:
        mesh[_PROPERTY] = dict(key=signature, positions=np.asarray(positions).ravel().tolist(),
                               references=np.concatenate([h.reference for h in data.holds]).ravel().tolist(),
                               across=np.concatenate([h.across for h in data.holds]).ravel().tolist())
