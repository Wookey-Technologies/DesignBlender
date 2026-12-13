# SPDX-License-Identifier: Apache-2.0
"""Keep the starting band frames when continuing a finished drape."""

from dataclasses import replace
import hashlib
import re

import numpy as np

from ..core import document
from ..export.body_record import mesh_sha256

_PROPERTY = "designblender_held_frames"


def _text(garment):
    # A pre-23 band was keyed on the original pair, before the solver
    # averaged it. Reproduce those bytes even after a print edit and save.
    if any(f.buckling or f.bend_warp != f.bend_weft for f in garment.fabrics):
        return document.dumps(garment)
    fabrics = []
    for f in garment.fabrics:
        if pair := f.original_bend():
            warp, weft = pair
            f = replace(f, bend_warp=warp, bend_weft=weft, legacy_bend=None)
        fabrics.append(f)
    text = document.dumps(replace(garment, fabrics=fabrics))
    return re.sub(r'^ +(?:"buckling": 0\.0|"legacy_bend": null),\n', '', text, flags=re.MULTILINE)


def key(garment, mesh, body):
    return _key(_text(garment), mesh, body)


def _key(text, mesh, body):
    # Hash the version 19 text, including compact steam grids. Later versions
    # added print settings and puckering, which have no effect on a held
    # band, and two pin fields that are empty in older files.
    text = re.sub(r'^ +"print_(?:x|y|angle)": [^,]+,\n', '', text, flags=re.MULTILINE)
    text = re.sub(r'^ +"(?:area|path)": null,\n', '', text, flags=re.MULTILINE)
    text = re.sub(r'^ +"pucker": (?:null|\{[^{}]*\}),\n', '', text, flags=re.MULTILINE)
    text = re.sub(r'"schema_version": 2[0123]\b', '"schema_version": 19', text)
    digest = hashlib.sha256(text.encode())
    digest.update(np.asarray(mesh.rest, dtype="<f8").tobytes())
    digest.update(np.asarray(mesh.vertex_piece, dtype="<u4").tobytes())
    digest.update(mesh_sha256(body.positions, body.triangles).encode())
    return digest.hexdigest()


def resume(obj, saved, garment, mesh, body, data):
    """An older Blender file hashed the document before its schema upgrade."""
    current = _text(garment)
    signature = _key(current, mesh, body)
    record = obj.data.get(_PROPERTY) if obj is not None else None
    if record is not None and record["key"] != signature and saved != current and document.loads(saved) == garment:
        read(obj, _key(saved, mesh, body), data)
    else:
        read(obj, signature, data)
    return signature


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
