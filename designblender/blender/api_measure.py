# SPDX-License-Identifier: Apache-2.0
"""Measure the cloth shown by Check Garment, in world coordinates."""

import numpy as np

from ..core import cloth_scale, fabric_metric, fit_map, measure as tape, seam_gaps, sewing
from . import body, check_tools, fit_map as display, store


def _girth(skin, mesh, positions, section):
    point = section["point"]
    normal = section["normal"]
    seed = section.get("seed", point)
    try:
        result = tape.garment_girth(skin.positions, skin.triangles, positions, mesh.triangles,
                                    point, normal, seed, join_tolerance=.005 * cloth_scale.mesh_unit(mesh))
    except tape.MeasureError as error:
        return dict(section=section, complete=False, ease_m=None, message=str(error))
    return dict(section=section, complete=result.complete, body_m=result.body.tape_length,
                garment_m=result.length, ease_m=result.ease)


def measure(context, root, sections):
    garment = store.load(root)
    mesh, xyz = check_tools._check_shape(root, garment)
    target = context.scene.designblender.body
    if target is None:
        raise ValueError("Choose a collision body to measure clearance")
    xyz, collision, _ = check_tools.check_surfaces(context, root, xyz, context.scene.frame_current_final)
    distances, signed, _ = display.Distance([collision]).run(xyz)
    skin = body.read(context, target, require_closed=False)
    metric = fabric_metric.rest_metric(garment, mesh)
    stretch = fit_map.Stretch(metric, mesh.triangles, mesh.triangle_piece)
    extension = stretch.measure(xyz)
    pieces = []
    for i, pid in enumerate(mesh.pieces):
        own = mesh.vertex_piece == i
        values = extension[own[stretch.vertices]]
        pieces.append(dict(id=pid, name=garment.piece(pid).name, signed=signed[own].all(),
                           clearance_min_mm=distances[own].min(),
                           clearance_p05_mm=np.percentile(distances[own], 5),
                           stretch_p95_percent=np.percentile(values, 95)))
    chains = sewing.sewn_runs(garment, mesh)
    layers = np.array([garment.piece(pid).layer for pid in mesh.pieces])[mesh.vertex_piece]
    gaps = seam_gaps.SeamGaps(chains, mesh.triangles, layers)
    measured = gaps.measure(xyz)
    if sections is None:
        # A section through the cloth, along the garment's local axis.
        # Around Body rotates this axis with the measured limb.
        sections = [dict(point=xyz.mean(0), normal=np.array(root.matrix_world)[:3, 2])]
    return dict(pieces=pieces, widest_seam_gap_mm=1000 * measured.widest,
                widest_seam=gaps.seams[np.argmax(measured.maxima)] if measured.widest else None,
                girths=[_girth(skin, mesh, xyz, section) for section in sections])
