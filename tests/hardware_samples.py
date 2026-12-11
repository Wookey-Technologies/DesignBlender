# SPDX-License-Identifier: Apache-2.0
"""Weighted chiffon on a body, including a second contacting cloth layer."""
import numpy as np

from designblender import solver
from designblender.core import document, fabrics, hardware, meshing
from samples import add_rectangle


def scene(spacing, grams, layered=True):
    from designblender.blender.delaunay import cdt
    from blender.test_solver import ellipsoid
    g = document.new_garment('Weighted chiffon')
    g.particle_distance = spacing
    fabrics.apply_preset(g, g.default_fabric, 'Chiffon')
    p = add_rectangle(g, 'Lower cloth', .16, .24)
    if layered:
        p = add_rectangle(g, 'Upper cloth', .16, .24)
        p.layer = 1
    item = hardware.add(g, p.id, g.new_id('mesh'), (.08, .12), 'Buckle', weight=grams)
    mesh = meshing.build(g, cdt)
    positions = np.column_stack((mesh.rest, 1.12+.018*mesh.vertex_piece))
    footprint = np.array([[-.04,-.04],[.04,-.04],[.04,.04],[-.04,.04]])+item.position
    data, warnings = solver.cloth_input(g, mesh, positions, hardware_footprints={item.id: footprint})
    body = ellipsoid((.12, .17, .15), (.08, .12, .85), around=24, up=16)
    return g, mesh, data, body, warnings


def measure(spacing, grams, animated, steps=240):
    from measure_held_bands import body_distances
    from tangles import crossings
    g, mesh, data, initial, warnings = scene(spacing, grams)
    backend = solver.backend()
    sim = backend.start_animation(data, [initial]) if animated else backend.start(data, [initial])
    gap, crossed, movement = np.inf, 0, 0
    body = initial
    try:
        for step in range(steps):
            before = sim.positions()
            if animated:
                phase = 2*np.pi*(step+1)/steps
                # Rigid travel and a changing body shape exercise both carries.
                scale = np.array((1+.03*np.sin(phase), 1, 1+.02*np.sin(phase)))
                xyz = (initial.positions-(.08,.12,.85))*scale+(.08+.025*np.sin(phase),.12,.85+.01*np.sin(phase))
                body = solver.Body(xyz, initial.triangles)
                count = sim.begin_frame([body], np.eye(4), 1/120)
                for i in range(count):
                    sim.animation_step((i+1)/count, 1/120/count)
            else:
                sim.step(1/120)
            now = sim.positions()
            if not np.isfinite(now).all():
                raise AssertionError('Weighted cloth has invalid positions')
            movement = max(movement, float(np.linalg.norm(now-before, axis=1).max()))
            if step % 20 == 19:
                gap = min(gap, float(body_distances(body)(now).min()))
                crossed = max(crossed, crossings(now, mesh.triangles))
        return dict(spacing_mm=spacing*1000, grams=grams, animated=animated, points=len(mesh.rest),
                    used_g=float(np.sum(data.point_masses)*1000), warnings=warnings,
                    clearance_mm=gap*1000, crossings=crossed, largest_step_mm=movement*1000,
                    limited=sim.animation_refusals() if animated else 0)
    finally:
        sim.close()
