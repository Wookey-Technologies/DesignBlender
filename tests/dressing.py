# SPDX-License-Identifier: Apache-2.0
"""Dress an avatar the way a person does: start, place, simulate, Fit, finish, export.

Uses the add-on's own operators. Simulate is an event loop that background
Blender does not run, so `simulate` feeds that operator its timer events.
"""
from dataclasses import dataclass, field
import contextlib
import io
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from designblender.blender import body, finish_rebuild, finished_mesh, shape_object, starter_tools, state, store
from designblender.blender import simulate as simulation
from designblender.core import attachments, checks, starters


@dataclass
class Result:
    messages: list = field(default_factory=list)
    steps: int = 0
    problems: dict = field(default_factory=dict)  # check name -> message
    refused: str = ""  # why it could not go on
    worn: str = ""  # empty when it is still on the body
    seconds: float = 0.
    motion: float = 0.
    fit: float = 1.


def start(context, avatar, kind, part=None):
    """Add or Around Body with a person's click and drag; keep honest refusals."""
    return _start(context, avatar, kind, part)


def _remove(root):
    for obj in (*root.children_recursive, root):
        bpy.data.objects.remove(obj, do_unlink=True)


def _start(context, avatar, kind, part):
    said = []
    report = starter_tools._placement_report
    def listen(*args, **values):
        level, message = report(*args, **values)
        if message:
            said.append(message)
        return level, message
    context.scene.designblender.garment = None
    starter_tools._placement_report = listen
    try:
        if part is None:
            _run(bpy.ops.designblender.add_starter, kind=kind)
        else:
            _run(bpy.ops.designblender.starter_around_body, 'EXEC_DEFAULT', **around(context, avatar, kind, part))
    finally:
        starter_tools._placement_report = report
    return state.root(context), said


def _run(operator, *args, **values):
    with contextlib.redirect_stdout(io.StringIO()):
        return operator(*args, **values)


def around(context, avatar, kind, part):
    """Use the interactive click and drag, including its refusal for other starters."""
    if kind not in starters.AROUND_BODY_KINDS:
        return starters.around_body_properties(kind, None)
    surface = body.read(context, avatar.object)
    tree = BVHTree.FromPolygons(surface.positions.tolist(), surface.triangles.tolist(), all_triangles=True)
    (point, normal, _, _), (end, _, _, _) = (tree.find_nearest(Vector(p)) for p in avatar.parts[part])
    scale = starter_tools._body_scale(context)
    mesh = starters.prepare_cross_section_mesh(surface.positions, surface.triangles)
    section = starters.find_cross_section(mesh, None, np.array(point), np.array(normal))
    offset = float(np.array(end - point) @ section.direction)
    sampled = starters.cross_section_at_offset(mesh, None, section, offset)
    return starters.around_body_properties(kind, section, drag_offset=offset, end_section=sampled,
                                           body_scale=scale)


def starting_placement_problems(context, avatar, root, kind, part=None):
    """Check intended coverage separately from collision and sewing checks."""
    if kind not in starters.HUMAN_GUIDE_KINDS:
        return []
    garment = store.load(root)
    if garment.guides:
        return starters.placement_problems(
            garment, kind, *starters.placement_section(kind, garment.guides),
            root_matrix=np.array(root.matrix_world))
    part = part or ("waist" if kind == "trousers" else "neck" if kind in ("cape", "poncho") else "chest")
    surface = body.read(context, avatar.object)
    tree = BVHTree.FromPolygons(surface.positions.tolist(), surface.triangles.tolist(), all_triangles=True)
    point, normal, _, _ = tree.find_nearest(Vector(avatar.parts[part][0]))
    section = starters.find_cross_section(surface.positions, surface.triangles, point, normal)
    return starters.placement_problems(garment, kind, section.center, section.direction,
                                      section.radius, root_matrix=np.array(root.matrix_world))


def coarsen(root, factor=3.2):
    """Fewer cloth points than the starter asks for, to save time."""
    garment = store.load(root)
    garment.particle_distance *= factor
    store.save(root, garment)
    shape_object.sync(root, garment, reset=[p.id for p in garment.pieces])


def hold_top(root, region="other"):
    """Attach to Body along the edge that goes on first. Gravity pulls a tube off a smooth limb."""
    garment = store.load(root)
    edges = []
    for piece in garment.pieces:
        ys = {e.id: (piece.points[e.start][1] + piece.points[e.end][1]) / 2 for e in piece.outline}
        low = min(ys.values())
        spread = max(ys.values()) - low
        edges += [k for k, y in ys.items() if y < low + .2 * spread]
    attachments.add_attachment(garment, edges, region)
    store.save(root, garment)


def simulate(context, close=150, hang=180, fit=None):
    """Close the seams without gravity, then hang and Fit. Returns a Result."""
    result = Result()
    operator = type("Simulate", (), dict(vars(simulation.DESIGNBLENDER_OT_simulate)))
    press = {k: v for k, v in vars(operator).items() if callable(v) and not k.startswith('__')}
    me = SimpleNamespace(report=lambda level, text: result.messages.append(text))
    for name, function in press.items():
        setattr(me, name, function.__get__(me))
    settings = context.scene.designblender_simulation
    settings.gravity, settings.stop_when_settled = False, False
    initial = drape(state.root(context))[2]
    began = time.perf_counter()
    try:
        me._start(context)
    except (simulation.solver.SolverError, simulation.MeshError, simulation.PlacementError, body.BodyError) as error:
        result.refused = str(error)
        return result
    simulation._operator = me
    timer = SimpleNamespace(type='TIMER', value='NOTHING', ctrl=False, oskey=False)
    runner, hung = me.runner, None
    try:
        while True:
            ended = me.modal(context, timer)
            if 'FINISHED' in ended or 'CANCELLED' in ended:
                break
            if hung is None and (runner.steps >= close or me.sewing.gaps is not None and runner.steps > 60 and runner.state == 'settled'):
                settings.gravity, hung = True, runner.steps
                if fit:
                    context.window_manager.designblender_fit = fit * 100
            if hung is not None and runner.steps >= hung + hang:
                result.fit = runner.shown_scale
                runner.stop(wait=False)
            time.sleep(1 / 30)
    finally:
        if simulation._runner is runner:
            runner.stop(wait=True)
            me._finish(context, "Stopped trial")
    result.steps, result.seconds = runner.steps, time.perf_counter() - began
    result.messages.extend(me.sewing.stall_text())
    if simulation._message.startswith('Failed'):
        result.refused = simulation._message
    final = drape(state.root(context))[2]
    result.motion = float(np.linalg.norm(final - initial, axis=1).max())
    return result


def drape(root):
    garment = store.load(root)
    mesh, positions, left_out = shape_object.starting_shape(root, garment)
    return garment, mesh, positions


def inspect(context, root, result, ring=None):
    """Add what Check Garment finds and whether the garment is still worn.

    `ring` is the (center, axis) of a body part the cloth should go around.
    """
    garment, mesh, positions = drape(root)
    surface = body.read(context, context.scene.designblender.body)
    for finding in checks.run_all(garment, mesh, positions, surface.positions, surface.triangles):
        if finding.count and not finding.skipped and finding.kind != 'seam_length':
            result.problems[finding.kind] = finding.message
    result.worn = fallen(surface, positions, mesh.triangles)
    if not result.worn and ring is not None and not surrounds(positions, mesh.triangles, *ring):
        result.worn = "not around the body part"
    return result


def fallen(surface, positions, triangles):
    low, high = surface.positions.min(0), surface.positions.max(0)
    size = (high - low).max()
    if positions[:, 2].mean() < low[2] or (np.abs(positions.mean(0) - (low + high) / 2) > (high - low) / 2 + .15 * size).any():
        return "fell off"
    tree = BVHTree.FromPolygons(surface.positions.tolist(), surface.triangles.tolist(), all_triangles=True)
    near = np.array([tree.find_nearest(Vector(p))[3] for p in positions[::7]])
    if near.min() > .02 * size:
        return "touches nothing"
    return ""


def surrounds(positions, triangles, center, axis, widest=100.):
    """Cloth is on every side of a line through the body part, with no gap wider than `widest` degrees."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    first = np.cross(axis, [0, 0, 1] if abs(axis[2]) < .9 else [1, 0, 0])
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    points = np.concatenate([positions, positions[triangles].mean(1)]) - center
    angle = np.sort(np.arctan2(points @ second, points @ first))
    return np.degrees(np.diff(np.r_[angle, angle[0] + 2 * np.pi]).max()) < widest


def finish(context, root):
    """Create Finished Mesh. Returns what is wrong, or an empty text."""
    try:
        _run(bpy.ops.designblender.create_finished_mesh)
    except RuntimeError as error:
        return str(error).strip()
    return buried(context, finished_mesh.find(root))


def buried(context, obj):
    context.view_layer.update()
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        points = np.array([obj.matrix_world @ v.co for v in mesh.vertices])
        mesh.calc_loop_triangles()
        triangles = np.array([t.vertices[:] for t in mesh.loop_triangles])
    finally:
        evaluated.to_mesh_clear()
    surface = body.read(context, context.scene.designblender.body)
    inside = checks.check_body_penetration(surface.positions, surface.triangles, points)
    crossing = checks.check_surface_crossings(points, triangles, surface.positions, surface.triangles)
    return "; ".join(f.message for f in (inside, crossing) if f.count)


def rebuild(context, root, target):
    """Make the finish again for another body, with the button the panel offers."""
    context.scene.designblender.body = target
    refit = simulate(context, close=30, hang=90)
    if refit.refused:
        return "Refit for the new body: " + refit.refused
    if not finish_rebuild.needed(root, target):
        return finish(context, root)
    try:
        _run(bpy.ops.designblender.rebuild_for_body, 'EXEC_DEFAULT')
    except RuntimeError as error:
        return str(error).strip()
    return buried(context, finished_mesh.find(root))


def export(context, root, format):
    from designblender.blender import sansar_export
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "garment.glb"
        try:
            _with_quiet(sansar_export.export, context, root, str(path), format=format)
        except sansar_export.ExportError as error:
            return str(error)
        return "" if path.stat().st_size > 1000 else "empty file"


def _with_quiet(call, *args, **values):
    with contextlib.redirect_stdout(io.StringIO()):
        return call(*args, **values)
