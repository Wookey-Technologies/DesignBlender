# SPDX-License-Identifier: Apache-2.0
"""One garment's display and saved drape within a simulation."""

from dataclasses import replace
import hashlib
from types import SimpleNamespace

import bpy
import numpy as np

from .. import solver
from ..core import colorways, layers, retarget, sewing, starter_shirt, steam
from ..core.meshing import SeamChain
from ..solver.sewing import cloth_ticks
from . import cloth_drag, drape_record, finish_checks, fit, fit_map, hardware_mesh, hold_record, seam_view, shape_object, start_clearance, store, tack_body

_WORN_OVER = "designblender_worn_over"


def obstacle(root):
    obj = shape_object.find(root)
    shape_object.check_transform(root)
    shape_object.check_transform(obj)
    shape = shape_object.read(obj)
    garment = store.load(root)
    pieces = [garment.piece(p) for p in shape.pieces]
    fabrics = garment.fabrics
    assigned = [next(i for i, f in enumerate(fabrics) if f.id == (p.fabric or garment.default_fabric)) for p in pieces]
    owners = shape.vertex_piece[shape.triangles[:, 0]]
    rest, unit = solver.flat_layout(shape)
    chains = [SeamChain(c['seam'], np.array(c['a'], int), np.array(c['b'], int),
                        np.array(c['fractions']) if c.get('fractions') is not None else None, c.get('gap', 0))
              for c in (shape.topology or {}).get('chains', [])]
    chains = sewing.sewn_runs(garment, SimpleNamespace(chains=chains))
    solver.check_sewing(garment, shape, chains)
    # Locked surface stitches cannot close at a different garment's thickness.
    chains = [c for c in chains if not c.gap]
    sewn = [(c.a, c.b) for c in chains]
    levels = layers.contact_layers(garment, pieces)
    data = solver.ClothInput(shape.positions, rest, shape.triangles, shape.rest[shape.triangles],
        np.ones(len(rest), bool),
        sewn, fabrics, np.asarray(assigned)[owners],
        layers=[levels[i] for i in owners], seam_info=solver.seam_information(garment, chains),
        _pattern_unit=unit)
    return SimpleNamespace(root=root.name, root_uid=root.session_uid, shape=obj.name,
        mesh=obj.data.session_uid, count=len(rest), saved=root[store.PROPERTY], data=data,
        garment=garment, mesh_data=shape, chains=chains,
        root_matrix=shape_object.world_matrix(root), shape_matrix=shape_object.world_matrix(obj))


def obstacle_changed(run, scene):
    return changed(run, scene) is not None


def inputs(run, root, context, *, for_drape=False):
    """Read a moving member without writing to its Blender objects."""
    run.size = shape_object.size_factor(root)
    if root.mode != "OBJECT" or any(child.mode != "OBJECT" for child in root.children):
        raise solver.SolverError("Leave Edit Mode before applying the garment size")
    run.garment = store.load(root)
    run.spacing_scale = context.scene.designblender_simulation.spacing / 100 if for_drape else None
    run.tack_places, run.tacks_moved, lost = tack_body.resolve(context, root, run.garment, context.scene.designblender.body)
    # Simulate applies pending sizes later, once it has checked the outfit.
    return _cloth(run, root, 1. if for_drape else run.size, for_drape=for_drape), lost


def _cloth(run, root, size, *, for_drape):
    run.mesh_data, run.positions, run.left_out = shape_object.starting_shape(
        root, run.garment, size=size, spacing_scale=run.spacing_scale)
    if not run.mesh_data.pieces:
        raise solver.SolverError(f'{root.name}: Place at least one piece in 3D first')
    matrix = np.array(shape_object.world_matrix(root))
    matrix[:3, :3] /= size
    obj = shape_object.find(root)
    run.draped = drape_record.placement(obj)
    if for_drape and not run.draped and not shape_object.manual_frames(root):
        run.positions = starter_shirt.starting_sleeves(run.garment, run.mesh_data, run.positions)
    run.data, warnings = solver.cloth_input(run.garment, run.mesh_data, run.positions, matrix,
        hardware_footprints=hardware_mesh.footprints(root, run.garment), body_points=run.tack_places,
        draped=run.draped)
    if for_drape and run.mesh_data.spacing_scale != run.spacing_scale:
        reason = 'preserve frozen cloth' if run.data.locked.any() else 'avoid crossing a fold'
        warnings.append(f'Kept {run.mesh_data.spacing_scale:.0%} particle spacing to {reason}. '
                        'The other quality settings still apply.')
    return warnings


def apply_inputs(run, root):
    if run.size != 1:
        shape_object.apply_size(root)
    tack_body.keep(root, run.tack_places, run.tacks_moved)
    if run.size != 1 or run.tacks_moved:
        run.garment = store.load(root)


def prepare(run, root, bodies, settings):
    warnings, lost = inputs(run, root, bpy.context, for_drape=True)
    run.input_warning_count = len(warnings)
    run.hold_key = None
    run.simulated_body = bodies[0] if bodies else None
    if not bodies:
        owners = run.garment.edge_owners()
        marked = any(a.enabled and any(owners[s.edge][0].id in run.mesh_data.pieces for s in a.spans)
                     for a in run.garment.attachments)
        if marked:
            warnings.append('No body is selected. The garment will simulate without holding its marked bands.')
        elif settings.gravity and not settings.floor and not run.data.pins:
            raise solver.SolverError('Choose a body, turn on the floor, or turn off gravity')
        if any(p.body for p in run.data.pins):
            warnings.append('No body is selected. Body pins will stay in place for this drape.')
    warnings.extend(lost)
    if run.left_out:
        warnings.append('Left out because they are not placed: ' + ', '.join(p.name for p in run.left_out))
    run.warnings = warnings
    run.root, run.saved = root.name, root[store.PROPERTY]
    run.pins_changed = False
    run.root_uid = root.session_uid
    run.root_matrix = shape_object.world_matrix(root)
    run.frozen = bool(run.data.locked.any())


def resize(run):
    """Rebuild the cloth and hardware on a sized copy before combining."""
    root = bpy.data.objects[run.root]
    if run.size != 1:
        run.warnings[:run.input_warning_count] = _cloth(run, root, run.size, for_drape=True)
    if run.simulated_body is not None and run.data.holds:
        run.hold_key = hold_record.resume(shape_object.find(root), root[store.PROPERTY], run.garment,
                                          run.mesh_data, run.simulated_body, run.data)


def _contact_surfaces(run, positions, *, shown=False):
    """The sewn surface, then the garments it covered, inside first."""
    yield run.data, positions
    for name, data, still in run.entries:
        if name == run.root:
            break
        if still:
            yield data, data.positions
        else:
            member = next(m for m in run.members if m.root == name)
            yield data, member.drag.positions if shown else member.positions


def _surface_key(data):
    digest = hashlib.sha256(data.triangles.tobytes())
    if len(set(data.layers)) > 1:
        digest.update(np.asarray(data.layers, dtype=int).tobytes())
    return digest.hexdigest()


def _resume_layers(run):
    # Opening a fresh gap under an already sewn pocket can turn a fold
    # through itself. Keep contact only if the whole fit is unchanged.
    first = run.triangle_region.start
    if not first or not run.draped or not run.data.surface_names or not run.data.layers:
        return
    if any(m.data.layers and m.triangle_region.start < first for m in run.members):
        return  # Another moving garment needs its own piece order.
    obj = shape_object.find(bpy.data.objects[run.root])
    if _WORN_OVER not in obj.data:
        return
    saved = iter(obj.data[_WORN_OVER])
    before, now = [], []
    for data, points in _contact_surfaces(run, run.positions):
        key = _surface_key(data)
        # A garment below may now be hidden or ignored.
        match = next((item for item in saved if item["key"] == key), None)
        if match is None or len(match["points"]) != points.size:
            return
        before.append(np.asarray(match["points"]).reshape(-1, 3))
        now.append(points)
    # Grade Pattern may have moved and scaled the entire outfit together.
    if retarget.similarity(np.concatenate(before), np.concatenate(now)) is None:
        return
    # The support now meets the cloth underneath by ordinary contact.
    # Keep the sewn-on pieces above it and leave each lock as chosen.
    levels = run.combined.layers
    levels[:first] = [min(levels[run.triangle_region])] * first
    run.resumed_layers = True


def _prepare_start(run, bodies):
    run.resumed_layers = False
    if len(run.entries) > 1:
        _resume_layers(run)
    run.blocked_join = start_clearance.prepare(run.entries, bodies, run.combined)
    if not bodies:
        return
    # Check the positions going to the solver, including sewing offsets.
    surfaces = {}
    for member in run.members:
        warning = finish_checks.placement_warning(member.garment, member.mesh_data, member.data.positions,
                                                  member.simulated_body, surfaces=surfaces)
        if warning:
            member.warnings.append(warning)
            run.report({'WARNING'}, f'{member.root}: {warning}' if len(run.entries) > 1 else warning)


def begin(run, bodies):
    if hasattr(run, 'entries'):
        # The primary run now has every resized member and Keep Still surface.
        seam_view.watch_run(run, bpy.context.scene.designblender.body)
        _prepare_start(run, bodies)
        if len(run.entries) > 1:
            # Each garment may have a seam-1. Keep the unique solver key but
            # show the ID the pattern maker can find on that garment.
            run.seam_owners = {}
            for i, info in enumerate(run.combined.seam_info):
                index, _, authored = info.id.partition('/')
                shown = replace(info, display_id=authored)
                run.combined.seam_info[i] = shown
                run.seam_owners[shown.stop_prefix] = run.entries[int(index)][0]
    root = bpy.data.objects[run.root]
    apply_inputs(run, root)
    run.saved = root[store.PROPERTY]
    run.root_matrix = shape_object.world_matrix(root)
    # Keep the visible drape and its body and hold records together until
    # the worker publishes a pose. A save, Stop or refusal can come first.
    obj = shape_object.find(root)
    run.pending = obj is not None and (run.draped or shape_object.mesh_spacing(obj) != run.mesh_data.spacing_scale)
    if not run.pending:
        obj = shape_object.show(root, run.mesh_data, run.positions)
    run.shape, run.mesh, run.count = obj.name, obj.data.session_uid, len(obj.data.vertices)
    run.shape_matrix = shape_object.world_matrix(obj)
    run.sewing = seam_view.Display(root, obj, run.garment, run.mesh_data, run.positions)
    run.fit_display = fit_map.Display(root, obj, run.data, run.mesh_data, run.positions, bodies)
    if run.pending:
        run.sewing.mesh_uid = None
        run.fit_display.awaiting_pose = True
    run.steam_start = 1 - steam.triangle_values(run.garment, run.mesh_data) / 100
    run.steam_metric = run.data.metric.copy()


def changed(run, scene):
    root, obj = bpy.data.objects.get(run.root), bpy.data.objects.get(run.shape)
    if (root is None or root.name not in scene.objects or root.session_uid != run.root_uid
            or not store.same_cloth(run.saved, root.get(store.PROPERTY)) or shape_object.world_matrix(root) != run.root_matrix
            or obj is None or obj != shape_object.find(root) or obj.data.session_uid != run.mesh
            or len(obj.data.vertices) != run.count or shape_object.world_matrix(obj) != run.shape_matrix):
        return 'garment'
    return None if obj.mode == 'OBJECT' else 'mode'


class Hand:
    """Translate a local cloth grab to the shared solver's point numbers."""
    def __init__(self, runner, offset):
        self.runner, self.offset = runner, offset

    def grab(self, vertices, targets):
        self.runner.grab(vertices + self.offset, targets)

    def release(self):
        self.runner.release()


def attach(run, runner, region):
    run.runner = runner
    run.region = region
    run.drag = cloth_drag.Drag(runner if region.start == 0 else Hand(runner, region.start),
                               run.mesh_data, run.data.locked, run.positions)


def show(run, positions, runner):
    obj = bpy.data.objects[run.shape]
    if run.pending:
        shape_object.show(obj.parent, run.mesh_data, positions)
        run.mesh = run.sewing.mesh_uid = obj.data.session_uid
        run.count = len(positions)
        run.pending = False
    else:
        shape_object.move(obj, positions)
    run.drag.positions = positions
    if runner.shown_steam is not None:
        run.data.metric = run.steam_metric * runner.shown_steam[run.triangle_region, None, None]
        run.fit_display.measure = run.fit_display.key = None
        run.fit_display.revision += 1
        run.fit_display.steaming = True
    run.fit_display.update(obj, positions, runner.shown_scale)
    ticks = cloth_ticks(runner.shown_steps / runner.substeps)
    run.sewing.update(obj, positions, ticks, runner.shown_revision,
                       runner.shown_busy or runner.shown_revision != runner.revision)


def keep(run, root, obj, factor, settled):
    """Store new pins, the reached Fit size and the body beside the shown drape.

    Returns whether the garment is still the one this run started with.
    """
    unchanged = store.same_cloth(run.saved, root[store.PROPERTY])
    if unchanged and run.pins_changed:
        colorways.copy_looks(run.garment, store.load(root))
        store.save(root, run.garment)
    if getattr(run, 'pending', False) and factor == 1:
        return unchanged
    shape = shape_object.read(obj)
    positions = shape.positions
    garment, mesh = run.garment, run.mesh_data
    if factor != 1:
        obj, garment, mesh = fit.keep(root, factor)
    # The saved pattern can include new artwork even without a pin or Fit edit.
    run.hold_key = None
    if unchanged and run.simulated_body is not None and run.data.holds:
        run.hold_key = hold_record.key(garment, mesh, run.simulated_body)
    # A pose supplied directly has no live runner.
    runner = getattr(run, 'runner', None)
    if runner is None or runner.shown_steps:
        drape_record.write(obj.data, run.simulated_body, positions, settled)
        if _WORN_OVER in obj.data:
            del obj.data[_WORN_OVER]
        if settled and unchanged and run.simulated_body is not None:
            if factor != 1:
                shape = shape_object.read(obj)
            obj.data[drape_record.CLOTH_KEY] = drape_record.cloth_key(root[store.PROPERTY], shape)
        # Once the layers have settled, Stop must let the next run continue
        # at the displayed pose, even if this run stopped early.
        if (unchanged and hasattr(run, 'entries') and run.triangle_region.start
                and run.data.surface_names and run.data.layers
                and (run.resumed_layers or (settled and len(run.members) == 1))):
            obj.data[_WORN_OVER] = [
                dict(key=_surface_key(data), points=points.ravel().tolist())
                for data, points in _contact_surfaces(run, shape.positions, shown=True)]
    hold_record.write(obj.data, run.hold_key, run.data, positions)
    return unchanged


def before_save(run, saved):
    """What `after_save` puts back, so that the run can go on."""
    root, obj = bpy.data.objects[run.root], bpy.data.objects[run.shape]
    return root[store.PROPERTY], shape_object.size_state(obj), saved, run.hold_key


def after_save(run, state):
    text, size, run.saved, run.hold_key = state
    root, obj = bpy.data.objects[run.root], bpy.data.objects[run.shape]
    shape_object.restore_size(obj, size)
    if not run.pending:
        drape_record.clear(obj.data)
        hold_record.clear(obj.data)
    if root[store.PROPERTY] != text:
        store.restore(root, text)


def finish(run, context, factor, settled):
    if hasattr(run, 'seam_owners') and run.runner.error:
        # Check Current Cloth and the recovery controls follow the failed seam.
        from . import simulate
        for prefix, name in run.seam_owners.items():
            if run.runner.error.startswith(prefix):
                owner = bpy.data.objects[name]
                context.scene.designblender.garment = owner
                simulate._message_owner = context.scene.session_uid, owner.session_uid
                break
    root = bpy.data.objects.get(run.root)
    obj = bpy.data.objects.get(run.shape)
    if (root is None or not store.is_root(root)
            or root.session_uid != run.root_uid
            or (not store.same_cloth(run.saved, root[store.PROPERTY]) and factor == 1)
            or obj is None or obj.type != 'MESH' or obj != shape_object.find(root)
            or (obj.mode != 'OBJECT' and not (factor != 1 and obj.mode == 'EDIT'))
            or obj.data.session_uid != run.mesh or len(obj.data.vertices) != run.count):
        return False
    mode = obj.mode
    if mode == 'EDIT':
        with context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.mode_set(mode='OBJECT')
    unchanged = keep(run, root, obj, factor, settled)
    if mode == 'EDIT':
        with context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.mode_set(mode='EDIT')
    if not run.pending and unchanged and mode == 'OBJECT' and abs(obj.matrix_world.determinant()) > 1e-12:
        run.sewing.freeze(root, obj)
        run.fit_display.freeze(root, obj)
        return True
    return False
