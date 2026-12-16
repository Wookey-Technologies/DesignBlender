# SPDX-License-Identifier: Apache-2.0
"""The Simulate button, its settings and the panel in the 3D view."""

import time
from types import SimpleNamespace

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup

from .. import solver
from ..core.document import DocumentError
from ..core.meshing import MeshError
from ..core.placement import PlacementError
from ..solver.runner import Runner
from ..solver import outfit as cloth_scene
from . import body, drape_run, fit_map, outfit, seam_view, shape_object, state, store, wind

_GRAVITY = -9.81
_runner = None  # the running simulation
_operator = None
_timer = None  # wakes its operator
_message = ""  # how the last one ended
_message_owner = None  # scene and garment session IDs of that run
_before_saving = []  # what the running garments get back once the file is written
_keymaps = []
_draw_handler = None


def running():
    return _runner is not None


def summary(context):
    """The last run's explanation, only for the garment it describes."""
    root = state.root(context)
    if root is not None and _message_owner == (context.scene.session_uid, root.session_uid):
        return _message
    return ""


def participates(root):
    return _operator is not None and any(member.root == root.name for member in _operator.members)


def member(root):
    return next((m for m in _operator.members if m.root == root.name), None) if _operator and root else None


def _finishing(settings):
    return settings.stop_when_settled and (_runner.hanging or _runner.state == "settled")


def _fabric_edit(run, context):
    """Accept a fabric change only if the same cloth is still on screen."""
    from ..core import colorways, document
    edits = []
    for item in run.members:
        root = bpy.data.objects.get(item.root)
        if root is None or not store.is_root(root):
            return False
        if item.saved == root[store.PROPERTY]:
            continue
        old, new = document.loads(item.saved), store.load(root)
        old.fabrics, old.default_fabric = new.fabrics, new.default_fabric
        for a, b in zip(old.pieces, new.pieces):
            a.fabric = b.fabric
        if colorways.physical_key(old) != colorways.physical_key(new):
            return False
        edits.append((item, root, item.saved, new))
    if not edits:
        return False
    for item, root, _, _ in edits:
        item.saved = root[store.PROPERTY]
    if run._changed(context):
        for item, _, saved, _ in edits:
            item.saved = saved
        return False
    for item, _, _, new in edits:
        # keep() merges live pins, including their records in every size.
        if not item.pins_changed:
            item.garment = new
    return True


def _restart(run, context):
    """Rebuild masses and contacts without baking Fit into the pattern."""
    global _message
    _runner.stop()
    reached, target = _runner.shown_scale, _runner.fit_target
    size, steam_changed = run.size, run.steam_changed
    roots = [bpy.data.objects[item.root] for item in run.members]
    try:
        for item, root in zip(run.members, roots):
            drape_run.keep(item, root, bpy.data.objects[item.shape], 1., False)
        run._start(context, fit=(reached, target))
    except (solver.SolverError, MeshError, PlacementError, body.BodyError, DocumentError) as error:
        run.members = []
        _stop()
        if reached != 1:
            from . import fit
            for root in roots:
                fit.keep(root, reached)
        _message = str(error)
        run.report({"ERROR"}, _message)
        return {"FINISHED"}
    run.size, run.steam_changed = size, steam_changed
    return {"PASS_THROUGH"}


def _stop():
    """End the simulation at once. The 3D shape stays as last shown."""
    global _runner, _operator, _timer
    if _operator is not None:
        for member in _operator.members:
            member.drag.release()
    if _runner is not None:
        _runner.stop()
        _runner = None
    _operator = None
    if _timer is not None:
        bpy.context.window_manager.event_timer_remove(_timer)
        _timer = None


# Spacing as a percentage of the garment default, steps per second of cloth
# time, passes per step and rest motion as a percentage of the largest piece.
_PREVIEW = (110, 110, 3, .25)
_NORMAL = (100, 120, 4, .15)
_FINAL = (90, 150, 5, .12)
_PRESETS = (_PREVIEW, _NORMAL, _FINAL)
_CHOICES = [("PREVIEW", "Preview", "Try the fit quickly with fewer cloth points and passes"),
            ("NORMAL", "Normal", "Use the garment's own spacing and standard solver settings"),
            ("FINAL", "Final", "Use finer cloth and let smaller folds settle"),
            ("CUSTOM", "Custom", "Using the individual settings in Advanced")]


def _quality(settings):
    values = settings.spacing, settings.substeps, settings.iterations, round(settings.settle, 3)
    return _PRESETS.index(values) if values in _PRESETS else len(_PRESETS)


def _set_quality(settings, index):
    if index < len(_PRESETS):
        settings.spacing, settings.substeps, settings.iterations, settings.settle = _PRESETS[index]


def _quality_choices(settings, context):
    # Custom describes an edit. It has no values of its own to apply.
    return _CHOICES if _quality(settings) == len(_PRESETS) else _CHOICES[:-1]


class SimulationSettings(PropertyGroup):
    quality: EnumProperty(
        name="Quality", items=_quality_choices, get=_quality, set=_set_quality, default=1, options=set())
    spacing: IntProperty(
        name="Particle Spacing", subtype="PERCENTAGE", default=_NORMAL[0], min=25, max=400, options=set(),
        description="Percentage of each garment's Particle Distance. Piece overrides keep their spacing")
    substeps: IntProperty(
        name="Substeps per Second", default=_NORMAL[1], min=60, max=240, options=set(),
        description="Simulation steps per second of cloth motion. More steps resolve faster movement")
    iterations: IntProperty(
        name="Contact Iterations", default=_NORMAL[2], min=1, max=16, options=set(),
        description="Passes over fabric and contacts in each ordinary step")
    settle: FloatProperty(
        name="Settle Motion", subtype="PERCENTAGE", default=_NORMAL[3], min=.01, max=1.,
        step=1, precision=3, options=set(),
        description="Motion allowed over half a second as a percentage of the largest piece's diagonal")
    start_frame: IntProperty(name='Start Frame', default=1)
    end_frame: IntProperty(name='End Frame', default=250)
    gravity: BoolProperty(
        name="Gravity", default=True,
        description="Let the cloth hang after the seams close. Can be changed during a simulation")
    floor: BoolProperty(
        name="Floor", default=False,
        description="Stop the cloth at height 0. Takes effect at the next start")
    wind: BoolProperty(
        name="Wind", default=False,
        description="After sewing, blow on the cloth along the arrows of visible Wind force fields. "
                    "Can be changed during a simulation")
    stop_when_settled: BoolProperty(
        name="Stop When Settled", default=True,
        description="Stop once the seams are closed and the cloth has come to rest")


class _StepLimit:
    """Stop at a step boundary, even when the worker outruns polling.

    Let Runner test for rest and finish its final pass on the last allowed
    step. Refuse only the next step, through the backend's normal stop path.
    """
    MESSAGE = 'Reached the simulation step limit'

    def __init__(self, backend, steps, substeps):
        self.backend, self.max_steps, self.substeps = backend, steps, substeps
        self.steps = 0
        self.joined = None

    def start(self, data, *args):
        self.before = self.sample = data.positions
        self.simulation = self.backend.start(data, *args)
        return self

    def __getattr__(self, name):
        return getattr(self.simulation, name)

    def step(self, dt):
        if self.steps == self.max_steps:
            raise solver.SolverError(self.MESSAGE)
        self.simulation.step(dt)
        self.steps += 1

    def positions(self):
        # Keep a pose one to two cloth seconds back. Polling can miss many
        # steps, and the starting gap alone can hide a seam that stopped.
        positions = self.simulation.positions()
        if self.steps and self.steps % self.substeps == 0:
            self.before, self.sample = self.sample, positions
        return positions

    def sewn(self):
        self.joined = self.simulation.sewn()
        return self.joined


class Run:
    """One Simulate action, advanced by a timer or a blocking caller."""

    def report(self, level, message):
        if not hasattr(self, "messages"):
            self.messages, self.notices = [], []
        (self.messages if "ERROR" in level else self.notices).append(message)

    def _start(self, context, fit=(1., 1.), *, max_steps=None):
        global _runner
        settings = context.scene.designblender_simulation
        if abs(context.scene.unit_settings.scale_length - 1) > 1e-6:
            raise solver.SolverError("Set Scene Properties > Units > Unit Scale to 1.0")
        backend = solver.backend()
        target = context.scene.designblender.body
        bodies = [] if target is None else [body.read(
            context, target, report=lambda message: self.report({"INFO"}, message))]

        root = state.root(context)
        shape_object.size_factor(root)
        obj = shape_object.find(root)
        if obj is not None:
            shape_object.check_transform(obj)
        rows = outfit.choices(context.scene, root)
        multiple = sum(mode != 'IGNORE' for _, mode in rows) > 1
        self.members, entries, self.obstacles = [], [], []
        for other, mode in rows:
            if mode == 'IGNORE':
                continue
            if mode == 'STILL':
                obstacle = drape_run.obstacle(other)
                self.obstacles.append(obstacle)
                entries.append((other.name, obstacle.data, True))
                continue
            member = self if other == root else SimpleNamespace()
            drape_run.prepare(member, other, bodies, settings)
            self.members.append(member)
            entries.append((other.name, member.data, False))
        for member in self.members:
            drape_run.resize(member)
            for warning in member.warnings:
                self.report({'WARNING'}, f'{member.root}: {warning}' if multiple else warning)
        entries = [(name, next((m.data for m in self.members if m.root == name), data), still)
                   for name, data, still in entries]
        face = 0
        for name, data, still in entries:
            moving = next((m for m in self.members if m.root == name), None)
            if moving is not None:
                moving.triangle_region = slice(face, face + len(data.triangles))
            face += len(data.triangles)
        self.steam_scales = np.ones(face)
        self.steam_changed = False
        combined, ranges = cloth_scene.combine(entries)
        self.entries, self.bodies = entries, bodies
        outfit.remember(root, rows)
        self.combined = combined
        self.scene = context.scene.name
        self.body = target and (target.name, target.matrix_world.copy())
        self.gravity = settings.gravity
        self.winds = wind.read(context)
        self.settled = False
        seam_view.clear()
        fit_map.clear()
        for member in self.members:
            drape_run.begin(member, bodies)
            member.region = ranges[next(i for i, entry in enumerate(entries) if entry[0] == member.root)]
            member.fit_display.update(bpy.data.objects[member.shape], member.positions, fit[0])
        seam_view._display, fit_map._display = self.sewing, self.fit_display
        seam_view._others = {m.root: m.sewing for m in self.members if m is not self}
        fit_map._others = {m.root: m.fit_display for m in self.members if m is not self}
        fit_map.watch(context)
        if len(entries) > 1:
            backend = cloth_scene.Backend(backend, [name for name, _, _ in entries])
        if max_steps is not None:
            self.limit = backend = _StepLimit(backend, max_steps, settings.substeps)
        self.runner = _runner = Runner(backend, combined, bodies, _GRAVITY if settings.gravity else 0.0,
                                       0.0 if settings.floor else None, winds=self.winds,
                                       stop_when_settled=settings.stop_when_settled, fit=fit,
                                       substeps=settings.substeps, iterations=settings.iterations,
                                       still=round(settings.settle, 3) / 100, stored=drape_run.storage(self.members))
        for member in self.members:
            drape_run.attach(member, self.runner)

    def _changed(self, context):
        """What changed so that the simulation no longer fits, or None."""
        if context.scene.name != self.scene:
            return "scene"
        target = context.scene.designblender.body
        if target is not None and target.name not in context.scene.objects:
            return "body"
        if self.body != (target and (target.name, target.matrix_world)):
            return "body"
        root = state.root(context)
        if root is None or root.name != self.root or not store.same_cloth(self.saved, root[store.PROPERTY]):
            return "garment"
        for member in self.members:
            changed = drape_run.changed(member, context.scene)
            if changed:
                return changed
        for obstacle in self.obstacles:
            if drape_run.obstacle_changed(obstacle, context.scene):
                return 'garment'
        return None

    def advance(self, context, *, timer=False):
        """Show the latest pose and commit stopped, failed or settled runs."""
        settings = context.scene.designblender_simulation
        finishing = _finishing(settings)
        if finishing and timer:
            from . import field_edit
            # Wait for release or cancellation before comparing whole patterns.
            if any(bpy.data.objects.get(item.root) in field_edit.pending for item in self.members):
                return {"PASS_THROUGH"}
        changed = self._changed(context)
        if changed == "garment" and (finishing or _runner.stopping):
            if not _fabric_edit(self, context):
                return self._finish(context, "Stopped because the garment changed")
            if not _runner.stopping:
                return _restart(self, context)
            changed = None
        if changed:
            return self._finish(context, f"Stopped because the {changed} changed")
        _runner.set_stop_when_settled(settings.stop_when_settled)
        if settings.gravity != self.gravity:
            self.gravity = settings.gravity
            _runner.set_gravity(_GRAVITY if self.gravity else 0.0)
        winds = wind.read(context)
        if winds != self.winds:
            self.winds = winds
            _runner.set_wind(winds)
        # Read the state first: positions taken after it are never older.
        current = _runner.state
        if current == 'failed' and _runner.error == _StepLimit.MESSAGE:
            current = 'stopped'
        if current != "stopped":  # stopping keeps the shape as it was
            self.settled = current == "settled"
        positions = _runner.take_positions()
        for member in self.members:
            if member.sewing.history._revision != _runner.revision:
                member.sewing.history.reset()
        if positions is not None:
            for member in self.members:
                drape_run.show(member, positions[member.region], _runner)
        state.redraw(context)
        if current == "failed":
            error = _runner.error
            if _runner.steps and _runner.crossing is not None:
                from . import drape_report
                self.crossing_owner, self.crossing = drape_report.crossing(self, _runner.crossing)
                error = self.crossing['message']
            print(f"DesignBlender simulation failed: {error}", flush=True)
            if not _runner.steps:
                from . import check_tools
                error = check_tools.simulation_refusal(context, self, error)
                self.report({"ERROR"}, error)
                return self._finish(context, "Failed: " + error)
            # Solver face numbers don't identify faces on the saved cloth.
            if "seed crossing faces" in error:
                names = ', '.join(m.root for m in self.members)
                error = f"{names}: the solver found a crossing"
            self.report({"ERROR"}, error)
            result = self._finish(context, f"Failed: {error.rstrip('.')}. Stopped")
            from . import check_tools
            check_tools.simulation_failure(context)
            return result
        if current == "stopped":
            return self._finish(context, "Stopped")
        if current == "settled" and settings.stop_when_settled:
            message = "Settled"
            if _runner.hang_warning:
                message = _runner.hang_warning + ". Kept the first drape"
            return self._finish(context, message)
        return {"PASS_THROUGH"}

    def _finish(self, context, message):
        global _message
        steps = _runner.steps
        factor, tight = _runner.shown_scale, _runner.tight
        _stop()
        for member in self.members:
            if not drape_run.finish(member, context, factor, self.settled):
                if member is self:
                    seam_view._display = None
                    fit_map._display = None
                else:
                    seam_view._others.pop(member.root, None)
                    fit_map._others.pop(member.root, None)
                member.fit_display.close()
        _message = f"{message} after {steps} step{'s' if steps != 1 else ''}" if steps else message
        if abs(self.size - 1) > 1e-6:
            _message += f". Pattern resized to {self.size:.0%}"
        if factor != 1:
            _message += (f". The garment is tight at {factor:.0%}" if tight
                         else f". Pattern fitted to {factor:.0%}")
        state.redraw(context)
        return {"FINISHED"}


def run_to_settled(context, *, max_steps=5000, timeout_s=600):
    """Run the same worker as Simulate and commit its last complete pose.

    The timeout requests a stop. A native step already in progress must
    return before its surfaces can be released.
    """
    global _operator, _message, _message_owner
    from . import animation, drape_report
    run = Run()
    run.messages, run.notices = [], []
    settings = context.scene.designblender_simulation
    previous = settings.stop_when_settled
    result = dict(state='refused', steps=0, settled=False, error='', hang_warning='',
                  warnings=run.notices, messages=run.messages)
    if running() or animation.running():
        return dict(result, error='Stop the current simulation first')
    if context.mode != 'OBJECT' or state.root(context) is None:
        return dict(result, error='Choose a garment in Object Mode first')
    if (type(max_steps) is not int or max_steps < 1 or type(timeout_s) not in (float, int)
            or not np.isfinite(timeout_s) or timeout_s <= 0):
        return dict(result, error='Use a positive step limit and timeout')
    start = time.monotonic()
    try:
        settings.stop_when_settled = True
        try:
            run._start(context, max_steps=max_steps)
        except (solver.SolverError, MeshError, PlacementError, body.BodyError, DocumentError) as error:
            return dict(result, error=str(error))
        _operator = run
        _message = ''
        _message_owner = context.scene.session_uid, state.root(context).session_uid
        runner = run.runner
        elapsed = 0.
        while runner.state in ('starting', 'running'):
            elapsed = time.monotonic() - start
            if elapsed >= timeout_s:
                runner.stop()
                break
            time.sleep(.005)
        status, error = runner.state, runner.error
        if status == 'stopped':
            status = 'timeout'
        elif status == 'failed' and error == _StepLimit.MESSAGE:
            status = 'step_limit'
        elif status == 'failed' and not runner.steps:
            status = 'refused'
        run.advance(context)
        if run.settled:
            open_seams = sum(int(member.sewing.gaps.open.sum()) for member in run.members)
        else:
            result['problem'] = drape_report.problem(run, status, error, elapsed, timeout_s)
            open_seams = result['problem']['values']['open_seams']
            if status == 'timeout' or runner.crossing is not None:
                error = result['problem']['message']
        return dict(result, state=status, settled=run.settled, steps=runner.steps,
                    open_seams=open_seams,
                    refusal=getattr(run, "refusal", None),
                    error=error, hang_warning=runner.hang_warning)
    finally:
        if running():
            _stop()
        settings.stop_when_settled = previous


class DESIGNBLENDER_OT_simulate(Operator, Run):
    """Sew the garment and drape it on the body. Press again or Esc to stop"""

    bl_idname = "designblender.simulate"
    bl_label = "Simulate"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        from . import animation
        if animation.running():
            return False
        if running():
            return True
        if state.root(context) is None:
            cls.poll_message_set("Create or choose a garment first")
            return False
        if context.mode != "OBJECT":
            cls.poll_message_set("Switch to Object Mode first")
            return False
        return True

    def invoke(self, context, event):
        global _operator, _timer, _message, _message_owner
        if running():
            _runner.stop(wait=False)  # the modal operator sees this and finishes
            return {"CANCELLED"}
        try:
            self._start(context)
        except (solver.SolverError, MeshError, PlacementError, body.BodyError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _message = ""
        _message_owner = context.scene.session_uid, state.root(context).session_uid
        _operator = self
        _timer = context.window_manager.event_timer_add(1 / 30, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if self.runner is not _runner:  # ended by undo or loading a file
            return {"CANCELLED"}  # unlike FINISHED, adds no undo step
        undo = event.type == "Z" and (event.ctrl or event.oskey)
        if undo and event.value == 'PRESS' and self.steam_changed:
            _stop()
            return {'CANCELLED', 'PASS_THROUGH'}
        if event.value == "PRESS" and (event.type == "ESC" or undo):
            _runner.stop()
        elif event.type != "TIMER":
            return {"PASS_THROUGH"}

        return Run.advance(self, context, timer=event.type == "TIMER")

    def cancel(self, context):  # Blender closed the window or is quitting
        if self.runner is _runner:
            self._finish(context, "Stopped")
            bpy.ops.ed.undo_push(message="Simulate")


class DESIGNBLENDER_OT_grab_cloth(Operator):
    """Hold the cloth under the pointer while Simulate is running"""

    bl_idname = "designblender.grab_cloth"
    bl_label = "Hold Cloth"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return (_operator is not None and not any(m.drag.held for m in _operator.members)
                and _runner.state in {"running", "settled"})

    def invoke(self, context, event):
        tool = context.workspace.tools.from_space_view3d_mode('OBJECT', create=False)
        if tool is not None and tool.idname == 'designblender.steam_tool':
            return {'CANCELLED', 'PASS_THROUGH'}
        if not _operator._changed(context):
            result = bpy.ops.designblender.move_pin('INVOKE_DEFAULT')
            if 'CANCELLED' not in result:
                return {'FINISHED'}
            for member in _operator.members:
                if member.drag.press(context, event, bpy.data.objects[member.shape]):
                    self.runner, self.drag = _runner, member.drag
                    context.window_manager.modal_handler_add(self)
                    return {"RUNNING_MODAL"}
        return {"CANCELLED", "PASS_THROUGH"}

    def modal(self, context, event):
        if self.runner is not _runner or not self.drag.held:
            self.drag.release()
            return {"CANCELLED"}
        if event.type == 'P' and event.value == 'PRESS':
            from . import pin_tools
            pin_tools.add_drag(context, self.drag)
            self.drag.release()
            return {'FINISHED'}
        if ((event.type == "ESC" and event.value == "PRESS")
                or (event.type == "LEFTMOUSE" and event.value == "RELEASE")):
            self.drag.release()
            return {"FINISHED"}
        if (event.type == "WINDOW_DEACTIVATE"
                or (event.type == "MIDDLEMOUSE" and event.value == "PRESS")):
            self.drag.release()  # navigation takes over mouse releases
            return {"FINISHED", "PASS_THROUGH"}
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            self.drag.move(context, event)
            return {"RUNNING_MODAL"} if self.drag.held else {"FINISHED"}
        return {"PASS_THROUGH"}

    def cancel(self, context):
        self.drag.release()


class DESIGNBLENDER_OT_stop_simulation(Operator):
    """Stop Simulate from any 3D view"""

    bl_idname = "designblender.stop_simulation"
    bl_label = "Stop Simulation"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        from . import animation
        return running() or animation.running()

    def execute(self, context):
        from . import animation
        if animation.running():
            animation.stop()
        elif _runner is not None:
            _runner.stop(wait=False)
        return {"FINISHED"}


class DESIGNBLENDER_PT_simulate(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Simulation"
    bl_order = 10

    def draw(self, context):
        from . import animation
        layout = self.layout
        settings, main = context.scene.designblender_simulation, context.scene.designblender
        column = layout.column()
        column.enabled = not running() and not animation.running()
        column.prop(main, "garment")
        if state.root(context) is not None:
            column.prop(main, "body")
        if animation.running():
            animation.panel(layout, context)
            return
        column.prop(settings, "quality")
        row = layout.row()
        row.scale_y = 1.5
        row.operator(DESIGNBLENDER_OT_simulate.bl_idname,
                     text="Stop" if running() else "Simulate",
                     icon="PAUSE" if running() else "PLAY", depress=running())
        control = layout.row()
        control.enabled = running()
        control.prop(context.window_manager, "designblender_fit", text="Fit", slider=True)
        layout.prop(settings, "gravity")
        layout.prop(settings, "floor")
        seam_view.labels_prop(layout, context, settings, "stop_when_settled")
        wind.panel(layout, context)
        # Run feedback stays below the controls, including when it gains rows.
        if running():
            if _runner.hanging:
                seam_view.labels(layout, context, "Letting the fabric hang")
            elif _runner.state == "starting":
                layout.label(text="Preparing...")
            elif _runner.sewing:
                waiting = " and ".join(name for name, enabled in
                                       (("gravity", settings.gravity), ("wind", settings.wind)) if enabled)
                action = f"Sewing before {waiting}" if waiting else "Sewing"
                seam_view.labels(layout, context, f"{action}, step {_runner.steps}")
            else:
                layout.label(text=f"Draping, step {_runner.steps}")
            if _runner.steps:
                layout.label(text=f"{_runner.step_ms:.2f} ms per step")
            if abs(_operator.size - 1) > 1e-6:
                seam_view.labels(layout, context, f"Pattern resized to {_operator.size:.0%}")
            reached, requested = _runner.shown_scale, _runner.fit_target
            if abs(reached - requested) > 1e-8:
                seam_view.labels(layout, context, f"Fit: at {reached:.0%}, going to {requested:.0%}")
            if _runner.tight:
                seam_view.labels(layout, context, f"The garment is tight at {_runner.rest_scale:.0%}")
            if _operator.frozen:
                seam_view.labels(layout, context, "Frozen shapes stay fixed. Their patterns resize when you stop.")
        else:
            message = summary(context)
            if message:
                for line in message.split(". "):
                    seam_view.labels(layout, context, line)
                from . import check_tools
                check_tools.recovery_panel(layout, context)
                check_tools.jump_button(layout, context)
        seam_view.panel(layout, context)
        if running() and len(_operator.members) > 1:
            seam_view.labels(layout, context, 'Fit resizes all Simulate Too garments.')
        # Blender popups cannot contain collapsible sections.
        if context.region and context.region.type != 'UI':
            return
        header, advanced = layout.panel("designblender_quality", default_closed=True)
        header.label(text="Advanced")
        if advanced is not None:
            advanced.enabled = not running()
            for field in ("spacing", "substeps", "iterations", "settle"):
                advanced.prop(settings, field)
        root = state.root(context)
        if root is not None and any(other != root for other in store.roots(context.scene)):
            header, extra = layout.panel("designblender_other_garments", default_closed=True)
            header.label(text="Other Garments")
            if extra is not None:
                outfit.panel(extra, context)
        if not running():
            header, body = layout.panel("designblender_animation", default_closed=True)
            header.label(text="Animation")
            if body is not None:
                animation.panel(body, context)


def draw_header_action(self, context):
    from . import animation
    if state.root(context) is None and not animation.running():
        return
    busy = running() or animation.running()
    self.layout.operator('designblender.stop_simulation' if busy else 'designblender.simulate',
                         text='Stop' if busy else 'Simulate', icon='PAUSE' if busy else 'PLAY')


@persistent
def _before_replacing_data(*_):
    global _message, _message_owner
    _message_owner = None
    if running():
        _stop()
        _message = "Stopped"
    seam_view.clear()


@persistent
def _before_save(*_):
    """Write the file as Stop would leave it: one size for the pattern and the drape."""
    if _operator is None or _before_saving:  # saving animation files saves twice
        return
    scene = bpy.data.scenes[_operator.scene]
    # Save can arrive between a slider release and the next simulation timer.
    # Restore the old comparison text afterwards so the timer still restarts.
    original = [(member, member.saved) for member in _operator.members]
    if _finishing(scene.designblender_simulation) or _runner.stopping:
        _fabric_edit(_operator, bpy.context)
    for member, saved in original:
        if drape_run.changed(member, scene):  # this run is about to end
            continue
        _before_saving.append((member, drape_run.before_save(member, saved)))
        drape_run.keep(member, bpy.data.objects[member.root], bpy.data.objects[member.shape],
                       _runner.shown_scale, _operator.settled)


@persistent
def _after_save(*_):
    while _before_saving:
        drape_run.after_save(*_before_saving.pop())


@persistent
def _after_geometry(scene, depsgraph):
    seam_view.changed(scene, depsgraph)


_HANDLERS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)
_SAVED = (bpy.app.handlers.save_post, bpy.app.handlers.save_post_fail)


_CLASSES = (SimulationSettings, DESIGNBLENDER_OT_simulate, DESIGNBLENDER_OT_grab_cloth,
            DESIGNBLENDER_OT_stop_simulation, DESIGNBLENDER_PT_simulate)


def register():
    global _draw_handler
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_simulation = PointerProperty(type=SimulationSettings)
    # WindowManager controls do not insert undo steps during the modal drape.
    bpy.types.WindowManager.designblender_fit = FloatProperty(
        name="Fit", subtype="PERCENTAGE", min=30, max=150, precision=1,
        get=lambda self: 100 if _runner is None else _runner.fit_target * 100,
        set=lambda self, value: _runner.set_fit(value / 100) if _runner is not None else None,
        description="100% is the pattern size. Resize gradually while simulating; "
                    "shrinking stops where the cloth is stretched 20%. Frozen shapes stay fixed, "
                    "but their patterns resize when you stop. Simulate Too garments resize together")
    for handlers in _HANDLERS:
        handlers.append(_before_replacing_data)
    bpy.app.handlers.save_pre.append(_before_save)
    for handlers in _SAVED:
        handlers.append(_after_save)
    bpy.app.handlers.depsgraph_update_post.append(_after_geometry)
    _draw_handler = bpy.types.SpaceView3D.draw_handler_add(seam_view.draw, (), 'WINDOW', 'POST_VIEW')
    bpy.types.VIEW3D_HT_header.prepend(draw_header_action)
    keyconfig = bpy.context.window_manager.keyconfigs.addon
    if keyconfig is not None:
        keymap = keyconfig.keymaps.new(name="3D View", space_type="VIEW_3D")
        for operator, event in ((DESIGNBLENDER_OT_grab_cloth, "LEFTMOUSE"),
                                (DESIGNBLENDER_OT_stop_simulation, "ESC")):
            item = keymap.keymap_items.new(operator.bl_idname, event, "PRESS", head=True)
            _keymaps.append((keymap, item))


def unregister():
    global _draw_handler
    if _operator is not None:
        _operator.cancel(bpy.context)
    else:
        _stop()
    for keymap, item in _keymaps:
        keymap.keymap_items.remove(item)
    _keymaps.clear()
    for handlers in _HANDLERS:
        handlers.remove(_before_replacing_data)
    bpy.app.handlers.save_pre.remove(_before_save)
    for handlers in _SAVED:
        handlers.remove(_after_save)
    bpy.app.handlers.depsgraph_update_post.remove(_after_geometry)
    bpy.types.VIEW3D_HT_header.remove(draw_header_action)
    bpy.types.SpaceView3D.draw_handler_remove(_draw_handler, 'WINDOW')
    _draw_handler = None
    seam_view.clear()
    del bpy.types.Scene.designblender_simulation
    del bpy.types.WindowManager.designblender_fit
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
