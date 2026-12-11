# SPDX-License-Identifier: Apache-2.0
"""The Simulate button, its settings and the panel in the 3D view."""

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatProperty, IntProperty, PointerProperty
from bpy.types import Operator, Panel, PropertyGroup

from .. import solver
from ..core.meshing import MeshError
from ..core.placement import PlacementError
from ..solver.runner import Runner
from . import body, cloth_drag, drape_record, fit, fit_map, hardware_mesh, hold_record, seam_view, shape_object, state, store

_GRAVITY = -9.81
_runner = None  # the running simulation
_operator = None
_timer = None  # wakes its operator
_message = ""  # how the last one ended
_keymaps = []
_draw_handler = None


def running():
    return _runner is not None


def _stop():
    """End the simulation at once. The 3D shape stays as last shown."""
    global _runner, _operator, _timer
    if _operator is not None:
        _operator.drag.release()
    if _runner is not None:
        _runner.stop()
        _runner = None
    _operator = None
    if _timer is not None:
        bpy.context.window_manager.event_timer_remove(_timer)
        _timer = None


class SimulationSettings(PropertyGroup):
    start_frame: IntProperty(name='Start Frame', default=1)
    end_frame: IntProperty(name='End Frame', default=250)
    gravity: BoolProperty(
        name="Gravity", default=True,
        description="Let the cloth hang. Turn it off to close the seams first. "
                    "Can be changed during a simulation")
    floor: BoolProperty(
        name="Floor", default=False,
        description="Stop the cloth at height 0. Takes effect at the next start")
    stop_when_settled: BoolProperty(
        name="Stop When Settled", default=True,
        description="Stop once the seams are closed and the cloth has come to rest")


class DESIGNBLENDER_OT_simulate(Operator):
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
        global _operator, _timer, _message
        if running():
            _runner.stop(wait=False)  # the modal operator sees this and finishes
            return {"CANCELLED"}
        try:
            self._start(context)
        except (solver.SolverError, MeshError, PlacementError, body.BodyError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _message = ""
        _operator = self
        _timer = context.window_manager.event_timer_add(1 / 30, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _start(self, context):
        global _runner
        settings = context.scene.designblender_simulation
        if abs(context.scene.unit_settings.scale_length - 1) > 1e-6:
            raise solver.SolverError("Set Scene Properties > Units > Unit Scale to 1.0")
        backend = solver.backend()
        target = context.scene.designblender.body
        bodies = [] if target is None else [body.read(
            context, target, report=lambda message: self.report({"INFO"}, message))]

        root = state.root(context)
        self.size = shape_object.size_factor(root)
        garment = store.load(root)
        mesh, positions, left_out = shape_object.starting_shape(root, garment)
        if not mesh.pieces:
            raise solver.SolverError("Place at least one piece in 3D first")
        data, warnings = solver.cloth_input(garment, mesh, positions, shape_object.world_matrix(root), hardware_footprints=hardware_mesh.footprints(root, garment))
        input_warning_count = len(warnings)
        self.hold_key = None
        self.data = data
        self.frozen = bool(data.locked.any())
        if not bodies:
            owners = garment.edge_owners()
            marked = any(a.enabled and any(owners[s.edge][0].id in mesh.pieces for s in a.spans)
                         for a in garment.attachments)
            if marked:
                warnings.append("No body is selected. The garment will simulate without holding its marked bands.")
            elif settings.gravity and not settings.floor and not data.pins:
                raise solver.SolverError("Choose a body, turn on the floor, or turn off gravity")
            if any(p.body for p in data.pins):
                warnings.append('No body is selected. Body pins will stay in place for this drape.')
        elif data.holds:
            self.hold_key = hold_record.key(garment, mesh, bodies[0])
            hold_record.read(shape_object.find(root), self.hold_key, data)
        if left_out:
            warnings.append("Left out because they are not placed: "
                            + ", ".join(p.name for p in left_out))
        shape_object.apply_size(root)
        if self.size != 1:
            garment = store.load(root)
            mesh, positions, _ = shape_object.starting_shape(root, garment)
            data, prepared = solver.cloth_input(garment, mesh, positions, shape_object.world_matrix(root), hardware_footprints=hardware_mesh.footprints(root, garment))
            self.data = data
            warnings[:input_warning_count] = prepared
            if bodies and data.holds:
                self.hold_key = hold_record.key(garment, mesh, bodies[0])
                hold_record.read(shape_object.find(root), self.hold_key, data)

        for warning in warnings:
            self.report({"WARNING"}, warning)

        # Names, not objects: undo and file loading replace every object.
        self.root, self.saved = root.name, root[store.PROPERTY]
        self.garment = garment
        self.pins_changed = False
        self.scene = context.scene.name
        self.body = target and (target.name, target.matrix_world.copy())
        self.simulated_body = bodies[0] if bodies else None
        self.shape = shape_object.show(root, mesh, positions).name
        self.mesh = bpy.data.objects[self.shape].data.session_uid
        self.count = len(positions)
        self.gravity = settings.gravity
        self.settled = False
        seam_view.begin(root, bpy.data.objects[self.shape], garment, mesh, positions)
        fit_map.begin(root, bpy.data.objects[self.shape], data, mesh, positions, bodies)
        self.sewing = seam_view._display
        self.runner = _runner = Runner(backend, data, bodies, _GRAVITY if settings.gravity else 0.0,
                         0.0 if settings.floor else None)
        self.drag = cloth_drag.Drag(self.runner, mesh, data.locked, positions)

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
        if root is None or root.name != self.root or root[store.PROPERTY] != self.saved:
            return "garment"
        obj = shape_object.find(root)
        if (obj is None or obj.name != self.shape or obj.data.session_uid != self.mesh
                or len(obj.data.vertices) != self.count):
            return "garment"
        return None if obj.mode == "OBJECT" else "mode"

    def modal(self, context, event):
        if self.runner is not _runner:  # ended by undo or loading a file
            return {"CANCELLED"}  # unlike FINISHED, adds no undo step
        undo = event.type == "Z" and (event.ctrl or event.oskey)
        if undo and event.value == 'PRESS' and hasattr(self, 'steam_start'):
            _stop()
            return {'CANCELLED', 'PASS_THROUGH'}
        if event.value == "PRESS" and (event.type == "ESC" or undo):
            _runner.stop()
        elif event.type != "TIMER":
            return {"PASS_THROUGH"}

        changed = self._changed(context)
        if changed:
            return self._finish(context, f"Stopped because the {changed} changed")
        settings = context.scene.designblender_simulation
        if settings.gravity != self.gravity:
            self.gravity = settings.gravity
            _runner.set_gravity(_GRAVITY if self.gravity else 0.0)
        # Read the state first: positions taken after it are never older.
        current = _runner.state
        if current != "stopped":  # stopping keeps the shape as it was
            self.settled = current == "settled"
        positions = _runner.take_positions()
        if self.sewing.history._revision != _runner.revision:
            self.sewing.history.reset()
        if positions is not None:
            shape_object.move(bpy.data.objects[self.shape], positions)
            self.drag.positions = positions
            fit_map.update(bpy.data.objects[self.shape], positions, _runner.shown_scale)
            self.sewing.update(bpy.data.objects[self.shape], positions, _runner.shown_steps,
                               _runner.shown_revision,
                               _runner.shown_busy or _runner.shown_revision != _runner.revision)
        state.redraw(context)
        if current == "failed":
            self.report({"ERROR"}, _runner.error)
            return self._finish(context, "Failed: " + _runner.error)
        if current == "stopped":
            return self._finish(context, "Stopped")
        if current == "settled" and settings.stop_when_settled:
            return self._finish(context, "Settled")
        return {"PASS_THROUGH"}

    def cancel(self, context):  # Blender closed the window or is quitting
        if self.runner is _runner:
            self._finish(context, "Stopped")
            bpy.ops.ed.undo_push(message="Simulate")

    def _finish(self, context, message):
        global _message
        steps = _runner.steps
        factor, tight = _runner.shown_scale, _runner.tight
        _stop()
        kept_sewing = False
        root = bpy.data.objects.get(self.root)
        obj = bpy.data.objects.get(self.shape)
        if (root is not None and store.is_root(root)
                and (root[store.PROPERTY] == self.saved or factor != 1)
                and obj is not None and obj.type == "MESH"
                and (obj.mode == "OBJECT" or (factor != 1 and obj.mode == "EDIT"))
                and obj.data.session_uid == self.mesh
                and len(obj.data.vertices) == self.count):
            mode = obj.mode
            if mode == "EDIT":
                with context.temp_override(object=obj, active_object=obj):
                    bpy.ops.object.mode_set(mode="OBJECT")
            positions = shape_object.read(obj).positions
            unchanged = root[store.PROPERTY] == self.saved
            if unchanged and self.pins_changed:
                store.save(root, self.garment)
                if self.simulated_body is not None and self.data.holds:
                    self.hold_key = hold_record.key(self.garment, self.drag.mesh, self.simulated_body)
            if not unchanged:
                self.hold_key = None
            if factor != 1:
                obj, garment, mesh = fit.keep(root, factor)
                if unchanged and self.simulated_body is not None and self.data.holds:
                    self.hold_key = hold_record.key(garment, mesh, self.simulated_body)
            drape_record.write(obj.data, self.simulated_body, positions, self.settled)
            hold_record.write(obj.data, self.hold_key, self.data, positions)
            if mode == "EDIT":
                with context.temp_override(object=obj, active_object=obj):
                    bpy.ops.object.mode_set(mode="EDIT")
            if unchanged and mode == "OBJECT" and abs(obj.matrix_world.determinant()) > 1e-12:
                self.sewing.freeze(root, obj)
                fit_map.freeze(root, obj)
                kept_sewing = True
        if not kept_sewing:
            seam_view.clear()
            fit_map.clear()
        _message = f"{message} after {steps} steps" if steps else message
        if abs(self.size - 1) > 1e-6:
            _message += f". Pattern resized to {self.size:.0%}"
        if factor != 1:
            _message += (f". The garment is tight at {factor:.0%}" if tight
                         else f". Pattern fitted to {factor:.0%}")
        state.redraw(context)
        return {"FINISHED"}


class DESIGNBLENDER_OT_grab_cloth(Operator):
    """Hold the cloth under the pointer while Simulate is running"""

    bl_idname = "designblender.grab_cloth"
    bl_label = "Hold Cloth"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return (_operator is not None and not _operator.drag.held
                and _runner.state in {"running", "settled"})

    def invoke(self, context, event):
        tool = context.workspace.tools.from_space_view3d_mode('OBJECT', create=False)
        if tool is not None and tool.idname == 'designblender.steam_tool':
            return {'CANCELLED', 'PASS_THROUGH'}
        if not _operator._changed(context):
            result = bpy.ops.designblender.move_pin('INVOKE_DEFAULT')
            if 'CANCELLED' not in result:
                return {'FINISHED'}
            if _operator.drag.press(context, event, bpy.data.objects[_operator.shape]):
                self.runner, self.drag = _runner, _operator.drag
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

    def draw(self, context):
        from . import animation
        layout = self.layout
        settings, main = context.scene.designblender_simulation, context.scene.designblender
        column = layout.column()
        column.enabled = not running() and not animation.running()
        column.prop(main, "garment")
        column.prop(main, "body")
        if animation.running():
            animation.panel(layout, context)
            return
        row = layout.row()
        row.scale_y = 1.5
        if running():
            row.operator(DESIGNBLENDER_OT_simulate.bl_idname, text="Stop", icon="PAUSE", depress=True)
            layout.label(text="Preparing..." if _runner.state == "starting"
                         else f"Running, step {_runner.steps}")
            if abs(_operator.size - 1) > 1e-6:
                layout.label(text=f"Pattern resized to {_operator.size:.0%}")
            reached, requested = _runner.shown_scale, _runner.fit_target
            if abs(reached - requested) > 1e-8:
                layout.label(text=f"Fit: at {reached:.0%}, going to {requested:.0%}")
            if _runner.tight:
                layout.label(text=f"The garment is tight at {_runner.rest_scale:.0%}")
            if _operator.frozen:
                layout.label(text="Frozen shapes stay fixed.")
                layout.label(text="Their patterns resize when you stop.")
        else:
            row.operator(DESIGNBLENDER_OT_simulate.bl_idname, icon="PLAY")
            if _message:
                for line in _message.split(". "):
                    seam_view.labels(layout, context, line)
        seam_view.panel(layout, context)
        control = row.row()
        control.enabled = running()
        control.prop(context.window_manager, "designblender_fit", slider=True)
        layout.prop(settings, "gravity")
        layout.prop(settings, "floor")
        layout.prop(settings, "stop_when_settled")
        if not running():
            animation.panel(layout, context)


@persistent
def _before_replacing_data(*_):
    global _message
    if running():
        _stop()
        _message = "Stopped"
    seam_view.clear()


@persistent
def _after_geometry(scene, depsgraph):
    seam_view.changed(scene, depsgraph)


_HANDLERS = (bpy.app.handlers.load_pre, bpy.app.handlers.undo_pre, bpy.app.handlers.redo_pre)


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
                    "but their patterns resize when you stop")
    for handlers in _HANDLERS:
        handlers.append(_before_replacing_data)
    bpy.app.handlers.depsgraph_update_post.append(_after_geometry)
    _draw_handler = bpy.types.SpaceView3D.draw_handler_add(seam_view.draw, (), 'WINDOW', 'POST_VIEW')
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
    bpy.app.handlers.depsgraph_update_post.remove(_after_geometry)
    bpy.types.SpaceView3D.draw_handler_remove(_draw_handler, 'WINDOW')
    _draw_handler = None
    seam_view.clear()
    del bpy.types.Scene.designblender_simulation
    del bpy.types.WindowManager.designblender_fit
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
