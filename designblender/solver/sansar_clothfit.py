# SPDX-License-Identifier: Apache-2.0
"""Backend for the native SansarClothFit library (see native/)."""

import ctypes as ct
import os
import sys

import numpy as np

from . import SolverError, components

NAME = "Sansar Cloth Fit"
_VERSION = 25  # must equal dbs_version() in native/capi.cpp
_SUFFIX = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
LIBRARY = os.path.join(os.path.dirname(__file__), "bin", "designblender_solver" + _SUFFIX)
_library = None


class _Fabric(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in
                ("weft", "warp", "shear", "bending", "density", "friction", "thickness")]


def _load():
    global _library
    if _library is None:
        library = ct.CDLL(LIBRARY)
        if library.dbs_version() != _VERSION:
            raise OSError("the solver library is from another version of the add-on")
        session, real, count, array = ct.c_void_p, ct.c_double, ct.c_uint32, ct.c_void_p
        for name, result, arguments in (
            ("create", session, [count]),
            ("destroy", None, [session]),
            ("message", ct.c_char_p, [session]),
            ("add_body", ct.c_int, [session, array, count, array, count]),
            ("set_cloth", ct.c_int,
             [session, array, array, array, count, array, array, count, array, ct.POINTER(_Fabric), count]),
            ("set_outfit", ct.c_int, [session]),
            ("set_animation_obstacles", ct.c_int, [session]),
            ("set_folds", ct.c_int, [session, array, array, count]),
            ("set_elastics", ct.c_int, [session, array, array, count]),
            ("set_layers", ct.c_int, [session, array, count]),
            ("set_pressures", ct.c_int, [session, array, count]),
            ("add_point_masses", ct.c_int, [session, array, count]),
            ("set_metric_rest", ct.c_int, [session]),
            ("add_seam", ct.c_int, [session, array, array, count, real]),
            ("add_hold", ct.c_int, [session, array, array, array, array, count]),
            ("set_pins", ct.c_int, [session, array, array, array, count]),
            ("add_button", ct.c_int, [session, array, array, array, array, count, count, real]),
            ("add_tack", ct.c_int, [session, array, array, array, array, count, count, real, ct.c_int, ct.c_int]),
            ("set_wind", ct.c_int, [session, array, count]),
            ("start", ct.c_int, [session, real, real, real]),
            ("settle_swatch", ct.c_int, [session]),
            ("start_animation", ct.c_int, [session, real, real, real]),
            ("animation_pose", ct.c_int, [session, array, count, array]),
            ("animation_holds", ct.c_int, [session, array, count]),
            ("animation_refusals", count, [session]),
            ("step", ct.c_int, [session, real]),
            ("set_gravity", ct.c_int, [session, real]),
            ("set_rest_scale", ct.c_int, [session, real, real]),
            ("rest_scale", real, [session]),
            ("set_triangle_rest_scales", ct.c_int, [session, array, count, real]),
            ("stretch", real, [session]),
            ("grab", ct.c_int, [session, array, array, count]),
            ("release", None, [session]),
            ("positions", ct.c_int, [session, array]),
            ("sewn", ct.c_int, [session]),
            ("motion", real, [session]),
        ):
            function = getattr(library, "dbs_" + name)
            function.restype, function.argtypes = result, arguments
        _library = library
    return _library


def library_missing():
    return not os.path.exists(LIBRARY)


def unavailable():
    if library_missing():
        return f"its library {os.path.basename(LIBRARY)} is not included for this system. Check the zip you installed."
    try:
        _load()
    except (OSError, AttributeError) as error:
        return f"its library {os.path.basename(LIBRARY)} did not load: {error}"
    return None


def start(data, bodies=(), gravity=-9.81, floor=None):
    return _Simulation(data, bodies, gravity, floor)


def settle_swatch(data):
    """Return the equilibrium positions of a clamped fabric sample."""
    # On a swatch the sparse solve dominates. Waking workers for the few
    # hundred free points takes longer than doing their work here.
    simulation = _Simulation(data, (), -9.81, None, threads=1)
    try:
        simulation._call("settle_swatch")
        return simulation.positions()
    finally:
        simulation.close()


def start_animation(data, bodies=(), gravity=-9.81, floor=None):
    return _Simulation(data, bodies, gravity, floor, animation=True)


def _array(values, kind, *shape):
    """A contiguous copy that C can read, checked against the expected shape."""
    result = np.array(values, dtype=kind, order="C")
    if result.shape != shape:
        raise ValueError(f"expected an array of shape {shape}, got {result.shape}")
    if kind is np.float64 and not np.isfinite(result).all():
        raise ValueError("cloth values must be finite numbers")
    return result


def _rest_spacing(data):
    """The smallest piece's fifth-percentile triangle height, in meters."""
    if len(data.triangles) == 0:
        raise SolverError("The garment has no cloth to simulate.")
    # Shrinkage changes the cloth's own lengths but not the pattern in `rest`.
    corners = data.metric if data.metric_rest else data.rest[data.triangles]
    a, b, c = corners.transpose(1, 0, 2)
    u, v = b - a, c - a
    longest = np.max([np.linalg.norm(e, axis=1) for e in (u, v, c - b)], axis=0)
    height = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / np.maximum(longest, 1e-12)
    piece = components(len(data.rest), data.triangles)[data.triangles[:, 0]]
    return min(np.percentile(height[piece == k], 5) for k in np.unique(piece))


def _search_radius(data):
    """How far around each point the solver looks for collisions, in meters.

    Points closer than this limit each other's movement. If it reaches neighbors
    in the same piece, the cloth crawls instead of falling, so stay below the
    height of all but the narrowest triangles of every piece.
    """
    low = _rest_spacing(data)
    # The cloth, the solver's clearance and the smallest useful gap to the body.
    thickness = data.thickness
    smallest = thickness + 0.0005 + 0.0005 + 2e-6
    if smallest > 0.8 * low:
        raise SolverError(
            f"A piece has cloth points about {low * 1000:.1f} mm apart, too close for fabric "
            f"{thickness * 1000:.1f} mm thick. Use a particle distance of at least "
            f"{np.ceil(smallest / 0.5 * 1000):.0f} mm, thinner fabric, or a wider piece.")
    return max(0.6 * low, smallest)


class _Simulation:
    def __init__(self, data, bodies, gravity, floor, animation=False, threads=0):
        self._sewing = None
        if len(data.triangles) == 0:
            raise SolverError("The garment has no cloth to simulate.")
        fabric_ids = _array(data.triangle_fabric, np.uint32, len(data.triangles))
        if not data.fabrics or np.any(fabric_ids >= len(data.fabrics)):
            raise SolverError("A piece has no fabric assigned.")
        radius = _search_radius(data)
        self._spacing = _rest_spacing(data)
        self._bodies = bodies
        thickness = data.thickness
        hold_radius = max(thickness + .001002, .5*radius) if bodies and data.holds else radius
        self._clearance = min(.0025, .55 * hold_radius, hold_radius - thickness - .000501) + thickness / 2 + .0005
        self._library = _load()
        self._count = n = len(data.positions)
        self._triangles = m = len(data.triangles)
        # Passing arrays by address: these names keep them alive during calls.
        positions = _array(data.positions, np.float64, n, 3)
        rest = _array(np.column_stack([data.rest, np.zeros(n)]), np.float64, n, 3)
        locked = _array(data.locked, np.uint8, n)
        triangles = _array(data.triangles, np.uint32, m, 3)
        metric = _array(data.metric, np.float64, m, 3, 2)
        from dataclasses import replace
        self._steam_data = replace(data, metric=metric.copy(), metric_rest=True)
        self._steam_scales = np.ones(m)
        self._steam_locked = np.all(data.locked[data.triangles], axis=1)
        # The solver bends equally both ways, so use the average of the two.
        fabrics = (_Fabric * len(data.fabrics))(*[
            _Fabric(f.stretch_weft, f.stretch_warp, f.shear, (f.bend_warp + f.bend_weft) / 2,
                    f.density, f.friction, f.thickness) for f in data.fabrics])

        self._session = self._library.dbs_create(threads)
        if not self._session:
            raise SolverError("The solver could not be created.")
        try:
            for body in bodies:
                b, t = len(body.positions), len(body.triangles)
                xyz, ids = _array(body.positions, np.float64, b, 3), _array(body.triangles, np.uint32, t, 3)
                self._call("add_body", xyz.ctypes.data, b, ids.ctypes.data, t)
            self._call("set_cloth", positions.ctypes.data, rest.ctypes.data, locked.ctypes.data, n,
                       triangles.ctypes.data, metric.ctypes.data, m, fabric_ids.ctypes.data,
                       fabrics, len(fabrics))
            if len(data.garments) > 1:
                self._call('set_outfit')
            if getattr(data, 'cached_regions', []):
                self._call('set_animation_obstacles')
            if data.metric_rest:
                self._call('set_metric_rest')
            if len(data.point_masses):
                masses = _array(data.point_masses, np.float64, n)
                self._call('add_point_masses', masses.ctypes.data, n)
            if len(data.layers):
                authored = np.asarray(data.layers)
                if authored.dtype.kind not in 'iu' or np.any(authored < -1000) or np.any(authored > 1000):
                    raise SolverError('Layer must be a whole number between -1000 and 1000.')
                layers = _array(authored, np.int32, m)
                self._call('set_layers', layers.ctypes.data, m)
            if len(data.pressures):
                if not np.isfinite(data.pressures).all() or np.any(np.abs(data.pressures) > 100000):
                    raise SolverError('Pressure must be between -100000 and 100000 Pa.')
                pressures = _array(data.pressures, np.float64, m)
                self._call('set_pressures', pressures.ctypes.data, m)
            if data.elastics:
                springs = np.asarray(data.elastics)
                ids = _array(springs[:, :2], np.uint32, len(springs), 2)
                values = _array(springs[:, 2:], np.float64, len(springs), 2)
                self._call('set_elastics', ids.ctypes.data, values.ctypes.data, len(ids))
            if data.folds:
                edges = _array(list(data.folds), np.uint32, len(data.folds), 2)
                angles = _array(list(data.folds.values()), np.float64, len(data.folds))
                self._call("set_folds", edges.ctypes.data, angles.ctypes.data, len(edges))
            angles = _array(data.seam_angles or [0.0] * len(data.seams), np.float64, len(data.seams))
            for (a, b), angle in zip(data.seams, angles):
                a, b = _array(a, np.uint32, len(a)), _array(b, np.uint32, len(a))
                self._call("add_seam", a.ctypes.data, b.ctypes.data, len(a), angle)
            if bodies:
                for hold in data.holds:
                    ids = _array(hold.vertices, np.uint32, len(hold.vertices))
                    stiffness = _array(hold.stiffness, np.float64, len(ids))
                    reference = _array(hold.reference, np.float64, len(ids), 3)
                    across = _array(hold.across, np.float64, len(ids), 3)
                    self._call("add_hold", ids.ctypes.data, stiffness.ctypes.data, reference.ctypes.data,
                               across.ctypes.data, len(ids))
            for button in data.buttons:
                a, b = button.a, button.b
                triangles = _array(np.r_[a.triangle, b.triangle], np.uint32, 6)
                weights = _array(np.r_[a.weights, b.weights], np.float64, 6)
                ids = _array(np.r_[a.vertices, b.vertices], np.uint32, len(a.vertices)+len(b.vertices))
                stiffness = _array(np.r_[a.stiffness, b.stiffness], np.float64, len(ids))
                self._call("add_button", triangles.ctypes.data, weights.ctypes.data, ids.ctypes.data,
                           stiffness.ctypes.data, len(a.vertices), len(b.vertices), button.gap)
            for tack in data.tacks:
                self._add_tack(tack, bodies)
            self._call("start_animation" if animation else "start", float(gravity),
                       -np.inf if floor is None else floor, radius)
            self._pin_bindings = {}
            if animation:
                from .moving import Motion
                self._motion = Motion(data, bodies, self._clearance)
                self._matrix = np.eye(4)
                self._radius = hold_radius
                for pin, binding in zip(data.pins, self._motion.pins):
                    if pin.body and bodies and pin.distributed:
                        self._pin_bindings[pin.id] = pin.target + pin.offsets, binding
            if data.pins:
                self.set_pins(data.pins)
            if not animation and data.seams:
                from .sewing import Progress
                self._sewing = Progress(data)
        except SolverError as error:
            self.close()
            if data.surface_names:
                raise SolverError(f"{' and '.join(data.surface_names)}: {error}") from error
            raise
        except BaseException:
            self.close()
            raise

    def _call(self, name, *arguments):
        if not self._session:
            raise SolverError("The simulation is closed.")
        if not getattr(self._library, "dbs_" + name)(self._session, *arguments):
            message = self._library.dbs_message(self._session).decode("utf-8", "replace")
            raise SolverError(message or "The solver failed without a reason.")

    def _add_tack(self, tack, bodies):
        a, b = tack.a, tack.b
        if b is None:
            if not bodies:
                return
            from .tacks import on_body
            triangle, place = on_body(tack.target, bodies)
            vertices, coefficients = a.vertices, a.stiffness
        else:
            triangle, place = b.triangle, b.weights
            vertices, coefficients = np.r_[a.vertices, b.vertices], np.r_[a.stiffness, b.stiffness]
        triangles = _array(np.r_[a.triangle, triangle], np.uint32, 6)
        weights = _array(np.r_[a.weights, place], np.float64, 6)
        ids = _array(vertices, np.uint32, len(vertices))
        stiffness = _array(coefficients, np.float64, len(ids))
        self._call("add_tack", triangles.ctypes.data, weights.ctypes.data, ids.ctypes.data, stiffness.ctypes.data,
                   len(a.vertices), len(ids) - len(a.vertices), float(tack.length), int(b is None), tack.side)

    def set_wind(self, winds):
        values = _array([[*velocity, gusts, seed] for velocity, gusts, seed in winds] or np.empty((0, 5)),
                        np.float64, len(winds), 5)
        self._call("set_wind", values.ctypes.data, len(values))
        self._reset_sewing()

    def step(self, seconds):
        self._call("step", seconds)
        if self._sewing is not None:
            self._sewing.update(seconds, self.positions, self.sewn)

    def _reset_sewing(self, held=None):
        if self._sewing is not None:
            if held is not None:
                self._sewing.held = held
            self._sewing.reset()

    def begin_frame(self, bodies, matrix, seconds):
        from . import Body
        from .moving import PosePath, same_topology, surface
        same_topology(self._bodies, bodies)
        if not np.isfinite(matrix).all() or not np.isfinite(seconds) or seconds <= 0:
            raise SolverError("The animation needs a finite pose and a positive frame rate.")
        self._seed_bodies, self._target_bodies = self._bodies, bodies
        self._seed_matrix, self._target_matrix = self._matrix, np.array(matrix, copy=True)
        self._pose_paths = [PosePath(a, b) for a, b in zip(self._bodies, bodies)]
        points = self.positions()
        low, high = points.min(axis=0)-.25, points.max(axis=0)+.25
        deformation = 0
        paths = self._pose_paths
        if len(paths) > 1:
            paths = [PosePath(Body(*surface(self._bodies)), Body(*surface(bodies)))]
        for path in paths:
            near = np.all((path.before.positions >= low) & (path.before.positions <= high), axis=1)
            deformation = max(deformation, path.deformation(near, self._radius))
        for region in getattr(self._motion.data, 'cached_regions', []):
            travel = np.linalg.norm(self._motion.data.cached_after[region]
                                    - self._motion.data.cached_before[region], axis=1).max(initial=0)
            deformation = max(deformation, travel)
        return min(256, max(1, int(np.ceil(seconds * 120)),
                            int(np.ceil(deformation / (.25 * self._radius)))))

    def animation_step(self, fraction, seconds):
        try:
            self._animation_step(fraction, seconds)
        except SolverError as error:
            if getattr(self._motion.data, 'cached_regions', []):
                raise SolverError('The cached garment cannot move safely through this outfit. Choose Simulate Too.') from error
            raise

    def _animation_step(self, fraction, seconds):
        from .moving import surface
        bodies = [path.body(fraction) for path in self._pose_paths]
        matrix = self._seed_matrix * (1-fraction) + self._target_matrix * fraction
        ids, stiffness, targets, frozen = self._motion.targets(bodies, matrix)
        xyz = _array(surface(bodies)[0], np.float64, sum(len(b.positions) for b in bodies), 3)
        frozen = _array(frozen, np.float64, self._count, 3)
        self._call('animation_pose', xyz.ctypes.data, len(xyz), frozen.ctypes.data)
        if self._motion.holds is not None:
            holds = np.ascontiguousarray(self._motion.holds.positions(bodies), dtype=np.float64)
            self._call('animation_holds', holds.ctypes.data, len(holds))
        ids = _array(ids, np.uint32, len(ids))
        stiffness = _array(stiffness, np.float64, len(ids))
        targets = _array(targets, np.float64, len(ids), 3)
        if len(ids):
            self._call('set_pins', ids.ctypes.data, stiffness.ctypes.data, targets.ctypes.data, len(ids))
        self.step(seconds)
        self._bodies, self._matrix = bodies, matrix

    def relieve_frame(self):
        from .moving import surface
        vertices, _ = surface(self._bodies)
        xyz = _array(vertices, np.float64, len(vertices), 3)
        positions = self.positions()
        self._call('animation_pose', xyz.ctypes.data, len(xyz), positions.ctypes.data)
        return self.positions()

    def animation_refusals(self):
        return self._library.dbs_animation_refusals(self._session)

    def positions(self):
        result = np.empty((self._count, 3))
        self._call("positions", result.ctypes.data)
        return result

    def sewn(self):
        return bool(self._session and self._library.dbs_sewn(self._session))

    def motion(self):
        return self._library.dbs_motion(self._session) if self._session else 0.0

    def set_gravity(self, gravity):
        self._call("set_gravity", gravity)
        self._reset_sewing()

    def set_rest_scale(self, scale):
        before = self._library.dbs_rest_scale(self._session) if self._session else None
        self._call("set_rest_scale", scale, self._spacing)
        after = self._library.dbs_rest_scale(self._session)
        if after != before:
            self._reset_sewing()
        return after

    def set_triangle_rest_scales(self, scales):
        try:
            values = _array(scales, np.float64, self._triangles).copy()
        except ValueError as error:
            raise SolverError(str(error)) from error
        next_scales = self._steam_scales + np.clip(values-self._steam_scales, -.001, .001)
        next_scales[self._steam_locked] = 1
        from dataclasses import replace
        spacing = _rest_spacing(replace(self._steam_data,
            metric=self._steam_data.metric * next_scales[:, None, None]))
        self._call('set_triangle_rest_scales', values.ctypes.data, len(values), spacing)
        if not np.array_equal(values, self._steam_scales):
            self._reset_sewing()
        self._spacing = spacing
        self._steam_scales = values.copy()
        return values

    def stretch(self):
        return self._library.dbs_stretch(self._session) if self._session else 0.0

    def grab(self, vertices, targets):
        ids = _array(vertices, np.uint32, len(vertices))
        xyz = _array(targets, np.float64, len(vertices), 3)
        self._call("grab", ids.ctypes.data, xyz.ctypes.data, len(ids))
        self._reset_sewing(held=True)

    def release(self):
        if self._session:
            self._library.dbs_release(self._session)
            self._reset_sewing(held=False)

    def set_pins(self, pins):
        from .moving import Binding
        from .point_holds import body_target

        vertices, coefficients, targets = [], [], []
        bindings = {}
        for pin in pins:
            vertices.extend(pin.patch.vertices)
            coefficients.extend(pin.patch.stiffness)
            if pin.body and self._bodies and pin.distributed:
                # Editing a spot leaves the other holds in place. Outfit
                # updates can copy a hold while shifting its vertex indices.
                points = pin.target + pin.offsets
                previous = self._pin_bindings.get(pin.id)
                if previous is not None and np.array_equal(previous[0], points):
                    binding = previous[1]
                else:
                    binding = Binding(points, self._bodies, self._clearance)
                bindings[pin.id] = points, binding
                targets.extend(binding.positions(self._bodies))
            else:
                target = body_target(pin.target, self._bodies, self._clearance) if pin.body else pin.target
                targets.extend(target + pin.offsets)
        ids = _array(vertices, np.uint32, len(vertices))
        stiffness = _array(coefficients, np.float64, len(vertices))
        xyz = _array(np.asarray(targets).reshape(-1, 3), np.float64, len(vertices), 3)
        self._call("set_pins", ids.ctypes.data, stiffness.ctypes.data, xyz.ctypes.data, len(ids))
        self._pin_bindings = bindings
        self._reset_sewing()

    def close(self):
        if self._session:
            self._library.dbs_destroy(self._session)
            self._session = None

    def __del__(self):
        if getattr(self, "_session", None):
            self.close()
