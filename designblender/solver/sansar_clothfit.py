# SPDX-License-Identifier: Apache-2.0
"""Backend for the native SansarClothFit library (see native/)."""

import ctypes as ct
import os
import re
import sys

import numpy as np

from . import SolverError, components
from ..core import cloth_scale
from ..core.seam_clearance import TOUCH

NAME = "Sansar Cloth Fit"
_VERSION = 47  # must equal dbs_version() in native/capi.cpp
_SUFFIX = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
LIBRARY = os.path.join(os.path.dirname(__file__), "bin", "designblender_solver" + _SUFFIX)
_library = None


class _Fabric(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in
                ("weft", "warp", "shear", "bend_weft", "density", "friction", "thickness", "bend_warp", "buckling")]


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
            ("hang", ct.c_int, [session, count]),
            ("end_hang", ct.c_int, [session, ct.c_int]),
            ("start_animation", ct.c_int, [session, real, real, real]),
            ("animation_pose", ct.c_int, [session, array, count, array]),
            ("animation_holds", ct.c_int, [session, array, count]),
            ("animation_refusals", count, [session]),
            ("step", ct.c_int, [session, real]),
            ("set_iterations", ct.c_int, [session, count]),
            ("set_gravity", ct.c_int, [session, real]),
            ("set_rest_scale", ct.c_int, [session, real, real]),
            ("rest_scale", real, [session]),
            ("set_triangle_rest_scales", ct.c_int, [session, array, count, real]),
            ("stretch", real, [session]),
            ("grab", ct.c_int, [session, array, array, count]),
            ("release", None, [session]),
            ("positions", ct.c_int, [session, array]),
            ("sewn", ct.c_int, [session]),
            ("finish_sewing", ct.c_int, [session, real]),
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


def prepare_join(data, bodies, draped):
    """Only this backend compacts close boundary seams before the first step."""
    from ..core import checks, seam_clearance

    unit = data.working_unit()
    gaps = [s.gap for s in data.seam_info]
    points, blocked = seam_clearance.sewing_start(
        data.positions, data.rest, data.triangles, data.seams, gaps, data.locked, unit,
        ((b.positions, b.triangles) for b in bodies), limit=.010 * unit, draped=draped)
    if (any(gaps) or len(data.layers)) and (blocked is not None or points is not data.positions):
        # An unfinished surface stitch can defer every join. Layer placement
        # can also clear the fold. Check both before moving or marking cloth.
        try:
            probe = _Simulation(data, (), 0., None, threads=1)
        except SolverError as error:
            # Layer placement itself can refuse the projected crossing.
            if 'seed crossing' in str(error):
                return points, blocked
            return data.positions, None
        try:
            start = probe.positions()
            if any(not gap and not np.array_equal(start[a], start[b])
                   for (a, b), gap in zip(data.seams, gaps)):
                return data.positions, None
            # With layers, a successful start has already validated the cloth.
            if len(data.layers) and not any(checks.check_surface_crossings(
                    start, data.triangles, b.positions, b.triangles).count for b in bodies):
                return data.positions, None
        finally:
            probe.close()
    return points, blocked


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


def _rest_spacing(data, groups=None):
    """The smallest piece's fifth-percentile triangle height, in meters."""
    if len(data.triangles) == 0:
        raise SolverError("The garment has no cloth to simulate.")
    # Shrinkage changes the cloth's own lengths but not the pattern in `rest`.
    corners = data.metric if data.metric_rest else data.rest[data.triangles]
    a, b, c = corners.transpose(1, 0, 2)
    u, v = b - a, c - a
    longest = np.max([np.linalg.norm(e, axis=1) for e in (u, v, c - b)], axis=0)
    height = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / np.maximum(longest, 1e-12)
    if groups is None:
        groups = components(len(data.rest), data.triangles)
    piece = groups[data.triangles[:, 0]]
    return min(np.percentile(height[piece == k], 5) for k in np.unique(piece))


def _search_radius(data, low=None, unit=None):
    """How far around each point the solver looks for collisions, in meters.

    Points closer than this limit each other's movement. If it reaches neighbors
    in the same piece, the cloth crawls instead of falling, so stay below the
    height of all but the narrowest triangles of every piece.
    """
    if low is None:
        low = _rest_spacing(data)
    if unit is None:
        unit = data.working_unit()
    # The cloth, the solver's clearance and the smallest useful gap to the body.
    thickness = data.thickness
    smallest = thickness + 0.0005 * unit + 0.0005 * unit + 2e-6 * unit
    if smallest > 0.8 * low:
        # A particle distance is a meshing target, not a triangle height.
        # Give the actual bound, rounded up, and label the suggestion as such.
        minimum = np.ceil(smallest / .8 * 1e9) / 1e6
        suggested = np.ceil(smallest / .5 * 1000 / unit) * unit
        raise SolverError(
            f"A piece has a typical triangle height of {low * 1000:.4g} mm. Fabric "
            f"{cloth_scale.mm(thickness)} mm thick needs at least {minimum:.9g} mm here. "
            f"Try an effective spacing of at least {suggested:g} mm. Set the piece's own "
            f"Particle Distance to {suggested:g} mm or more to bypass Particle Spacing, or use a wider piece.")
    return max(0.6 * low, smallest)


class _Simulation:
    _unit = 1.  # scene meters per working meter

    def __init__(self, data, bodies, gravity, floor, animation=False, threads=0):
        self._sewing = None
        self._conflict = False
        self._weld_motion = None
        if len(data.triangles) == 0:
            raise SolverError("The garment has no cloth to simulate.")
        fabric_ids = _array(data.triangle_fabric, np.uint32, len(data.triangles))
        if not data.fabrics or np.any(fabric_ids >= len(data.fabrics)):
            raise SolverError("A piece has no fabric assigned.")
        # Only lengths cross the boundary in working meters. Fabric, gravity,
        # wind and pressure describe the full-size character, with the same
        # clock. Convert area-weighted springs and masses with their areas.
        groups = components(len(data.rest), data.triangles)
        self._unit = unit = data.working_unit(groups)
        self._spacing = _rest_spacing(data, groups)
        radius = _search_radius(data, self._spacing, unit) / unit
        self._bodies = bodies
        thickness = data.thickness / unit
        hold_radius = max(thickness + .001002, .5*radius) if bodies and data.holds else radius
        skin = min(.0025, .55 * hold_radius, hold_radius - thickness - .000501)
        self._clearance = (skin + thickness / 2 + .0005) * unit
        self._library = _load()
        self._count = n = len(data.positions)
        self._triangles = m = len(data.triangles)
        # Passing arrays by address: these names keep them alive during calls.
        positions = self._points(data.positions, n)
        rest = _array(np.column_stack([data.rest, np.zeros(n)]), np.float64, n, 3)
        locked = _array(data.locked, np.uint8, n)
        triangles = _array(data.triangles, np.uint32, m, 3)
        metric = _array(data.metric, np.float64, m, 3, 2)
        from dataclasses import replace
        self._steam_data = replace(data, metric=metric.copy(), metric_rest=True)
        if unit != 1:
            rest /= unit
            metric /= unit
        self._steam_scales = np.ones(m)
        self._steam_locked = np.all(data.locked[data.triangles], axis=1)
        fabrics = (_Fabric * len(data.fabrics))(*[
            _Fabric(f.stretch_weft, f.stretch_warp, f.shear, f.bend_weft,
                    f.density, f.friction, f.thickness / unit, f.bend_warp, f.buckling) for f in data.fabrics])

        self._session = self._library.dbs_create(threads)
        if not self._session:
            raise SolverError("The solver could not be created.")
        try:
            for body in bodies:
                b, t = len(body.positions), len(body.triangles)
                faces = body.triangles
                if body.collision_order is not None:
                    faces = faces[body.collision_order]
                xyz, ids = self._points(body.positions, b), _array(faces, np.uint32, t, 3)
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
                masses = _array(data.point_masses, np.float64, n) / unit**2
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
                # A segment's stiffness is the authored force divided by its length.
                values[:, 0] /= unit
                values[:, 1] *= unit
                self._call('set_elastics', ids.ctypes.data, values.ctypes.data, len(ids))
            if data.folds:
                edges = _array(list(data.folds), np.uint32, len(data.folds), 2)
                angles = _array(list(data.folds.values()), np.float64, len(data.folds))
                self._call("set_folds", edges.ctypes.data, angles.ctypes.data, len(edges))
            if not animation and data.seams:
                from .sewing import Progress
                self._sewing = Progress(data, unit)
                self._conflict = self._sewing.measure.conflicting_locks(data.positions, data.locked, TOUCH * unit)
            angles = _array(data.seam_angles or [0.0] * len(data.seams), np.float64, len(data.seams))
            for i, ((a, b), angle) in enumerate(zip(data.seams, angles)):
                a, b = _array(a, np.uint32, len(a)), _array(b, np.uint32, len(a))
                # A clamp can hold just the end of a seam apart. Sew the
                # free span, but keep measuring the entire authored seam.
                if self._conflict and not (data.seam_info and data.seam_info[i].gap):
                    fixed = data.locked[a] & data.locked[b]
                    apart = fixed & (np.linalg.norm(positions[a] - positions[b], axis=1) > TOUCH)
                    span = np.flatnonzero(~apart)
                    if len(span) >= 2 and not fixed.all():
                        run = slice(span[0], span[-1] + 1)
                        a, b = a[run], b[run]
                self._call("add_seam", a.ctypes.data, b.ctypes.data, len(a), angle)
            if bodies:
                for hold in data.holds:
                    ids = _array(hold.vertices, np.uint32, len(hold.vertices))
                    stiffness = self._springs(hold.stiffness, len(ids))
                    reference = self._points(hold.reference, len(ids))
                    across = _array(hold.across, np.float64, len(ids), 3)
                    self._call("add_hold", ids.ctypes.data, stiffness.ctypes.data, reference.ctypes.data,
                               across.ctypes.data, len(ids))
            for button in data.buttons:
                a, b = button.a, button.b
                triangles = _array(np.r_[a.triangle, b.triangle], np.uint32, 6)
                weights = _array(np.r_[a.weights, b.weights], np.float64, 6)
                ids = _array(np.r_[a.vertices, b.vertices], np.uint32, len(a.vertices)+len(b.vertices))
                stiffness = self._springs(np.r_[a.stiffness, b.stiffness], len(ids))
                self._call("add_button", triangles.ctypes.data, weights.ctypes.data, ids.ctypes.data,
                           stiffness.ctypes.data, len(a.vertices), len(b.vertices), button.gap / unit)
            for tack in data.tacks:
                self._add_tack(tack, bodies)
            self._call("start_animation" if animation else "start", float(gravity),
                       -np.inf if floor is None else floor / unit, radius)
            self._frozen = data.positions[data.locked] if data.seams and locked.any() else None
            if self._frozen is not None:
                self._check_frozen()
            self._pin_bindings = {}
            if animation:
                from .moving import Motion
                self._frozen = None  # Frozen pieces now follow the animated body.
                self._motion = Motion(data, bodies, self._clearance, unit)
                self._matrix = np.eye(4)
                self._radius = hold_radius * unit
                for pin, binding in zip(data.pins, self._motion.pins):
                    if pin.body and bodies and pin.distributed:
                        self._pin_bindings[pin.id] = pin.target + pin.offsets, binding
            if data.pins:
                self.set_pins(data.pins)
        except SolverError as error:
            self.close()
            # An arrangement crossing can be far from every sewn-on piece.
            if data.surface_names and "seed crossing faces" not in str(error):
                raise SolverError(f"{' and '.join(data.surface_names)}: {error}") from error
            raise
        except BaseException:
            self.close()
            raise

    def _points(self, values, count):
        points = _array(values, np.float64, count, 3)
        if self._unit != 1:
            points /= self._unit
        return points

    def _springs(self, values, count):
        return _array(values, np.float64, count) / self._unit**2

    def _call(self, name, *arguments):
        if not self._session:
            raise SolverError("The simulation is closed.")
        if not getattr(self._library, "dbs_" + name)(self._session, *arguments):
            message = self._library.dbs_message(self._session).decode("utf-8", "replace")
            narrow = re.search(r"collapsed/ill-conditioned triangle .*?face=(\d+)", message)
            if narrow:
                # Body faces precede the cloth in the native scene.
                face = int(narrow[1])
                where = "body" if face < sum(len(b.triangles) for b in self._bodies) else "cloth"
                raise SolverError(f"A triangle in the {where} mesh is too narrow. "
                                  "Remove collapsed faces or simplify the mesh.")
            if message in ("degenerate triangle", "degenerate metric chart"):
                # Both native limits compare twice the area in working meters.
                pattern = message == "degenerate metric chart"
                where = "pattern" if pattern else "body" if name == "add_body" else "cloth"
                minimum = (5e-11 if pattern else 5e-5) * self._unit**2
                raise SolverError(f"A {where} triangle is too small. Each needs at least {minimum:.9g} mm². "
                                  "Remove collapsed faces or simplify the mesh.")
            if message in ("nonfinite/unsupported position/rest", "unsupported metric chart"):
                raise SolverError(f"Keep the body, cloth and pattern coordinates within "
                                  f"{10000 * self._unit:g} m of the origin for this garment.")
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
        stiffness = self._springs(coefficients, len(ids))
        self._call("add_tack", triangles.ctypes.data, weights.ctypes.data, ids.ctypes.data, stiffness.ctypes.data,
                   len(a.vertices), len(ids) - len(a.vertices), float(tack.length) / self._unit, int(b is None), tack.side)

    def set_wind(self, winds):
        values = _array([[*velocity, gusts, seed] for velocity, gusts, seed in winds] or np.empty((0, 5)),
                        np.float64, len(winds), 5)
        self._call("set_wind", values.ctypes.data, len(values))
        self._reset_sewing()

    def set_iterations(self, iterations):
        self._call("set_iterations", iterations)

    def step(self, seconds):
        before = None
        if self._sewing is not None:
            # The runner delivers grabs and other edits between steps.
            # Let them cancel a retry queued by the previous step.
            before = self._sewing.finish(self.sewn, self._finish_sewing, conflict=self._conflict)
        self._call("step", seconds)
        if self._sewing is not None:
            if self._conflict or (before is not None and self._frozen is not None):
                self._check_frozen()
            self._sewing.observe(seconds, self.positions, self.sewn)
        # The ordinary step measures from the already welded positions.
        self._weld_motion = None if before is None else np.linalg.norm(self.positions() - before, axis=1).max()

    def _finish_sewing(self, limit):
        self._call("finish_sewing", limit)

    def _check_frozen(self):
        # Startup and ordinary steps can also join close edges. Discard a
        # conflicting weld before any changed points reach the garment.
        delta = self._read_positions()[self._steam_data.locked] - self._frozen
        if (np.linalg.norm(delta, axis=1) > TOUCH * self._unit).any():
            self.close()
            raise SolverError("Sewing would move frozen cloth. Unfreeze the pieces or align their edges.")

    def hang(self, iterations):
        self._call("hang", iterations)
        return self.positions()

    def end_hang(self, keep):
        self._call("end_hang", keep)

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
        margin = .25 * self._unit
        low, high = points.min(axis=0) - margin, points.max(axis=0) + margin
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
        xyz = self._points(surface(bodies)[0], sum(len(b.positions) for b in bodies))
        frozen = self._points(frozen, self._count)
        self._call('animation_pose', xyz.ctypes.data, len(xyz), frozen.ctypes.data)
        if self._motion.holds is not None:
            holds = self._motion.holds.positions(bodies)
            holds = self._points(holds, len(holds))
            self._call('animation_holds', holds.ctypes.data, len(holds))
        ids = _array(ids, np.uint32, len(ids))
        stiffness = self._springs(stiffness, len(ids))
        targets = self._points(targets, len(ids))
        if len(ids):
            self._call('set_pins', ids.ctypes.data, stiffness.ctypes.data, targets.ctypes.data, len(ids))
        self.step(seconds)
        self._bodies, self._matrix = bodies, matrix

    def relieve_frame(self):
        from .moving import surface
        vertices, _ = surface(self._bodies)
        xyz = self._points(vertices, len(vertices))
        positions = self._points(self.positions(), self._count)
        self._call('animation_pose', xyz.ctypes.data, len(xyz), positions.ctypes.data)
        return self.positions()

    def animation_refusals(self):
        return self._library.dbs_animation_refusals(self._session)

    def positions(self):
        result = self._read_positions()
        if self._frozen is not None:
            # Keep the exact stored points even across a rounded corner.
            result[self._steam_data.locked] = self._frozen
        return result

    def _read_positions(self):
        result = np.empty((self._count, 3))
        self._call("positions", result.ctypes.data)
        if self._unit != 1:
            result *= self._unit
        return result

    def sewn(self):
        return bool(self._session and not self._conflict and self._library.dbs_sewn(self._session))

    def motion(self):
        if self._session and self._weld_motion is not None:
            return float(self._weld_motion)
        return self._library.dbs_motion(self._session) * self._unit if self._session else 0.0

    def set_gravity(self, gravity):
        self._call("set_gravity", gravity)
        self._reset_sewing()

    def set_rest_scale(self, scale):
        before = self._library.dbs_rest_scale(self._session) if self._session else None
        self._call("set_rest_scale", scale, self._spacing / self._unit)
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
        self._call('set_triangle_rest_scales', values.ctypes.data, len(values), spacing / self._unit)
        if not np.array_equal(values, self._steam_scales):
            self._reset_sewing()
        self._spacing = spacing
        self._steam_scales = values.copy()
        return values

    def stretch(self):
        return self._library.dbs_stretch(self._session) if self._session else 0.0

    def grab(self, vertices, targets):
        ids = _array(vertices, np.uint32, len(vertices))
        xyz = self._points(targets, len(vertices))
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
        stiffness = self._springs(coefficients, len(vertices))
        xyz = self._points(np.asarray(targets).reshape(-1, 3), len(vertices))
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
