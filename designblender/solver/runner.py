# SPDX-License-Identifier: Apache-2.0
"""Runs a simulation in a background thread, so the caller stays responsive."""

import threading
from time import perf_counter

import numpy as np

from . import SolverError, components, sewing
from ..core.finish import MAX_WELD_GAP
from ..core.seam_gaps import MAX_SEAM_GAP, StallHistory

STEP = 1 / 120  # seconds of cloth time
# The garment is at rest when 95% of every piece moves less than this fraction of
# the largest piece's diagonal over half a second: about 1 mm for a skirt.
# A few points keep twitching, so a limit for all would never hold.
_STILL = 1.5e-3
_HANG_WINDOW = 4
_HANG_LIMIT = 36
_DENSE_LIMIT = 12  # a coupled solve gets much costlier on a fine mesh
_HANG_STILL = .0005  # meters in the solver's working scale
_FIT_RATE = .10  # at most ten percentage points per second of cloth time
# Give the solver a full chance to report a stall, starting at its first sample.
_SEW_SECONDS = (StallHistory.WARMUP + StallHistory.WINDOW) * STEP


def _between(before, after, fraction):
    """Winds partway from one frame's to the next frame's."""
    if len(before) != len(after):
        return after
    def mix(a, b):
        return a * (1 - fraction) + b * fraction
    return [(tuple(map(mix, a[0], b[0])), mix(a[1], b[1]), b[2]) for a, b in zip(before, after)]


class Runner:
    """Start it, poll `take_positions` and `state`, then call `stop`.

    `state` is "starting", "running", "settled", "stopped" or "failed".
    Settled means the seams are closed and the cloth has come to rest; with
    automatic stopping it holds the final shape until stopped or edited.
    """

    def __init__(self, backend, data, bodies=(), gravity=-9.81, floor=None, animation=False, winds=(),
                 stop_when_settled=False, fit=(1., 1.), *, substeps=120, iterations=4, still=_STILL):
        self.state = "starting"
        self.error = ""
        self.steps = 0
        self.step_ms = 0.
        self.substeps = substeps
        self._iterations = iterations
        self._still = still
        self.revision = self.shown_revision = self.shown_steps = 0
        self.shown_busy = False
        self.shown_scale, self.fit_target = fit
        self.rest_scale = self.shown_scale
        self.tight = False
        self.sewing = False
        self.hanging = False
        self.hang_warning = ""
        self._auto = stop_when_settled
        self._lock = threading.Condition()
        self._stopping = threading.Event()
        self._gravity = None  # a change the thread has not applied yet
        self._wind = list(winds) or None  # as above; still air needs no call
        self._grab = None
        self._pins = None
        self._held = False
        self._latest = None
        self._latest_scale = self.shown_scale
        self._latest_progress = (0, 0, False)
        self._steam = self.shown_steam = self._latest_steam = None
        self._steam_locked = np.all(data.locked[data.triangles], axis=1)
        self._fit = None
        self._frame = self._completed_frame = None
        self._frame_busy = False
        self._frame_ready = threading.Event()
        self._bodies = bodies
        self._thread = threading.Thread(
            target=self._run_frames if animation else self._run,
            args=(backend, data, bodies, gravity, floor), daemon=True)
        self._thread.start()

    def take_positions(self):
        """The newest positions, or None if there are none since last time."""
        with self._lock:
            latest, self._latest = self._latest, None
            if latest is not None:
                self.shown_scale = self._latest_scale
                self.shown_steam = self._latest_steam
                self.shown_steps, self.shown_revision, self.shown_busy = self._latest_progress
        return latest

    def _wake(self):
        self.revision += 1
        self.hanging = False
        self.hang_warning = ""
        if self.state == "settled":
            self.state = "running"
        self._lock.notify()

    def set_stop_when_settled(self, enabled):
        with self._lock:
            if enabled != self._auto:
                self._auto = enabled
                self._wake()

    def set_fit(self, scale):
        if not np.isfinite(scale) or not .3 <= scale <= 1.5:
            raise SolverError("Fit must be between 30% and 150%.")
        with self._lock:
            if self._stopping.is_set() or self.state in {"failed", "stopped"}:
                return
            if scale != self.fit_target:
                self._wake()
                self._fit = self.fit_target = scale
                self.tight = False

    def set_steam(self, scales):
        values = np.array(scales, dtype=float, copy=True)
        if values.shape != self._steam_locked.shape:
            raise SolverError('Steam needs one size for each cloth triangle')
        values[self._steam_locked] = 1
        with self._lock:
            if self._stopping.is_set() or self.state in {'failed', 'stopped'}:
                return
            self._steam = values
            self._wake()

    def set_gravity(self, gravity):
        with self._lock:
            self._wake()
            self._gravity = gravity

    def set_wind(self, winds):
        """Replace every wind: (velocity in m/s, gusts, seed) each."""
        with self._lock:
            self._wake()
            self._wind = list(winds)

    def grab(self, vertices, targets):
        """Hold these points at the latest targets; discard older requests."""
        with self._lock:
            if self._stopping.is_set() or self.state in {"failed", "stopped"}:
                return
            self._grab = (np.array(vertices, copy=True), np.array(targets, copy=True))
            self._wake()
            self._held = True

    def release(self):
        """Let go, including a grab the thread has not applied yet."""
        with self._lock:
            self._wake()
            if self.state not in {"failed", "stopped"}:
                self._grab = (None, None)
            self._held = False

    def set_pins(self, pins):
        """Replace persistent holds at the next step, including an empty list."""
        with self._lock:
            self._wake()
            self._pins = list(pins)

    @property
    def stopping(self):
        return self._stopping.is_set()

    def stop(self, wait=True):
        """Stop after the current step. Starting can take seconds to stop."""
        self._stopping.set()
        self._frame_ready.set()
        with self._lock:
            self._lock.notify()
        if wait:
            self._thread.join()

    def alive(self):
        return self._thread.is_alive()

    def submit_frame(self, frame, bodies, matrix, seconds, transforms=None, obstacles=None, winds=()):
        """One evaluated pose from the main thread; no Blender data is retained."""
        from . import Body
        from .moving import same_topology
        same_topology(self._bodies, bodies)
        copied = [Body(np.array(b.positions, copy=True), np.array(b.triangles, copy=True)) for b in bodies]
        with self._lock:
            if self._stopping.is_set() or self.state in {'failed', 'stopped'}:
                raise SolverError('The animation has stopped. Simulate it again.')
            if self._frame_busy or self._frame is not None or self._completed_frame is not None:
                raise SolverError("Keep the completed frame before simulating the next one.")
            self.revision += 1
            self._frame_busy = True
            poses = None if transforms is None else np.array(transforms, copy=True)
            cached = None if obstacles is None else np.array(obstacles, copy=True)
            self._frame = (frame, copied, np.array(matrix, copy=True), seconds, poses, cached, list(winds))
            self._frame_ready.set()

    def take_frame(self):
        with self._lock:
            frame, self._completed_frame = self._completed_frame, None
            return frame

    def _run_frames(self, backend, data, bodies, gravity, floor):
        simulation = None
        try:
            simulation = backend.start_animation(data, bodies, gravity, floor)
            refusals = 0
            blowing, self._wind = self._wind or [], None
            if blowing:
                simulation.set_wind(blowing)
            self.state = 'running'
            while not self._stopping.is_set():
                self._frame_ready.wait()
                if self._stopping.is_set():
                    break
                with self._lock:
                    frame, bodies, matrix, seconds, transforms, cached, winds = self._frame
                    self._frame = None
                    self._frame_ready.clear()
                if transforms is not None:
                    data.frame_before = getattr(data, 'frame_after', transforms)
                    data.frame_after = transforms
                if cached is not None:
                    data.cached_before = getattr(data, 'cached_after', cached)
                    data.cached_after = cached
                steps = simulation.begin_frame(bodies, matrix, seconds) if seconds else 0
                for step in range(steps):
                    if self._stopping.is_set():
                        break
                    fraction = (step + 1) / steps
                    if transforms is not None or cached is not None:
                        data.frame_fraction = fraction
                    if winds != blowing:
                        simulation.set_wind(_between(blowing, winds, fraction))
                    simulation.animation_step(fraction, seconds / steps)
                    self.steps += 1
                else:
                    if steps:
                        blowing = winds
                    positions = simulation.positions() if seconds or transforms is not None else np.array(data.positions, copy=True)
                    if not np.isfinite(positions).all():
                        raise SolverError(f"Frame {frame}: the cloth has invalid coordinates.")
                    from .moving import diagnostics
                    report = diagnostics(data, bodies, positions)
                    if report['inside']:
                        positions = simulation.relieve_frame()
                        if not np.isfinite(positions).all():
                            raise SolverError(f"Frame {frame}: the cloth has invalid coordinates.")
                        report = diagnostics(data, bodies, positions)
                    limited = simulation.animation_refusals()
                    report['limited'] = limited - refusals
                    refusals = limited
                    with self._lock:
                        self._completed_frame = frame, positions, report
                        self._frame_busy = False
            self.state = 'stopped'
        except Exception as error:
            self.error = str(error)
            self.state = 'failed'
        finally:
            if simulation is not None:
                simulation.close()

    def _hang(self, simulation, data, resting, revision):
        # Check movement over the same window even when large meshes need
        # smaller batches to keep Stop and the cloth tools responsive.
        dense = np.count_nonzero(~data.locked) > 2000
        batch = 1 if dense else _HANG_WINDOW
        iterations = _DENSE_LIMIT if dense else _HANG_LIMIT
        limit = _HANG_STILL * data.working_unit()
        before = positions = resting
        keep = True
        try:
            for count in range(batch, iterations + 1, batch):
                if self._stopping.is_set() or self.revision != revision:
                    break
                positions = simulation.hang(batch)
                with self._lock:
                    self._latest = positions
                if count % _HANG_WINDOW == 0:
                    if np.max(np.linalg.norm(positions - before, axis=1)) < limit:
                        break
                    before = positions
        except SolverError as error:
            # The sewn drape was already usable. Discard the entire pass.
            keep = False
            with self._lock:
                self._latest = resting
                if self.revision == revision:
                    self.hang_warning = ("Mesh too dense for the final pass" if "scratch budget" in str(error)
                                         else "Could not finish the final pass")
        finally:
            simulation.end_hang(keep)
        return positions if keep else resting

    def _drop(self, simulation, data, positions, revision, contact):
        """A tight gather can stop moving in midair. Solve the cloth together
        until it reaches the floor, then resume ordinary steps on contact.
        """
        height = positions[:, 2].min()
        while height > contact:
            positions = self._hang(simulation, data, positions, revision)
            if self._stopping.is_set() or self.revision != revision:
                return
            lower = positions[:, 2].min()
            if lower > contact and height - lower < _HANG_STILL * data.working_unit():
                raise SolverError("The cloth stopped above the floor. Pull it down or try a different particle distance.")
            height = lower

    def _run(self, backend, data, bodies, gravity, floor):
        simulation = None
        try:
            # Fixed seams (for example on Keep Still cloth) cannot pull together.
            movable = [i for i, (a, b) in enumerate(getattr(data, 'seams', ()))
                       if not (data.locked[a].all() and data.locked[b].all())]
            applied = 0. if movable else gravity
            simulation = backend.start(data, bodies, applied, floor)
            if self._iterations != 4:
                simulation.set_iterations(self._iterations)
            dt = 1 / self.substeps
            half_second = round(self.substeps / 2)
            sew_limit = 1 + round(_SEW_SECONDS * self.substeps)
            elapsed = 0.
            # Start can join close edges. Ask the solver before the first step,
            # including for a resumed drape or a pocket with a deliberate gap.
            self.sewing = bool(movable) and not simulation.sewn()
            assisting = False
            gaps = None
            mixed = self.sewing and len(movable) != len(data.seams)
            if mixed:
                # A blocked frozen seam can keep the whole outfit unjoined.
                # Only moving seams count for the wait, even on a restart.
                gaps = sewing.seam_gaps(data, sewing.details(data), movable)
                unit = data.working_unit()
                self.sewing = bool(gaps.measure(simulation.positions(), MAX_SEAM_GAP * unit, sewing=True).open.any())
            sewing_since = 0
            ramp = 0
            self.state = "running"
            groups = components(len(data.locked), data.triangles)
            labels = np.where(data.locked, -1, groups)
            active = np.unique(labels[labels >= 0])
            moving = [np.flatnonzero(labels == k) for k in active]
            contact = None
            if floor is not None and not bodies and not data.locked.any():
                contact = floor + data.thickness + .0015 * data.working_unit()
            pinned = bool(getattr(data, 'pins', ()))
            # Frozen edges still give a panel its size.
            still = self._still * max((np.linalg.norm(np.ptp(data.rest[groups == k], axis=0)) for k in active), default=0)
            before, since = None, 0
            blowing = False
            wanted_wind = applied_wind = None
            # A fabric edit restarts from the shown drape. Fit still refers
            # to the original pattern for the whole Simulate action.
            target = self.fit_target
            scale = self.shown_scale
            if scale != 1:
                scale = simulation.set_rest_scale(scale)
            steam_target = steam_scale = None
            while not self._stopping.is_set():
                with self._lock:
                    revision, held = self.revision, self._held
                    gravity_changed = self._gravity is not None
                    if gravity_changed:
                        gravity, self._gravity = self._gravity, None
                    if self._wind is not None:
                        wanted_wind, self._wind = self._wind, None
                    grab, self._grab = self._grab, None
                    fit, self._fit = self._fit, None
                    steam, self._steam = self._steam, None
                    pins, self._pins = self._pins, None
                    if grab is not None:
                        vertices, targets = grab
                        if vertices is None:
                            simulation.release()
                        else:
                            simulation.grab(vertices, targets)
                        before = None
                if pins is not None:
                    simulation.set_pins(pins)
                    pinned = bool(pins)
                    before = None
                if assisting and held:
                    # Let the user correct a late join without fighting the forces.
                    self.sewing, assisting, ramp = True, False, 0
                force = 0. if self.sewing else gravity
                if ramp:
                    force *= ramp / half_second
                    ramp = ramp + 1 if gravity and ramp < half_second else 0
                # An edit starts a fresh stall observation even at zero force.
                if gravity_changed or force != applied:
                    simulation.set_gravity(force)
                    applied = force
                    before = None
                wind = None if self.sewing else wanted_wind
                if wind is not applied_wind:
                    simulation.set_wind(wind or [])
                    applied_wind = wind
                    blowing = any(any(velocity) for velocity, _, _ in wind or [])
                    before = None
                if fit is not None:
                    target = fit
                    before = None
                if steam is not None:
                    steam_target = steam
                steaming = steam_target is not None and (steam_scale is None or not np.array_equal(steam_target, steam_scale))
                if steaming:
                    steam_scale = simulation.set_triangle_rest_scales(steam_target)
                    before = None
                fitting = False
                if target != scale:
                    requested = scale + float(np.clip(target - scale, -_FIT_RATE * dt, _FIT_RATE * dt))
                    previous = scale
                    scale = simulation.set_rest_scale(requested)
                    self.tight = scale > requested + 1e-8
                    fitting = abs(scale - previous) > 1e-8
                    if fitting:
                        before = None
                started = perf_counter()
                simulation.step(dt)
                self.steps += 1
                positions = simulation.positions()
                elapsed += perf_counter() - started
                self.step_ms = 1000 * elapsed / self.steps
                with self._lock:
                    self._latest = positions
                    self._latest_scale = self.rest_scale = scale
                    self._latest_steam = steam_scale
                    self._latest_progress = (self.steps, revision, held or fitting or steaming)
                if self.sewing:
                    if held or fitting or steaming or grab is not None or pins is not None or gravity_changed:
                        sewing_since = self.steps
                    joined = simulation.sewn()
                    # Weight can help a slow join once every moving seam is
                    # close enough to weld. Handling starts a fresh wait.
                    late = self.steps - sewing_since >= sew_limit
                    if not joined and (mixed or late):
                        if gaps is None:
                            gaps = sewing.seam_gaps(data, sewing.details(data), movable)
                            unit = data.working_unit()
                        remaining = gaps.measure(positions, MAX_SEAM_GAP * unit, sewing=True)
                        joined = mixed and not remaining.open.any()
                        assisting = (not joined and late and self.revision == revision
                                     and remaining.widest <= MAX_WELD_GAP * unit)
                    if joined or assisting:
                        self.sewing = False
                        ramp = 1
                    continue
                if assisting and simulation.sewn():
                    assisting = False
                since += 1
                if before is None:
                    before, since = positions, 0
                elif since == half_second:
                    moved = np.linalg.norm(positions - before, axis=1)
                    resting = simulation.sewn() and all(
                        np.percentile(moved[piece], 95) < still for piece in moving)
                    airborne = (resting and contact is not None and gravity < 0 and not pinned
                                and not blowing and positions[:, 2].min() > contact)
                    with self._lock:
                        resting = (resting and revision == self.revision and not held
                                   and not fitting and not steaming)
                        finish = resting and self._auto
                        self.hanging = finish and bool(moving) and not blowing
                        self.state = "settled" if resting and not finish and not airborne else "running"
                    before, since = positions, 0
                    if finish:
                        if airborne:
                            self._drop(simulation, data, positions, revision, contact)
                            self.hanging = False
                            before = None
                            continue
                        if self.hanging:
                            self._hang(simulation, data, positions, revision)
                        with self._lock:
                            self.hanging = False
                            if self.revision == revision and not self._stopping.is_set():
                                self.state = "settled"
                                self._lock.wait_for(lambda: self._stopping.is_set() or self.revision != revision)
                        before = None
            self.state = "stopped"
        except SolverError as error:
            self.error = str(error)
            self.state = "failed"
        except Exception as error:  # a thread has nowhere else to report this
            self.error = f"{type(error).__name__}: {error}"
            self.state = "failed"
        finally:
            with self._lock:
                self._grab = None
                self._held = False
                if simulation is not None:
                    try:
                        simulation.release()
                    finally:
                        simulation.close()
