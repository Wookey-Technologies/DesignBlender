# SPDX-License-Identifier: Apache-2.0
"""Runs a simulation in a background thread, so the caller stays responsive."""

import threading

import numpy as np

from . import SolverError, components

STEP = 1 / 120  # seconds of cloth time
# The garment is at rest when 95% of every piece moves less than this fraction of
# the largest piece's diagonal, over this many steps: about 1 mm for a skirt.
# A few points keep twitching, so a limit for all would never hold.
_STILL = 1.5e-3
_STILL_STEPS = 60
_FIT_RATE = .10  # at most ten percentage points per second of cloth time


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
    Settled means the seams are closed and the cloth has come to rest; it keeps
    running, and goes back to "running" if something moves it again.
    """

    def __init__(self, backend, data, bodies=(), gravity=-9.81, floor=None, animation=False, winds=()):
        self.state = "starting"
        self.error = ""
        self.steps = 0
        self.revision = self.shown_revision = self.shown_steps = 0
        self.shown_busy = False
        self.fit_target = self.rest_scale = self.shown_scale = 1.0
        self.tight = False
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._gravity = None  # a change the thread has not applied yet
        self._wind = list(winds) or None  # as above; still air needs no call
        self._grab = None
        self._pins = None
        self._held = False
        self._latest = None
        self._latest_scale = 1.0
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

    def set_fit(self, scale):
        if not np.isfinite(scale) or not .3 <= scale <= 1.5:
            raise SolverError("Fit must be between 30% and 150%.")
        with self._lock:
            if self._stopping.is_set() or self.state in {"failed", "stopped"}:
                return
            if scale != self.fit_target:
                self.revision += 1
                self._fit = self.fit_target = scale
                self.tight = False
                if self.state == "settled":
                    self.state = "running"

    def set_steam(self, scales):
        values = np.array(scales, dtype=float, copy=True)
        if values.shape != self._steam_locked.shape:
            raise SolverError('Steam needs one size for each cloth triangle')
        values[self._steam_locked] = 1
        with self._lock:
            if self._stopping.is_set() or self.state in {'failed', 'stopped'}:
                return
            self._steam = values
            self.revision += 1
            if self.state == 'settled':
                self.state = 'running'

    def set_gravity(self, gravity):
        with self._lock:
            self.revision += 1
            self._gravity = gravity
            if self.state == "settled":
                self.state = "running"

    def set_wind(self, winds):
        """Replace every wind: (velocity in m/s, gusts, seed) each."""
        with self._lock:
            self.revision += 1
            self._wind = list(winds)
            if self.state == "settled":
                self.state = "running"

    def grab(self, vertices, targets):
        """Hold these points at the latest targets; discard older requests."""
        with self._lock:
            if self._stopping.is_set() or self.state in {"failed", "stopped"}:
                return
            self._grab = (np.array(vertices, copy=True), np.array(targets, copy=True))
            self.revision += 1
            self._held = True
            if self.state == "settled":
                self.state = "running"

    def release(self):
        """Let go, including a grab the thread has not applied yet."""
        with self._lock:
            self.revision += 1
            if self.state not in {"failed", "stopped"}:
                self._grab = (None, None)
            self._held = False

    def set_pins(self, pins):
        """Replace persistent holds at the next step, including an empty list."""
        with self._lock:
            self.revision += 1
            self._pins = list(pins)
            if self.state == "settled":
                self.state = "running"

    def stop(self, wait=True):
        """Stop after the current step. Starting can take seconds to stop."""
        self._stopping.set()
        self._frame_ready.set()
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

    def _run(self, backend, data, bodies, gravity, floor):
        simulation = None
        try:
            simulation = backend.start(data, bodies, gravity, floor)
            self.state = "running"
            groups = components(len(data.locked), data.triangles)
            labels = np.where(data.locked, -1, groups)
            active = np.unique(labels[labels >= 0])
            moving = [np.flatnonzero(labels == k) for k in active]
            # Frozen edges still give a panel its size.
            still = _STILL * max((np.linalg.norm(np.ptp(data.rest[groups == k], axis=0)) for k in active), default=0)
            before, since = None, 0
            target = scale = 1.0
            steam_target = steam_scale = None
            while not self._stopping.is_set():
                with self._lock:
                    revision, held = self.revision, self._held
                    gravity, self._gravity = self._gravity, None
                    wind, self._wind = self._wind, None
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
                    before = None
                if gravity is not None:
                    simulation.set_gravity(gravity)
                    before = None
                if wind is not None:
                    simulation.set_wind(wind)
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
                    requested = scale + float(np.clip(target - scale, -_FIT_RATE * STEP, _FIT_RATE * STEP))
                    previous = scale
                    scale = simulation.set_rest_scale(requested)
                    self.tight = scale > requested + 1e-8
                    fitting = abs(scale - previous) > 1e-8
                    if fitting:
                        before = None
                simulation.step(STEP)
                self.steps += 1
                positions = simulation.positions()
                with self._lock:
                    self._latest = positions
                    self._latest_scale = self.rest_scale = scale
                    self._latest_steam = steam_scale
                    self._latest_progress = (self.steps, revision, held or fitting or steaming)
                since += 1
                if before is None:
                    before, since = positions, 0
                elif since == _STILL_STEPS:
                    moved = np.linalg.norm(positions - before, axis=1)
                    resting = simulation.sewn() and all(
                        np.percentile(moved[piece], 95) < still for piece in moving)
                    with self._lock:
                        resting = (resting and self._gravity is None and self._wind is None
                                   and self._grab is None and not self._held
                                   and self._pins is None
                                   and self._fit is None and not fitting
                                   and self._steam is None and not steaming)
                        self.state = "settled" if resting else "running"
                    before, since = positions, 0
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
