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


class Runner:
    """Start it, poll `take_positions` and `state`, then call `stop`.

    `state` is "starting", "running", "settled", "stopped" or "failed".
    Settled means the seams are closed and the cloth has come to rest; it keeps
    running, and goes back to "running" if something moves it again.
    """

    def __init__(self, backend, data, bodies=(), gravity=-9.81, floor=None):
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
        self._grab = None
        self._pins = None
        self._held = False
        self._latest = None
        self._latest_scale = 1.0
        self._latest_progress = (0, 0, False)
        self._fit = None
        self._thread = threading.Thread(
            target=self._run, args=(backend, data, bodies, gravity, floor), daemon=True)
        self._thread.start()

    def take_positions(self):
        """The newest positions, or None if there are none since last time."""
        with self._lock:
            latest, self._latest = self._latest, None
            if latest is not None:
                self.shown_scale = self._latest_scale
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

    def set_gravity(self, gravity):
        with self._lock:
            self.revision += 1
            self._gravity = gravity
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
        if wait:
            self._thread.join()

    def alive(self):
        return self._thread.is_alive()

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
            while not self._stopping.is_set():
                with self._lock:
                    revision, held = self.revision, self._held
                    gravity, self._gravity = self._gravity, None
                    grab, self._grab = self._grab, None
                    fit, self._fit = self._fit, None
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
                if fit is not None:
                    target = fit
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
                    self._latest_progress = (self.steps, revision, held or fitting)
                since += 1
                if before is None:
                    before, since = positions, 0
                elif since == _STILL_STEPS:
                    moved = np.linalg.norm(positions - before, axis=1)
                    resting = simulation.sewn() and all(
                        np.percentile(moved[piece], 95) < still for piece in moving)
                    with self._lock:
                        resting = (resting and self._gravity is None
                                   and self._grab is None and not self._held
                                   and self._pins is None
                                   and self._fit is None and not fitting)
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
