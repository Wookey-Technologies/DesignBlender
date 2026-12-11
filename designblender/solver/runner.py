# SPDX-License-Identifier: Apache-2.0
"""Runs a simulation in a background thread, so the caller stays responsive."""

import threading

import numpy as np

from . import SolverError, components

STEP = 1 / 120  # seconds of cloth time
# A piece is at rest when 95% of it moves less than 5% of its particle spacing.
# A few points keep twitching, so a limit for all would never hold.
_STILL_STEPS = 60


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
        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._gravity = None  # a change the thread has not applied yet
        self._grab = None
        self._held = False
        self._latest = None
        self._thread = threading.Thread(
            target=self._run, args=(backend, data, bodies, gravity, floor), daemon=True)
        self._thread.start()

    def take_positions(self):
        """The newest positions, or None if there are none since last time."""
        with self._lock:
            latest, self._latest = self._latest, None
        return latest

    def set_gravity(self, gravity):
        with self._lock:
            self._gravity = gravity
            if self.state == "settled":
                self.state = "running"

    def grab(self, vertices, targets):
        """Hold these points at the latest targets; discard older requests."""
        with self._lock:
            if self._stopping.is_set() or self.state in {"failed", "stopped"}:
                return
            self._grab = (np.array(vertices, copy=True), np.array(targets, copy=True))
            self._held = True
            if self.state == "settled":
                self.state = "running"

    def release(self):
        """Let go, including a grab the thread has not applied yet."""
        with self._lock:
            if self.state not in {"failed", "stopped"}:
                self._grab = (None, None)
            self._held = False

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
            labels = np.where(data.locked, -1, components(len(data.locked), data.triangles))
            moving = [np.flatnonzero(labels == k) for k in np.unique(labels[labels >= 0])]
            edges = data.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
            lengths = np.linalg.norm(data.rest[edges[:, 0]] - data.rest[edges[:, 1]], axis=1)
            still = {k: .05 * np.median(lengths[labels[edges[:, 0]] == k])
                     for k in np.unique(labels[labels >= 0])}
            before, since = None, 0
            while not self._stopping.is_set():
                with self._lock:
                    gravity, self._gravity = self._gravity, None
                    grab, self._grab = self._grab, None
                    if grab is not None:
                        vertices, targets = grab
                        if vertices is None:
                            simulation.release()
                        else:
                            simulation.grab(vertices, targets)
                        before = None
                if gravity is not None:
                    simulation.set_gravity(gravity)
                    before = None
                simulation.step(STEP)
                self.steps += 1
                positions = simulation.positions()
                with self._lock:
                    self._latest = positions
                since += 1
                if before is None:
                    before, since = positions, 0
                elif since == _STILL_STEPS:
                    moved = np.linalg.norm(positions - before, axis=1)
                    resting = simulation.sewn() and all(
                        np.percentile(moved[piece], 95) < still[labels[piece[0]]] for piece in moving)
                    with self._lock:
                        resting = (resting and self._gravity is None
                                   and self._grab is None and not self._held)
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
