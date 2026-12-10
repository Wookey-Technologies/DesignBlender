# SPDX-License-Identifier: Apache-2.0
"""Runs a simulation in a background thread, so the caller stays responsive."""

import threading

import numpy as np

from . import SolverError, components

STEP = 1 / 120  # seconds of cloth time
# A piece is at rest when 95% of it moves less than this, in meters, over this
# many steps. A few points keep twitching, so a limit for all would never hold.
_STILL = 1e-3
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
            before, since = None, 0
            while not self._stopping.is_set():
                with self._lock:
                    gravity, self._gravity = self._gravity, None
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
                        np.percentile(moved[piece], 95) < _STILL for piece in moving)
                    with self._lock:
                        resting = resting and self._gravity is None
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
            if simulation is not None:
                simulation.close()
