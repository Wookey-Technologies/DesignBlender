# SPDX-License-Identifier: Apache-2.0
"""Runs a simulation in a background thread, so the caller stays responsive."""

import threading

import numpy as np

from . import SolverError

STEP = 1 / 120  # seconds of cloth time
# Cloth is at rest when 95% of it moves less than this, in meters, over this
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
        self._commands = {}  # name -> arguments; only the latest of each matters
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
        self._command("set_gravity", gravity)

    def grab(self, vertices, targets):
        self._command("grab", np.array(vertices), np.array(targets, float))

    def release(self):
        self._command("release")

    def stop(self, wait=True):
        """Stop after the current step. Starting can take seconds to stop."""
        self._stopping.set()
        if wait:
            self._thread.join()

    def alive(self):
        return self._thread.is_alive()

    def _command(self, name, *arguments):
        with self._lock:
            if name in ("grab", "release"):  # these replace each other
                self._commands.pop("grab", None)
                self._commands.pop("release", None)
            self._commands[name] = arguments

    def _run(self, backend, data, bodies, gravity, floor):
        simulation = None
        try:
            simulation = backend.start(data, bodies, gravity, floor)
            self.state = "running"
            before, since = None, 0
            while not self._stopping.is_set():
                with self._lock:
                    commands, self._commands = self._commands, {}
                for name, arguments in commands.items():
                    getattr(simulation, name)(*arguments)
                    before, self.state = None, "running"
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
                    resting = simulation.sewn() and np.percentile(moved, 95) < _STILL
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
