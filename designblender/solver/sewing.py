# SPDX-License-Identifier: Apache-2.0
"""Stop waiting for sewing that no longer makes progress."""

import numpy as np

from . import SeamInfo, SolverError
from ..core.finish import MAX_WELD_GAP
from ..core.meshing import SeamChain
from ..core.seam_gaps import MAX_SEAM_GAP, Gaps, SeamGaps, StallHistory


def details(data):
    if data.seam_info:
        if len(data.seam_info) != len(data.seams):
            raise SolverError('Each sewing run needs its own seam information.')
        return data.seam_info
    return [SeamInfo(f'seam {i + 1}', 'Cloth seam',
                    tuple(float(np.linalg.norm(np.diff(data.rest[side], axis=0), axis=1).sum())
                          for side in (a, b))) for i, (a, b) in enumerate(data.seams)]


def seam_gaps(data, info, runs):
    """Measure just these sewing runs, including the clearance of surface stitches."""
    chains = [SeamChain(info[i].id, *data.seams[i], gap=info[i].gap) for i in runs]
    layers = np.zeros(len(data.rest), int)
    if len(data.layers):
        layers[data.triangles.ravel()] = np.repeat(data.layers, 3)
    return SeamGaps(chains, data.triangles, layers)


def cloth_ticks(seconds):
    """The seam display and the solver both sample at 120 ticks per second."""
    return int(seconds * 120 + 1e-8)


class MovingSeams:
    """Only moving joins hold back gravity and wind, even in an outfit."""

    def __init__(self, data):
        self.data = data
        self.runs = [i for i, (a, b) in enumerate(getattr(data, 'seams', ()))
                     if not (data.locked[a].all() and data.locked[b].all())]
        self.surface = any(s.gap for s in getattr(data, 'seam_info', ()))
        self.measure = None

    def pending(self, simulation, positions=None):
        if not self.runs or simulation.sewn():
            return False
        # A restarted surface stitch can still be within its clearance
        # even when the solver wants another construction step.
        if len(self.runs) == len(self.data.seams) and not self.surface:
            return True
        # A fixed seam can block the common weld. Moving edges must meet
        # exactly, except for the intended clearance of surface stitches.
        if self.measure is None:
            self.measure = seam_gaps(self.data, details(self.data), self.runs)
            self.limit = MAX_SEAM_GAP * self.data.working_unit()
        if positions is None:
            positions = simulation.positions()
        return bool(self.measure.measure(positions, self.limit, sewing=True).open.any())


class Progress:
    def __init__(self, data, unit=1.):
        self.limit = MAX_SEAM_GAP * unit
        self.weld_limit = MAX_WELD_GAP * unit
        info = details(data)
        self.info = {s.id: s for s in info}
        self.unequal = {s.id for s in info if abs(s.lengths[0] - s.lengths[1])
                        > .05 * max(min(s.lengths), 1e-12)}
        self.measure = seam_gaps(data, info, range(len(info)))
        self.history = StallHistory()
        self.held = False
        self.reset()

    def reset(self):
        self.seconds = 0.
        self.next_sample = 0
        self.samples = []
        self.retry = self.stalled = None
        self.history.reset()

    def _closing_again(self, step):
        # A seam can be closing steadily after a fold briefly pinched it
        # narrower. Check the trend over the most recent two seconds.
        second = self.history.WINDOW // 3
        recent = [v for s, v in self.samples if s >= step - 2 * second]
        first, middle, last = np.array_split(recent, 3)
        a, b, c = first.mean(0), middle.mean(0), last.mean(0)
        return ((a > b) & (b > c) & (c < a * (1 - self.history.MOTION))).any()

    def update(self, seconds, positions, sewn, weld=None):
        """Sample and act immediately when there is no queue of edits."""
        self.observe(seconds, positions, sewn)
        self.finish(sewn, weld)

    def observe(self, seconds, positions, sewn):
        if self.held or not self.measure.seams or sewn():
            self.reset()
            return
        self.seconds += seconds
        step = cloth_ticks(self.seconds)
        if step < self.next_sample:
            return
        # Keep accumulated seconds consistent with the rounded tick at 60 Hz.
        self.seconds = max(self.seconds, step / 120)
        # The first sample belongs to tick zero, at every substep rate.
        step -= step % self.history.SAMPLE
        self.next_sample = step + self.history.SAMPLE
        points = positions()
        gaps = self.measure.measure(points)
        # A trapped fold can keep returning to the same small gap.
        # Compare recent lows, but report the actual gap below.
        # Add the display tolerance so tiny residuals cannot keep it going.
        values = np.array([gaps.maxima, gaps.means]) + self.limit
        if step >= self.history.WARMUP:
            self.samples.append((step, values))
            while self.samples[0][0] < step - self.history.WINDOW:
                self.samples.pop(0)
            values = np.minimum.reduce([v for _, v in self.samples])
        pending = Gaps(values[0], values[1], gaps.distances, np.ones(len(gaps.maxima), bool), gaps.widest)
        if self.history.update(step, pending).all() and not self._closing_again(step):
            self.stalled = gaps
        if step >= self.history.WARMUP + self.history.WINDOW and gaps.widest <= self.weld_limit:
            self.retry = points

    def finish(self, sewn, weld, *, conflict=False):
        """An edit since the observation cancels both the retry and the stop."""
        points, self.retry = self.retry, None
        gaps, self.stalled = self.stalled, None
        if points is not None and weld is not None and not conflict:
            weld(MAX_WELD_GAP)
            if sewn():
                self.reset()
                return points
        if gaps is None:
            return
        mismatched = [i for i, sid in enumerate(self.measure.seams)
                      if sid in self.unequal and gaps.maxima[i] > self.limit]
        index = max(mismatched, key=lambda i: gaps.maxima[i]) if mismatched else int(gaps.maxima.argmax())
        info = self.info[self.measure.seams[index]]
        gap = gaps.maxima[index]
        width = f'{gap * 1000:.2f}' if self.limit == MAX_SEAM_GAP else f'{gap * 1000:.3g}'
        message = f'{info.stop_prefix}{width} mm. '
        a, b = info.lengths
        if info.id in self.unequal:
            message += (f'The pattern edges have different lengths ({a * 100:.1f} cm and {b * 100:.1f} cm). '
                        'Check their lengths or intended gathering. ')
        elif conflict:
            raise SolverError(message + 'Some frozen edges cannot meet. Align them or unfreeze a piece, then Simulate again.')
        elif gaps.widest <= self.weld_limit:
            message += (f'The gaps are within {self.weld_limit * 1000:g} mm, but the solver could not safely finish the join. '
                        'Contact or a fold may be in the way. ')
        else:
            message += 'A body part, another layer or the placement may be in the way. '
        raise SolverError(message + 'Move the pieces or pull the cloth, then Simulate again.')
