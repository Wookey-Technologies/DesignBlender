# SPDX-License-Identifier: Apache-2.0
"""Stop waiting for sewing that no longer makes progress."""

import numpy as np

from . import SeamInfo, SolverError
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


class Progress:
    def __init__(self, data, unit=1.):
        self.limit = MAX_SEAM_GAP * unit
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
        self.history.reset()

    def update(self, seconds, positions, sewn):
        if self.held or not self.measure.seams or sewn():
            self.reset()
            return
        self.seconds += seconds
        step = cloth_ticks(self.seconds)
        if step < self.next_sample:
            return
        self.next_sample = step + self.history.SAMPLE
        gaps = self.measure.measure(positions())
        # Observe each seam separately. The display tolerance gives useful
        # closure an absolute scale, so vanishing residuals cannot keep waiting.
        # Native sewing is still pending even when display closure passes.
        pending = Gaps(gaps.maxima + self.limit, gaps.means + self.limit,
                       gaps.distances, np.ones(len(gaps.maxima), bool), gaps.widest)
        if not self.history.update(step, pending).all():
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
        elif gap <= self.limit:
            message += (f'The gaps are within {self.limit * 1000:g} mm, but the solver could not safely finish the join. '
                        'Contact or a fold may be in the way. ')
        else:
            message += 'A body part, another layer or the placement may be in the way. '
        raise SolverError(message + 'Move the pieces or pull the cloth, then Simulate again.')
