# SPDX-License-Identifier: Apache-2.0
"""Bundled Python: measure 50,000 stitches at 4096 and save a sample picture."""

import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

from designblender.core.stitches import Segments
from designblender.export import texture_bake as bake


def main():
    y, x = np.indices((200, 250))
    centers = np.column_stack(((x.ravel() + .5) / 250, (y.ravel() + .5) / 200))
    angle = np.arange(len(centers)) * .73
    arm = .0014 * np.column_stack((np.cos(angle), np.sin(angle)))
    thread = Segments(np.stack((centers - arm, centers + arm), axis=1), np.full(50000, .0003),
                      np.tile((.9, .5, .12), (50000, 1)), np.full(50000, 'thread'))
    look = bake.Look((.025, .08, .14), thread=thread)
    square = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], float)
    start = time.perf_counter()
    atlas = bake.bake([SimpleNamespace(grain=.73)], square, np.array([0, 0]), square, [look], 4096)
    seconds = time.perf_counter() - start
    folder = ROOT / 'build'
    folder.mkdir(exist_ok=True)
    (folder / 'sansar_stitches.png').write_bytes(bake.png(atlas))
    (folder / 'sansar_stitches_detail.png').write_bytes(bake.png(atlas[1800:2056, 1800:2056]))
    metrics = dict(stitches=50000, texture_size=4096, bake_seconds=seconds)
    (folder / 'sansar_stitches_measurement.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))
    assert seconds < 8, metrics
    assert np.any(atlas[2000, :, 0] > 150)


if __name__ == '__main__':
    main()
