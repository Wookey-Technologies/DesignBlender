# SPDX-License-Identifier: Apache-2.0
"""Snapshots for Blender fields whose Esc setter receives the original RNA value."""

from typing import NamedTuple

import numpy as np


def normalized(value):
    """Compare at RNA's float32 precision without rounding the saved document."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(np.float32(value))
    return tuple(float(np.float32(c)) for c in value)


class FieldEdit(NamedTuple):
    key: tuple
    original: object
    snapshot: object
    stamp: tuple
    playback: object = None

    def commit(self):
        if self.playback:
            from . import animation_cache
            animation_cache.commit_playback(self.playback)

    def continuing(self, key, stamp):
        """Other fields, documents or external edits end this edit."""
        if self.key == key and self.stamp == stamp:
            return self
        self.commit()

    def restores(self, value):
        return normalized(value) == self.original

    def advanced(self, stamp):
        return self._replace(stamp=stamp)
