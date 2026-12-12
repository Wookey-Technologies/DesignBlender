# SPDX-License-Identifier: Apache-2.0
"""Incremental standard PC2 files; only complete samples enter the header."""

import hashlib
import os
import struct

import numpy as np

_HEADER = struct.Struct('<12siiffi')


class Writer:
    def __init__(self, path, points):
        self.path, self.points, self.count = os.fspath(path), points, 0
        self.file = open(path, 'w+b')
        self.digest = hashlib.sha256()
        self.file.write(_HEADER.pack(b'POINTCACHE2\0', 1, points, 0, 1, 0))

    def append(self, positions):
        sample = np.asarray(positions, dtype='<f4')
        if sample.shape != (self.points, 3) or not np.isfinite(sample).all():
            raise ValueError('The animation frame has invalid cloth points.')
        self.file.seek(0, os.SEEK_END)
        raw = sample.tobytes()
        self.file.write(raw)
        self.digest.update(raw)
        self.file.flush()
        self.count += 1
        self.file.seek(28)
        self.file.write(struct.pack('<i', self.count))
        self.file.flush()

    def close(self):
        self.file.close()


def verify(path, points, frames, digest=None):
    """Check a complete recording, including a replacement with the same point count."""
    with open(path, 'rb') as stream:
        header = stream.read(_HEADER.size)
        if len(header) != _HEADER.size:
            raise ValueError('The animation cache is incomplete.')
        signature, version, count, start, rate, length = _HEADER.unpack(header)
        if (signature, version, start, rate) != (b'POINTCACHE2\0', 1, 0, 1):
            raise ValueError('The animation cache is damaged.')
        if count != points:
            raise ValueError('The animation was recorded for another mesh.')
        if length != frames or os.fstat(stream.fileno()).st_size != _HEADER.size + count * length * 12:
            raise ValueError('The animation cache is incomplete.')
        if digest and hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError('The animation cache was replaced or damaged.')


def sample(path, frame):
    with open(path, 'rb') as stream:
        header = stream.read(32)
        if len(header) != 32:
            raise ValueError('The garment animation cache is incomplete. Simulate it again.')
        signature, version, count, start, rate, frames = _HEADER.unpack(header)
        if signature != b'POINTCACHE2\0' or version != 1 or count <= 0 or frames <= 0 or rate <= 0:
            raise ValueError('The garment animation cache is damaged. Simulate it again.')
        time = np.clip((frame - start) / rate, 0, frames - 1)
        first, last = int(np.floor(time)), int(np.ceil(time))
        stream.seek(32 + first * count * 12)
        raw = stream.read((last-first+1) * count * 12)
        if len(raw) != (last-first+1) * count * 12:
            raise ValueError('The garment animation cache is incomplete. Simulate it again.')
        values = np.frombuffer(raw, dtype='<f4')
        values = values.reshape(-1, count, 3).astype(float)
        return values[0] * (1 - (time-first)) + values[-1] * (time-first)
