# SPDX-License-Identifier: Apache-2.0
"""Check distributed samples, including all frames of compressed Blender files."""

import io
from pathlib import Path
import re

import zstandard


def check_private_paths(path, extra=()):
    raw = path.read_bytes()
    if raw[:4] == b'\x28\xb5\x2f\xfd':
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw), read_across_frames=True) as reader:
            raw = reader.read()
    if path.suffix == '.blend':
        assert raw.startswith(b'BLENDER'), f'{path.name}: unreadable Blender file'
    home = str(Path.home()).encode()
    username = re.escape(Path.home().name.encode())
    # A drive prefix and one letter can occur by chance in packed textures.
    # Look for a complete path component or a drive root in a string.
    patterns = [re.escape(home), rb'/(?:Users/|home/|private/|tmp/|var/folders)',
                rb'(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+[A-Za-z0-9_. -]+(?=[\\/\x00\r\n\x22\x27]|$)',
                rb'(?:^|[\x00\s\x22\x27=])[A-Za-z]:[\\/]+(?=[\x00\r\n\x22\x27]|$)',
                rb'[\\/]' + username + rb'(?=[\\/\x00\r\n\x22\x27]|$)']
    patterns.extend(re.escape(str(p).encode()) for p in extra)
    assert not any(re.search(p, raw, re.IGNORECASE) for p in patterns), f'{path.name}: private path in file data'
