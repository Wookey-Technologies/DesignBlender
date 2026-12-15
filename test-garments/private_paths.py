# SPDX-License-Identifier: Apache-2.0
"""Check distributed samples, including all frames of compressed Blender files."""

import io
from pathlib import Path
import re

import zstandard


def _drive_path(raw):
    # A drive and a few random bytes can occur in packed textures. Check a
    # complete UTF-8 name, including punctuation allowed in Windows folders.
    drive = rb'(?:file:///|(?<![A-Za-z0-9_/\\]))[A-Za-z]:[\\/]+'
    path = drive + rb'[^<>:"|?*\x00-\x1f]+(?=[\x00\r\n\x22\x27]|$)'
    return any(match[0].decode('utf-8', errors='surrogateescape').isprintable()
               for match in re.finditer(path, raw, re.IGNORECASE))


def check_private_paths(path, extra=()):
    raw = path.read_bytes()
    if raw[:4] == b'\x28\xb5\x2f\xfd':
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw), read_across_frames=True) as reader:
            raw = reader.read()
    if path.suffix == '.blend':
        assert raw.startswith(b'BLENDER'), f'{path.name}: unreadable Blender file'
    home = str(Path.home()).encode()
    username = re.escape(Path.home().name.encode())
    patterns = [re.escape(home), rb'/(?:Users/|home/|private/|tmp/|var/folders)',
                rb'(?:^|[\x00\s\x22\x27=])[A-Za-z]:[\\/]+(?=[\x00\r\n\x22\x27]|$)',
                rb'[\\/]' + username + rb'(?=[\\/\x00\r\n\x22\x27]|$)']
    patterns.extend(re.escape(str(p).encode()) for p in extra)
    private = _drive_path(raw) or any(re.search(p, raw, re.IGNORECASE) for p in patterns)
    assert not private, f'{path.name}: private path in file data'
