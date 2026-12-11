# SPDX-License-Identifier: Apache-2.0
"""Named files the user saves in the extension's data folder.

Saved starters and saved fabrics are each a JSON file, with a small .blend
beside it for what only Blender can store.
"""

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from pathlib import Path

import bpy


def folder(kind, create=False):
    """The folder for one `kind` of saved file, such as "starters"."""
    try:
        path = bpy.utils.extension_path_user(__package__.rsplit(".blender", 1)[0], path=kind, create=create)
        if path:
            return Path(path)
    except ValueError:
        pass
    fallback = bpy.utils.user_resource("DATAFILES", path="designblender/" + kind, create=create)
    if fallback:
        return Path(fallback)
    path = Path.home() / ".designblender" / kind
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def clean_name(name, word, error):
    """The name as shown and compared. `word` says what is being named."""
    if not isinstance(name, str):
        raise error(f"Enter a name for the {word}")
    display = unicodedata.normalize("NFC", name.strip())
    if not display or not any(ch.isalnum() for ch in display):
        raise error(f"{word.capitalize()} name must include letters or numbers")
    return display


def stem(display, word):
    """A portable file name that differs for every name, in any language."""
    slug = re.sub(r"[^A-Za-z0-9-]+", "_", display).strip("_")[:48] or word
    return f"{slug}-{hashlib.sha256(display.encode('utf-8')).hexdigest()[:12]}"


def read_name(path, key, limit):
    """The saved name under `key`, or one made from the file name."""
    fallback = path.stem.replace("_", " ")
    try:
        if path.stat().st_size > limit:
            return fallback
        data = json.loads(path.read_bytes().decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return fallback
    name = data.get(key) if isinstance(data, dict) else None
    return name.strip() if isinstance(name, str) and name.strip() else fallback


def listing(where, cached, names, read):
    """Return ([(name, path), ...] sorted by name, new `cached`).

    `cached` comes from the last call and `names` is a dict kept by the caller,
    so a file is read again only after it changes.
    """
    key = str(where)
    files = []
    try:
        with os.scandir(where) as entries:
            for entry in entries:
                if not entry.name.endswith(".json") or entry.name.startswith("."):
                    continue
                try:
                    info = entry.stat()
                except OSError:
                    continue
                if entry.is_file():
                    files.append((entry.path, info.st_ino, info.st_mtime_ns, info.st_size))
    except OSError:
        return [], None
    files.sort()
    if cached is not None and cached[:2] == (key, files):
        return list(cached[2]), cached
    for old in [k for k in names if k[0].startswith(key) and k not in files]:
        del names[old]
    for file in files:
        if file not in names:
            names[file] = read(Path(file[0]))
    found = sorted(((names[file], Path(file[0])) for file in files),
                   key=lambda item: (item[0].casefold(), item[0], str(item[1])))
    return list(found), (key, files, found)


def write_json(path, payload, prefix):
    """Write all of the file or none of it."""
    text = json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix=prefix, suffix=".json", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        _remove(temporary)


def write_library(path, data, ending, prefix):
    """Save Blender data beside `path` and return the new file's name.

    Its name holds a digest of its contents, so a file already named by the
    JSON is never changed while the JSON is being replaced.
    """
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=prefix, suffix=".blend", delete=False) as stream:
            temporary = Path(stream.name)
        bpy.data.libraries.write(str(temporary), data, path_remap="ABSOLUTE", fake_user=True)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()[:16]
        name = f"{path.stem}.{digest}{ending}"
        os.replace(temporary, path.with_name(name))
        return name
    finally:
        _remove(temporary)


def _remove(temporary):
    if temporary is not None:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def owns(path, name, ending):
    """Whether `name` is a file write_library could have made for `path`."""
    return isinstance(name, str) and re.fullmatch(
        re.escape(path.stem) + r"\.[a-f0-9]{16}" + re.escape(ending), name) is not None


def remove_companions(path, ending, keep=None):
    """Delete the files saved beside `path`, except the one named `keep`."""
    for other in path.parent.glob(path.stem + ".*" + ending):
        if other.name != keep:
            other.unlink(missing_ok=True)
