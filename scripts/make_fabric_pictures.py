# SPDX-License-Identifier: Apache-2.0
"""Drape and render the picture of each built-in fabric.

Run from the repository folder after changing a preset or the swatch:
    blender -b --factory-startup --python scripts/make_fabric_pictures.py
Add `-- "Denim" "Velvet"` to make only those.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from designblender.blender import fabric_library_tools, fabric_look, fabric_swatch
from designblender.core import document, fabrics
from designblender.core.fabric_presets import ROUGHNESS

names = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else list(fabrics.PRESETS)
folder = fabric_library_tools.PICTURES
folder.mkdir(exist_ok=True)
for name in names:
    fabric = fabrics.add_fabric(document.new_garment("Pictures"), name)
    material = fabric_look._new(fabric)
    fabric_look.set_roughness(material, ROUGHNESS[name])
    path = folder / fabric_library_tools.picture_file(name)
    fabric_swatch.render(fabric, material, path)
    print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1000:.1f} KB", flush=True)
