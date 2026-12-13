# SPDX-License-Identifier: Apache-2.0
"""Write the two body meshes for the CLI examples in docs/guide/agents.md."""

from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import odd_avatars

folder = Path("build")
folder.mkdir(exist_ok=True)
person = odd_avatars.skin(odd_avatars.person(), voxel=.025)
animal = odd_avatars.skin(odd_avatars.four_legs())
for name, mesh in [("person", person), ("animal", animal)]:
    bpy.data.libraries.write(str((folder / (name + ".blend")).resolve()), {mesh})
