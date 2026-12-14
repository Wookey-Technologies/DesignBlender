# SPDX-License-Identifier: Apache-2.0
"""Read collision geometry for the body measurements."""

import math


def parse_obj(text):
    positions, triangles = [], []
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.partition("#")[0].split()
        if not parts:
            continue
        if parts[0] == "v":
            # Some exporters append a weight or vertex color after XYZ.
            point = tuple(map(float, parts[1:4]))
            if len(point) != 3 or not all(map(math.isfinite, point)):
                raise ValueError(f"Expected three finite coordinates on OBJ line {number}")
            positions.append(point)
        elif parts[0] == "f":
            if len(parts) < 4:
                raise ValueError(f"Expected at least three vertices on OBJ line {number}")
            face = []
            for corner in parts[1:]:
                index = int(corner.split("/")[0])
                vertex = index - 1 if index > 0 else len(positions) + index
                if not 0 <= vertex < len(positions):
                    raise ValueError(f"Invalid vertex index {index} on OBJ line {number}")
                face.append(vertex)
            triangles.extend((face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1))
    if not triangles:
        raise ValueError("The OBJ has no faces")
    return positions, triangles
