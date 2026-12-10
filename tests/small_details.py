# SPDX-License-Identifier: Apache-2.0
"""Garment-sized outlines for the small-detail measurements."""
import math

from designblender.core.document import Edge, Piece, new_garment


CASES = ("plain", "clipped", "dart10", "dart15", "dart20", "curves", "short", "step")


def pattern(case, distance):
    garment = new_garment(case)
    garment.particle_distance = distance
    corners = [(0, 0), (0.3, 0), (0.3, 0.4), (0, 0.4)]
    if case == "clipped":
        corners = [(0.003, 0), (0.3, 0), (0.3, 0.4), (0, 0.4), (0, 0.003)]
    elif case.startswith("dart"):
        half = 0.12 * math.tan(math.radians(int(case[4:])) / 2)
        corners = [(0, 0), (0.15 - half, 0), (0.15, 0.12), (0.15 + half, 0),
                   (0.3, 0), (0.3, 0.4), (0, 0.4)]
    elif case == "curves":
        corners = [(0, 0), (0.3, 0), (0.3, 0.22), (0.24, 0.37),
                   (0.18, 0.4), (0.12, 0.33), (0, 0.33)]
    elif case == "short":
        corners = [(0, 0), (0.003, 0), (0.3, 0), (0.3, 0.4), (0, 0.4)]
    elif case == "step":
        corners = [(0, 0), (0.148, 0), (0.148, 0.003), (0.152, 0.003),
                   (0.152, 0), (0.3, 0), (0.3, 0.4), (0, 0.4)]
    points = {garment.new_id("point"): p for p in corners}
    ids = list(points)
    edges = [Edge(garment.new_id("edge"), a, b) for a, b in zip(ids, ids[1:] + ids[:1])]
    if case == "curves":
        edges[2].start_handle, edges[2].end_handle = (-0.075, 0.01), (-0.04, -0.04)
        edges[4].start_handle, edges[4].end_handle = (-0.005, -0.05), (0.04, 0)
        edges[5].start_handle, edges[5].end_handle = (-0.04, 0), (0.04, 0)
    garment.pieces.append(Piece(garment.new_id("piece"), case, points, edges))
    return garment
