# SPDX-License-Identifier: Apache-2.0
"""Small garments shared by tests."""
import numpy as np

from designblender.core.document import Edge, Garment, Pair, Piece, Seam, Span, new_garment, piece_edges


def add_rectangle(garment: Garment, name: str, width: float, height: float) -> Piece:
    """Edges run bottom, right, top, left."""
    corners = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)]
    points = {garment.new_id("point"): corner for corner in corners}
    ids = list(points)
    outline = [Edge(garment.new_id("edge"), ids[i], ids[(i + 1) % 4]) for i in range(4)]
    piece = Piece(garment.new_id("piece"), name, points, outline)
    garment.pieces.append(piece)
    return piece


def two_panels() -> Garment:
    """Two equal rectangles sewn along both sides."""
    garment = new_garment("Two panels")
    front = add_rectangle(garment, "Front", 0.5, 0.6)
    back = add_rectangle(garment, "Back", 0.5, 0.6)
    for side in (1, 3):
        a, b = front.outline[side].id, back.outline[side].id
        garment.seams.append(Seam(garment.new_id("seam"), [Span(a)], [Span(b)]))
    return garment


def pair_up(garment: Garment) -> Pair:
    a, b = garment.pieces[:2]
    match = dict(zip(a.points, b.points))
    for ours, theirs in ((piece_edges(a), piece_edges(b)), (a.lines, b.lines), (a.notches, b.notches)):
        match.update((x.id, y.id) for x, y in zip(ours, theirs))
    pair = Pair(garment.new_id("pair"), a.id, b.id, match=match)
    garment.pairs.append(pair)
    return pair


def assert_outward(test, vertices, faces, slots):
    """Check that every closed shape in a mesh has its faces turned outward."""
    owner = list(range(len(vertices)))

    def find(v):
        while owner[v] != v:
            owner[v] = v = owner[owner[v]]
        return v
    for face in faces:
        for v in face[1:]:
            owner[find(v)] = find(face[0])
    volumes = {}
    for face in faces:
        first, *rest = (np.asarray(vertices[v]) - vertices[find(face[0])] for v in face)
        for a, b in zip(rest, rest[1:]):
            volumes[find(face[0])] = volumes.get(find(face[0]), 0) + first @ np.cross(a, b)
    test.assertTrue(volumes)
    test.assertGreater(min(volumes.values()), 0)
