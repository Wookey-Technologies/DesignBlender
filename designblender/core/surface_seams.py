# SPDX-License-Identifier: Apache-2.0
"""Starting sides and placement for cloth sewn onto another cloth surface."""

import numpy as np

from .meshing import MeshError


def supports(garment, mesh, positions, chains):
    """Yield the sewn-on points, supporting points and chosen surface normals."""
    chains = [c for c in chains if c.gap]
    if not chains:
        return
    faces = {}
    for tri in mesh.triangles:
        for a, b in zip(tri, np.roll(tri, -1)):
            faces.setdefault(tuple(sorted((a, b))), []).append(tri)
    for chain in chains:
        sides = (chain.a, chain.b)
        incident = [[faces.get(tuple(sorted((a, b))), []) for a, b in zip(side, side[1:])]
                    for side in sides]
        pieces = [garment.piece(mesh.pieces[mesh.vertex_piece[side[0]]]) for side in sides]
        base = 1 if any(len(f) == 2 for f in incident[1]) else 0
        if all(any(len(f) == 2 for f in row) for row in incident) and pieces[0].layer != pieces[1].layer:
            base = int(pieces[1].layer < pieces[0].layer)
        if not incident[base] or any(not f for f in incident[base]):
            raise MeshError(f"{pieces[0].name} and {pieces[1].name}: the sewing line leaves the cloth. Move it inside the piece.")
        triangles = np.array([f[0] for f in incident[base]])
        p = positions[triangles]
        normal = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-30)
        normal = np.concatenate((normal, normal[-1:]))
        delta = positions[sides[1-base]]-positions[sides[base]]
        side = np.sum(delta*normal)
        if pieces[0].layer != pieces[1].layer:
            sign = 1 if pieces[1-base].layer > pieces[base].layer else -1
        else:
            sign = np.sign(side) if abs(side) > 1e-8 else 1
        yield chain, sides[1-base], sides[base], normal*sign


def separate(garment, mesh, positions, chains):
    """Lift coincident sewn-on pieces before collision chooses a side."""
    positions = np.asarray(positions, float)
    moves = {}
    for chain, attached, base, normal in supports(garment, mesh, positions, chains):
        owner = int(mesh.vertex_piece[attached[0]])
        if owner == mesh.vertex_piece[base[0]] or garment.piece(mesh.pieces[owner]).state == 'frozen':
            continue
        delta = positions[attached]-positions[base]
        height = np.einsum('ij,ij->i', delta, normal)
        tangent = delta-height[:, None]*normal
        if np.linalg.norm(tangent, axis=1).max() < 1e-5 and height.min() < chain.gap:
            moves.setdefault(owner, []).extend(normal*(chain.gap-height)[:, None])
    if not moves:
        return positions
    result = positions.copy()
    for owner, values in moves.items():
        result[mesh.vertex_piece == owner] += np.mean(values, axis=0)
    return result


def placements(garment, mesh, positions, selected, world_to_local=None):
    """Fit selected pieces to sewn lines; convert meter gaps to the positions' frame."""
    groups = {}
    inverse = np.eye(3) if world_to_local is None else np.asarray(world_to_local, float)
    for chain, attached, base, normal in supports(garment, mesh, positions, mesh.chains):
        pid = mesh.pieces[mesh.vertex_piece[attached[0]]]
        if pid in selected and mesh.vertex_piece[attached[0]] != mesh.vertex_piece[base[0]]:
            incident = mesh.triangles[np.isin(mesh.triangles, base[:2]).sum(axis=1) == 2][0]
            p = positions[incident]
            front = np.cross(p[1]-p[0], p[2]-p[0])
            front /= max(np.linalg.norm(front), 1e-30)
            outside = normal @ inverse
            outside /= np.maximum(np.linalg.norm(outside, axis=1)[:, None], 1e-30)
            offset = outside @ inverse.T * chain.gap
            groups.setdefault(pid, []).append((mesh.rest[attached], positions[base]+offset, front))
    result = {}
    for pid, rows in groups.items():
        flat = np.column_stack((np.concatenate([r[0] for r in rows]), np.zeros(sum(len(r[0]) for r in rows))))
        target = np.concatenate([r[1] for r in rows])
        center, goal = flat.mean(0), target.mean(0)
        covariance = (flat-center).T @ (target-goal)
        normal = np.mean([r[2] for r in rows], axis=0)
        if np.linalg.matrix_rank(covariance, tol=1e-10) < 2:
            covariance[2] += normal*max(np.sum((flat-center)**2), 1e-6)
        u, _, vt = np.linalg.svd(covariance)
        sign = np.eye(3)
        sign[2, 2] = np.linalg.det(u @ vt)
        rotation = (u @ sign @ vt).T
        result[pid] = rotation, goal-rotation @ center
    if not result:
        raise MeshError("Select a piece sewn to an internal line on another piece first.")
    return result
