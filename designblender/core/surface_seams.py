# SPDX-License-Identifier: Apache-2.0
"""Starting sides and placement for cloth sewn onto another cloth surface."""

import numpy as np

from . import cloth_scale
from .meshing import MeshError


def supports(garment, mesh, positions, chains, selected=()):
    """Yield the sewn-on points, supporting points and chosen surface normals.

    Between two internal lines, the one selected piece is sewn on. Otherwise
    the lower layer supports the higher one, as in the solver.
    """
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
        if all(any(len(f) == 2 for f in row) for row in incident):
            chosen = [piece.id in selected for piece in pieces]
            if chosen[0] != chosen[1]:
                base = int(chosen[0])
            elif pieces[0].layer != pieces[1].layer:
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
    """Part coincident sewn surfaces before collision chooses a side.

    The sewn-on piece moves. If it is frozen, its support moves away instead.
    Move each support before the pieces that follow it.
    """
    positions = np.asarray(positions, float)
    frozen = [garment.piece(pid).state == 'frozen' for pid in mesh.pieces]
    moves, dependencies = {}, {}
    for chain, attached, base, normal in supports(garment, mesh, positions, chains):
        owner, support = int(mesh.vertex_piece[attached[0]]), int(mesh.vertex_piece[base[0]])
        if owner == support or frozen[owner] and frozen[support]:
            continue
        piece, other = (support, owner) if frozen[owner] else (owner, support)
        moves.setdefault(piece, []).append((chain, attached, base, normal, frozen[owner]))
        dependencies.setdefault(piece, set()).add(other)
    if moves:
        positions = positions.copy()
        tolerance = 1e-5 * cloth_scale.mesh_unit(mesh)
    while moves:
        piece = next((p for p in moves if not dependencies[p].intersection(moves)), next(iter(moves)))
        lift = np.zeros(3)
        for chain, attached, base, normal, support_moves in moves.pop(piece):
            delta = positions[attached]-positions[base]
            height = np.einsum('ij,ij->i', delta, normal)
            tangent = delta-height[:, None]*normal
            if np.linalg.norm(tangent, axis=1).max() < tolerance:
                for direction, clearance in zip(-normal if support_moves else normal, chain.gap-height):
                    lift += direction*max(0, clearance-direction @ lift)
        positions[mesh.vertex_piece == piece] += lift
    return positions


def rigid_frame(rest, target, normal=None):
    """Closest free placement. A straight seam needs a front to set the tilt."""
    flat = np.column_stack((rest, np.zeros(len(rest))))
    center, goal = flat.mean(0), target.mean(0)
    covariance = (flat-center).T @ (target-goal)
    if normal is not None and np.linalg.matrix_rank(covariance, tol=1e-10) < 2:
        covariance[2] += normal*max(np.sum((flat-center)**2), 1e-6)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.eye(3)
    sign[2, 2] = np.linalg.det(u @ vt)
    rotation = (u @ sign @ vt).T
    return rotation, goal-rotation @ center


def placements(garment, mesh, positions, selected, world_to_local=None):
    """Fit selected pieces to sewn lines; convert meter gaps to the positions' frame."""
    groups = {}
    inverse = np.eye(3) if world_to_local is None else np.asarray(world_to_local, float)
    for chain, attached, base, normal in supports(garment, mesh, positions, mesh.chains, selected):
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
        flat = np.concatenate([r[0] for r in rows])
        target = np.concatenate([r[1] for r in rows])
        normal = np.mean([r[2] for r in rows], axis=0)
        result[pid] = rigid_frame(flat, target, normal)
    if not result:
        raise MeshError("Select a piece sewn to an internal line on another piece first.")
    return result
