# SPDX-License-Identifier: Apache-2.0
"""Places on the body that cloth is tacked to, found again in any pose."""

import hashlib

import numpy as np

from ..core import measure, placement, tacks
from ..core.document import BodyPoint
from . import shape_object, store

NEAR = .05  # of the body's largest dimension: the farthest a tack moves to a new body


def surface(context, obj):
    """(fingerprint of its faces, points in the scene, triangles) of the body as shown."""
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        digest = hashlib.sha256(str(len(mesh.vertices)).encode())
        for items, name in ((mesh.loops, 'vertex_index'), (mesh.polygons, 'loop_total')):
            values = np.empty(len(items), np.int32)
            items.foreach_get(name, values)
            digest.update(values.tobytes())
        points = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get('co', points)
        matrix = np.array(evaluated.matrix_world)
        mesh.calc_loop_triangles()
        triangles = np.empty(len(mesh.loop_triangles) * 3, np.int32)
        mesh.loop_triangles.foreach_get('vertices', triangles)
        return (digest.hexdigest()[:16], points.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3],
                triangles.reshape(-1, 3))
    finally:
        evaluated.to_mesh_clear()


def make(root, fingerprint, triangle, weights, point):
    """The BodyPoint for a place on one of the body's triangles."""
    inverse = np.linalg.inv(np.array(shape_object.world_matrix(root)))
    weights = np.asarray(weights, float)
    return BodyPoint(fingerprint, tuple(int(v) for v in triangle), tuple(float(w) for w in weights / weights.sum()),
                     tuple(float(v) for v in inverse[:3, :3] @ point + inverse[:3, 3]))


def flip_places(context, garment, piece_ids):
    """Read the current body ends of tacks on cloth that is about to flip."""
    held = [tack for tack in garment.tacks if tack.body is not None
            and tacks.ends(garment, tack)[0][0].id in piece_ids]
    if not held:
        return None, {}
    obj = context.scene.designblender.body
    if obj is None:
        raise placement.PlacementError('Choose the body before flipping cloth tacked to it')
    found = surface(context, obj)
    fingerprint, points, triangles = found
    if not len(triangles) or any(tack.body.mesh != fingerprint for tack in held):
        raise placement.PlacementError('Place the tacks on the selected body before flipping this cloth')
    return found, {tack.a: tacks.place(tack.body, points) for tack in held}


def keep_flipped(root, garment, found, places):
    """Bind reflected body ends to their new triangles so they follow later poses."""
    if not places:
        return
    fingerprint, points, triangles = found
    corners = points[triangles]
    size = np.ptp(corners.reshape(-1, 3), axis=0).max()
    for tack in garment.tacks:
        if tack.a not in places:
            continue
        target = places[tack.a]
        feet, _ = measure.tri_closest_features(target, *corners.transpose(1, 0, 2))
        distance = np.linalg.norm(feet - target, axis=1)
        face = int(np.argmin(distance))
        if distance[face] > NEAR * size:
            raise placement.PlacementError('A flipped tack would miss the body. Remove it, flip the cloth, then place it again')
        tri = corners[face]
        uv = np.linalg.lstsq((tri[1:] - tri[0]).T, feet[face] - tri[0], rcond=None)[0]
        tack.body = make(root, fingerprint, triangles[face], np.r_[1 - uv.sum(), uv], feet[face])


def resolve(context, root, garment, obj):
    """({tack ID: place in the scene}, {tack ID: new BodyPoint}, warnings).

    A posed or moved body keeps every tack. On another mesh, each goes to the
    nearest place to where it was, or is removed if that is too far away.
    """
    held = [tack for tack in garment.tacks if tack.b is None
            and tacks.ends(garment, tack)[0][0].state == 'active']
    if not held:
        return {}, {}, []
    if obj is None:
        return {}, {}, ['No body is selected. Tacks to the body will not hold.']
    fingerprint, points, triangles = surface(context, obj)
    if not len(triangles):
        return {}, {}, []  # reading the body for collisions says what is wrong
    size = np.ptp(points[triangles].reshape(-1, 3), axis=0).max()
    matrix = np.array(shape_object.world_matrix(root))
    places, moved, warnings = {}, {}, []
    for tack in held:
        if tack.body.mesh == fingerprint:
            places[tack.id] = tacks.place(tack.body, points)
            point = make(root, fingerprint, tack.body.vertices, tack.body.weights, places[tack.id])
            if not np.allclose(point.position, tack.body.position, rtol=0, atol=1e-9):
                moved[tack.id] = point
            continue
        name = tacks.ends(garment, tack)[0][0].name
        before = matrix[:3, :3] @ tack.body.position + matrix[:3, 3]
        corners = points[triangles]
        feet, _ = measure.tri_closest_features(before, *corners.transpose(1, 0, 2))
        distance = np.linalg.norm(feet - before, axis=1)
        face = int(np.argmin(distance))
        if distance[face] > NEAR * size:
            moved[tack.id] = None
            warnings.append(f'{name}: a tack to the body was removed, because {obj.name} is too far from its place. '
                            'Place it again on this body.')
            continue
        tri = corners[face]
        uv = np.linalg.lstsq((tri[1:] - tri[0]).T, feet[face] - tri[0], rcond=None)[0]
        places[tack.id] = feet[face]
        moved[tack.id] = make(root, fingerprint, triangles[face], np.r_[1 - uv.sum(), uv], feet[face])
        warnings.append(f'{name}: a tack to the body moved to the nearest place on {obj.name}. Check that it is right.')
    return places, moved, warnings


def keep(root, places, moved):
    """Save the latest places on the body, including a moved or posed body."""
    if not moved:
        return
    garment = store.load(root)
    for tack_id, point in moved.items():
        if point is None:
            tacks.delete(garment, [tack_id])
            continue
        # Applying the garment's size can have changed its Empty since.
        tacks.set_body(garment, tack_id, make(root, point.mesh, point.vertices, point.weights, places[tack_id]))
    store.save(root, garment)
