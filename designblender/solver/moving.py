# SPDX-License-Identifier: Apache-2.0
"""Surface frames for animation. No rig, species or body axis is assumed."""

import numpy as np

from ..core import measure
from . import Body, SolverError


def same_topology(before, after):
    if (len(before) != len(after) or any(
            a.positions.shape != b.positions.shape or not np.array_equal(a.triangles, b.triangles)
            for a, b in zip(before, after))):
        raise SolverError("The body changed its topology. Keep the same points and faces throughout the animation.")
    if any(not np.isfinite(b.positions).all() for b in after):
        raise SolverError("The animated body has invalid coordinates.")


def surface(bodies):
    vertices, triangles, offset = [], [], 0
    for body in bodies:
        vertices.append(body.positions)
        triangles.append(body.triangles + offset)
        offset += len(body.positions)
    return (np.concatenate(vertices), np.concatenate(triangles)) if bodies else (
        np.empty((0, 3)), np.empty((0, 3), int))


def diagnostics(data, bodies, positions):
    from ..core import checks
    from . import components
    inside, deepest = set(), 0
    for body in bodies:
        labels = components(len(body.positions), body.triangles)
        for label in np.unique(labels):
            chosen = body.triangles[labels[body.triangles[:, 0]] == label]
            ids, remap = np.unique(chosen, return_inverse=True)
            if len(chosen):
                finding = checks.check_body_penetration(body.positions[ids], remap.reshape(-1, 3), positions)
                inside.update(finding.vertices.tolist())
                deepest = max(deepest, finding.detail['deepest'])
    crossing = checks.check_cloth_crossings(positions, data.triangles, data.seams)
    report = dict(inside=len(inside), crossings=crossing.detail['pairs'], deepest_mm=deepest*1000)
    if getattr(data, 'garments', []):
        report['garment_inside'] = [sum(region.start <= v < region.stop for v in inside) for region in data.garments]
    return report


def basis(corners):
    u = corners[:, 1] - corners[:, 0]
    n = np.cross(u, corners[:, 2] - corners[:, 0])
    u /= np.maximum(np.linalg.norm(u, axis=1)[:, None], 1e-30)
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-30)
    return np.stack((u, np.cross(n, u), n), axis=2)


def _closest_faces(points, corners):
    """Exact nearest faces in batches. Bound the search with a point on
    each block of neighboring faces, then discard boxes farther away.
    """
    centers = corners.mean(axis=1)
    count = len(corners)
    blocks = 1
    while count > 32 * blocks:
        blocks *= 2
    ids = np.arange(blocks * ((count+blocks-1)//blocks)) % count
    ids = ids.reshape(1, -1)
    while len(ids) < blocks:
        xyz = centers[ids]
        axis = np.ptp(xyz, axis=1).argmax(axis=1)
        along = xyz[np.arange(len(ids)), :, axis]
        order = np.argpartition(along, ids.shape[1]//2, axis=1)
        ids = np.take_along_axis(ids, order, axis=1).reshape(len(ids)*2, -1)
    low, high = corners.min(axis=1)[ids].min(axis=1), corners.max(axis=1)[ids].max(axis=1)
    sample = centers[ids[:, 0]]
    faces = np.empty(len(points), int)
    batch = max(1, 65536 // blocks)
    for start in range(0, len(points), batch):
        p = points[start:start+batch, None]
        limit = np.sum((p - sample)**2, axis=2).min(axis=1)
        gap = np.maximum(0, np.maximum(low - p, p - high))
        row, block = np.nonzero(np.sum(gap**2, axis=2) <= limit[:, None] * (1+1e-12) + 1e-20)
        row = np.repeat(row, ids.shape[1])
        candidates = ids[block].ravel()
        best = np.full(len(p), np.inf)
        chosen = np.full(len(p), count)
        for offset in range(0, len(row), 65536):
            i, j = row[offset:offset+65536], candidates[offset:offset+65536]
            query = p[i, 0]
            feet, _ = measure.tri_closest_features(query, *corners[j].transpose(1, 0, 2))
            # Match nearest_triangle's rounding and first-face tie break.
            # A tie on an edge can have two different surface normals.
            distance = np.linalg.norm(feet - query, axis=1)
            previous = best.copy()
            np.minimum.at(best, i, distance)
            chosen[best < previous] = count
            nearest = distance == best[i]
            np.minimum.at(chosen, i[nearest], j[nearest])
        faces[start:start+len(p)] = chosen
    return faces


class Binding:
    def __init__(self, points, bodies, clearance=None):
        vertices, triangles = surface(bodies)
        corners = vertices[triangles]
        points = np.asarray(points, float).reshape(-1, 3)
        faces = _closest_faces(points, corners)
        self.triangles = triangles[faces]
        tri = corners[faces]
        feet, _ = measure.tri_closest_features(points, *tri.transpose(1, 0, 2))
        self.weights = np.empty_like(points)
        for row, face, foot in zip(self.weights, tri, feet):
            uv = np.linalg.lstsq((face[1:] - face[0]).T, foot - face[0], rcond=None)[0]
            row[:] = 1 - uv.sum(), *uv
        if clearance is None:
            self.offsets = (basis(tri).transpose(0, 2, 1) @ (points-feet)[:, :, None])[:, :, 0]
        else:
            self.offsets = np.zeros_like(points)
            self.offsets[:, 2] = clearance

    def positions(self, bodies):
        vertices, _ = surface(bodies)
        corners = vertices[self.triangles]
        return (np.einsum('ij,ijk->ik', self.weights, corners)
                + np.einsum('ijk,ik->ij', basis(corners), self.offsets))


class Motion:
    def __init__(self, data, bodies, clearance, unit=None):
        self.data, self.bodies = data, bodies
        self.holds = None
        if bodies and data.holds:
            gaps = clearance
            if data.layers:
                if unit is None:
                    unit = data.working_unit()
                levels = np.unique(data.layers)
                ranks = np.searchsorted(levels, data.layers)
                vertex_rank = np.zeros(len(data.positions), int)
                np.maximum.at(vertex_rank, data.triangles.ravel(), np.repeat(ranks, 3))
                held = np.concatenate([h.vertices for h in data.holds])
                gap = data.thickness + .0015 * unit
                gaps = clearance + vertex_rank[held]*gap
            self.holds = Binding(np.concatenate([h.reference for h in data.holds]), bodies, gaps)
        self.pins = []
        from .point_holds import body_target
        for pin in data.pins:
            points = pin.target + pin.offsets
            if pin.body and bodies and pin.distributed:
                # A waistband can wrap all the way around a body. Bind each
                # point to its own face, even when the center is inside.
                self.pins.append(Binding(points, bodies, clearance))
            elif pin.body and bodies:
                points = body_target(pin.target, bodies, clearance) + pin.offsets
                self.pins.append(Binding(points, bodies))
            else:
                self.pins.append(points)

    def targets(self, bodies, matrix):
        ids, stiffness, positions = [], [], []
        groups = getattr(self.data, 'frame_groups', None)
        matrices = None
        if groups is not None:
            fraction = self.data.frame_fraction
            matrices = self.data.frame_before * (1-fraction) + self.data.frame_after * fraction
        for pin, binding in zip(self.data.pins, self.pins):
            transform = matrix if matrices is None else matrices[next(
                i for i, region in enumerate(groups) if region.start <= pin.patch.vertices[0] < region.stop)]
            points = (binding.positions(bodies) if isinstance(binding, Binding)
                      else binding @ transform[:3, :3].T + transform[:3, 3])
            ids.extend(pin.patch.vertices)
            stiffness.extend(pin.patch.stiffness)
            positions.extend(points)
        if matrices is None:
            frozen = self.data.positions @ matrix[:3, :3].T + matrix[:3, 3]
        else:
            frozen = np.empty_like(self.data.positions)
            for region, transform in zip(groups, matrices):
                frozen[region] = self.data.positions[region] @ transform[:3, :3].T + transform[:3, 3]
        for region in getattr(self.data, 'cached_regions', []):
            fraction = self.data.frame_fraction
            frozen[region] = (self.data.cached_before[region] * (1-fraction)
                              + self.data.cached_after[region] * fraction)
        return ids, stiffness, np.asarray(positions).reshape(-1, 3), frozen


def _local_frames(before, after, triangles, vertices):
    """Rigid fit of each listed vertex's one-ring from before to after: rotation, centers."""
    pairs = np.concatenate([triangles[:, [i, j]] for i in range(3) for j in range(3)])
    order = np.argsort(pairs[:, 0], kind='stable')
    pairs = pairs[order]
    wanted = np.zeros(len(before), bool)
    wanted[vertices] = True
    pairs = pairs[wanted[pairs[:, 0]]]
    slot = np.full(len(before), -1)
    slot[vertices] = np.arange(len(vertices))
    owner = slot[pairs[:, 0]]
    count = np.bincount(owner, minlength=len(vertices))[:, None]
    center_a = np.zeros((len(vertices), 3))
    center_b = np.zeros((len(vertices), 3))
    np.add.at(center_a, owner, before[pairs[:, 1]])
    np.add.at(center_b, owner, after[pairs[:, 1]])
    center_a /= np.maximum(count, 1)
    center_b /= np.maximum(count, 1)
    da = before[pairs[:, 1]] - center_a[owner]
    db = after[pairs[:, 1]] - center_b[owner]
    covariance = np.zeros((len(vertices), 3, 3))
    np.add.at(covariance, owner, da[:, :, None] * db[:, None, :])
    u, _, vt = np.linalg.svd(covariance)
    sign = np.ones((len(vertices), 3))
    sign[:, 2] = np.sign(np.linalg.det(np.transpose(vt, (0, 2, 1)) @ np.transpose(u, (0, 2, 1))))
    sign[sign == 0] = 1
    rotation = np.transpose(vt, (0, 2, 1)) @ (sign[:, :, None] * np.transpose(u, (0, 2, 1)))
    return rotation, center_a, center_b


def reachable_travel(before, after, near, cloth, motion, contact, ignore):
    """Largest approach this frame, relative to the body carrying the cloth, of a face that can reach it.

    Cloth rides on its closest body part, so a limb swinging past does not
    need small steps unless it can come within `contact` of the cloth, and
    neither does the part the cloth rests on. Each cloth point is followed in
    the local frame of its nearest body point, with its own expected `motion`,
    against every body face as it was at the start of the frame. Travel at or
    below `ignore` is already covered and is not searched for.
    """
    ids = np.flatnonzero(near)
    if not len(ids) or not len(cloth):
        return 0.
    a, b = before.positions, after.positions
    triangles = before.triangles[np.any(near[before.triangles], axis=1)]
    # Nearest near body point for each cloth point, in blocks.
    carrier = np.empty(len(cloth), int)
    for start in range(0, len(cloth), 256):
        block = cloth[start:start+256]
        d2 = ((block[:, None, :] - a[ids][None]) ** 2).sum(axis=2)
        carrier[start:start+256] = ids[np.argmin(d2, axis=1)]
    carriers, group = np.unique(carrier, return_inverse=True)
    group = group.ravel()
    rotation, center_a, center_b = _local_frames(a, b, before.triangles, carriers)
    corners = a[triangles]
    middle = corners.mean(axis=1)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-30)
    size = np.linalg.norm(corners - middle[:, None], axis=2).max(axis=1)
    worst = float(ignore)
    for k in range(len(carriers)):
        own = np.flatnonzero(group == k)
        points = cloth[own]
        carried = (points - center_a[k]) @ rotation[k].T + center_b[k]
        drift = points + motion[own] - carried  # cloth motion relative to its carrier
        moved = (b[triangles] - ((corners - center_a[k]) @ rotation[k].T + center_b[k])).mean(axis=1)
        # The largest relative travel any pair from this group can have.
        bound = np.linalg.norm(moved, axis=1) + np.linalg.norm(drift, axis=1).max()
        spread = np.linalg.norm(points - points.mean(axis=0), axis=1).max()
        reach = np.linalg.norm(middle - points.mean(axis=0), axis=1) - size - spread
        faces = np.flatnonzero((bound > worst) & (reach < bound + contact))
        if not len(faces):
            continue
        relative = drift[:, None, :] - moved[None, faces, :]  # cloth path against each face
        # Only motion toward a face can carry cloth through it; sliding along
        # the surface the cloth rests on keeps its contact.
        side = np.einsum('pfj,fj->pf', points[:, None, :] - middle[None, faces], normal[faces])
        travel = -np.einsum('pfj,fj->pf', relative, normal[faces]) * np.where(side < 0, -1, 1)
        pi, fi = np.nonzero(travel > worst)
        if len(pi):
            # A path that stays farther than `contact` from the face's bounding sphere cannot reach it.
            offset = middle[faces[fi]] - points[pi]
            path = relative[pi, fi]
            along = np.clip(np.einsum('ij,ij->i', offset, path) / np.maximum(np.einsum('ij,ij->i', path, path), 1e-30), 0, 1)
            keep = np.linalg.norm(offset - path * along[:, None], axis=1) - size[faces[fi]] < contact
            pi, fi = pi[keep], fi[keep]
        if not len(pi):
            continue
        samples = np.maximum(2, np.ceil(np.linalg.norm(relative[pi, fi], axis=1) / (.5 * contact)).astype(int) + 1)
        repeat = np.repeat(np.arange(len(pi)), samples)
        first = np.cumsum(samples) - samples
        fraction = (np.arange(len(repeat)) - first[repeat]) / (samples[repeat] - 1)
        path = points[pi[repeat]] + relative[pi[repeat], fi[repeat]] * fraction[:, None]
        tri = corners[faces[fi[repeat]]]
        foot, _ = measure.tri_closest_features(path, tri[:, 0], tri[:, 1], tri[:, 2])
        close = np.linalg.norm(path - foot, axis=1) < contact
        if close.any():
            worst = max(worst, float(travel[pi, fi][np.unique(repeat[close])].max()))
    return worst if worst > ignore else 0.


class PosePath:
    """Interpolate the rigid part without shrinking a turning body."""
    def __init__(self, before, after):
        self.before, self.after = before, after
        self.center = before.positions.mean(axis=0)
        self.target = after.positions.mean(axis=0)
        a, b = before.positions-self.center, after.positions-self.target
        u, _, vt = np.linalg.svd(a.T @ b)
        sign = np.eye(3)
        sign[2, 2] = np.linalg.det(vt.T @ u.T)
        rotation = vt.T @ sign @ u.T
        self.rotation = rotation
        self.residual = b - a @ rotation.T
        cosine = np.clip((np.trace(rotation)-1)/2, -1, 1)
        axis = np.array((rotation[2, 1]-rotation[1, 2], rotation[0, 2]-rotation[2, 0],
                         rotation[1, 0]-rotation[0, 1]))
        sine = np.linalg.norm(axis)/2
        self.angle = np.arctan2(sine, cosine)
        if sine < 1e-8 and cosine < 0:
            _, vectors = np.linalg.eigh(rotation+rotation.T)
            axis = vectors[:, -1]
        self.axis = axis / max(np.linalg.norm(axis), 1e-30)

    def deformation(self, near, radius):
        relative_travel = np.linalg.norm(self.residual[near], axis=1).max(initial=0)
        return float(max(self.shape_change(near, radius), relative_travel))

    def shape_change(self, near, radius):
        """Stretch and local turning of the body near the cloth, as a distance."""
        triangles = self.before.triangles
        selected = np.any(near[triangles], axis=1)
        ids = triangles[selected]
        if not len(ids):
            return 0
        a = self.before.positions[ids]
        b = (self.after.positions-self.target) @ self.rotation + self.center
        b = b[ids]
        edges_a = np.roll(a, -1, axis=1)-a
        edges_b = np.roll(b, -1, axis=1)-b
        strain = np.abs(np.linalg.norm(edges_b, axis=2)-np.linalg.norm(edges_a, axis=2)).max(initial=0)
        frames_a, frames_b = basis(a), basis(b)
        turning = np.linalg.norm(frames_b-frames_a, axis=1).max(initial=0)
        # About one degree of local turning per step, independent of travel.
        return float(strain + 12.5*radius*turning)

    def rotation_at(self, fraction):
        angle, axis = self.angle*fraction, self.axis
        skew = np.array(((0, -axis[2], axis[1]), (axis[2], 0, -axis[0]), (-axis[1], axis[0], 0)))
        return np.eye(3) + np.sin(angle)*skew + (1-np.cos(angle))*(skew @ skew)

    def body(self, fraction):
        if fraction == 1:
            return self.after
        rotation = self.rotation_at(fraction)
        points = ((self.before.positions-self.center) @ rotation.T
                  + self.center*(1-fraction) + self.target*fraction + self.residual*fraction)
        return Body(points, self.before.triangles)
