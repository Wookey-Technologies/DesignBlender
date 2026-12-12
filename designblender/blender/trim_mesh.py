# SPDX-License-Identifier: Apache-2.0
"""Fabric cords and folded strips on the evaluated cloth."""
from . import fabric_look, graphic_look, surface_parts
from ..core import fabrics, trims

MARK = 'designblender_trim'
_HAS = 'designblender_has_trim'
_MATERIALS = 'designblender_trim_materials'
_COLORS = 'designblender_trim_colors'
_SLOTS = 'designblender_trim_slots'
NAME = 'Piping and Binding'
ROUGHNESS = .8
SHARED = False
LIVE = True
BOTH = True
SELECTABLE = True

from .surface_parts import refresh, moved, _tick


def find(root):
    return surface_parts.find(root, MARK)


def items(garment):
    owners = garment.edge_owners()
    result = []
    for trim in garment.trims:
        spans = trims._cord_spans(garment, trim.spans) if trim.kind == 'piping' else trim.spans
        used = dict.fromkeys(trim.fabric or garment.piece(getattr(s, 'piece', owners[s.edge][0].id)).fabric or garment.default_fabric for s in spans)
        result.extend((trim.id+'.'+fid, trim.color, trim.name) for fid in used)
    return result


def geometry(garment, surface, cache):
    mesh, keys = trims.on_surface(garment, surface, cache)
    slots = {sid: i for i, (sid, _, _) in enumerate(items(garment))}
    cache['uv'] = mesh.uv
    cache['faces'] = mesh.faces
    topology = tuple(cache['rings'])
    if cache.get('topology') != topology:
        cache.pop('clearance_faces', None)
    cache['topology'] = topology
    return mesh.positions, mesh.faces, [slots[sid+'.'+fid] for sid, fid in keys]


def new_material(root, sid, name):
    from . import store
    garment = store.load(root)
    fid = sid.partition('.')[2]
    source = fabric_look.material(root, fid) or fabric_look.ensure(root, fabrics.find_fabric(garment, fid))
    mat = source.copy()
    graphic_look.refresh(root, garment, mat, set(), [])
    mat.name = name
    mat['designblender_trim_fabric'] = fid
    return mat


def update_material(root, sid, mat):
    # Keep the fabric image and its real-world repeat size live. Hand-assigned
    # trim materials keep their own nodes and mapping.
    fid = sid.partition('.')[2]
    if mat.get('designblender_trim_fabric') != fid:
        return
    source = fabric_look.material(root, fid)
    src, dst = fabric_look.node(source, fabric_look.TEXTURE), fabric_look.node(mat, fabric_look.TEXTURE)
    if src and dst:
        fabric_look.set_image(mat, src.image)
        fabric_look.set_width(mat, fabric_look.width(source))


def color_material(mat, color):
    from ..core.document import Fabric
    fabric_look._color(mat, Fabric('', '', color=color))


def deform(obj, source):
    from . import finish_armature
    finish_armature.follow_surface(obj, source)


def clearance(root, source, positions, cache, *, collision=None):
    """Keep the profile outside the body, using its current pose when attached."""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    import bpy
    from . import finish_armature, finish_clearance, finished_mesh, shape_object, store
    from ..core import checks
    if not len(positions):
        return positions
    rig = source.get(finish_armature._RIG)
    if collision is not None:
        bp, bt = collision.positions, collision.triangles
        stamp = None  # a new pose for each frame of a recording
    elif rig:
        target = bpy.context.scene.designblender.body
        if not target or not any(m.type == 'ARMATURE' and m.object == rig for m in target.modifiers):
            return positions
        current = finish_clearance.read()
        if current is None:
            return positions
        bp, bt = current.positions, current.triangles
        stamp = (rig.session_uid, hash(bp.tobytes()), hash(bt.tobytes()))
    else:
        collision = source.data.get(finish_clearance._BODY) if source.get(finished_mesh.MARK) else None
        if collision is None:
            return positions
        world = np.array(shape_object.world_matrix(source))
        stamp = (collision.session_uid, tuple(world.ravel()))
        bp = finish_clearance._positions(collision) @ world[:3, :3].T + world[:3, 3]
        bt = finish_clearance._triangles(collision)
    if stamp is None or cache.get('collision_stamp') != stamp:
        tree = BVHTree.FromPolygons(bp.tolist(), bt.tolist(), all_triangles=True)
        cache.update(collision_stamp=stamp, collision_tree=tree,
                     collision_surface=(bp, bt, checks._body_normals(bp, bt)[:4]))
    positions = positions.copy()
    rings = cache['rings']
    group = np.concatenate([np.repeat(np.arange(count)+sum(n for _, n, _ in rings[:i]), ring)
                            for i, (_, count, ring) in enumerate(rings)])
    # Test face centers too: a chord between clear points can cut into a curved body.
    faces = cache.get('clearance_faces')
    if faces is None:
        faces = np.array([face for face in cache['faces'] if len(face) == 4], int)
        cache['clearance_faces'] = faces
    margin = max(1e-6, max(t.width for t in store.load(root).trims)*.01)
    for _ in range(3):
        centers = positions[faces].mean(axis=1)
        distance, normal = finish_clearance._signed(cache['collision_tree'],
            np.concatenate((positions, centers)), cache['collision_surface'])
        if distance.min() >= margin:
            break
        required = np.zeros(int(group.max())+1)
        np.maximum.at(required, group, np.maximum(0, margin-distance[:len(positions)]))
        np.maximum.at(required, group[faces].ravel(), np.repeat(np.maximum(0, margin-distance[len(positions):]), 4))
        for start, count, ring in rings:
            stop = start+count*ring
            direction = normal[start:stop].reshape(count, ring, 3).mean(axis=1)
            direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-30)
            depth = required[group[start:stop:ring]]
            positions[start:stop] += np.repeat(direction*depth[:, None], ring, axis=0)
    return positions
