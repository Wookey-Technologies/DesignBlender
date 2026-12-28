# SPDX-License-Identifier: Apache-2.0
"""Fabric cords and folded strips on the evaluated cloth."""
from . import fabric_look, fabric_maps, fabric_solid, graphic_look, surface_parts
from ..core import fabrics, trims

MARK = 'designblender_trim'
_HAS = 'designblender_has_trim'
_MATERIALS = 'designblender_trim_materials'
_COLORS = 'designblender_trim_colors'
_SLOTS = 'designblender_trim_slots'
_METALLIC = 'designblender_trim_metallic'
_ROUGHNESS = 'designblender_trim_roughness'
# The note of the last copied value, and how to read and write it.
_FINISH = ((_ROUGHNESS, fabric_look.roughness, fabric_look.set_roughness),
           (_METALLIC, fabric_look.metallic, fabric_look.set_metallic))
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


def _source_material(root, fid):
    from . import colorway_look, finished_mesh
    if root.get(finished_mesh._SHOW):
        finished = finished_mesh.find(root)
        if finished and finished.get(finished_mesh._COLORWAY):
            return colorway_look.material(root, fid, finished[finished_mesh._COLORWAY])
    return fabric_look.material(root, fid)


def new_material(root, sid, name):
    from . import pucker_look, store
    garment = store.load(root)
    fid = sid.partition('.')[2]
    source = _source_material(root, fid) or fabric_look.ensure(root, fabrics.find_fabric(garment, fid))
    mat = source.copy()
    pucker_look.remove(mat)
    fabric_solid.discard(mat)
    graphic_look.refresh(root, garment, mat, set(), [])
    mat.name = name
    mat['designblender_trim_fabric'] = fid
    mat[_METALLIC] = fabric_look.metallic(source)
    return mat


def update_material(root, sid, mat):
    # Keep the fabric image and its real-world repeat size live. Hand-assigned
    # trim materials keep their own nodes and mapping.
    fid = sid.partition('.')[2]
    if mat.get('designblender_trim_fabric') != fid:
        return
    source = _source_material(root, fid)
    src, dst = fabric_look.node(source, fabric_look.TEXTURE), fabric_look.node(mat, fabric_look.TEXTURE)
    if src and dst:
        fabric_look.set_image(mat, src.image)
        surface = fabric_look.node(source, fabric_look.SURFACE)
        target = fabric_look.node(mat, fabric_look.SURFACE)
        if not surface or not target:
            return
        # Follow the fabric while the trim still has the value it copied last.
        # One changed by hand stays.
        for key, read, write in _FINISH:
            value, copied = read(source), _copied(mat, source, key)
            if read(mat) == copied:
                if copied != value:
                    write(mat, value)
                copied = value
            if mat.get(key) != copied:
                mat[key] = copied
        if fabric_maps.different_back(mat) != fabric_maps.different_back(source):
            fabric_maps.set_back(mat, fabric_maps.different_back(source))
        for key in fabric_maps.slots(source)[1:]:
            image = fabric_maps.image(source, key)
            if image != fabric_maps.image(mat, key):
                fabric_maps.set_image(mat, key, image)
            if image and not key.endswith('texture'):
                _copy_value(fabric_maps.strength(source, key), fabric_maps.strength(mat, key))
        if fabric_maps.different_back(source):
            for socket in (fabric_maps.back_color, fabric_maps.back_roughness):
                _copy_value(socket(source), socket(mat))
        fabric_look.set_width(mat, fabric_look.width(source))


def _copied(mat, source, key):
    """The fabric's value when the trim last took it."""
    if key in mat:
        return mat[key]
    # Older files have no note. Their trims always took the fabric's roughness.
    if key == _ROUGHNESS:
        return fabric_look.roughness(mat)
    # A trim at 0 was made before its fabric turned metallic.
    value = fabric_look.metallic(source)
    return value if fabric_look.metallic(mat) == value else 0.


def edited(root):
    """Trim materials with a finish of their own, and whether that covers Roughness and Metallic.

    A replaced material keeps both. In a generated one, only a value changed by hand counts.
    """
    materials, obj = dict(root.get(_MATERIALS, {})), find(root)
    if obj:
        materials.update((key, slot.material) for key, slot in zip(obj.data.get(_SLOTS, ()), obj.material_slots)
                         if slot.material)
    result = {}
    for sid, mat in materials.items():
        fid = sid.partition('.')[2]
        if not mat:
            continue
        own = [mat.get('designblender_trim_fabric') != fid
               or read(mat) != _copied(mat, _source_material(root, fid), key) for key, read, _ in _FINISH]
        if any(own):
            result[sid] = mat, own
    return result


def _copy_value(source, target):
    if not source or not target:
        return
    if source.type == 'RGBA':
        if tuple(source.default_value) == tuple(target.default_value):
            return
    elif source.default_value == target.default_value:
        return
    target.default_value = source.default_value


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
