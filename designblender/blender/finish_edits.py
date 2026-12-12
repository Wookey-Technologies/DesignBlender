# SPDX-License-Identifier: Apache-2.0
"""Keep work done by hand on a finished mesh when the mesh is updated.

The finish remembers its last automatic shape, and short digests of what else
it wrote. Anything that differs was done by hand. On an unchanged layout the
hand-edited mesh stays and only the automatic parts are replaced. On another
layout the changes are read at the same piece and flat pattern position.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from ..core import document, drape, fabrics, hand_edits
from . import finish_clearance, graphic_look, shape_object

_BASE = 'designblender_finish_automatic'  # on points: the shape before body clearance and hand changes
_BONES = 'designblender_finish_bones'  # on points: a checksum of the avatar's weights
_BONE_PAINT = 'designblender_finish_bone_paint'  # on points: painting carried through earlier updates
_PIECE = 'designblender_finish_piece'  # the original face piece, before live graphics remap it
_STAMPS = 'designblender_finish_stamps'
_PRINTS = 'designblender_finish_prints'
_LAST = 'designblender_finish_last_edit'  # on the mesh: hand work as it was after the last update
BEFORE = 'designblender_before_update'
NOTES = 'designblender_finish_not_carried'
KEPT = 'designblender_finish_carried'
_OURS = 'designblender'
_MARKS = ('crease_edge', 'sharp_edge', 'crease_vert')
_BUILT_IN = {'position', 'material_index', 'Pattern', *_MARKS}
_PAINT = ('.sculpt_mask', '.sculpt_face_set')
_FIELDS = {'FLOAT': ('value', 1, np.float32), 'INT': ('value', 1, np.int32), 'BOOLEAN': ('value', 1, bool),
           'INT8': ('value', 1, np.int32), 'FLOAT_VECTOR': ('vector', 3, np.float32),
           'FLOAT2': ('vector', 2, np.float32), 'FLOAT_COLOR': ('color', 4, np.float32),
           'BYTE_COLOR': ('color', 4, np.float32), 'QUATERNION': ('value', 4, np.float32),
           'FLOAT4': ('value', 4, np.float32), 'FLOAT4X4': ('value', 16, np.float32),
           'INT16_2D': ('value', 2, np.int32), 'INT32_2D': ('value', 2, np.int32)}
_SMOOTH = {'FLOAT', 'FLOAT_VECTOR', 'FLOAT2', 'FLOAT4', 'FLOAT_COLOR', 'BYTE_COLOR'}


def _get(attribute):
    if attribute.data_type == 'STRING':
        return np.array([item.value for item in attribute.data], object).reshape(-1, 1)
    name, size, kind = _FIELDS[attribute.data_type]
    values = np.empty(len(attribute.data) * size, kind)
    attribute.data.foreach_get(name, values)
    return values.reshape(-1, size)


def _set(mesh, name, kind, domain, values):
    attribute = mesh.attributes.get(name)
    if attribute and (attribute.data_type, attribute.domain) != (kind, domain):
        mesh.attributes.remove(attribute)
        attribute = None
    if attribute is None:
        attribute = mesh.attributes.new(name, kind, domain)
    if kind == 'STRING':
        for item, value in zip(attribute.data, values.ravel()):
            item.value = value
    else:
        field_name, _, dtype = _FIELDS[kind]
        attribute.data.foreach_set(field_name, values.ravel().astype(dtype))


def _hash(*arrays):
    digest = hashlib.sha256()
    for values in arrays:
        digest.update(values.tobytes())
    return digest.hexdigest()


def _numbers(items, name, size, kind):
    values = np.empty(len(items) * size, kind)
    items.foreach_get(name, values)
    return values.reshape(-1, size) if size > 1 else values


def _corners(mesh):
    return _numbers(mesh.loops, 'vertex_index', 1, np.int32)


def _edges(mesh):
    return _numbers(mesh.edges, 'vertices', 2, np.int32)


def _faces_stamp(mesh):
    return _hash(_corners(mesh), _numbers(mesh.polygons, 'loop_total', 1, np.int32), np.sort(_edges(mesh), axis=1))


def _mark_stamp(mesh, name):
    """Blender may drop an empty attribute, which means the same as one full of zeros."""
    attribute = mesh.attributes.get(name)
    values = _get(attribute).ravel() if attribute else np.zeros(0)
    used = np.flatnonzero(values)
    return _hash(used, values[used].astype(np.float32))


def _pattern_stamp(mesh):
    layer = mesh.uv_layers.get('Pattern')
    return _hash(_get(mesh.attributes['Pattern'])) if layer else ''


def _offsets(mesh):
    delta = mesh.attributes.get(finish_clearance._DELTA)
    return _get(delta).astype(float) if delta else np.zeros((len(mesh.vertices), 3))


def base(mesh):
    attribute = mesh.attributes.get(_BASE)
    return _get(attribute).astype(float) if attribute else None


def tolerance(positions):
    """Allow a few float32 rounding steps in each coordinate independently."""
    return np.maximum(4 * np.spacing(np.abs(positions).astype(np.float32)).astype(float), 1e-12)


def _sculpt(now, start):
    moved = now - start
    moved[np.abs(moved) <= tolerance(np.maximum(np.abs(now), np.abs(start)))] = 0
    return moved


def tracked_layout(mesh):
    """Only a known layout lets us set sculpting aside during clearance."""
    return _BASE in mesh.attributes and mesh.get(_STAMPS, {}).get('faces') == _faces_stamp(mesh)


@contextmanager
def before_sculpt(mesh):
    """Apply Density and Thickness clearance to the automatic shape only."""
    current = finish_clearance.shape(mesh)
    moved = _sculpt(current - _offsets(mesh), base(mesh))
    if moved.any():
        finish_clearance.move(mesh, current - moved)
    try:
        yield
    finally:
        if moved.any():
            finish_clearance.move(mesh, finish_clearance.shape(mesh) + moved)


def _members(mesh):
    """Every vertex group membership: vertices, group numbers and weights."""
    rows = [(vertex.index, member.group, member.weight) for vertex in mesh.vertices for member in vertex.groups]
    values = np.array(rows, float).reshape(-1, 3)
    return values[:, 0].astype(int), values[:, 1].astype(int), values[:, 2].astype(np.float32)


def _weight_table(members, count, groups):
    """Columns in the order of `groups`."""
    result = np.zeros((count, len(groups)), np.float32)
    vertex, group, weight = members
    if len(vertex):
        order = {group: i for i, group in enumerate(groups)}
        column = np.array([order.get(i, -1) for i in range(group.max() + 1)], int)
        used = column[group] >= 0
        result[vertex[used], column[group[used]]] = weight[used]
    return result


def _bone_names(obj):
    from . import finish_armature
    rig = obj.get(finish_armature._RIG)
    return [bone.name for bone in rig.data.bones if bone.use_deform] if rig else []


def _bone_groups(obj, names):
    return [obj.vertex_groups[name].index if name in obj.vertex_groups else -1 - i for i, name in enumerate(names)]


def _checksums(table):
    bits = np.where(table != 0, table.view(np.uint32), 0).astype(np.uint64)
    bits *= np.arange(1, table.shape[1] + 1, dtype=np.uint64) * np.uint64(2654435761) | np.uint64(1)
    return (bits.sum(axis=1) >> np.uint64(16)).astype(np.uint32).view(np.int32)


def _thickness_group(obj):
    from . import finished_mesh
    solid = finished_mesh._modifier(obj, 'SOLIDIFY')
    return obj.vertex_groups.get(finished_mesh._GROUP) or (obj.vertex_groups.get(solid.vertex_group) if solid else None)


def _user_modifiers(obj):
    from . import animation_cache, finished_mesh, finish_armature
    automatic = [finished_mesh._modifier(obj, kind) for kind in ('SUBSURF', 'SOLIDIFY')]
    automatic.append(animation_cache.modifier_for(obj))
    automatic += [next((m for m in obj.modifiers if m.type == 'ARMATURE'
                        and m.object == obj.get(finish_armature._RIG)), None)]
    return [modifier for modifier in obj.modifiers if modifier not in automatic]


def remember_bones(obj, painted=None):
    names = _bone_names(obj)
    if names and _BASE in obj.data.attributes:
        table = _weight_table(_members(obj.data), len(obj.data.vertices), _bone_groups(obj, names))
        _set(obj.data, _BONES, 'INT', 'POINT', _checksums(table))
        if painted is not None:
            _set(obj.data, _BONE_PAINT, 'BOOLEAN', 'POINT', painted[0][:, None])


def remember(obj, painted_bones=None):
    """Record the automatic result, before any hand change is added to it."""
    mesh = obj.data
    _set(mesh, _BASE, 'FLOAT_VECTOR', 'POINT', finish_clearance.shape(mesh) - _offsets(mesh))
    from . import finished_mesh
    _set(mesh, _PIECE, 'INT', 'FACE', _get(mesh.attributes[shape_object._PIECE]))
    mesh[_STAMPS] = {'faces': _faces_stamp(mesh), 'uv': _pattern_stamp(mesh),
                     'pieces': list(mesh[finished_mesh._PIECES]),
                     **{name: _mark_stamp(mesh, name) for name in _MARKS}}
    remember_bones(obj, painted_bones)


def _prints(garment):
    return {p.id: [p.print_x, p.print_y, p.print_angle] for p in garment.pieces
            if p.print_x or p.print_y or p.print_angle}


def remember_prints(mesh, garment):
    mesh[_PRINTS] = _prints(garment)


def refresh_prints(obj, garment):
    """Move prints on an existing finish without rebuilding it or losing painted UVs."""
    mesh = obj.data
    previous = {key: list(value) for key, value in mesh.get(_PRINTS, {}).items()}
    wanted = _prints(garment)
    if previous == wanted or not mesh.uv_layers.get('Pattern'):
        return
    pieces = _pieces(mesh)
    if pieces is None:
        return
    own = np.repeat(pieces, _numbers(mesh.polygons, 'loop_total', 1, np.int32))
    stamps = mesh.get(_STAMPS)
    clean = stamps is not None and stamps['uv'] == _pattern_stamp(mesh)
    uv = _get(mesh.attributes['Pattern'])
    rest = _get(mesh.attributes[shape_object._REST])
    for piece in garment.pieces:
        if previous.get(piece.id) == wanted.get(piece.id):
            continue
        mask = own == piece.id
        local = rest[mask]
        if not clean:
            # Undo only the old print transform, retaining hand edits in piece space.
            x, y, angle = previous.get(piece.id, (0., 0., 0.))
            local = fabrics.pattern_uv(uv[mask], -piece.grain - angle) + (x, y)
        uv[mask] = fabrics.print_uv(local, fabrics.print_frame(piece))
    with automatic(obj):
        mesh.uv_layers['Pattern'].uv.foreach_set('vector', uv.ravel())
        if clean:
            stamps['uv'] = _pattern_stamp(mesh)
        mesh.update()
        remember_prints(mesh, garment)


def _user_layers(mesh):
    result = []
    for attribute in mesh.attributes:
        name = attribute.name
        if (name in _BUILT_IN or name.startswith(_OURS) or attribute.is_required
                or (name.startswith('.') and name not in _PAINT)
                or (attribute.data_type not in _FIELDS and attribute.data_type != 'STRING')):
            continue
        # Blender adds these itself, for instance when Edit Mode closes.
        if attribute.data_type == 'BOOLEAN' and not _get(attribute).any():
            continue
        if name in _PAINT:
            values = _get(attribute)
            if not len(values) or (values == values[0]).all() and (name != '.sculpt_mask' or values[0] == 0):
                continue
        result.append(name)
    return result


def _work_stamp(obj):
    """Everything a person can have changed on the mesh, for noticing new work."""
    mesh = obj.data
    arrays = [finish_clearance.shape(mesh).astype(np.float32), _corners(mesh), *_members(mesh),
              _numbers(mesh.polygons, 'material_index', 1, np.int32)]
    if mesh.shape_keys:
        arrays += [finish_clearance._positions_of(key.data).astype(np.float32) for key in mesh.shape_keys.key_blocks]
        arrays.append(np.array([key.name for key in mesh.shape_keys.key_blocks], 'U'))
    for name in sorted(_user_layers(mesh)):
        values = _get(mesh.attributes[name])
        arrays += [np.array([name], 'U'), values.astype('U') if values.dtype == object else values]
    arrays.append(np.array([_pattern_stamp(mesh), *[_mark_stamp(mesh, name) for name in _MARKS]], 'U'))
    # Include settings that a person may change on a copy before the next update.
    # Animated key values are evaluated state, so they do not mean new hand work.
    settings = [[(group.name, group.lock_weight) for group in obj.vertex_groups],
                [_properties(modifier) for modifier in _user_modifiers(obj)],
                [material.name_full if material else '' for material in mesh.materials],
                [(key, repr(_plain(mesh[key]))) for key in sorted(mesh.keys()) if not key.startswith(_OURS)]]
    if mesh.shape_keys:
        settings += [[_properties(key, {'value'}) for key in mesh.shape_keys.key_blocks]]
        animation = mesh.shape_keys.animation_data
        if animation:
            settings += [animation.action.name_full if animation.action else '',
                         [(curve.data_path, curve.driver.expression,
                           [(_properties(variable), [_properties(target) for target in variable.targets])
                            for variable in curve.driver.variables]) for curve in animation.drivers]]
    arrays.append(np.array([repr(settings)], 'U'))
    return _hash(*arrays)


def _copy_stamp(obj):
    settings = [[_properties(modifier) for modifier in obj.modifiers],
                [_properties(constraint) for constraint in obj.constraints],
                (obj.parent.name_full if obj.parent else '', obj.parent_type, obj.parent_bone),
                [(key, repr(_plain(obj[key]))) for key in sorted(obj.keys()) if not key.startswith(_OURS)]]
    return _hash(np.array([_work_stamp(obj), repr(settings)], 'U'),
                 np.array(obj.matrix_basis), np.array(obj.matrix_parent_inverse))


def _properties(source, skip=()):
    """Simple RNA settings, without evaluated state or nested collections."""
    result = []
    for prop in source.bl_rna.properties:
        if prop.is_readonly or prop.identifier in skip or prop.type == 'COLLECTION':
            continue
        value = getattr(source, prop.identifier)
        if prop.type == 'POINTER':
            value = value.name_full if isinstance(value, bpy.types.ID) else getattr(value, 'name', '')
        elif getattr(prop, 'is_array', False):
            value = tuple(value)
        result.append((prop.identifier, value))
    return result


@contextmanager
def automatic(obj):
    """Wrap an automatic change, so it is not taken for new hand work later."""
    settled = _LAST in obj.data and obj.data[_LAST] == _work_stamp(obj)
    yield
    if settled:
        obj.data[_LAST] = _work_stamp(obj)


@dataclass
class Edits:
    mesh: object
    document: str | None  # the garment it was made from
    unknown: bool  # made before hand changes were tracked
    cut: bool  # faces were added or removed by hand
    fresh: bool  # edited by hand since the last update
    moved: np.ndarray
    base: np.ndarray
    marks: list
    uv: bool
    layers: list
    groups: dict  # name -> weights
    thickness: tuple | None  # painted vertices and weights
    bones: tuple | None  # painted vertices, names and weights
    faces: np.ndarray  # faces with a material chosen by hand
    multires: bool
    bound: list
    modifiers: list
    copy: bool = False  # something was refitted or left behind
    notes: list = field(default_factory=list)
    kept: list = field(default_factory=list)
    _places: object = None

    def places(self, mesh, garment):
        if self._places is None:
            self._places = _Same() if _same(self.mesh, mesh) else _Flat(self, mesh, garment)
        return self._places

    def painted_bones(self, mesh, garment):
        """Bone weights painted by hand, on the vertices of the new mesh."""
        if self.bones is None:
            return None
        painted, names, weights = self.bones
        places = self.places(mesh, garment)
        values = places.points(weights)
        total = values.sum(axis=1)
        mask = places.points(painted[:, None].astype(float))[:, 0] > .5
        if not places.same:
            values = values / np.maximum(total, 1e-30)[:, None]
        return mask, names, values


def read(obj):
    """What was done by hand since the last automatic result, or None for nothing."""
    from . import finished_mesh
    mesh = obj.data
    count = len(mesh.vertices)
    stamps, start = mesh.get(_STAMPS), base(mesh)
    unknown = stamps is None
    now = finish_clearance.shape(mesh) - _offsets(mesh)
    moved = _sculpt(now, start) if start is not None else np.zeros((count, 3))
    cut = not unknown and stamps['faces'] != _faces_stamp(mesh)
    members = _members(mesh)
    thick, names = _thickness_group(obj), _bone_names(obj)
    automatic_groups = {graphic_look.SHELL, *names, *([thick.name] if thick else [])}
    extra = [group for group in obj.vertex_groups if group.name not in automatic_groups]
    table = _weight_table(members, count, [group.index for group in extra])
    groups = {group.name: table[:, i] for i, group in enumerate(extra) if table[:, i].any()}
    thickness = None
    written = mesh.get(finished_mesh._WEIGHTS)
    if thick and written is not None:
        actual, written = _weight_table(members, count, [thick.index])[:, 0], np.array(written, np.float32)
        # Deleted points leave only the fabrics' own weights to compare with.
        painted = actual != written if len(written) == count and not cut else ~np.isin(actual, np.unique(written))
        if painted.any():
            thickness = painted, actual
    bones = None
    checks = mesh.attributes.get(_BONES)
    if names and checks:
        weights = _weight_table(members, count, _bone_groups(obj, names))
        painted = _checksums(weights) != _get(checks)[:, 0]
        carried = mesh.attributes.get(_BONE_PAINT)
        if carried:
            painted |= _get(carried)[:, 0].astype(bool)
        if painted.any():
            bones = painted, names, weights
    assigned = mesh.attributes.get(finished_mesh._ASSIGNED)
    actual = _numbers(mesh.polygons, 'material_index', 1, np.int32)
    faces = actual != _get(assigned)[:, 0] if assigned else np.zeros(len(actual), bool)
    edits = Edits(
        mesh, obj.get(finished_mesh._DOCUMENT), unknown, cut,
        _LAST not in mesh or mesh[_LAST] != _work_stamp(obj), moved, now if start is None else start,
        [] if unknown else [name for name in _MARKS if stamps[name] != _mark_stamp(mesh, name)],
        not unknown and stamps['uv'] != _pattern_stamp(mesh), _user_layers(mesh), groups, thickness, bones, faces,
        any(m.type == 'MULTIRES' and m.total_levels for m in obj.modifiers),
        [m.name for m in obj.modifiers if getattr(m, 'is_bound', False) or getattr(m, 'is_bind', False)],
        [m.name for m in _user_modifiers(obj)])
    if (unknown or cut or moved.any() or mesh.shape_keys or edits.marks or edits.uv or edits.layers or groups
            or thickness or bones or faces.any() or edits.multires or edits.bound or edits.modifiers):
        return edits
    return None


def piece_map(mesh, data):
    """Use the face IDs at creation, even on an evaluated copy of an old finish."""
    from . import finished_mesh
    stamps = data.get(_STAMPS, {})
    if _PIECE in mesh.attributes and 'pieces' in stamps:
        return mesh.attributes[_PIECE], stamps['pieces']
    return mesh.attributes.get(shape_object._PIECE), data.get(shape_object._MARK, data.get(finished_mesh._PIECES))


def _pieces(mesh):
    """Each face's piece ID, '' for a face that has none."""
    attribute, names = piece_map(mesh, mesh)
    if attribute is None or names is None or shape_object._REST not in mesh.attributes:
        return None
    index = _get(attribute)[:, 0]
    names = np.array([*names, ''], object)
    return names[np.where((index >= 0) & (index < len(names) - 1), index, len(names) - 1)]


def _same(old, new):
    """The same cloth, point for point."""
    if len(old.vertices) != len(new.vertices) or _faces_stamp(old) != _faces_stamp(new):
        return False
    a, b = _pieces(old), _pieces(new)
    return a is not None and b is not None and np.array_equal(a, b)


class _Same:
    same = True
    known = None

    def points(self, values):
        return values


class _Cloth:
    """The flat triangles of each piece of a finished mesh."""

    def __init__(self, mesh, edits=None):
        self.owner, self.triangles = {}, np.empty((0, 3), int)
        self.loops = np.empty((0, 3), int)
        self.polygons = np.empty(0, int)
        self.flat = np.empty((0, 3, 2))
        pieces = _pieces(mesh)
        mesh.calc_loop_triangles()
        triangles = mesh.loop_triangles
        if pieces is None or not len(triangles):
            return
        self.triangles = _numbers(triangles, 'vertices', 3, np.int32)
        self.loops = _numbers(triangles, 'loops', 3, np.int32)
        self.polygons = _numbers(triangles, 'polygon_index', 1, np.int32)
        self.flat = _get(mesh.attributes[shape_object._REST]).astype(float)[self.loops]
        a, b = self.flat[:, 1] - self.flat[:, 0], self.flat[:, 2] - self.flat[:, 0]
        area = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        good = area > 1e-20
        if edits and edits.cut:
            good &= self._original(edits, area)
        for piece in set(pieces) - {''}:
            own = np.flatnonzero(good & (pieces[self.polygons] == piece))
            if len(own):
                sides = np.linalg.norm(self.flat[own] - np.roll(self.flat[own], 1, axis=1), axis=2)
                # Chords of a curved outline differ between layouts by far less than this.
                self.owner[piece] = own, np.median(sides) / 2

    def _original(self, edits, area):
        """Leave out faces made by hand: those with no cloth shape, or copied out of other faces."""
        points = edits.base[self.triangles]
        solid = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
        length = np.linalg.norm(edits.moved, axis=1)
        _, same = np.unique(edits.base, axis=0, return_inverse=True)
        same = same.ravel()
        nearest = np.full(same.max(initial=0) + 1, np.inf)
        np.minimum.at(nearest, same, length)
        return (solid > area * 1e-2) & (length == nearest[same])[self.triangles].all(axis=1)

    def find(self, names, own, points, patterns):
        """The triangle and corner weights at each flat point, and whether it lies on the piece."""
        found = np.full(len(points), -1)
        weights = np.zeros((len(points), 3))
        inside = np.zeros(len(points), bool)
        for i, piece in enumerate(names):
            mine = np.flatnonzero(own == i)
            if not len(mine) or piece not in self.owner:
                continue
            triangles, slack = self.owner[piece]
            places = points[mine]
            if all(p and piece in p for p in patterns):
                places = drape._material_points(*[p[piece] for p in patterns], places)
            flat = self.flat[triangles].reshape(-1, 2)
            faces = np.arange(len(flat)).reshape(-1, 3)
            at, value = drape._locate(flat, faces, places)
            close = at >= 0
            if not close.all():
                solid = np.column_stack((flat, np.zeros(len(flat))))
                tree = BVHTree.FromPolygons(solid.tolist(), faces.tolist(), all_triangles=True)
                for j in np.flatnonzero(~close):
                    hit, _, at[j], gap = tree.find_nearest((*places[j], 0))
                    close[j] = gap <= slack
                    a, b, c = flat[faces[at[j]]]
                    second, third = np.linalg.solve(np.column_stack((b - a, c - a)), np.array(hit[:2]) - a)
                    value[j] = 1 - second - third, second, third
            value = np.maximum(value, 0)
            found[mine], weights[mine], inside[mine] = triangles[at], value / value.sum(axis=1)[:, None], close
        return found, weights, inside


class _Flat:
    """The place of each new point, corner and face on the old cloth."""

    same = False

    def __init__(self, edits, new, garment):
        self.count, self.new = len(new.vertices), new
        self.cloth = _Cloth(edits.mesh, edits)
        self.patterns = [drape.pattern(document.loads(edits.document)) if edits.document else None,
                         drape.pattern(garment)]
        sizes = _numbers(new.polygons, 'loop_total', 1, np.int32)
        starts = _numbers(new.polygons, 'loop_start', 1, np.int32)
        rest = _get(new.attributes[shape_object._REST]).astype(float)
        faces = _pieces(new)
        names = sorted(set(faces))
        own = np.searchsorted(names, faces)
        rows, corner = np.unique(np.column_stack((_corners(new), np.repeat(own, sizes), rest)),
                                 axis=0, return_inverse=True)
        self.corner, self.vertex = corner.ravel(), rows[:, 0].astype(int)
        self.found, self.weights, inside = self.cloth.find(names, rows[:, 1].astype(int), rows[:, 2:], self.patterns)
        self.known = np.zeros(self.count, bool)
        self.known[self.vertex[inside]] = True
        centers = np.add.reduceat(rest, starts, axis=0) / sizes[:, None]
        found, _, on = self.cloth.find(names, own, centers, self.patterns)
        self.face = np.full(len(found), -1)
        if on.any():
            self.face[on] = self.cloth.polygons[found[on]]
        # An average must not mix a real place with a guess from the other side of a seam.
        self.share = inside | (~self.known[self.vertex] & (self.found >= 0))

    def points(self, values):
        """Read per-point values. Both sides of a weld share one answer, so it stays closed."""
        result = np.zeros((self.count, values.shape[1]))
        use = np.flatnonzero(self.share)
        if len(use):
            samples = np.einsum('ni,nij->nj', self.weights[use], values[self.cloth.triangles[self.found[use]]])
            np.add.at(result, self.vertex[use], samples)
            result /= np.maximum(np.bincount(self.vertex[use], minlength=self.count), 1)[:, None]
        return result

    def nearest(self, values):
        result = np.zeros((self.count, values.shape[1]), values.dtype)
        if values.dtype == object:
            result[:] = b''
        use = np.flatnonzero(self.share)
        pick = self.cloth.triangles[self.found[use], self.weights[use].argmax(axis=1)]
        result[self.vertex[use]] = values[pick]
        return result

    def corners(self, values, smooth):
        result = np.zeros((len(self.found), values.shape[1]), float if smooth else values.dtype)
        use = np.flatnonzero(self.found >= 0)
        loops = self.cloth.loops[self.found[use]]
        result[use] = (np.einsum('ni,nij->nj', self.weights[use], values[loops]) if smooth
                       else values[loops[np.arange(len(use)), self.weights[use].argmax(axis=1)]])
        return result[self.corner]

    def lost(self, changed):
        """Whether cloth that was changed by hand is no longer in the pattern."""
        for piece, (triangles, _) in self.cloth.owner.items():
            corners = np.flatnonzero(changed[self.cloth.triangles[triangles]].ravel())
            if len(corners):
                points = self.cloth.flat[triangles].reshape(-1, 2)[corners]
                now = _Cloth(self.new).find([piece], np.zeros(len(points), int), points, self.patterns[::-1])
                if not now[2].all():
                    return True
        return False


def _continuous(mesh, values):
    """Whether a UV map has no island border inside a pattern piece."""
    sizes = _numbers(mesh.polygons, 'loop_total', 1, np.int32)
    pieces = np.unique(_pieces(mesh), return_inverse=True)[1].ravel()
    rows = np.column_stack((_corners(mesh), np.repeat(pieces, sizes), _get(mesh.attributes[shape_object._REST])))
    _, group = np.unique(rows, axis=0, return_inverse=True)
    low, high = np.full((group.max() + 1, 2), np.inf), np.full((group.max() + 1, 2), -np.inf)
    np.minimum.at(low, group.ravel(), values)
    np.maximum.at(high, group.ravel(), values)
    return (high - low).max() <= 1e-4 * max(np.ptp(values, axis=0).max(), 1e-12)


def _settings(source, target, skip=()):
    # Twice, since some settings limit others.
    for prop in [*source.bl_rna.properties] * 2:
        if not prop.is_readonly and prop.identifier not in {'name', *skip}:
            try:
                setattr(target, prop.identifier, getattr(source, prop.identifier))
            except (AttributeError, TypeError, RuntimeError):
                pass  # settings that do not apply to this kind


def _copy_modifiers(source, target):
    for modifier in list(target):
        target.remove(modifier)
    for modifier in source:
        copy = target.new(modifier.type)
        _settings(modifier, copy)
        if modifier.type == 'ENVELOPE':
            for point in modifier.control_points:
                _settings(point, copy.control_points.add(point.frame))


def _copy_curve(source, target):
    _settings(source, target, {'group'})
    target.keyframe_points.clear()
    target.keyframe_points.add(len(source.keyframe_points))
    for point, copy in zip(source.keyframe_points, target.keyframe_points):
        _settings(point, copy)
    if source.sampled_points:
        for point in source.sampled_points:
            target.keyframe_points.insert(*point.co, options={'FAST'})
        target.update()
        target.convert_to_samples(start=round(source.sampled_points[0].co.x),
                                  end=round(source.sampled_points[-1].co.x) + 1)
    target.update()
    _copy_modifiers(source.modifiers, target.modifiers)


def _copy_animation(source, target):
    old = source.animation_data
    if old is None:
        return
    new = target.animation_data_create()
    _settings(old, new)
    for curve in old.drivers:
        new.drivers.from_existing(src_driver=curve)
    for track in old.nla_tracks:
        copy = new.nla_tracks.new()
        copy.name = track.name
        for strip in track.strips:
            if strip.action:
                added = copy.strips.new(strip.name, round(strip.frame_start), strip.action)
                _settings(strip, added)
                for curve in strip.fcurves:
                    target_curve = added.fcurves.find(curve.data_path, index=curve.array_index)
                    if target_curve is None:
                        added.keyframe_insert(curve.data_path, index=curve.array_index)
                        target_curve = added.fcurves.find(curve.data_path, index=curve.array_index)
                    _copy_curve(curve, target_curve)
        _settings(track, copy)


def follow_keys(old, new):
    """Point drivers that read the old shape keys at the new ones."""
    if old is None or new is None or old == new:
        return
    for owner in {old, new}.union(*bpy.data.user_map(subset=[old]).values()) - {old}:
        trees = [owner, getattr(owner, 'node_tree', None)]
        for item in trees:
            animation = getattr(item, 'animation_data', None)
            for curve in animation.drivers if animation else ():
                for variable in curve.driver.variables:
                    for target in variable.targets:
                        if target.id == old:
                            target.id = new


def _plain(value):
    return value.to_dict() if hasattr(value, 'to_dict') else value.to_list() if hasattr(value, 'to_list') else value


def _write_group(obj, name, values):
    group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
    group.remove(list(range(len(values))))
    used = np.flatnonzero(values)
    order = used[np.argsort(values[used], kind='stable')]
    for part in np.split(order, np.flatnonzero(np.diff(values[order])) + 1):
        if len(part):
            group.add(part.tolist(), float(values[part[0]]), 'REPLACE')


def _keep_layout(obj, edits):
    """Use a copy of the hand-edited mesh, with only its automatic parts renewed."""
    from . import finished_mesh
    fresh = obj.data
    names = [*_bone_names(obj), graphic_look.SHELL]
    thick = _thickness_group(obj)
    if thick:
        names.append(thick.name)
    groups = {name: obj.vertex_groups[name].index for name in names if name in obj.vertex_groups}
    table = _weight_table(_members(fresh), len(fresh.vertices), list(groups.values()))
    mesh = edits.mesh.copy()
    uv = edits.uv
    if uv and _grain_changed(edits.document, document.loads(obj[finished_mesh._DOCUMENT])):
        uv = False
        edits.notes.append('Changes to the Pattern UV map, because the grain changed')
    for name in [attribute.name for attribute in mesh.attributes]:
        if (name.startswith(_OURS) or (name in _MARKS and name not in edits.marks)) and name not in fresh.attributes:
            mesh.attributes.remove(mesh.attributes[name])
    for attribute in fresh.attributes:
        name = attribute.name
        if (name.startswith(_OURS) or name == 'material_index' or (name in _MARKS and name not in edits.marks)
                or (name == 'Pattern' and not uv)):
            _set(mesh, name, attribute.data_type, attribute.domain, _get(attribute))
    for key in [key for key in mesh.keys() if key.startswith(_OURS)]:
        del mesh[key]
    for key in fresh.keys():
        mesh[key] = _plain(fresh[key])
    mesh.materials.clear()
    for material in fresh.materials:
        mesh.materials.append(material)
    mesh.polygons.foreach_set('material_index', _numbers(fresh.polygons, 'material_index', 1, np.int32))
    mesh.vertices.foreach_set('co', _numbers(fresh.vertices, 'co', 3, np.float32).ravel())
    name = fresh.name
    shape_object._replace_mesh(obj, mesh)
    mesh.name = name
    for i, group in enumerate(groups):
        _write_group(obj, group, table[:, i])


def _carry_layers(obj, garment, edits, places):
    old, new = edits.mesh, obj.data
    from . import finished_mesh
    if edits.layers or edits.uv or edits.groups or edits.thickness or edits.bones or edits.faces.any():
        if places.lost(np.ones(len(old.vertices), bool)):
            edits.notes.append('Weights, UV maps, colors or materials on cloth that the pattern no longer has')
    for name, values in edits.groups.items():
        _write_group(obj, name, places.points(values[:, None])[:, 0].astype(np.float32))
    if edits.thickness:
        painted, values = edits.thickness
        mask = places.points(painted[:, None].astype(float))[:, 0] > .5
        group = _thickness_group(obj)
        current = np.array(new[finished_mesh._WEIGHTS], np.float32)
        _write_group(obj, group.name, np.where(mask, places.points(values[:, None])[:, 0], current).astype(np.float32))
    face = np.flatnonzero(places.face >= 0)
    if edits.faces.any():
        chosen = _numbers(old.polygons, 'material_index', 1, np.int32)
        index = _numbers(new.polygons, 'material_index', 1, np.int32)
        hand = face[edits.faces[places.face[face]]]
        hand = hand[chosen[places.face[hand]] < len(obj.material_slots)]
        index[hand] = chosen[places.face[hand]]
        new.polygons.foreach_set('material_index', index)
    edge_marks = bool(edits.marks)
    for name in edits.layers + (['Pattern'] if edits.uv else []):
        attribute = old.attributes[name]
        kind, domain, values = attribute.data_type, attribute.domain, _get(attribute)
        if domain == 'EDGE':
            edge_marks = True
            continue
        if name == 'custom_normal':
            edits.notes.append('Custom normals')
            continue
        if name == 'Pattern' and _grain_changed(edits.document, garment):
            edits.notes.append('Changes to the Pattern UV map, because the grain changed')
            continue
        if domain == 'CORNER' and kind == 'FLOAT2' and not _continuous(old, values):
            edits.notes.append(f'UV map {name}: it has cuts inside a pattern piece')
            continue
        if domain == 'POINT':
            result = places.points(values) if kind in _SMOOTH else places.nearest(values)
        elif domain == 'CORNER':
            result = places.corners(values, kind in _SMOOTH)
        else:
            result = np.zeros((len(new.polygons), values.shape[1]), values.dtype)
            result[:] = b'' if values.dtype == object else 1 if name == '.sculpt_face_set' else 0
            result[face] = values[places.face[face]]
        _set(new, name, kind, domain, result)
    for layer in old.uv_layers:
        if layer.active_render and layer.name in new.uv_layers:
            new.uv_layers[layer.name].active_render = True
    if old.uv_layers.active and old.uv_layers.active.name in new.uv_layers:
        new.uv_layers.active = new.uv_layers[old.uv_layers.active.name]
    for choice in ('active_color_name', 'default_color_name'):
        if getattr(old.attributes, choice) in new.attributes:
            setattr(new.attributes, choice, getattr(old.attributes, choice))
    for key in old.keys():
        if not key.startswith(_OURS) and key not in new:
            new[key] = _plain(old[key])
    if edge_marks:
        edits.notes.append('Sharp edges, creases and other edge marks')
    if edits.multires:
        edits.notes.append('Multiresolution sculpting (modifier disabled)')
    if edits.bound:
        edits.notes.append('Bindings of ' + ', '.join(edits.bound) + ': disabled; bind again')
    for modifier in obj.modifiers:
        if (modifier.type == 'MULTIRES' and edits.multires) or modifier.name in edits.bound:
            modifier.show_viewport = modifier.show_render = False
        elif modifier.name in edits.modifiers and modifier.type in {'HOOK', 'NODES', 'MESH_CACHE', 'MESH_SEQUENCE_CACHE'}:
            edits.notes.append(f'Point or face references in {modifier.name}: check them against the new mesh')


def _grain_changed(before, garment):
    grain = {piece.id: piece.grain for piece in garment.pieces}
    return any(grain.get(piece.id, piece.grain) != piece.grain for piece in document.loads(before).pieces)


def _add_keys(obj, source):
    old = source.shape_keys
    for key in old.key_blocks:
        if obj.data.shape_keys:
            obj.data.shape_keys.use_relative = old.use_relative
            obj.data.shape_keys.eval_time = key.frame
        obj.shape_key_add(name=key.name, from_mix=False)
    new = obj.data.shape_keys
    new.use_relative = old.use_relative
    for key, copy in zip(old.key_blocks, new.key_blocks):
        _settings(key, copy)
        copy.relative_key = new.key_blocks[key.relative_key.name]
    new.eval_time = old.eval_time
    for name in old.keys():
        new[name] = _plain(old[name])
        try:
            new.id_properties_ui(name).update_from(old.id_properties_ui(name))
        except TypeError:
            pass  # groups and ID links have no UI settings
        path = f'["{bpy.utils.escape_identifier(name)}"]'
        new.property_overridable_library_set(path, old.is_property_overridable_library(path))
    _copy_animation(old, new)


def carry(obj, garment, edits):
    """Put the hand changes on a new automatic result."""
    fresh, old = obj.data, edits.mesh
    places = edits.places(fresh, garment)
    if edits.cut:
        edits.notes.append('Faces you added or deleted')
    if _pieces(old) is None:
        edits.notes.append('All hand changes: the mesh lost its pattern positions, as after a remesh')
        edits.copy = True
        return
    keys = old.shape_keys
    fields = [edits.moved]
    if keys:
        start = finish_clearance.shape(old)
        fields += [finish_clearance._positions_of(key.data) - start for key in keys.key_blocks]
    work = np.stack(fields, axis=1)
    result = None
    if work.any():
        fresh.calc_loop_triangles()
        edges, triangles = _edges(fresh), _numbers(fresh.loop_triangles, 'vertices', 3, np.int32)
        turn = hand_edits.turns(edges, triangles, places.points(edits.base), base(fresh), places.known)
        result = np.einsum('nij,nkj->nki', turn, places.points(work.reshape(len(work), -1)).reshape(-1, len(fields), 3))
        if not places.same:
            result = hand_edits.spread(result.reshape(len(result), -1), places.known, edges).reshape(result.shape)
            if places.lost((np.abs(work) > tolerance(edits.base)[:, None, :]).any(axis=(1, 2))):
                edits.notes.append('Sculpting or shape keys on cloth that the pattern no longer has')
    if places.same:
        if (edits.layers or edits.marks or edits.uv or edits.multires or work.any() or keys):
            _keep_layout(obj, edits)
    else:
        _carry_layers(obj, garment, edits, places)
        if keys:
            _add_keys(obj, old)
            if keys.animation_data and any(strip.type != 'CLIP' for track in keys.animation_data.nla_tracks for strip in track.strips):
                edits.notes.append('Shape key NLA transition or meta strips')
            if keys.animation_data and any(strip.modifiers for track in keys.animation_data.nla_tracks for strip in track.strips):
                edits.notes.append('Shape key NLA strip modifiers')
    mesh = obj.data
    if edits.unknown:
        edits.notes.append('Any sculpting or edge marks: an older version made this mesh and did not track them')
    # Leave sculpting on top of the automatic correction, even where
    # Check Garment will need to flag a crossing.
    if result is not None or keys:
        position = _numbers(mesh.vertices, 'co', 3, np.float32).astype(float)
        if result is not None:
            position += result[:, 0]
        mesh.vertices.foreach_set('co', position.ravel().astype(np.float32))
        for i, key in enumerate(mesh.shape_keys.key_blocks if keys else ()):
            value = position + (result[:, i + 1] if result is not None else 0)
            key.data.foreach_set('co', value.ravel().astype(np.float32))
        mesh.update()
    # Materials and modifiers stay on the existing object. Refitted mesh work
    # and replaced layers need the original geometry as a recovery copy.
    edits.copy = bool(edits.notes or edits.moved.any() or keys or not places.same
                      or edits.layers or edits.marks or edits.uv or edits.groups or edits.thickness or edits.bones)
    if edits.moved.any() or (edits.multires and places.same):
        edits.kept.append('sculpting')
    if keys and len(keys.key_blocks) > 1:
        count = len(keys.key_blocks) - 1
        edits.kept.append(f'{count} shape key{"s" if count != 1 else ""}')
    if edits.groups or edits.thickness or edits.bones:
        edits.kept.append('painted weights')


def copy(root):
    """The hidden mesh as it was last edited by hand."""
    return next((obj for obj in root.children if obj.get(BEFORE)), None)


def publish(root, obj, saved, edits):
    """Finish an update: keep one copy of the last hand-edited mesh, and say what it holds.

    Returns whether `saved` became that copy. Updating again without new hand
    work leaves the copy alone, so it never becomes a copy of a carried result.
    A copy that was renamed or edited belongs to the user and stays.
    """
    from . import finish_rebuild
    for key in (NOTES, KEPT):
        if key in obj:
            del obj[key]
    previous = copy(root)
    if edits is None:
        if previous is not None and previous.get(NOTES):
            obj[NOTES] = list(previous[NOTES])
        return False
    if edits.notes:
        obj[NOTES] = edits.notes
    if edits.copy and edits.kept:
        obj[KEPT] = ', '.join(edits.kept)
    follow_keys(edits.mesh.shape_keys, obj.data.shape_keys)
    stays = previous is not None and not edits.fresh
    if stays and previous.get(NOTES):
        obj[NOTES] = list(dict.fromkeys([*previous[NOTES], *edits.notes]))
    work = _work_stamp(obj) if edits.copy or stays else None
    if edits.copy and not stays:
        replace = None
        if previous is not None:
            about = previous[BEFORE]
            if about['name'] == previous.name and about['work'] == _copy_stamp(previous):
                replace = previous
            else:
                del previous[BEFORE]
        saved.parent = root
        for collection in obj.users_collection:
            collection.objects.link(saved)
        finish_rebuild.hide_copy(saved, 'Before Update ' + obj.name)
        saved[BEFORE] = {'name': saved.name, 'work': _copy_stamp(saved)}
        if edits.notes:
            saved[NOTES] = edits.notes
        stays = True
        if replace is not None:
            finish_rebuild.discard(replace)
    if stays:
        obj.data[_LAST] = work
    return saved.get(BEFORE) is not None
