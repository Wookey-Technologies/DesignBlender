# SPDX-License-Identifier: Apache-2.0
"""Lay a finished garment out on one texture and make lighter meshes of it.

The garment is read in the pose it has now. Every mesh made here is a separate
copy in world meters, until publish() puts a level in the scene.
"""

from dataclasses import dataclass, field
from itertools import combinations
import math

import bpy
import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from .. import solver
from ..core import checks, drape, fabrics, finish, placement, simplify, skinning
from . import body, button_mesh, finish_armature, finish_clearance, finish_layers, finished_mesh, hardware_mesh, shape_object, stitch_mesh, store, surface_parts, trim_mesh, zipper_mesh

UV = 'UVMap'
FABRIC_UV = 'Pattern'
MARK = 'designblender_game_level'


@dataclass
class Model:
    """Cloth fronts followed by solid details, as arrays, and the meshes to copy the look from."""
    cloth: bpy.types.Mesh
    groups: list  # vertex group names of the cloth mesh
    flat_parts: list  # meshes to paint onto the cloth: thread, teeth and buttons
    solid_parts: list  # meshes that stay real: buttons, trims and hardware
    pieces: int  # charts below this number are cloth pieces
    surface: simplify.Surface
    back: np.ndarray  # cloth vertex behind each vertex, or -1
    chart: np.ndarray  # of each corner
    pattern: np.ndarray  # fabric UV of each corner
    bones: list
    weights: np.ndarray  # of each vertex
    thickness: float
    lift: float  # how far the flat parts stand above the cloth
    size: float  # of the garment
    loops: tuple  # vertex, piece and chart position of each face corner of the cloth mesh
    sheets: np.ndarray | None  # cloth piece -> sheet, when there is more than one
    places: dict = field(default_factory=dict)  # (chart, is back) -> 2x3 matrix to the texture
    rim: float = 0  # width of the thickness on the texture, in meters


def build(name, points, faces, uvs=(), smooth=True):
    """A mesh from triangles. Each uvs item is a name and one position per face corner."""
    mesh = bpy.data.meshes.new(name)
    faces = np.asarray(faces, np.int32).reshape(-1, 3)
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set('co', np.asarray(points, np.float32).ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set('vertex_index', faces.ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set('loop_start', np.arange(0, faces.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set('use_smooth', np.full(len(faces), smooth))
    for label, values in uvs:
        mesh.uv_layers.new(name=label).uv.foreach_set('vector', np.asarray(values, np.float32).ravel())
    if UV in mesh.uv_layers:
        mesh.uv_layers.active = mesh.uv_layers[UV]
        mesh.uv_layers[UV].active_render = True
    mesh.update(calc_edges=True)
    return mesh


def _array(collection, field_name, width, dtype):
    values = np.empty(len(collection) * width, dtype)
    collection.foreach_get(field_name, values)
    return values.reshape(-1, width) if width > 1 else values


def _snapshot(obj, graph):
    evaluated = obj.evaluated_get(graph)
    mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=graph)
    for index, slot in enumerate(evaluated.material_slots):
        if index < len(mesh.materials):
            mesh.materials[index] = slot.material.original if slot.material else None
    mesh.transform(obj.matrix_world)
    if obj.matrix_world.determinant() < 0:
        mesh.flip_normals()
    return mesh


def _triangles(mesh):
    mesh.calc_loop_triangles()
    return tuple(_array(mesh.loop_triangles, name, width, np.int32)
                 for name, width in (('vertices', 3), ('loops', 3), ('polygon_index', 1)))


def _weights(mesh, groups, names):
    """Normalized weights of each vertex, from the strongest bones."""
    columns = {index: names.index(name) for index, name in enumerate(groups) if name in names}
    weights = np.zeros((len(mesh.vertices), len(names)))
    for vertex in mesh.vertices:
        for group in vertex.groups:
            if group.group in columns:
                weights[vertex.index, columns[group.group]] = group.weight
    return skinning.limit(weights)


def read(root, unwrap, retain=lambda mesh: mesh):
    """Copy the finished garment and its details. unwrap(points, triangles) returns corner UVs."""
    finished = finished_mesh.find(root)
    graph = bpy.context.evaluated_depsgraph_get()
    cloth = retain(_snapshot(finished, graph))
    groups = [group.name for group in finished.vertex_groups]
    vertices, loops, polygons = _triangles(cloth)
    rest_attribute, piece_attribute = (cloth.attributes.get(n) for n in (shape_object._REST, shape_object._PIECE))
    if rest_attribute is None or piece_attribute is None:
        raise placement.PlacementError('The finished mesh lost its pattern. Update the finished mesh first.')
    rest = _array(rest_attribute.data, 'vector', 2, np.float32).astype(float)
    pattern = _array(cloth.uv_layers[FABRIC_UV].uv, 'vector', 2, np.float32)
    piece = _array(piece_attribute.data, 'value', 1, np.int32)[polygons]
    points = _array(cloth.vertices, 'co', 3, np.float32).astype(float)
    corner_rest = rest[loops]
    area = simplify.cross(corner_rest[:, 1] - corner_rest[:, 0], corner_rest[:, 2] - corner_rest[:, 0])
    ids = list(finished.data[finished_mesh._PIECES])
    reverse = finished_mesh.turned(finished.get(finished_mesh._DOCUMENT), tuple(ids)) ^ (finished.matrix_world.determinant() < 0)
    area[reverse[piece]] *= -1
    front, behind = area > 1e-20, area < -1e-20
    if not front.any():
        raise placement.PlacementError('The finished mesh has no faces.')

    # Fronts and backs have the same vertices in the same order, half the mesh apart.
    back = np.full(len(points), -1)
    if behind.any():
        half = len(points) // 2
        own = np.unique(vertices[front])
        other = own + half if own[0] < half else own - half
        if not np.array_equal(np.unique(vertices[behind]), np.sort(other)):
            raise placement.PlacementError('Keep Thickness last in the finished mesh’s modifiers.')
        back[own] = other
    gaps = np.linalg.norm(points[back] - points, axis=1)[back >= 0]
    thickness = float(np.median(gaps)) if len(gaps) else 0.

    garment = store.load(root)
    grains = {p.id: p.grain for p in garment.pieces}
    sizes = _array(cloth.polygons, 'loop_total', 1, np.int32)
    loop_piece = np.repeat(_array(piece_attribute.data, 'value', 1, np.int32), sizes)
    flat = np.zeros_like(rest)
    for index, pid in enumerate(ids):
        flat[loop_piece == index] = fabrics.pattern_uv(rest[loop_piece == index], grains.get(pid, 0))
    # Keep the texture charts right-handed without changing the fabric print.
    flat[reverse[loop_piece], 0] *= -1
    sources = [(points, vertices[front], flat[loops[front]], pattern[loops[front]], piece[front])]
    size = float(np.linalg.norm(np.ptp(points, axis=0)))

    tree = BVHTree.FromPolygons(points.tolist(), vertices[front].tolist(), all_triangles=True)
    rig = finished.get(finish_armature._RIG)
    bones = [b.name for b in rig.data.bones if b.use_deform] if rig else []
    flat_parts, solid_parts, solids, lift = _details(root, garment, graph, size, tree, unwrap, retain, bones)
    charts = len(ids)
    for part_points, tris, uv, fabric_uv, chart, _, _ in solids:
        sources.append((part_points, tris, uv, fabric_uv, chart + charts))
        charts += int(chart.max()) + 1

    offsets = np.cumsum([0] + [len(s[0]) for s in sources])
    all_points = np.concatenate([s[0] for s in sources])
    tris = np.concatenate([s[1] + o for s, o in zip(sources, offsets)])
    uv = np.concatenate([s[2] for s in sources]).reshape(-1, 2)
    fabric_uv = np.concatenate([s[3] for s in sources]).reshape(-1, 2)
    chart = np.repeat(np.concatenate([s[4] for s in sources]), 3)
    index, first = simplify.corners(tris.ravel(), chart, uv)
    back = np.r_[back, np.full(len(all_points) - len(points), -1)]
    is_cloth = np.arange(len(tris)) < len(sources[0][1])
    thick = is_cloth & (back[tris] >= 0).all(axis=1)

    weights = np.zeros((len(all_points), len(bones)))
    if bones:
        weights[:len(points)] = _weights(cloth, groups, bones)
        for (part_points, _, _, _, _, rigid, anchor), start in zip(solids, offsets[1:]):
            weights[start:start + len(part_points)] = (anchor if anchor is not None else
                _follow(tree, points, vertices[front], weights, part_points, rigid))
    surface = simplify.Surface(
        index.reshape(-1, 3), tris.ravel()[first], uv[first], np.column_stack((all_points, _spread(weights) * size * .05)),
        np.where(thick, 2, 1), np.where(thick, 2, 0), np.where(is_cloth, 1., 4.))
    layout = finish_layers.sheets(finished, vertices, (piece, tuple(ids)))
    return Model(cloth, groups, flat_parts, solid_parts, len(ids), surface, back, chart[first], fabric_uv[first],
                 bones, weights, thickness, lift, size,
                 (_array(cloth.loops, 'vertex_index', 1, np.int32), loop_piece, flat),
                 layout.group if layout else None)


def _spread(weights):
    """The few directions in which bone weights vary most, so simplifying keeps bends."""
    if not weights.size:
        return weights[:, :0]
    centered = weights - weights.mean(axis=0)
    values, axes = np.linalg.eigh(centered.T @ centered)
    return centered @ axes[:, np.argsort(-values)[:4]]


def _follow(tree, points, triangles, weights, positions, rigid):
    """Weights of the nearest cloth; a rigid part moves as one."""
    wanted = positions
    if rigid is not None:
        count = np.bincount(rigid)
        wanted = np.column_stack([np.bincount(rigid, positions[:, k]) / np.maximum(count, 1) for k in range(3)])
        wanted[count == 0] = positions[0]
    result = finish_armature.nearest_weights(tree, points, triangles, weights, wanted)
    return result if rigid is None else result[rigid]


def _details(root, garment, graph, size, tree, unwrap, own, bones):
    """Return the meshes to paint on the cloth, the solid ones, their arrays, and the height of the paint."""
    flat_parts, solid_parts, solids, lift = [], [], [], 0.
    holes = {h.id for p in garment.pieces for h in p.buttonholes}
    for kind in surface_parts.kinds():
        objects = kind.instances(root) if hasattr(kind, 'instances') else [surface_parts.find(root, kind.MARK)]
        for obj in objects:
            if obj is None or not len(obj.data.polygons):
                continue
            mesh = own(_snapshot(obj, graph))
            points = _array(mesh.vertices, 'co', 3, np.float32).astype(float)
            if kind in (stitch_mesh, zipper_mesh, button_mesh):
                flat_parts.append(mesh)
                some = points[::max(1, len(points) // 4000)]
                lift = max(lift, *(tree.find_nearest(point)[3] for point in some))
            if kind in (stitch_mesh, zipper_mesh):
                continue
            solid_parts.append(mesh)
            vertices, loops, polygons = _triangles(mesh)
            if kind is trim_mesh:
                uv = _array(mesh.uv_layers[FABRIC_UV].uv, 'vector', 2, np.float32)[loops].astype(float)
                solids.append(_solid(points, vertices, uv, uv, None, size))
                continue
            if kind is button_mesh:
                thread = np.array([sid.partition('.')[0] in holes for sid in obj.data[kind._SLOTS]])
                solid = ~thread[_array(mesh.polygons, 'material_index', 1, np.int32)[polygons]]
                if not solid.any():
                    continue
                vertices = vertices[solid]
            used, vertices = np.unique(vertices, return_inverse=True)
            points, vertices = points[used], vertices.reshape(-1, 3)
            vertices = _lighter(points, vertices)
            used, vertices = np.unique(vertices, return_inverse=True)
            points, vertices = points[used], vertices.reshape(-1, 3)
            uv = unwrap(points, vertices)
            anchor = hardware_mesh.anchor_weights(root, obj[kind.MARK], bones) if kind is hardware_mesh and bones else None
            solids.append(_solid(points, vertices, uv, np.zeros_like(uv), solver.components(len(points), vertices), size, anchor))
    return flat_parts, solid_parts, solids, lift


def _lighter(points, triangles):
    """Drop detail that a texture shows just as well, before unwrapping."""
    whole = solver.components(len(points), triangles)
    _, whole = np.unique(whole, return_inverse=True)
    low, high = np.full((whole.max() + 1, 3), np.inf), np.full((whole.max() + 1, 3), -np.inf)
    np.minimum.at(low, whole, points)
    np.maximum.at(high, whole, points)
    tolerance = float(np.median(np.linalg.norm(high - low, axis=1))) * .01
    one = np.ones(len(triangles))
    surface = simplify.Surface(triangles, np.arange(len(points)), np.zeros((len(points), 2)), points, one, one * 0, one)
    for result in _finish(simplify.levels(surface, [0], tolerance)):
        return result.triangles


def _finish(generator):
    while True:
        try:
            next(generator)
        except StopIteration as done:
            return done.value


def _solid(points, triangles, uv, fabric_uv, rigid, size, anchor=None):
    """Number the flat parts of an unwrap, at real size and facing up."""
    index, first = simplify.corners(triangles.ravel(), np.zeros(triangles.size, int), uv.reshape(-1, 2))
    chart = solver.components(len(first), index.reshape(-1, 3))[index.reshape(-1, 3)[:, 0]]
    _, chart = np.unique(chart, return_inverse=True)
    p = points[triangles]
    real = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    signed = simplify.cross(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0])
    real, plain, up = (np.bincount(chart, x) for x in (real, np.abs(signed), signed))
    uv = uv * np.sqrt(real / np.maximum(plain, 1e-30))[chart][:, None, None]
    uv[..., 0] *= np.where(up < 0, -1, 1)[chart][:, None]
    # Long strips share the texture better in lengths.
    piece = np.floor(uv[:, :, 0].min(axis=1) / (size * .25))
    _, chart = np.unique(np.column_stack((chart, piece)), axis=0, return_inverse=True)
    return points, triangles, uv, fabric_uv, chart.ravel(), rigid, anchor


def _rim_sides(surface):
    tris = surface.triangles
    sides = tris[:, simplify.SIDES].reshape(-1, 2)
    _, edge, uses, _ = simplify.edges(surface.vertex[tris])
    rim = np.flatnonzero((uses[edge] == 1) & np.repeat(surface.rim > 0, 3))
    return sides[rim], rim // 3


def _rims(surface, sides):
    """How far the thickness reaches past each open edge in the chart."""
    along = surface.flat[sides[:, 1]] - surface.flat[sides[:, 0]]
    out = np.column_stack((along[:, 1], -along[:, 0]))
    out /= np.maximum(np.linalg.norm(out, axis=1)[:, None], 1e-30)
    total, count = np.zeros((2, len(surface.flat), 2))
    for k in (0, 1):
        np.add.at(total, sides[:, k], out)
        np.add.at(count, sides[:, k], 1)
    # Where two sides meet, reach their common corner, but never far out.
    reach = total / np.maximum((total**2).sum(axis=1)[:, None] / np.maximum(count, 1), .5)
    return reach


def layout(model, surface, size, pack):
    """Place every chart on the texture. pack(islands, gap, turn) returns a matrix for each."""
    tris, chart = surface.triangles, model.chart[surface.triangles[:, 0]]
    area = simplify.cross(*(surface.flat[tris[:, k]] - surface.flat[tris[:, 0]] for k in (1, 2))) / 2
    total = float((area * np.where(surface.rim > 0, 2, 1)).sum())
    model.rim = max(model.thickness, 2.5 * math.sqrt(total / .65) / size)  # at least two pixels
    sides, _ = _rim_sides(surface)
    reach = _rims(surface, sides)
    keys, islands = [], []
    for index in np.unique(chart):
        own = surface.flat[tris[chart == index]]
        edge = model.chart[sides[:, 0]] == index
        a, b = sides[edge].T
        flat, out = surface.flat, reach * model.rim
        strip = np.concatenate((np.stack((flat[b], flat[a], flat[a] + out[a]), axis=1),
                                np.stack((flat[b], flat[a] + out[a], flat[b] + out[b]), axis=1)))
        own = np.concatenate((own, strip))
        keys.append((int(index), False))
        islands.append(own)
        if (surface.rim[chart == index] > 0).any():
            keys.append((int(index), True))
            islands.append((own * (-1, 1))[:, ::-1])
    # Keep the grain upright unless turning pieces gains clearly more detail.
    upright, turned = (pack(islands, margin(size) / size, turn) for turn in (False, True))
    scales = [math.sqrt(abs(np.linalg.det(places[0][:, :2]))) for places in (upright, turned)]
    model.places = dict(zip(keys, turned if scales[1] > 1.06 * scales[0] else upright))


def margin(size):
    """Pixels between pieces: enough for five smaller copies of the texture."""
    return size // 128


def density(model):
    """Texture widths per meter."""
    return math.sqrt(abs(np.linalg.det(next(iter(model.places.values()))[:, :2])))


def _place(model, corner_chart, flat, back):
    result = np.zeros((len(flat), 2))
    for (chart, behind), matrix in model.places.items():
        mine = corner_chart == chart
        if behind == back and mine.any():
            points = flat[mine] * ((-1, 1) if back else (1, 1))
            result[mine] = points @ matrix[:, :2].T + matrix[:, 2]
    return result


def ray_targets(model):
    """The cloth's front and the solid details, each with one texture layout, or None."""
    surface = model.surface
    uv = _place(model, model.chart, surface.flat, False)
    cloth = model.chart[surface.triangles[:, 0]] < model.pieces
    result = []
    for mine in (cloth, ~cloth):
        tris = surface.triangles[mine]
        used, faces = np.unique(surface.vertex[tris], return_inverse=True)
        result.append(build('Texture target', surface.points[used, :3], faces.reshape(-1, 3), ((UV, uv[tris]),))
                      if len(tris) else None)
    return result


def unfold(model):
    """Give the full cloth mesh its texture positions, for baking its own look."""
    surface = model.surface
    vertex, piece, flat = model.loops
    front = np.full(len(model.back), -1)
    behind = np.flatnonzero(model.back >= 0)
    front[model.back[behind]] = behind
    is_back = front[vertex] >= 0
    owner = np.where(is_back, front[vertex], vertex)
    sides, _ = _rim_sides(surface)
    reach = _rims(surface, sides)
    # Match each face corner to its place in the pattern. Both sides of a seam share a vertex.
    cloth = np.flatnonzero(model.chart < model.pieces)
    joined, _ = simplify.corners(np.r_[surface.vertex[cloth], owner], np.r_[model.chart[cloth], piece],
                                 np.concatenate((surface.flat[cloth], flat)))
    lookup = np.full(joined.max() + 1, -1)
    lookup[joined[:len(cloth)]] = cloth
    corner = lookup[joined[len(cloth):]]
    edge = np.where((corner >= 0)[:, None], reach[corner], 0) * model.rim
    sizes = _array(model.cloth.polygons, 'loop_total', 1, np.int32)
    polygon = np.repeat(np.arange(len(sizes)), sizes)
    backs = np.bincount(polygon, is_back)[polygon]
    uv = _place(model, piece, flat, False)
    whole = backs == sizes[polygon]
    uv[whole] = _place(model, piece[whole], flat[whole], True)
    rim = is_back & ~whole
    uv[rim] = _place(model, piece[rim], flat[rim] + edge[rim], False)
    # The bake copy has no use for Workbench's layer. Free its slot for the atlas.
    from . import fabric_solid
    fabric_solid.remove_uv(model.cloth)
    layer = model.cloth.uv_layers.new(name=UV)
    if layer is None:
        raise ValueError('The finished mesh needs a free UV map for the game texture')
    layer.uv.foreach_set('vector', uv.ravel().astype(np.float32))
    model.cloth.uv_layers.active = layer  # baked into, while the fabric still reads its own layer


def fit(model, surface, locked=None):
    """Positions that follow the full cloth evenly, instead of cutting its curves short."""
    points = model.surface.points[:, :3].copy()
    tris, full = surface.triangles, model.surface
    charts = model.chart[tris[:, 0]]
    rows, columns, shares = [], [], []
    for index in range(model.pieces):
        own, corners = tris[charts == index], np.flatnonzero(model.chart == index)
        if not len(own) or not len(corners):
            continue
        found, share = drape._locate(surface.flat, own, full.flat[corners])
        inside = found >= 0
        rows.append(full.vertex[corners[inside]])
        columns.append(surface.vertex[own[found[inside]]])
        shares.append(share[inside])
    if not rows:
        return points
    rows, columns, shares = (np.concatenate(x) for x in (rows, columns, shares))
    target, start = points[rows], points.copy()
    total = np.bincount(columns.ravel(), shares.ravel(), minlength=len(points))
    for _ in range(12):
        missing = target - (points[columns] * shares[..., None]).sum(axis=1)
        for k in range(3):
            points[:, k] += np.bincount(columns.ravel(), (shares * missing[:, k:k+1]).ravel(), minlength=len(points)) / np.maximum(total, 1)
        if locked is not None:
            points[locked] = start[locked]
    front = np.flatnonzero((model.back >= 0) & (total > 0))
    points[model.back[front]] += points[front] - start[front]
    return points


def collision(root):
    """The finished garment's body, evaluated at the pose being baked."""
    target = finished_mesh.find(root).get(finished_mesh._BODY) or bpy.context.scene.designblender.body
    if target is None:
        return
    try:
        return body.read(bpy.context, target)
    except (body.BodyError, RuntimeError, ValueError):
        return


def body_intersections(model, surface, points, collision):
    """Reject new body intersections, while leaving source drape problems alone."""
    if collision is None:
        return np.empty(0, int)
    def triangles(surface):
        cloth = model.chart[surface.triangles[:, 0]] < model.pieces
        front = surface.vertex[surface.triangles[cloth]]
        thick = (model.back[front] >= 0).all(axis=1)
        return np.concatenate((front, model.back[front[thick]][:, ::-1]))

    faces, original = triangles(surface), triangles(model.surface)
    tree = BVHTree.FromPolygons(collision.positions.tolist(), collision.triangles.tolist(), all_triangles=True)
    cloth = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    hits = np.asarray(cloth.overlap(tree), int).reshape(-1, 2)
    used, index = np.unique(faces, return_inverse=True)
    samples = points[used]
    if len(hits):
        samples = np.concatenate((samples, finish.crossing_witnesses(points[faces[hits[:, 0]]],
                                                                    collision.positions[collision.triangles[hits[:, 1]]])))
    normals = checks._body_normals(collision.positions, collision.triangles)[:4]
    body_surface = collision.positions, collision.triangles, normals
    tolerance = max(model.size * .001, model.thickness * .5)
    distance, _ = finish_clearance._signed(tree, samples, body_surface)
    inside = distance < -tolerance
    if not inside.any():
        return np.empty(0, int)
    source = BVHTree.FromPolygons(model.surface.points[:, :3].tolist(), original.tolist(), all_triangles=True)
    nearest = np.array([source.find_nearest(point)[0] for point in samples[inside]])
    before, _ = finish_clearance._signed(tree, nearest, body_surface)
    bad = np.zeros(len(samples), bool)
    bad[inside] = distance[inside] < np.minimum(before, 0) - tolerance
    bad_faces = bad[:len(used)][index].reshape(-1, 3).any(axis=1)
    if len(hits):
        owners = np.r_[np.repeat(hits[:, 0], 3), np.repeat(hits[:, 0], 9)]
        bad_faces[owners[bad[len(used):]]] = True
    cloth_faces = np.flatnonzero(model.chart[surface.triangles[:, 0]] < model.pieces)
    thick = (model.back[surface.vertex[surface.triangles[cloth_faces]]] >= 0).all(axis=1)
    return np.unique(np.r_[cloth_faces, cloth_faces[thick]][bad_faces])


def _shell(model, surface):
    """Build the same fronts, backs and split rims for the fit and the published level."""
    sides, rim = _rim_sides(surface)
    a, b = surface.vertex[sides].T
    front = surface.vertex[surface.triangles]
    back = model.back
    thick = np.flatnonzero(surface.rim > 0)
    faces = np.concatenate((front, back[front[thick]][:, ::-1],
                            np.column_stack((b, a, back[a])), np.column_stack((b, back[a], back[b]))))
    return faces, np.r_[np.arange(len(front)), thick, rim, rim], sides


def _swapped(model, surface, points):
    """A coarse face can pass right through a pocket and leave no crossing.

    Every surviving vertex has its original index. Compare its side of
    the support on the two meshes, away from shared seams and open edges.
    """
    def panels(level):
        piece = model.chart[level.triangles[:, 0]]
        cloth = np.flatnonzero(piece < model.pieces)
        sheet = model.sheets[piece[cloth]]
        return {i: cloth[sheet == i] for i in np.unique(sheet)}

    def middle(p):
        mid = p.copy()
        thick = model.back >= 0
        mid[thick] = .5 * (p[thick] + p[model.back[thick]])
        return mid

    before, after = middle(model.surface.points[:, :3]), middle(points)
    original, reduced = panels(model.surface), panels(surface)
    full = model.surface.vertex[model.surface.triangles]
    faces = surface.vertex[surface.triangles]
    for i, j in combinations(reduced, 2):
        if len(original[i]) > len(original[j]):
            i, j = j, i
        patch, support = reduced[i], reduced[j]
        vertices = np.setdiff1d(faces[patch], faces[support])
        if not len(vertices):
            continue
        first = finish_layers._tree(before, full[original[j]])
        second = finish_layers._tree(after, faces[support])
        swapped = []
        for v in vertices:
            a, n, _, da = first.find_nearest(before[v])
            b, m, k, db = second.find_nearest(after[v])
            old, new = (before[v] - a) @ n, (after[v] - b) @ m
            if old * new < 0 and abs(old) > .5 * da and abs(new) > .5 * db:
                yield support[k]
                swapped.append(v)
        if swapped:
            yield from patch[np.isin(faces[patch], swapped).any(1)]


def layer_intersections(model, surface, points):
    """Return cloth faces to protect when making a coarser level."""
    if model.sheets is None:
        return np.empty(0, int)
    faces, source, _ = _shell(model, surface)
    piece = model.chart[surface.triangles[:, 0]]
    cloth = piece[source] < model.pieces
    source = source[cloth]
    sheets = model.sheets[piece[source]]
    contacts = [source[np.r_[x, y]] for _, _, x, y in finish_layers.crossings(points, faces[cloth], sheets)]
    contacts.append(np.fromiter(_swapped(model, surface, points), int))
    return np.unique(np.concatenate(contacts))


def protect(model, surface, faces, locked):
    """Keep the original geometry in places where a coarse face cuts another surface."""
    before = locked.sum()
    triangles = surface.triangles[faces]
    chart = model.chart[triangles[:, 0]]
    for number in np.unique(chart):
        corners = np.flatnonzero(model.chart == number)
        found, _ = drape._locate(surface.flat, triangles[chart == number], model.surface.flat[corners])
        locked[model.surface.vertex[corners[found >= 0]]] = True
    return locked.sum() > before


def level_mesh(model, surface, points, name):
    """One closed mesh from a level: fronts, backs, thickness and details."""
    tris, vertex = surface.triangles, surface.vertex
    thick = surface.rim > 0
    faces, source, sides = _shell(model, surface)
    reach = _rims(surface, sides)
    flat, out = surface.flat, surface.flat + reach * model.rim
    front, behind = (_place(model, model.chart, flat, back) for back in (False, True))
    beyond = _place(model, model.chart, out, False)
    a, b = sides.T
    back = model.back[vertex]
    uv = np.concatenate((front[tris], behind[tris[thick]][:, ::-1],
                         np.stack((front[b], front[a], beyond[a]), axis=1), np.stack((front[b], beyond[a], beyond[b]), axis=1)))
    p = model.pattern
    fabric = np.concatenate((p[tris], p[tris[thick]][:, ::-1], p[np.column_stack((b, a, a))], p[np.column_stack((b, a, b))]))
    used, faces = np.unique(faces, return_inverse=True)
    mesh = build(name, points[used], faces.reshape(-1, 3), ((UV, uv), (FABRIC_UV, fabric)))
    if model.sheets is not None:
        # Keep one extra ID for solid details, which are not cloth.
        piece = np.minimum(model.chart[tris[source, 0]], model.pieces)
        ids = mesh.attributes.new(shape_object._PIECE, 'INT', 'FACE')
        ids.data.foreach_set('value', piece.astype(np.int32))
    # Hard edges along the thickness keep its shading off the cloth.
    number = np.full(len(points), -1)
    number[used] = np.arange(len(used))
    hard = np.concatenate((np.column_stack((vertex[a], vertex[b])), np.column_stack((back[a], back[b]))))
    _mark_sharp(mesh, number[hard])
    return mesh, used


def _mark_sharp(mesh, pairs):
    if not len(pairs):
        return
    count = len(mesh.vertices)
    edges = np.sort(_array(mesh.edges, 'vertices', 2, np.int32), axis=1).astype(np.int64) @ (count, 1)
    pairs = np.sort(pairs, axis=1).astype(np.int64) @ (count, 1)
    mesh.attributes.new('sharp_edge', 'BOOLEAN', 'EDGE').data.foreach_set('value', np.isin(edges, pairs))
    mesh.update()


def publish(root, model, number, surface, points, name, collection):
    """Add one level to the scene, following the body's armature if the garment does."""
    mesh, used = level_mesh(model, surface, points, name)
    obj = bpy.data.objects.new(name, mesh)
    obj[MARK] = number
    if model.sheets is not None:
        mesh[finished_mesh._PIECES] = [*finished_mesh.find(root).data[finished_mesh._PIECES], '']
        mesh[finish_layers.GAME_SHEETS] = [*model.sheets.tolist(), -1]
    collection.objects.link(obj)
    rig = finished_mesh.find(root).get(finish_armature._RIG)
    if rig:
        obj.parent = rig  # at the armature's own place, as engines expect
        matrix = rig.matrix_world.copy()
    else:
        # At the garment's place, with its size applied.
        place, turn, _ = root.matrix_world.decompose()
        matrix = Matrix.LocRotScale(place, turn, None)
        obj.parent = root
        obj.matrix_parent_inverse = root.matrix_world.inverted()
        obj.matrix_basis = matrix
    mesh.transform(matrix.inverted())
    if matrix.determinant() < 0:
        mesh.flip_normals()
    if rig:
        weights = model.weights[used]
        # Plain weights: engines have no volume-preserving bend.
        rest = finish_armature._unpose(obj, rig, False, model.bones, weights)
        finish_armature.apply(obj, (rig, False, model.bones, weights, rest))
    return obj
