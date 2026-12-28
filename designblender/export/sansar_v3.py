# SPDX-License-Identifier: Apache-2.0
"""Prepare physical garment data and finish an ordinary GLB as cloth v3."""

import copy
from dataclasses import dataclass, replace
import math

import numpy as np

from .. import solver
from ..core import buttons, cloth_scale, curves, editing, layers, measure, pins, sewing, tacks
from ..core.seam_gaps import MAX_SEAM_GAP, SeamGaps
from ..solver import tacks as tack_hold
from . import sansar, sansar_glb as glb, sansar_v3_bands, sansar_v3_check, sansar_v3_joins
from .sansar import ExportError
from .sansar_v3_schema import MAX_BODY_GAP, MIN_BODY_GAP


@dataclass
class Garment:
    positions: np.ndarray  # (p, 3) Sansar Z-up, +Y facing, meters
    triangles: np.ndarray  # (m, 3) welded particle indices
    corner_rest: np.ndarray  # (m, 3, 2) piece-local pattern coordinates in meters
    corner_uvs: np.ndarray  # (m, 3, 2) packed into 0..1 at one uniform scale
    materials: list[sansar.MaterialSection]
    triangle_material: np.ndarray
    warnings: list[str]
    triangle_piece: np.ndarray
    scales: np.ndarray
    extension: dict
    lists: list
    buckling: list[float]
    # Facings and tacks held without stitches share particles. Both surfaces keep
    # their own render points there, so their normals stay apart. None means
    # one point per particle.
    render_triangles: np.ndarray | None = None
    render_particles: np.ndarray | None = None


def _fold(value, turned=False):
    direction = value.direction
    if turned:
        direction = 'valley' if direction == 'mountain' else 'mountain'
    return dict(angle=value.angle, direction=direction)


def _runs(segments):
    """Join edge segments into deterministic paths, retaining each edge once."""
    neighbors = {}
    for a, b in segments:
        if a != b:
            neighbors.setdefault(int(a), set()).add(int(b))
            neighbors.setdefault(int(b), set()).add(int(a))
    while neighbors:
        start = next((v for v in sorted(neighbors) if len(neighbors[v]) != 2), min(neighbors))
        path = [start]
        while neighbors.get(path[-1]):
            a = path[-1]
            b = min(neighbors[a])
            neighbors[a].remove(b)
            neighbors[b].remove(a)
            if not neighbors[a]:
                del neighbors[a]
            if not neighbors.get(b):
                neighbors.pop(b, None)
            path.append(b)
            if b == start or len(neighbors.get(b, ())) != 1:
                break
        yield path


def _elastic_paths(particles):
    """Split off each loop where a sewn edge meets the path again."""
    path, index = [], {}
    for particle in particles:
        if path and particle == path[-1]:
            continue
        if particle not in index:
            index[particle] = len(path)
            path.append(particle)
            continue
        start = index[particle]
        loop = path[start:]
        if len(loop) == 2:
            # Both sides of the same welded edge still pull.
            yield loop, False
            yield loop[::-1], False
        else:
            yield loop, True
        for vertex in loop[1:]:
            del index[vertex]
        del path[start + 1:]
    if len(path) > 1:
        yield path, False


def _span_segments(garment, mesh, spans):
    owners = garment.edge_owners()
    segments = {}
    for span in spans:
        if span.edge not in mesh.edge_vertices:
            continue
        piece, edge = owners[span.edge]
        ids = mesh.edge_vertices[span.edge]
        curve = editing.edge_curve(piece, edge)
        if curves.is_line(curve):
            lengths = np.linalg.norm(np.diff(mesh.rest[ids], axis=0), axis=1)
            along = np.r_[0, np.cumsum(lengths)] / lengths.sum()
        else:
            along = curves.t_to_fraction(curve, [curves.nearest(curve, p)[0] for p in mesh.rest[ids]])
        low, high = sorted((span.start, span.end))
        for j, middle in enumerate((along[:-1] + along[1:]) / 2):
            if low - 1e-9 <= middle <= high + 1e-9:
                segments.setdefault(piece.id, []).append((ids[j], ids[j + 1]))
    return segments


def _dart_tip(garment, mesh, seam, chain):
    # Meshing drops shared tips because they exert no sewing force.
    sides = [_span_segments(garment, mesh, spans) for spans in (seam.a, seam.b)]
    edges = [set(tuple(sorted(map(int, pair))) for pairs in side.values() for pair in pairs) for side in sides]
    vertices = [{v for pair in side for v in pair} for side in edges]
    a, b = chain.a, chain.b
    if (a == b).any():
        return a, b
    tips = vertices[0] & vertices[1]
    original_a, original_b = a, b
    for end in (-1, 0):
        if end == -1 and seam.zipper is not None and seam.zipper.closed != 1:
            continue
        for tip in sorted(tips):
            if all(tuple(sorted((int(ids[end]), tip))) in side for ids, side in zip((original_a, original_b), edges)):
                if end == -1:
                    a, b = np.r_[a, tip], np.r_[b, tip]
                else:
                    a, b = np.r_[tip, a], np.r_[tip, b]
                tips.remove(tip)
                break
    return a, b


def _fabrics(garment, pieces, warnings, body_gap=None):
    fabrics, assigned, used, buckling = [], [], {}, []
    source = {f.id: f for f in garment.fabrics}
    damping = solver.free_motion_damping()
    for piece in pieces:
        f = source[piece.fabric or garment.default_fabric]
        stretch = piece.interfacing.stretch if piece.interfacing else 1
        bending = piece.interfacing.bending if piece.interfacing else 1
        key = (f.id, (stretch, bending) if piece.interfacing else None)
        if key not in used:
            if f.thickness < .0001:
                raise ExportError(f"{f.name} is {cloth_scale.mm(f.thickness)} mm thick. Sansar v3 requires at "
                                  "least 0.1 mm. Increase the fabric thickness or keep the finished mesh.")
            warp, weft = f.stretch_warp * stretch, f.stretch_weft * stretch
            poisson = .2 * warp / weft
            limited = min(poisson, .49, math.nextafter(math.sqrt(warp / weft), 0))
            if limited != poisson:
                warnings.append(f'{f.name}: Poisson ratio was limited to {limited:g} for Sansar v3.')
            used[key] = len(fabrics)
            buckling.append(f.buckling)
            bend_warp, bend_weft = f.scaled_bend(bending)
            fabrics.append(dict(name=f.name + (' (interfacing)' if piece.interfacing else ''),
                density=f.density, stretchWarp=warp, stretchWeft=weft, shear=f.shear * stretch,
                bendWarp=bend_warp, bendWeft=bend_weft,
                poisson=limited, friction=f.friction, thickness=f.thickness, damping=damping))
            if body_gap is not None:
                fabrics[-1]['contactDistance'] = body_gap
        assigned.append(used[key])
    return fabrics, assigned, buckling


def _open_surface_seams(garment, mesh, positions, chains):
    """The `id()` of each run on an internal line that Check Garment would call open."""
    runs = [replace(chain, seam=str(i)) for i, chain in enumerate(chains)]  # judge every run by itself
    layer = np.array([garment.piece(pid).layer for pid in mesh.pieces])[mesh.vertex_piece]
    gaps = SeamGaps(runs, mesh.triangles, layer)
    opened = gaps.open_seams(gaps.measure(positions, MAX_SEAM_GAP * cloth_scale.mesh_unit(mesh)))
    return {id(chain) for i, chain in enumerate(chains) if chain.gap and str(i) in opened}


def prepare(garment, mesh, positions, facing=sansar.DEFAULT_FACING, material_sections=False, body=None,
            *, body_gap=None, hold_without_stitches=False, skin=None):
    """Keep piece-local rest charts, weld closed sewing, and retain authored constraints.

    `body_gap` is the distance in meters Sansar keeps from the body. None
    leaves it to the client. `hold_without_stitches` replaces the stitches of
    edges sewn onto internal lines and of cloth tacks without thread with
    shared points. `skin` is the body's (positions, triangles) beside the
    cloth, and those points stay clear of it.
    """
    if body_gap is not None and not MIN_BODY_GAP <= body_gap <= MAX_BODY_GAP:
        raise ExportError(f'Use a body gap from {MIN_BODY_GAP * 1000:g} to {MAX_BODY_GAP * 1000:g} mm.')
    axes = sansar.facing_axes(facing)
    if not mesh.pieces or not len(mesh.triangles):
        raise ExportError('There are no pieces to export.')
    positions = np.asarray(positions, dtype=float)
    if positions.shape != (len(mesh.rest), 3) or not np.isfinite(positions).all() or not np.isfinite(mesh.rest).all():
        raise ExportError('The cloth has invalid coordinates. Check the pattern and simulate again.')
    pieces = [garment.piece(pid) for pid in mesh.pieces]
    chains = sewing.sewn_runs(garment, mesh)
    # Pieces sewn onto an internal line stay separate surfaces: a welded line
    # there would give one edge three triangles.
    unit = cloth_scale.mesh_unit(mesh)
    closed = [c for c in chains if not c.gap and
              (np.linalg.norm(positions[c.a] - positions[c.b], axis=1) <= MAX_SEAM_GAP * unit).all()]
    still_open = _open_surface_seams(garment, mesh, positions, chains) if hold_without_stitches else ()
    binding, welded_pos = sansar._weld(pieces, mesh, positions, closed)
    # Turn the garment's front to +Y before the glTF axis conversion.
    welded_pos[:, :2] = welded_pos[:, :2] @ axes.T
    turned = layers.turned_pieces(garment, mesh.pieces)
    mesh = replace(mesh, triangles=layers.oriented_triangles(garment, mesh))
    triangles = binding[mesh.triangles]
    sansar._check_topology(pieces, mesh, welded_pos, triangles)
    # Use the same grips and overlap test as simulation.
    targets = {t.id: t.body.position for t in garment.tacks if t.body is not None}
    tack_grips, _ = tack_hold.tack_holds(garment, mesh, targets)
    warnings, held, refused, render = [], set(), {}, {}
    if hold_without_stitches:
        if skin is not None:
            skin = np.array(skin[0], float), skin[1]
            skin[0][:, :2] = skin[0][:, :2] @ axes.T
        shared, welded_pos, held, warnings, refused = sansar_v3_joins.hold(
            garment, mesh, binding, welded_pos, chains, tack_grips, still_open, skin)
        if held:
            render = dict(render_triangles=triangles, render_particles=shared)
            binding = shared[binding]
            triangles = shared[triangles]
            sansar._check_topology(pieces, mesh, welded_pos, triangles)
    if (np.abs(welded_pos) > 100).any():
        raise ExportError('Move the garment within 100 m of the origin before exporting.')
    uvs = sansar.pattern_uvs(pieces, mesh)
    rest = mesh.rest.copy()
    for i, piece in enumerate(pieces):
        own = mesh.vertex_piece == i
        rotation = editing._rotation(piece.grain)
        rest[own] = (rest[own] @ rotation * (1 - piece.shrink_weft / 100, 1 - piece.shrink_warp / 100)) @ rotation.T
    corner_rest = rest[mesh.triangles]
    metric = corner_rest.astype(np.float32).astype(float)
    sansar_v3_check._rest_check(metric, mesh.triangle_piece, [p.name for p in pieces])
    from ..core.steam import triangle_values
    scales = (1 - triangle_values(garment, mesh) / 100).astype(np.float32)
    materials, tri_material = sansar._materials(garment, pieces, mesh, material_sections)
    lists = []

    def listing(values, shape='SCALAR', component=5123):
        lists.append((np.asarray(values), shape, component))
        return len(lists) - 1

    fabrics, assigned, buckling = _fabrics(garment, pieces, warnings, body_gap)
    ext = dict(schemaVersion=3, mesh=0, particleCount=len(welded_pos), fabrics=fabrics,
               pieces=[dict(name=p.name, id=p.id, fabric=f, grain=p.grain, layer=p.layer,
                            pressure=-p.pressure if p.id in turned else p.pressure)
                       for p, f in zip(pieces, assigned)])
    if body is not None:
        ext['body'] = dict(kind='custom', pose='bind', **{k: body[k] for k in ('meshSha256', 'clearance') if k in body})
    seams, sewn = [], set()
    seam_by_id = {s.id: s for s in garment.seams}
    closed_ids = {id(c) for c in closed}

    def priority(chain):
        # A short fold may need both corners. Flat sewing can spare a pair.
        if id(chain) not in closed_ids and not chain.gap and seam_by_id[chain.seam].fold.angle:
            return (0, len(chain.a), chain.seam)
        return (1,)

    for chain in sorted(chains, key=priority):
        seam = seam_by_id[chain.seam]
        if id(chain) in held:
            if seam.fold.angle:
                warnings.append(f'{seam.id}: Sansar v3 cannot keep the full fold along this seam.')
            continue
        piece = mesh.pieces[mesh.vertex_piece[chain.a[0]]]
        item = dict(name=seam.id, id=seam.id, fold=_fold(seam.fold, piece in turned))
        a, b = _dart_tip(garment, mesh, seam, chain)
        a, b = binding[a], binding[b]
        if id(chain) in closed_ids:
            for path in _runs(zip(a[:-1], a[1:])):
                seams.append(dict(item, kind='welded', particles=listing(path)))
        else:
            pairs = np.column_stack((a, b))
            # Seams that meet at a corner share its pair; the format lists it once.
            kept = []
            for i, pair in enumerate(pairs):
                key = tuple(sorted(map(int, pair)))
                if hold_without_stitches and key[0] == key[1] and 0 < i < len(pairs) - 1:
                    continue
                if key not in sewn:
                    sewn.add(key)
                    kept.append(i)
            has_pair = (pairs[kept, 0] != pairs[kept, 1]).any()
            if seam.fold.angle and (chain.gap or len(kept) != len(pairs) or len(kept) < 2 or not has_pair):
                warnings.append(f'{seam.id}: Sansar v3 cannot keep the full fold along this seam.')
            if not has_pair:
                continue
            if chain.gap or len(kept) < 2 or np.ptp(kept) != len(kept) - 1:
                del item['fold']
            item.update(kind='stitched', pairs=listing(pairs[kept], 'VEC2'))
            if chain.gap:
                lengths = np.where(pairs[kept, 0] == pairs[kept, 1], 0, chain.gap)
                item['restLength'] = listing(lengths, component=5126)
            seams.append(item)
    folds = []
    for piece in pieces:
        for line in piece.lines:
            if line.hole or not line.fold.angle:
                continue
            segments = [(binding[a], binding[b]) for edge in line.edges if edge.id in mesh.edge_vertices
                        for a, b in zip(mesh.edge_vertices[edge.id][:-1], mesh.edge_vertices[edge.id][1:])]
            for path in _runs(segments):
                folds.append(dict(name=line.id, id=line.id, particles=listing(path), fold=_fold(line.fold, piece.id in turned)))
    attachments = []
    u, v = metric[:, 1] - metric[:, 0], metric[:, 2] - metric[:, 0]
    thirds = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) * scales.astype(float)**2 / 6
    area = np.bincount(triangles.ravel(), weights=np.repeat(thirds, 3), minlength=len(welded_pos))
    for band in garment.attachments:
        if not band.enabled:
            continue
        fraction = sansar_v3_bands.coverage(garment, mesh, band)
        covered = np.bincount(triangles.ravel(), weights=np.repeat(thirds * fraction, 3), minlength=len(area))
        ids = np.flatnonzero(covered > 0)
        if len(ids):
            item = dict(name=band.id, kind='body', region=band.region, particles=listing(ids),
                        weights=listing(np.clip(covered[ids] / area[ids], 0, 1), component=5126))
            if band.stiffness is not None:
                item['stiffness'] = band.stiffness
            attachments.append(item)
    for piece in pieces:
        if piece.state != 'active':
            continue
        faces = mesh.triangles[mesh.triangle_piece == mesh.pieces.index(piece.id)]
        flat = mesh.rest[faces]
        grips = []
        for pin in piece.pins:
            if not pin.enabled:
                continue
            kind = 'pin' if pin.hold == 'space' else 'body'
            if pin.position is not None:
                grips.append((pin.id, pin.position, pin.radius, kind))
            else:
                ids = np.unique(binding[pins.vertices(piece, pin, mesh)])
                if len(ids):
                    attachments.append(dict(name=pin.id, kind=kind, particles=listing(ids)))
        for name, position, radius, kind in grips:
            foot, _ = measure.tri_closest_features(np.asarray(position), *flat.transpose(1, 0, 2))
            ids = np.unique(binding[faces[np.linalg.norm(foot - position, axis=1) <= radius]])
            if len(ids):
                attachments.append(dict(name=name, kind=kind, particles=listing(ids)))
    for elastic in garment.elastics:
        ratio = max(.5, elastic.relaxed / 100)
        if elastic.relaxed < 50:
            warnings.append(f'{elastic.id}: relaxed elastic length was limited to 50% for Sansar v3.')
        for segments in _span_segments(garment, mesh, elastic.spans).values():
            for path in _runs(segments):
                for ids, closed_path in _elastic_paths(binding[path].tolist()):
                    attachments.append(dict(name=elastic.id, kind='elastic', particles=listing(ids),
                        relaxed=ratio, strength=elastic.strength, closed=closed_path))
    paired = {tuple(sorted(map(int, pair))) for seam in seams if seam['kind'] == 'stitched'
              for pair in lists[seam['pairs']][0]}
    joined = [(*pair, 0.) for pair in buttons.fastened_pairs(garment)]
    tack_grips = {hold.id: hold for hold in tack_grips}
    for tack in garment.tacks:
        ends = tacks.ends(garment, tack)
        if any(piece.id not in mesh.pieces or piece.state == 'off' for piece, _ in ends):
            warnings.append(f'{tack.id}: tack left out because a piece is missing from the export.')
        elif all(piece.state == 'frozen' for piece, _ in ends):
            warnings.append(f'{tack.id}: tack left out because the cloth is frozen.')
        elif tack.id not in tack_grips:
            warnings.append(f'{tack.id}: tack left out. Check that both grips are on cloth and do not overlap. '
                            'Move the marks or use a smaller particle distance.')
        elif tack.b is None:
            # Only the cloth end of a body hold goes in the file.
            ids = np.unique(binding[tack_grips[tack.id].a.vertices])
            attachments.append(dict(name=tack.id, kind='body', particles=listing(ids)))
            if tack.length:
                warnings.append(f'{tack.id}: Sansar body attachments have no thread length. '
                                'This tack will hold the cloth against the body.')
        elif tack.id not in held:
            (piece, point), (other, end) = ends
            joined.append((piece.id, point.position, other.id, end.position, tack.id, tack.length))
    has_threaded_tacks = False
    for pa, a, pb, b, name, length in joined:
        if pa not in mesh.pieces or pb not in mesh.pieces:
            warnings.append(f'{name}: stitch left out because a piece is missing from the export.')
            continue
        ids = []
        for pid, point in ((pa, a), (pb, b)):
            own = np.flatnonzero(mesh.vertex_piece == mesh.pieces.index(pid))
            ids.append(int(binding[own[np.argmin(np.linalg.norm(mesh.rest[own] - point, axis=1))]]))
        key = tuple(sorted(ids))
        if ids[0] == ids[1] or key in paired:
            warnings.append(f'{name}: stitch left out because the nearest points are already joined. '
                            'Use a smaller particle distance or move the marks apart.')
            continue
        item = dict(name=name, id=name, kind='stitched', pairs=listing([ids], 'VEC2'))
        if length:
            item['restLength'] = listing([length], component=5126)
            has_threaded_tacks = True
        seams.append(item)
        paired.add(key)
        if name in refused:
            warnings.append(refused[name])
    if has_threaded_tacks:
        warnings.append("Sansar's current client closes cloth tacks fully, ignoring thread length.")
    stitched = list(dict.fromkeys(s['name'] for s in seams if s['kind'] == 'stitched'))
    if hold_without_stitches and stitched:
        # Name every one, since a single stitch left behind brings the effect back.
        for i in range(0, len(stitched), 8):
            warnings.append(f"The file still has stitches at {', '.join(stitched[i:i + 8])}.")
        warnings.append('In Sansar, even one stitch can tangle layered cloth.')
    for key, values in (('seams', seams), ('folds', folds), ('attachments', attachments)):
        if values:
            ext[key] = values
    for piece in pieces:
        for item in piece.hardware:
            warnings.append(f'{item.name} ({piece.name}): Sansar v3 uses visual hardware without its {item.weight:g} g weight.')
        for item in piece.buttonholes:
            warnings.append(f'{item.id} ({piece.name}): Sansar bakes the buttonhole thread into the cloth.')
    for trim in garment.trims:
        warnings.append(f'{trim.name}: Sansar bakes piping and binding into the cloth.')
    for seam in garment.seams:
        if seam.zipper:
            warnings.append(f'{seam.id}: Sansar v3 leaves out zipper teeth and slider pulls.')
    return Garment(welded_pos, triangles, corner_rest, uvs, materials, tri_material, warnings,
                   mesh.triangle_piece, scales, ext, lists, buckling, **render)


def _append(doc, binary, values, shape, component=5126, target=None, bounds=False):
    dtype = {5126: '<f4', 5121: '<u1', 5123: '<u2', 5125: '<u4'}[component]
    values = np.asarray(values, dtype=dtype)
    binary.extend(b'\0' * (-len(binary) % 4))
    view = dict(buffer=0, byteOffset=len(binary), byteLength=values.nbytes)
    if target:
        view['target'] = target
    binary.extend(values.tobytes())
    doc.setdefault('bufferViews', []).append(view)
    accessor = dict(bufferView=len(doc['bufferViews']) - 1, componentType=component, count=len(values), type=shape)
    if bounds:
        rows = values.reshape(len(values), -1)
        accessor.update(min=rows.min(axis=0).tolist(), max=rows.max(axis=0).tolist())
    doc.setdefault('accessors', []).append(accessor)
    return len(doc['accessors']) - 1


def finish_glb(garment, doc, binary, exporter_version='0.1.0', blender_version=''):
    """Recover Blender's material order, append cloth accessors, and check saved bytes."""
    glb.check_render_content(doc, len(binary))
    original = copy.deepcopy(doc)
    access = sansar_v3_check.Accessors(original, binary)
    # Repack the render data, replacing only the cloth.
    source, binary = binary, bytearray()
    doc['accessors'], doc['bufferViews'] = [], []
    for image in doc.get('images', []):
        view = original['bufferViews'][image['bufferView']]
        start = view.get('byteOffset', 0)
        binary.extend(b'\0' * (-len(binary) % 4))
        image['bufferView'] = len(doc['bufferViews'])
        doc['bufferViews'].append(dict(buffer=0, byteOffset=len(binary), byteLength=view['byteLength']))
        binary.extend(source[start:start + view['byteLength']])
    copied = {}

    def copy_accessor(index, target, bounds=False):
        if index not in copied:
            a = original['accessors'][index]
            copied[index] = _append(doc, binary, access.read(index), a['type'], a['componentType'], target, bounds)
        return copied[index]

    for mesh in doc['meshes'][1:]:
        for prim in mesh['primitives']:
            prim['indices'] = copy_accessor(prim['indices'], 34963)
            prim['attributes'] = {key: copy_accessor(index, 34962, key == 'POSITION')
                                  for key, index in prim['attributes'].items()}
    ext = dict(garment.extension)
    lookup = {tuple(sorted(tri)): i for i, tri in enumerate(garment.triangles.tolist())}
    scales, exported = [], set()
    for prim in doc['meshes'][0]['primitives']:
        attrs = prim['attributes']
        old = {key: access.read(index) for key, index in attrs.items()}
        if glb.PARTICLE_ATTRIBUTE not in old:
            raise ExportError('glTF export dropped the particle binding attribute.')
        ids = sansar_v3_check._integers(old[glb.PARTICLE_ATTRIBUTE], len(garment.positions), glb.PARTICLE_ATTRIBUTE)
        indices = access.read(prim['indices']).reshape(-1, 3)
        rows, rest, pieces, new_ix, seen = [], [], [], [], {}
        for face in indices:
            particle_tri = ids[face]
            t = lookup.get(tuple(sorted(particle_tri.tolist())))
            if t is None or t in exported:
                raise ExportError("glTF export changed the garment's triangles.")
            exported.add(t)
            scales.append(garment.scales[t])
            corners = {int(p): k for k, p in enumerate(garment.triangles[t])}
            for vertex, particle in zip(face, particle_tri):
                chart = garment.corner_rest[t, corners[int(particle)]]
                piece = int(garment.triangle_piece[t])
                key = (int(vertex), *chart, piece)
                if key not in seen:
                    seen[key] = len(rows)
                    rows.append(vertex)
                    rest.append(chart)
                    pieces.append(piece)
                new_ix.append(seen[key])
        for key, values in old.items():
            shape = original['accessors'][attrs[key]]['type']
            prim['attributes'][key] = _append(doc, binary, values[rows], shape, target=34962, bounds=key == 'POSITION')
        prim['attributes']['_SANSAR_REST'] = _append(doc, binary, rest, 'VEC2', target=34962)
        prim['attributes']['_SANSAR_PIECE'] = _append(doc, binary, pieces, 'SCALAR', target=34962)
        prim['indices'] = _append(doc, binary, new_ix, 'SCALAR', 5123 if len(rows) <= 65535 else 5125, target=34963)
    if len(exported) != len(garment.triangles):
        raise ExportError("glTF export changed the garment's triangles.")
    refs = [_append(doc, binary, values, shape, component) for values, shape, component in garment.lists]
    for key in ('seams', 'folds', 'attachments'):
        ext[key] = [dict(item) for item in ext.get(key, [])]
        for item in ext[key]:
            for field in ('particles', 'pairs', 'restLength', 'weights'):
                if field in item:
                    item[field] = refs[item[field]]
        if not ext[key]:
            del ext[key]
    if np.any(garment.scales != 1):
        ext['triangleRestScale'] = _append(doc, binary, scales, 'SCALAR')
    ext['exporter'] = dict(name='DesignBlender', version=exporter_version, blender=blender_version)
    doc.setdefault('extensions', {})[glb.EXTENSION] = ext
    doc['extensionsUsed'] = [glb.EXTENSION]
    # SANSAR_cloth v3 rejects unknown fields, including in fabric records.
    if any(garment.buckling):
        doc.setdefault('extras', {})['designBlenderBuckling'] = garment.buckling
    doc['buffers'][0]['byteLength'] = len(binary)
    data = glb.write_glb(doc, binary)
    try:
        sansar_v3_check.check(data)
    except glb.GlbError as error:
        raise ExportError(str(error)) from error
    return data
