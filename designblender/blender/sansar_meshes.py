# SPDX-License-Identifier: Apache-2.0
"""Export one local mesh per source and instance it at the welded fittings."""

from collections import Counter
from functools import lru_cache

import bpy
from mathutils import Matrix
import numpy as np

from ..core import buttons, cloth_scale, document
from ..export import sansar_glb, sansar_parts
from ..export.sansar import ExportError
from ..export.sansar_v3_schema import MAX_PARTS, MAX_PART_TRIANGLES
from . import (game_bake, game_mesh, hardware_mesh, outfit, sansar_choices, sansar_details, sansar_light,
               shape_object, store)


def _mounts(root, garment, pieces, warnings, *, preview=False):
    """Use the same eligibility rules for the panel, the outfit and the file."""
    spans = sansar_light.preview_spans if preview else {}
    empty = set()
    for pid in pieces:
        piece = garment.piece(pid)
        for item in piece.hardware:
            if sansar_choices.baked(root, item):
                continue
            source = hardware_mesh.mesh_for(root, item)
            if not source or not source.polygons:
                warnings.append(f'{item.name} ({piece.name}): missing hardware mesh. The part was skipped.')
                continue
            light = source.designblender_light_mesh
            if light and not light.polygons and source not in empty:
                empty.add(source)
                warnings.append(f'Light Mesh {light.name} has no faces. Using Triangle Target for {source.name}.')
            mount = sansar_parts.Mount(item.name, pid, item.position, item.rotation, item.lift, item.scale, item.side)
            yield mount, sansar_light.choice(source, item.scale, spans)
        for item in piece.buttons:
            if sansar_choices.baked(root, item):
                continue
            target, mark = piece, item
            if item.fastened:
                target, mark = buttons.find(garment, item.hole)
                if target.id not in pieces:
                    continue
            mount = sansar_parts.Mount(item.id, target.id, mark.position, getattr(mark, 'rotation', 0),
                                       0, (item.diameter,) * 3, button=True)
            yield mount, (None, 0)


def _count(root, mounts, warnings, *, preview=False, budget=None):
    """Count each instance, reducing each distinct mesh and target just once."""
    counts, sources, reduced = Counter(), {}, {}
    estimated = False
    for mount, (source, target) in mounts.items():
        if mount.button:
            sides = root.designblender_button_sides
            # Four rings, two caps and four dimples.
            counts['Buttons', 8*sides - 4 + 4*((sides+1)//2 - 2)] += 1
            continue
        if target and preview:
            count = sansar_light.preview(source, target)
            estimated |= count is None
            count = count or target
        elif target:
            key = source, target
            if key not in reduced:
                reduced[key] = sansar_light.reduce(source, target)
                kept = len(reduced[key].faces)
                if kept > target:
                    warnings.append(f'{mount.name} needs {kept:,} triangles to keep its shape, shading and UVs. '
                                    'Choose a light mesh or bake the item.')
            sources[mount] = reduced[key]
            count = len(reduced[key].faces)
        else:
            sources[mount] = source
            count = sansar_light.triangles(source)
        counts[mount.name, count] += 1
    items = [dict(name=name, count=n, each=each, triangles=each*n) for (name, each), n in counts.items()]
    items.sort(key=lambda row: -row['triangles'])
    return sources, dict(name=root.name, budget=root.designblender_part_budget if budget is None else budget,
                         triangles=sum(row['triangles'] for row in items), items=items, estimated=estimated)


def _over_budget(row, limit):
    heavy = ', '.join(f"{item['name']} ({item['triangles']:,})" for item in row['items'][:3])
    return (f"{row['name']} has {row['triangles']:,} part triangles. {limit} "
            f"Most triangles come from {heavy}. Simplify the meshes, lower the detail or bake these items.")


def collect(root, garment, mesh, welded, warnings, budget=None):
    mounts = dict(_mounts(root, garment, mesh.pieces, warnings))
    if len(mounts) > MAX_PARTS:
        raise ExportError(f'{len(mounts)} parts exceed the limit of {MAX_PARTS}. Bake some buttons or hardware.')
    sources, row = _count(root, mounts, warnings, budget=budget)
    if row['triangles'] > MAX_PART_TRIANGLES:
        raise ExportError(_over_budget(row, f'The limit is {MAX_PART_TRIANGLES:,}.'))
    if row['triangles'] > row['budget']:
        warnings.append(_over_budget(row, f"Your budget is {row['budget']:,}."))
    rigid = {m.name for m in mounts if m.button}
    if rigid:
        finishes = sansar_details.button_finishes(root, garment, rigid, warnings)
        lift = .0005 * cloth_scale.pattern_unit(garment.pieces)
        for mount in mounts:
            if mount.button:
                mount.lift = lift
                sources[mount] = root.designblender_button_sides, finishes[mount.name], finishes[mount.name + '.holes']
    # Measure the exported mesh once per source, outside the panel's count pass.
    bounds = {}
    for mount, source in sources.items():
        if mount.button:
            continue
        if source not in bounds:
            if isinstance(source, sansar_light.Reduced):
                points = source.points
            else:
                points = game_mesh._array(source.vertices, 'co', 3, np.float32)
            xy = points[:, :2]
            bounds[source] = np.array([xy.min(axis=0), xy.max(axis=0)], float)
        mount.bounds = bounds[source]
    parts = [(sources[m], m.name, anchor, center, rotation, m.scale)
             for m, anchor, center, rotation in sansar_parts.bind(garment, mesh, welded, mounts)]
    return parts, row


# Other garments have no state.garment() cache. Only read these copies.
_read = lru_cache(maxsize=16)(document.loads)


def part_totals(scene, root, *, exported=None):
    """Garments worn with the active one, in wear order. Skip ignored layers."""
    rows = []
    for other, mode in outfit.choices(scene, root, displayed=True):
        if mode == 'IGNORE':
            continue
        if other == root and exported is not None:
            rows.append(exported)
            continue
        garment = _read(other[store.PROPERTY])
        known = shape_object.piece_ids(other)
        pieces = [p.id for p in garment.pieces if p.state != 'off' and (p.placement or p.id in known)]
        mounts = dict(_mounts(other, garment, pieces, [], preview=exported is None))
        _, row = _count(other, mounts, [], preview=exported is None)
        rows.append(row)
    return dict(garments=rows, total=sum(row['triangles'] for row in rows))


def _plain(name, finish, temporary):
    mat = bpy.data.materials.new(name)
    temporary.callback(bpy.data.materials.remove, mat)
    mat.use_nodes = True
    node = game_bake.principled(mat.node_tree)
    node.inputs['Base Color'].default_value = (*np.clip(finish[:3], 0, 1), 1.)
    node.inputs['Roughness'].default_value = finish[3]
    node.inputs['Metallic'].default_value = finish[4]
    return mat


def _button(source, temporary):
    """One unit across, with a raised lip and four dark dimples."""
    sides, *finishes = source
    angle = np.arange(sides) * (2 * np.pi / sides)
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    vertices, faces = [], []
    for radius, height in ((.5, 0.), (.5, .115), (.455, .16), (.405, .115)):
        start = len(vertices)
        vertices.extend((*xy, height) for xy in radius * unit)
        if start:
            for i in range(sides):
                a, b = start + i, start + (i + 1) % sides
                faces.append((a - sides, b - sides, b, a))
    faces.extend([tuple(reversed(range(sides))), tuple(range(3*sides, 4*sides))])
    count = (sides + 1) // 2
    angle = np.arange(count) * (2 * np.pi / count)
    dimple = np.column_stack((np.cos(angle), np.sin(angle)))
    for x in (-.135, .135):
        for y in (-.135, .135):
            start = len(vertices)
            vertices.extend((*xy, .116) for xy in dimple * .054 + (x, y))
            faces.append(tuple(range(start, start + count)))
    mesh = bpy.data.meshes.new('Button')
    temporary.callback(bpy.data.meshes.remove, mesh)
    mesh.from_pydata(vertices, [], faces)
    for label, finish in zip(('Button', 'Button dimples'), finishes):
        mesh.materials.append(_plain(label, finish, temporary))
    for polygon in mesh.polygons[-4:]:
        polygon.material_index = 1
    for polygon in mesh.polygons[:3*sides]:
        polygon.use_smooth = True
    mesh.update()
    return mesh


def link(context, parts, temporary, warnings):
    """Let Blender write split normals, UVs, images and material slots once per source."""
    sources = {}
    for source, *_ in parts:
        if source in sources:
            continue
        if isinstance(source, (bpy.types.Mesh, sansar_light.Reduced)):
            if isinstance(source, sansar_light.Reduced):
                original, mesh = source.source, source.build()
            else:
                original, mesh = source, source.copy()
            temporary.callback(bpy.data.meshes.remove, mesh)
            while len(mesh.uv_layers) > 1:
                mesh.uv_layers.remove(next(layer for layer in mesh.uv_layers if not layer.active_render))
            uv = mesh.uv_layers[0].name if mesh.uv_layers else None
            # The cloth needs custom attributes enabled in glTF. Keep
            # unrelated hardware attributes out of that export.
            for name in [a.name for a in mesh.attributes if a.name.startswith('_') and a.name != uv]:
                mesh.attributes.remove(mesh.attributes[name])
            for i, mat in enumerate(mesh.materials):
                if mat and not sansar_details.supported(mat, uv, warnings=warnings):
                    warnings.append(f'{original.name}: simplified material {mat.name} for Sansar.')
                    mesh.materials[i] = _plain(mat.name, sansar_details._material(mat), temporary)
        else:
            mesh = _button(source, temporary)
        obj = bpy.data.objects.new(mesh.name, mesh)
        temporary.callback(bpy.data.objects.remove, obj, do_unlink=True)
        context.scene.collection.objects.link(obj)
        obj.select_set(True)
        sources[source] = obj.name
    return sources


def instances(doc, welded, parts, sources, cloth_name):
    if not parts:
        return
    by_name = {n['name']: n for n in doc['nodes']}
    if any(name not in by_name or 'mesh' not in by_name[name] for name in [cloth_name, *sources.values()]):
        raise ExportError("Blender's glTF export dropped a garment mesh.")
    cloth = by_name[cloth_name]
    meshes = doc['meshes']
    index = cloth['mesh']
    meshes[0], meshes[index] = meshes[index], meshes[0]
    cloth['mesh'] = 0
    nodes, records = [cloth], []
    for source, name, anchor, center, rotation, scale in parts:
        mesh = by_name[sources[source]]['mesh']
        # Both the local mesh and the world axes change from Z up to Y up.
        w, x, y, z = Matrix(rotation.tolist()).to_quaternion()
        records.append(dict(name=name, node=len(nodes), anchor=anchor))
        nodes.append(dict(name=name, mesh=index if mesh == 0 else mesh,
                          translation=list(sansar_glb.to_gltf(center)), rotation=[x, z, -y, w],
                          scale=[scale[0], scale[2], scale[1]]))
    doc['nodes'] = nodes
    doc['scenes'][doc.get('scene', 0)]['nodes'] = list(range(len(nodes)))
    welded.extension['parts'] = records
