# SPDX-License-Identifier: Apache-2.0
"""Export one local mesh per source and instance it at the welded fittings."""

import bpy
from mathutils import Matrix
import numpy as np

from ..core import buttons, cloth_scale
from ..export import sansar_glb, sansar_parts
from ..export.sansar import ExportError
from ..export.sansar_v3_schema import MAX_PARTS, MAX_PART_TRIANGLES
from . import game_bake, hardware_mesh, sansar_choices, sansar_details


def collect(root, garment, mesh, welded, warnings):
    sources = {}
    keys = buttons.material_keys(garment)
    rigid = {keys[item.id] for pid in mesh.pieces for item in garment.piece(pid).buttons
             if not sansar_choices.baked(root, item)}
    finishes = sansar_details.button_finishes(root, garment, rigid, warnings) if rigid else {}
    lift = .0005 * cloth_scale.pattern_unit(garment.pieces)
    for pid in mesh.pieces:
        piece = garment.piece(pid)
        for item in piece.hardware:
            if sansar_choices.baked(root, item):
                continue
            source = hardware_mesh.mesh_for(root, item)
            if not source or not source.polygons:
                warnings.append(f'{item.name} ({piece.name}): missing hardware mesh. The part was skipped.')
                continue
            mount = sansar_parts.Mount(item.name, pid, item.position, item.rotation, item.lift, item.scale, item.side)
            sources[mount] = source
        for item in piece.buttons:
            if sansar_choices.baked(root, item):
                continue
            target, mark = piece, item
            if item.fastened:
                target, mark = buttons.find(garment, item.hole)
                if target.id not in mesh.pieces:
                    continue
            mount = sansar_parts.Mount(item.id, target.id, mark.position, getattr(mark, 'rotation', 0),
                                       lift, (item.diameter,) * 3, button=True)
            key = keys[item.id]
            sources[mount] = finishes[key], finishes[key + '.holes']
    # Check before copying meshes or baking large images. A repeated mesh
    # costs just as many triangles to draw as the original.
    if len(sources) > MAX_PARTS:
        raise ExportError(f'{len(sources)} parts exceed the limit of {MAX_PARTS}. Bake some buttons or hardware.')
    triangles = sum(len(s.loop_triangles) if isinstance(s, bpy.types.Mesh) else 148 for s in sources.values())
    if triangles > MAX_PART_TRIANGLES:
        raise ExportError(f'{triangles:,} part triangles exceed the limit of {MAX_PART_TRIANGLES:,}. '
                          'Simplify meshes or bake some buttons or hardware.')
    return [(sources[m], m.name, anchor, center, rotation, m.scale)
            for m, anchor, center, rotation in sansar_parts.bind(garment, mesh, welded, sources)]


def _plain(name, finish, temporary):
    mat = bpy.data.materials.new(name)
    temporary.callback(bpy.data.materials.remove, mat)
    mat.use_nodes = True
    node = game_bake.principled(mat.node_tree)
    node.inputs['Base Color'].default_value = (*np.clip(finish[:3], 0, 1), 1.)
    node.inputs['Roughness'].default_value = finish[3]
    node.inputs['Metallic'].default_value = finish[4]
    return mat


def _button(finishes, temporary):
    """One unit across, with a raised lip and four dark dimples. 148 triangles."""
    angle = np.arange(16) * (np.pi / 8)
    unit = np.column_stack((np.cos(angle), np.sin(angle)))
    vertices, faces = [], []
    for radius, height in ((.5, 0.), (.5, .115), (.455, .16), (.405, .115)):
        start = len(vertices)
        vertices.extend((*xy, height) for xy in radius * unit)
        if start:
            for i in range(16):
                a, b = start + i, start + (i + 1) % 16
                faces.append((a - 16, b - 16, b, a))
    faces.extend([tuple(reversed(range(16))), tuple(range(48, 64))])
    for x in (-.135, .135):
        for y in (-.135, .135):
            start = len(vertices)
            vertices.extend((*xy, .116) for xy in unit[::2] * .054 + (x, y))
            faces.append(tuple(range(start, start + 8)))
    mesh = bpy.data.meshes.new('Button')
    temporary.callback(bpy.data.meshes.remove, mesh)
    mesh.from_pydata(vertices, [], faces)
    for label, finish in zip(('Button', 'Button dimples'), finishes):
        mesh.materials.append(_plain(label, finish, temporary))
    for polygon in mesh.polygons[-4:]:
        polygon.material_index = 1
    for polygon in mesh.polygons[:48]:
        polygon.use_smooth = True
    mesh.update()
    return mesh


def link(context, parts, temporary, warnings):
    """Let Blender write split normals, UVs, images and material slots once per source."""
    sources = {}
    for source, *_ in parts:
        if source in sources:
            continue
        if isinstance(source, bpy.types.Mesh):
            mesh = source.copy()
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
                    warnings.append(f'{source.name}: simplified material {mat.name} for Sansar.')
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
