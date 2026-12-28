# SPDX-License-Identifier: Apache-2.0
"""Export a draped DesignBlender garment to a Sansar .glb file."""

from contextlib import ExitStack
from dataclasses import replace
from itertools import groupby
import math
import os
from pathlib import Path
import tempfile
import tomllib

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup
from bpy_extras.io_utils import ExportHelper
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import numpy as np

from ..core import buttons, colorways, document, layers, meshing, placement
from ..core.fabric_presets import DEFAULT_ROUGHNESS
from ..export import sansar, sansar_glb, sansar_v3, texture_bake
from ..export.sansar import ExportError
from ..export.sansar_v3_schema import DEFAULT_BODY_GAP, MAX_BODY_GAP, MIN_BODY_GAP
from . import body, colorway_tools, drape_record, sansar_choices, sansar_light, sansar_meshes, sansar_textures, shape_object, state, store


def read_body_record(root):
    """Return (stored drape record, warnings) for the v3 exporter."""
    obj = shape_object.find(root)
    record = drape_record.read(obj.data) if obj is not None else None
    warnings = [] if record is not None else [
        "The garment has no recorded body. Simulate it on a body before exporting."]
    return record, warnings


def _addon_version():
    manifest = Path(__file__).resolve().parents[1] / "blender_manifest.toml"
    try:
        with open(manifest, "rb") as stream:
            return str(tomllib.load(stream).get("version", "0.1.0"))
    except OSError:
        return "0.1.0"


def _principled_material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        mat.node_tree.nodes.clear()
        bsdf = mat.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
        output = mat.node_tree.nodes.new("ShaderNodeOutputMaterial")
        mat.node_tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])
    rgba = (*color, 1.0)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = DEFAULT_ROUGHNESS
    mat.diffuse_color = rgba
    return mat


def _run_gltf_export(path, tangents=False):
    gltf_export = bpy.ops.export_scene.gltf
    if "export_image_add_compressed_images" in gltf_export.get_rna_type().properties:
        image_options = dict(
            export_image_add_compressed_images=False,
            export_compressed_images_fallback=False,
        )
    else:
        image_options = dict(export_image_add_webp=False)
    try:
        result = gltf_export(
            filepath=path,
            export_format="GLB",
            use_selection=True,
            use_visible=False,
            use_renderable=False,
            use_active_collection=False,
            use_active_scene=True,
            export_apply=False,
            export_yup=True,
            export_texcoords=True,
            export_normals=True,
            export_tangents=tangents,
            export_materials="EXPORT",
            export_image_format="AUTO",
            export_keep_originals=False,
            **image_options,
            export_vertex_color="MATERIAL",
            export_all_vertex_colors=False,
            export_active_vertex_color_when_no_material=False,
            export_attributes=True,
            use_mesh_edges=False,
            use_mesh_vertices=False,
            export_cameras=False,
            export_lights=False,
            export_extras=False,
            export_animations=False,
            export_current_frame=True,
            export_skins=False,
            export_morph=False,
            export_gpu_instances=False,
            export_draco_mesh_compression_enable=False,
            export_use_gltfpack=False,
            export_shared_accessors=False,
            will_save_settings=False,
        )
    except Exception as error:
        raise ExportError(f"Blender's glTF exporter failed: {error}") from error
    if "FINISHED" not in result:
        raise ExportError("Blender's glTF exporter did not finish.")


# Degrees between the two faces at a seam. Seams that should look smooth reached 45 on real garments.
_FOLD, _FOLD_END = 60, 30


def _sharpen_folds(mesh, welded):
    """Shade each side of a folded seam by itself, as Blender shows the cloth.

    Welding averages the normals of the two sides. Across a fold the average
    points along the cloth and draws zigzag creases. Gentle seams keep it and
    show no line. A fold starts at _FOLD and follows its own seam down to
    _FOLD_END, since one limit would switch on and off where the angle varies.
    """
    count = len(mesh.loops)
    edge, particle = np.empty(count, np.int32), np.empty(len(mesh.vertices), np.float32)
    normal, ends = np.empty((count // 3, 3), np.float32), np.empty((len(mesh.edges), 2), np.int32)
    mesh.loops.foreach_get("edge_index", edge)
    mesh.attributes[sansar_glb.PARTICLE_ATTRIBUTE].data.foreach_get("value", particle)
    mesh.polygons.foreach_get("normal", normal.ravel())
    mesh.edges.foreach_get("vertices", ends.ravel())
    first, last = np.empty((2, len(ends)), int)
    last[edge], first[edge[::-1]] = np.arange(count), np.arange(count)[::-1]
    cosine = (normal[first // 3] * normal[last // 3]).sum(axis=1)
    fold, fold_end = np.cos(np.radians((_FOLD, _FOLD_END)))
    index = {pair: i for i, pair in enumerate(map(tuple, np.sort(particle[ends].astype(int), axis=1).tolist()))}
    sharp = np.zeros(len(ends), bool)
    for seam in welded.extension.get("seams", ()):
        if seam["kind"] != "welded":
            continue
        path = welded.lists[seam["particles"]][0]
        run = [index[pair] for pair in map(tuple, np.sort(np.column_stack((path[:-1], path[1:])), axis=1).tolist())]
        if path[0] == path[-1]:
            # Start a closed seam at its flattest edge, so no fold crosses the start.
            flat = int(np.argmax(cosine[run]))
            run = run[flat:] + run[:flat]
        for bent, group in groupby(run, key=lambda i: cosine[i] <= fold_end):
            group = list(group)
            sharp[group] = bent and cosine[group].min() <= fold
    mesh.edges.foreach_set("use_edge_sharp", sharp)


def _export_render_glb(context, welded, parts=(), tangents=False):
    """Export a temporary welded mesh via Blender's glTF exporter and return (gltf, binary)."""
    view_layer = context.view_layer
    selected = [o for o in view_layer.objects if o.select_get()]
    active = view_layer.objects.active

    temp_mesh = bpy.data.meshes.new("DesignBlenderSansarExport")
    temporary = ExitStack()
    temp_materials = []
    temp_obj = None
    linked = False
    try:
        particles, triangles = welded.render_particles, welded.render_triangles
        if particles is None:
            particles, triangles = np.arange(len(welded.positions)), welded.triangles
        n, m = len(particles), len(triangles)
        temp_mesh.vertices.add(n)
        temp_mesh.vertices.foreach_set("co", welded.positions[particles].ravel().astype(np.float32))
        temp_mesh.loops.add(3 * m)
        temp_mesh.polygons.add(m)
        temp_mesh.loops.foreach_set("vertex_index", triangles.ravel().astype(np.int32))
        temp_mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * m, 3, dtype=np.int32))
        temp_mesh.polygons.foreach_set("loop_total", np.full(m, 3, dtype=np.int32))
        temp_mesh.polygons.foreach_set("use_smooth", np.ones(m, dtype=bool))
        for section in welded.materials:
            mat = _principled_material(section.name, section.color)
            temp_materials.append(mat)
            temp_mesh.materials.append(mat)
        temp_mesh.polygons.foreach_set("material_index", welded.triangle_material.astype(np.int32))
        uv_layer = temp_mesh.uv_layers.new(name="UVMap")
        uv_layer.data.foreach_set("uv", welded.corner_uvs.ravel().astype(np.float32))
        ids = temp_mesh.attributes.new(sansar_glb.PARTICLE_ATTRIBUTE, "FLOAT", "POINT")
        ids.data.foreach_set("value", particles.astype(np.float32))
        temp_mesh.update(calc_edges=True)
        temp_mesh.validate()

        _sharpen_folds(temp_mesh, welded)

        temp_obj = bpy.data.objects.new("DesignBlenderSansarExport", temp_mesh)
        context.scene.collection.objects.link(temp_obj)
        linked = True

        for other in selected:
            other.select_set(False)
        sources = sansar_meshes.link(context, parts, temporary, welded.warnings)
        temp_obj.select_set(True)
        view_layer.objects.active = temp_obj
        view_layer.update()

        with tempfile.TemporaryDirectory(prefix="designblender_sansar_") as folder:
            render_path = os.path.join(folder, "render.glb")
            if tangents:
                _run_gltf_export(render_path, tangents=True)
            else:
                _run_gltf_export(render_path)
            with open(render_path, "rb") as stream:
                doc, binary = sansar_glb.read_glb(stream.read())
            sansar_meshes.instances(doc, welded, parts, sources, temp_obj.name)
            return doc, binary
    except sansar_glb.GlbError as error:
        raise ExportError(str(error)) from error
    finally:
        temporary.close()
        if temp_obj is not None:
            if linked:
                context.scene.collection.objects.unlink(temp_obj)
            bpy.data.objects.remove(temp_obj)
        temp_mesh.materials.clear()
        bpy.data.meshes.remove(temp_mesh)
        for mat in temp_materials:
            bpy.data.materials.remove(mat)
        for other in selected:
            if view_layer.objects.get(other.name) == other:
                other.select_set(True)
        if active is not None and view_layer.objects.get(active.name) == active:
            view_layer.objects.active = active
        else:
            view_layer.objects.active = None


def _skin(context, target):
    try:
        return body.read(context, target)
    except body.BodyError as error:
        raise ExportError(f"Could not check stitches against {target.name}. {error}") from error


def _check_fasteners(context, garment, welded, facing):
    """Check the actual button and tack stitches in the body's world space."""
    target = context.scene.designblender.body
    if target is None:
        return
    names = {pair[-1] for pair in buttons.fastened_pairs(garment)}
    names.update(t.id for t in garment.tacks if t.b is not None)
    stitches = [s for s in welded.extension.get('seams', ()) if s['kind'] == 'stitched' and s['id'] in names]
    if not stitches:
        return
    skin = _skin(context, target)
    tree = BVHTree.FromPolygons(skin.positions.tolist(), skin.triangles.tolist(), all_triangles=True)
    points = welded.positions.astype(np.float32)
    points[:, :2] = points[:, :2] @ sansar.facing_axes(facing)
    for stitch in stitches:
        for i, j in welded.lists[stitch['pairs']][0]:
            start, end = Vector(points[i]), Vector(points[j])
            direction = end - start
            if direction.length and tree.ray_cast(start, direction, direction.length)[0] is not None:
                raise ExportError(f"{stitch['name']}: the stitch crosses the body {target.name}. "
                                  "Move the marks or adjust the drape and simulate again.")


def _write_atomic(filepath, data, *, overwrite=True):
    folder = os.path.dirname(os.path.abspath(filepath))
    temporary = os.path.join(folder, f".{os.path.basename(filepath)}.{os.getpid()}.tmp")
    try:
        os.makedirs(folder, exist_ok=True)
        with open(temporary, "wb") as stream:  # not mkstemp, which hides the file from other users
            stream.write(data)
        if overwrite:
            os.replace(temporary, filepath)
        else:
            # A new file may have appeared since the batch was checked.
            os.link(temporary, filepath)
            os.remove(temporary)
    except OSError as error:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise ExportError(f"Could not write {filepath}: {error}") from error
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def export(context, root, filepath, facing=sansar.DEFAULT_FACING,
           texture_size=2048, report=None, colorway=None, *, overwrite=True, part_budget=None, part_report=None,
           body_gap=None, hold_without_stitches=None):
    """Export the garment under `root` to `filepath` as a verified Sansar GLB.

    `body_gap` is in meters. Left at None, it and `hold_without_stitches` follow the garment's settings.
    Returns a list of user-facing warnings. Raises ExportError on any failure.
    """
    if context.mode != "OBJECT" or (context.active_object is not None and context.active_object.mode != "OBJECT"):
        raise ExportError("Switch to Object Mode before exporting.")
    if root is None or not store.is_root(root):
        raise ExportError("Select a garment to export.")
    if not filepath:
        raise ExportError("Choose a file path to export to.")
    scale = context.scene.unit_settings.scale_length
    if abs(scale - 1.0) > 1e-6:
        raise ExportError(
            f"Scene Unit Scale is {scale:g}. Set Scene Properties > Units > Unit Scale to 1.0 "
            "(meters) before exporting."
        )
    shape_obj = shape_object.find(root)
    if shape_obj is None:
        raise ExportError("This garment has no 3D shape yet. Simulate the garment first before exporting.")

    context.view_layer.update()
    matrix = shape_object.world_matrix(shape_obj)
    if not all(math.isfinite(v) for row in matrix for v in row):
        raise ExportError("The garment's 3D object has an invalid transform.")
    det = matrix.to_3x3().determinant()
    if abs(det) <= 1e-12:
        raise ExportError(
            "The garment has a zero scale. Set a positive scale on the garment and its 3D mesh before exporting."
        )

    try:
        garment = store.load(root)
        if colorway and colorway != 'CURRENT':
            garment = colorways.at_colorway(garment, colorway)
        mesh, positions, left_out = shape_object.starting_shape(root, garment)
    except (document.DocumentError, meshing.MeshError, placement.PlacementError) as error:
        raise ExportError(str(error)) from error

    if det < 0:
        mesh = replace(mesh, triangles=mesh.triangles[:, [0, 2, 1]])

    if body_gap is None:
        body_gap = root.designblender_body_gap / 1000
    body_gap = round(body_gap, 7)  # drop the property's float32 tail
    if hold_without_stitches is None:
        hold_without_stitches = root.designblender_hold_without_stitches
    bounds = {}
    looks, warnings, textured = sansar_textures.read(root, garment, mesh.pieces, mesh=mesh, bounds=bounds)
    # Fabrics with the default finish are joined by color. Another finish needs its own material, but no images.
    by_fabric = textured or any(look.metallic or not np.isclose(look.roughness, DEFAULT_ROUGHNESS) for look in looks)
    try:
        record, _ = read_body_record(root)
        target = context.scene.designblender.body
        skin = _skin(context, target) if hold_without_stitches and target is not None else None
        welded = sansar_v3.prepare(garment, mesh, positions, facing=facing,
                                  material_sections=by_fabric, body=record,
                                  body_gap=None if body_gap == DEFAULT_BODY_GAP else body_gap,
                                  hold_without_stitches=hold_without_stitches,
                                  skin=skin and (skin.positions, skin.triangles))
    except sansar_glb.GlbError as error:
        raise ExportError(str(error)) from error
    _check_fasteners(context, garment, welded, facing)
    from . import finish_checks, wind
    for warning in finish_checks.export_warnings(context, root):
        warnings.append(f'{warning} Sansar uses the simulated cloth.')
    if wind.read(context):
        warnings.append('Sansar export keeps the draped shape but leaves out wind. Set up wind again in the destination.')
    if left_out:
        names = ", ".join(p.name for p in left_out)
        warnings.append(f"Left out pieces with no 3D shape: {names}.")

    parts, counts = sansar_meshes.collect(root, garment, mesh, welded, warnings, part_budget, bounds=bounds)
    if part_report is not None:
        part_report.update(sansar_meshes.part_totals(context.scene, root, exported=counts))
    atlas = None
    if textured:
        pieces = [garment.piece(pid) for pid in mesh.pieces]
        rest = mesh.rest[layers.oriented_triangles(garment, mesh)]
        try:
            atlas = texture_bake.bake_maps(pieces, rest, mesh.triangle_piece, welded.corner_uvs, looks, int(texture_size))
        except ValueError as error:
            raise ExportError(str(error)) from error
    gltf, binary = _export_render_glb(context, welded, parts, tangents=any(look.has_normal() for look in looks))
    if by_fabric:
        # A single fabric can cover both puckered and plain pieces.
        sections = []
        for i in range(len(welded.materials)):
            indices = np.unique(mesh.triangle_piece[welded.triangle_material == i])
            sections.append(max((looks[j] for j in indices), key=lambda look: (bool(look.details), look.has_normal())))
        if atlas is not None:
            gltf, binary = texture_bake.embed(gltf, binary, atlas, sections)
        else:
            texture_bake.finishes(gltf, sections)
    try:
        data = sansar_v3.finish_glb(
            welded,
            gltf,
            binary,
            exporter_version=_addon_version(),
            blender_version=bpy.app.version_string,
        )
    except sansar_glb.GlbError as error:
        raise ExportError(str(error)) from error
    _write_atomic(filepath, data, overwrite=overwrite)
    if atlas is not None and report is not None:
        detail = texture_bake.pixels_per_cm(rest, welded.corner_uvs, int(texture_size))
        report(f"Texture: {texture_size} × {texture_size} pixels, {detail:.1f} pixels per centimeter.")
    return welded.warnings + warnings


def colorway_paths(garment, filepath):
    """Numbered names remain distinct on case-insensitive filesystems."""
    import re
    path = Path(filepath)
    def part(text, limit):
        value = re.sub(r'[^\w-]+', '_', text, flags=re.UNICODE).strip('_-')
        return value.encode('utf-8')[:limit].decode('utf-8', errors='ignore').rstrip('_-') or 'Colorway'
    result = []
    for index, look in enumerate(garment.colorways, 1):
        name = part(look.name, 96)
        result.append((look.id, path.with_name(f'{part(path.stem, 72)}_{index:02d}_{name}.glb')))
    return result


def export_colorways(context, root, filepath, colorway='CURRENT', facing=sansar.DEFAULT_FACING,
                     texture_size=2048, report=None):
    if colorway != 'ALL':
        return export(context, root, filepath, facing, texture_size, report, colorway)
    paths = colorway_paths(store.load(root), filepath)
    for _, path in paths:
        if os.path.lexists(path):
            raise ExportError(f"{path} already exists. Choose another name for All Colorways.")
    warnings = []
    for cid, path in paths:
        warnings.extend(export(context, root, str(path), facing, texture_size, report, cid, overwrite=False))
        if report is not None:
            report(f"Exported Sansar garment to {path.absolute()}")
    return warnings


# --- Blender UI ---------------------------------------------------------------


def _source_note(layout, context):
    box = layout.box()
    box.label(text="Source: simulated cloth", icon="INFO")
    box.label(text="Finished Mesh")
    box.label(text="smoothing/thickness")
    box.label(text="are not included")
    box.label(text="Front fabric on both sides")
    box.label(text="Opacity clips at 50%")


def _fit_settings(layout, context):
    root = state.root(context)
    if root is None:
        return
    box = layout.box()
    box.prop(root, 'designblender_body_gap')
    box.prop(root, 'designblender_hold_without_stitches')


def _part_budget(layout, context):
    root = state.root(context)
    if root is None:
        return
    totals = sansar_meshes.part_totals(context.scene, root)
    box = layout.box()
    box.prop(root, 'designblender_part_budget')
    if any(p.buttons for p in state.garment(context).pieces):
        box.prop(root, 'designblender_button_sides')
    for garment in totals['garments']:
        total, budget = garment['triangles'], garment['budget']
        row = box.row()
        row.alert = total > budget
        row.label(text=garment['name'])
        row.label(text=f"{total:,} / {budget:,}")
        for item in garment['items']:
            row = box.row()
            row.label(text=item['name'])
            count = f"{item['count']} × {item['each']:,} = " if item['count'] > 1 else ''
            row.label(text=f"{count}{item['triangles']:,}")
        if total > budget:
            box.label(text='Over budget. Simplify or bake.', icon='ERROR')
    box.label(text=f"Worn together: {totals['total']:,} triangles")
    if any(g['estimated'] for g in totals['garments']):
        box.label(text='Estimated until export', icon='INFO')


class SansarExportSettings(PropertyGroup):
    colorway: EnumProperty(name='Colorway', items=colorway_tools.export_items)
    facing: EnumProperty(
        name="Garment Faces",
        description="Direction the front of the garment faces in Blender",
        items=sansar.FACINGS,
        default=sansar.DEFAULT_FACING,
    )
    texture_size: EnumProperty(
        name="Texture Size",
        description="Detail for fabric images and graphics",
        items=sansar_textures.SIZE_ITEMS,
        default="2048",
    )


class DESIGNBLENDER_OT_export_sansar(Operator, ExportHelper):
    """Export the simulated cloth as a Sansar v3 garment (.glb). Client support is unverified"""

    bl_idname = "designblender.export_sansar"
    bl_label = "Export Sansar Garment"
    filename_ext = ".glb"
    filter_glob: StringProperty(default="*.glb", options={"HIDDEN"})
    colorway: EnumProperty(name='Colorway', items=colorway_tools.export_items)

    facing: EnumProperty(
        name="Garment Faces",
        description="Direction the front of the garment faces in Blender",
        items=sansar.FACINGS,
        default=sansar.DEFAULT_FACING,
    )
    texture_size: EnumProperty(
        name="Texture Size",
        description="Detail for fabric images and graphics",
        items=sansar_textures.SIZE_ITEMS,
        default="2048",
    )

    @classmethod
    def poll(cls, context):
        return state.root(context) is not None

    def invoke(self, context, event):
        settings = context.scene.designblender_sansar
        self.facing = settings.facing
        self.texture_size = settings.texture_size
        self.colorway = settings.colorway
        garment = state.garment(context)
        if garment is not None and garment.name:
            self.filepath = bpy.path.clean_name(garment.name) + self.filename_ext
        return super().invoke(context, event)

    def draw(self, context):
        layout = self.layout
        _source_note(layout, context)
        _fit_settings(layout, context)
        sansar_choices.draw(layout, context)
        _part_budget(layout, context)
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "facing")
        layout.prop(self, "colorway")
        if sansar_textures.matters(state.root(context), state.garment(context), getattr(self, 'colorway', 'CURRENT')):
            layout.prop(self, "texture_size")

    def execute(self, context):
        settings = context.scene.designblender_sansar
        settings.facing = self.facing
        settings.texture_size = self.texture_size
        settings.colorway = self.colorway
        try:
            warnings = export_colorways(context, state.root(context), self.filepath, self.colorway,
                self.facing, int(self.texture_size), lambda message: self.report({'INFO'}, message))
        except ExportError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        for warning in warnings:
            self.report({"WARNING"}, warning)
        if self.colorway != 'ALL':
            self.report({"INFO"}, f"Exported Sansar garment to {os.path.abspath(self.filepath)}")
        return {"FINISHED"}


class DESIGNBLENDER_PT_sansar_export(Panel):
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "DesignBlender"
    bl_label = "Sansar Export"
    bl_order = 70
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        layout.prop(context.scene.designblender, "garment", text="")
        _source_note(layout, context)
        _fit_settings(layout, context)
        sansar_choices.draw(layout, context)
        _part_budget(layout, context)
        layout.use_property_split = True
        layout.use_property_decorate = False
        settings = context.scene.designblender_sansar
        layout.prop(settings, "facing")
        layout.prop(settings, "colorway")
        if sansar_textures.matters(state.root(context), state.garment(context), settings.colorway):
            layout.prop(settings, "texture_size")
        layout.operator(DESIGNBLENDER_OT_export_sansar.bl_idname, text="Sansar Garment (.glb)", icon="EXPORT")


def _export_menu(self, _context):
    self.layout.operator(DESIGNBLENDER_OT_export_sansar.bl_idname, text="Sansar Garment (.glb)")


_CLASSES = (sansar_choices.DESIGNBLENDER_OT_sansar_parts, SansarExportSettings, DESIGNBLENDER_OT_export_sansar, DESIGNBLENDER_PT_sansar_export)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_sansar = PointerProperty(type=SansarExportSettings)
    bpy.types.Object.designblender_body_gap = FloatProperty(
        name='Body Gap (mm)',
        description='How far this garment stays from the body in Sansar. Raise it if skin shows through, '
                    'and give outer layers more than the ones underneath. It also keeps the garment\'s own '
                    'layers apart, so a large gap can puff out lapels and pockets',
        min=MIN_BODY_GAP * 1000, max=MAX_BODY_GAP * 1000, soft_max=15, default=DEFAULT_BODY_GAP * 1000,
        step=50, precision=1)
    bpy.types.Object.designblender_hold_without_stitches = BoolProperty(
        name='Hold Without Stitches',
        description='Hold facings, hems, linings and pockets sewn onto an internal line, and cloth tacks with no '
                    'thread length, by shared points of cloth. Even one stitch can tangle layered cloth in Sansar. '
                    'Fastened buttons, tacks with thread and open seams stay stitched',
        default=False)
    bpy.types.Object.designblender_part_budget = IntProperty(
        name='Part Budget', description='Warn above this many 3D part triangles on this garment',
        min=0, default=4000, soft_max=10000)
    bpy.types.Object.designblender_button_sides = IntProperty(
        name='Button Sides', description='Sides around each 3D button on this garment',
        min=8, default=16, max=24)
    bpy.types.Mesh.designblender_light_mesh = PointerProperty(
        type=bpy.types.Mesh, name='Light Mesh', poll=lambda mesh, other: mesh != other and bool(other.polygons),
        description='Use this local mesh for all 3D copies of this hardware, with its own materials and UVs')
    bpy.types.Mesh.designblender_part_target = IntProperty(
        name='Triangle Target', description='Triangles per 3D copy of this mesh. Zero sets the target by size',
        min=0, default=0, soft_max=1000)
    sansar_light.register()
    bpy.types.TOPBAR_MT_file_export.append(_export_menu)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(_export_menu)
    sansar_light.unregister()
    sansar_meshes._read.cache_clear()
    del bpy.types.Mesh.designblender_part_target
    del bpy.types.Mesh.designblender_light_mesh
    del bpy.types.Object.designblender_button_sides
    del bpy.types.Object.designblender_part_budget
    del bpy.types.Object.designblender_hold_without_stitches
    del bpy.types.Object.designblender_body_gap
    del bpy.types.Scene.designblender_sansar
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
