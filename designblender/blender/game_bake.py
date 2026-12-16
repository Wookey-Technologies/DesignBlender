# SPDX-License-Identifier: Apache-2.0
"""Copy a garment's look into images, in a separate scene that is removed afterwards."""

from dataclasses import dataclass

import bpy
import numpy as np

from ..export import texture_bake
from . import game_mesh

SCENE = 'Game Mesh Bake'
MARK = 'designblender_game_bake'
_SHIFTS = np.array(((.375, -.125), (-.125, -.375), (.125, .375), (-.375, .125)))  # of a pixel, to soften edges


@dataclass
class Bake:
    """One run of Blender's baker. The operator decides how to wait for it."""
    context: dict
    options: dict


def principled(tree):
    """Return the Principled surface connected to the active output."""
    output = tree.get_output_node('CYCLES')
    socket = output.inputs['Surface'] if output else None
    if socket and socket.is_linked:
        node = socket.links[0].from_node
        if node.type == 'BSDF_PRINCIPLED':
            return node
    return None


class _Surface:
    """A copy of a material that shows one channel of its Principled BSDF as plain light."""

    def __init__(self, material):
        if material is None:
            material = bpy.data.materials.new(SCENE)
            self.material = material
        else:
            self.material = material.copy()
            self.material.name = SCENE
        self.material.use_nodes = True
        nodes, links = self.material.node_tree.nodes, self.material.node_tree.links
        output = self.material.node_tree.get_output_node('CYCLES') or nodes.new('ShaderNodeOutputMaterial')
        self.output = output.inputs['Surface']
        self.shader = self.output.links[0].from_socket if self.output.is_linked else None
        self.node = principled(self.material.node_tree)
        if self.node is None:
            found = [node for node in nodes if node.type == 'BSDF_PRINCIPLED']
            self.node = found[0] if len(found) == 1 else None
        self.light = nodes.new('ShaderNodeEmission')
        self.image = nodes.new('ShaderNodeTexImage')
        for node in nodes:
            node.select = node == self.image
        nodes.active = self.image
        self.values = nodes.new('ShaderNodeCombineColor')
        if self.node:
            for name, target in zip(('Roughness', 'Metallic', 'Alpha'), self.values.inputs):
                self._follow(self.node.inputs[name], target)
        else:
            for value, target in zip((material.roughness, material.metallic, 1), self.values.inputs):
                target.default_value = value

    def _follow(self, source, target):
        links = self.material.node_tree.links
        if source.is_linked:
            links.new(source.links[0].from_socket, target)
            return
        for link in list(target.links):
            links.remove(link)
        target.default_value = source.default_value

    def show(self, channel, image):
        self.image.image = image
        links, color = self.material.node_tree.links, self.light.inputs['Color']
        if channel == 'normal':
            if self.shader:
                links.new(self.shader, self.output)
            return
        links.new(self.light.outputs[0], self.output)
        if channel == 'values':
            links.new(self.values.outputs[0], color)
        elif self.node:
            self._follow(self.node.inputs['Base Color'], color)
        else:
            for link in list(color.links):
                links.remove(link)
            color.default_value = self.material.diffuse_color


class Studio:
    """The scene holding copies of everything that is baked."""

    def __init__(self, device='CPU'):
        self.scene = bpy.data.scenes.new(SCENE)
        self.scene[MARK] = True
        self.scene.render.engine = 'CYCLES'
        self.scene.cycles.device = device
        self.scene.cycles.use_denoising = False
        self.scene.cycles.use_adaptive_sampling = False
        self.scene.world = bpy.data.worlds.new(SCENE)
        self.materials = {}

    def own(self, mesh):
        """Remember a mesh even when the run stops before it is used."""
        mesh[MARK] = True
        return mesh

    def add(self, mesh, groups=()):
        self.own(mesh)
        obj = bpy.data.objects.new(SCENE, mesh)
        for name in groups:
            obj.vertex_groups.new(name=name)
        self.scene.collection.objects.link(obj)
        if not len(mesh.materials):
            mesh.materials.append(None)
        for index, material in enumerate(mesh.materials):
            mesh.materials[index] = self._copy(material)
        return obj

    def _copy(self, material):
        if material not in self.materials:
            self.materials[material] = _Surface(material)
        return self.materials[material].material

    def image(self, size):
        image = bpy.data.images.new(SCENE, size, size, alpha=True, float_buffer=True, is_data=True)
        image.generated_color = (0, 0, 0, 0)
        return image

    def show(self, channel, image):
        for surface in self.materials.values():
            surface.show(channel, image)

    def release(self, image):
        """Bakes at 4096 need room for the next image."""
        for surface in self.materials.values():
            if surface.image.image == image:
                surface.image.image = None
        bpy.data.images.remove(image, do_unlink=True)

    def bake(self, active, sources=(), *, kind='EMIT', samples=1, together=False, **options):
        layer = self.scene.view_layers[0]
        chosen = [*sources, active]
        for obj in self.scene.objects:
            obj.select_set(obj in chosen, view_layer=layer)
        layer.objects.active = active
        self.scene.cycles.samples = samples
        context = dict(scene=self.scene, view_layer=layer, active_object=active, object=active,
                       selected_objects=chosen, selected_editable_objects=chosen)
        options.update(type=kind, margin=0, use_clear=False, use_selected_to_active=bool(sources) and not together)
        return Bake(context, options)

    def close(self):
        sweep()


def sweep():
    """Remove the baking scene and all that only it used, also after an undo brought it back."""
    for scene in [s for s in bpy.data.scenes if s.get(MARK)]:
        for obj in list(scene.objects):
            mesh = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        world = scene.world
        bpy.data.scenes.remove(scene)
        if world and world.users == 0:
            bpy.data.worlds.remove(world)
    for collection in (bpy.data.materials, bpy.data.images):
        for item in [i for i in collection if i.name.startswith(SCENE) and i.users == 0]:
            collection.remove(item)
    for mesh in [m for m in bpy.data.meshes if m.get(MARK) and m.users == 0]:
        bpy.data.meshes.remove(mesh)


def _read(image):
    size = image.size[0]
    pixels = np.empty(size * size * 4, np.float32)
    image.pixels.foreach_get(pixels)
    return pixels.reshape(size, size, 4)


def _spread(pixels, covered):
    """Continue colors into the gaps, so smaller copies of the texture stay clean."""
    pixels[~covered] = 0
    texture_bake._fill_gaps(pixels, covered)
    return pixels


def maps(studio, model, level, size, occlusion):
    """Bake every channel, as a generator of (progress, text) and Bake runs.

    The full cloth gives its own look through the shared layout, so nothing is
    projected between its layers. Only details are read by short rays.
    Returns arrays with rows from the bottom: color, alpha, roughness,
    metallic, normal and, if asked for, occlusion.
    """
    cloth = studio.add(model.cloth, model.groups)
    sources, targets = {}, []
    for label, meshes in (('paint', model.flat_parts), ('solid', model.solid_parts)):
        for mesh in meshes:
            if mesh not in sources:
                sources[mesh] = studio.add(mesh)
    front, solid = game_mesh.ray_targets(model)
    for mesh in (front, solid):
        if mesh:
            studio.own(mesh)
    reach = model.size * 2e-4
    if front and model.flat_parts:
        targets.append((studio.add(front), [sources[m] for m in model.flat_parts], model.lift + reach))
    if solid and model.solid_parts:
        targets.append((studio.add(solid), [sources[m] for m in model.solid_parts], reach * 3))
    shifts = [(target, _uvs(target)) for target, _, _ in targets]
    result = {}
    total, done = 3 + 12 * len(targets) + 1 + 6 * occlusion, 0
    for channel, text in (('color', 'Baking color'), ('values', 'Baking surface values'), ('normal', 'Baking folds and thread')):
        options = dict(kind='NORMAL', normal_space='OBJECT') if channel == 'normal' else {}
        image = studio.image(size)
        studio.show(channel, image)
        yield done / total, text
        done += 1
        yield studio.bake(cloth, samples=1 if channel == 'normal' else 16, **options)
        pixels = _read(image)
        studio.release(image)
        covered = pixels[..., 3] > 0
        pixels = pixels[..., :3]
        if targets:
            painted = np.zeros((size, size, 4), np.float32)
            for shift in _SHIFTS / size:
                image = studio.image(size)
                studio.show(channel, image)
                for (target, parts, height), (_, uv) in zip(targets, shifts):
                    target.data.uv_layers[0].uv.foreach_set('vector', (uv + shift).ravel().astype(np.float32))
                    yield done / total, text
                    done += 1
                    yield studio.bake(target, parts, cage_extrusion=height, max_ray_distance=height + reach, **options)
                found = _read(image)
                studio.release(image)
                hit = found[..., 3] > 0
                painted[hit, :3] += found[hit, :3] / len(_SHIFTS)
                painted[hit, 3] += 1 / len(_SHIFTS)
            share = np.where(covered, 1 - painted[..., 3], 0)[..., None]
            only = ~covered & (painted[..., 3] > 0)
            painted[only, :3] /= painted[only, 3:]
            pixels = pixels * share + painted[..., :3]
            covered |= only
        result[channel] = _spread(pixels, covered)
    normal = result.pop('normal')
    values = result.pop('values')
    result.update(roughness=values[..., 0], metallic=values[..., 1], alpha=values[..., 2])

    yield done / total, 'Baking normals'
    lowest = studio.add(level)
    turned = studio.image(size)
    turned.pixels.foreach_set(np.dstack((normal, np.ones((size, size), np.float32))).ravel())
    turned.update()
    image = studio.image(size)
    _relief(lowest.data, turned, image)
    yield studio.bake(lowest, kind='NORMAL', normal_space='TANGENT')
    pixels = _read(image)
    studio.release(image)
    covered = pixels[..., 3] > 0
    pixels = pixels[..., :3].copy()
    pixels[~covered] = (.5, .5, 1)
    direction = _spread(pixels, covered) * 2 - 1
    direction /= np.maximum(np.linalg.norm(direction, axis=2, keepdims=True), 1e-6)
    result['normal'] = direction * .5 + .5

    if occlusion:
        yield (done + 1) / total, 'Baking occlusion'
        for obj in studio.scene.objects:
            obj.hide_render = obj != lowest
        studio.scene.world.light_settings.distance = model.size * .08
        image = studio.image(size)
        _relief(lowest.data, turned, image)
        yield studio.bake(lowest, kind='AO', samples=48)
        pixels = _read(image)
        studio.release(image)
        result['occlusion'] = _spread(pixels[..., :3].copy(), pixels[..., 3] > 0)[..., 0]
    return result


def _uvs(obj):
    layer = obj.data.uv_layers[0].uv
    values = np.empty(len(layer) * 2, np.float32)
    layer.foreach_get('vector', values)
    return values.reshape(-1, 2)


def _relief(mesh, normals, target):
    """A material that shows world directions from an image, to bake them relative to the mesh."""
    material = bpy.data.materials.new(SCENE)
    material.use_nodes = True
    mesh.materials[0] = material
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    texture, relief = nodes.new('ShaderNodeTexImage'), nodes.new('ShaderNodeNormalMap')
    texture.image, texture.interpolation, relief.space = normals, 'Closest', 'OBJECT'
    surface, output = nodes.new('ShaderNodeBsdfDiffuse'), nodes.new('ShaderNodeOutputMaterial')
    links.new(texture.outputs['Color'], relief.inputs['Color'])
    links.new(relief.outputs[0], surface.inputs['Normal'])
    links.new(surface.outputs[0], output.inputs['Surface'])
    result = nodes.new('ShaderNodeTexImage')
    result.image = target
    for node in nodes:
        node.select = node == result
    nodes.active = result
