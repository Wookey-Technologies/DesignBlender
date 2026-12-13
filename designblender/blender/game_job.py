# SPDX-License-Identifier: Apache-2.0
"""Bake in a separate Blender process, then bring back only the completed asset."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

import bpy
import numpy as np


class Job:
    def __init__(self, root):
        self.folder = tempfile.TemporaryDirectory(prefix='designblender-game-')
        self.path = Path(self.folder.name)
        self.process, self.log = None, None
        try:
            images = []
            for image in bpy.data.images:
                if not image.users or image.source not in {'FILE', 'GENERATED'} or not image.is_dirty or not image.has_data:
                    continue
                filename = f'image-{len(images)}.npy'
                pixels = np.empty(len(image.pixels), np.float32)
                image.pixels.foreach_get(pixels)
                np.save(self.path / filename, pixels)
                images.append((image.name, filename, *image.size))
            (self.path / 'images.json').write_text(json.dumps(images))
            bpy.ops.wm.save_as_mainfile(filepath=str(self.path / 'source.blend'), copy=True)
            self.log = (self.path / 'worker.log').open('w')
            self.process = subprocess.Popen([
                bpy.app.binary_path, '--background', '--factory-startup', '-t', '2', '--python-exit-code', '1',
                '--python', __file__, '--', str(self.path), str(Path(__file__).resolve().parents[1]), root.name,
            ], stdout=self.log, stderr=subprocess.STDOUT)
        except Exception:
            self.close()
            raise

    def progress(self):
        try:
            return json.loads((self.path / 'progress.json').read_text())
        except (OSError, ValueError):
            return {'progress': 0, 'text': 'Starting Blender'}

    def error(self):
        status = self.progress()
        return status.get('error', 'Blender stopped while making the game asset')

    def adopt(self, root):
        """Link the completed meshes, restoring references to the original garment and rig."""
        from . import finish_armature, finished_mesh, game_asset, game_mesh
        name = self.progress().get('collection')
        if not name:
            raise RuntimeError('Blender did not finish the game asset')
        with bpy.data.libraries.load(str(self.path / 'result.blend'), link=False) as (source, target):
            if name not in source.collections:
                raise RuntimeError('The baked game asset is missing')
            target.collections = [name]
        new = target.collections[0]
        try:
            rig = finished_mesh.find(root).get(finish_armature._RIG)
            for obj in new.objects:
                obj.parent = rig or root
                if not rig:
                    obj.matrix_parent_inverse = root.matrix_world.inverted()
                if rig:
                    for modifier in obj.modifiers:
                        if modifier.type == 'ARMATURE':
                            modifier.object = rig
                    obj[finish_armature._RIG] = rig
            (root.users_collection[0] if root.users_collection else bpy.context.scene.collection).children.link(new)
            new[game_asset._ROOT] = root
        except Exception:
            game_asset._discard(new)
            raise
        old = game_asset.collection(root)
        if old:
            game_asset._discard(old)
        root[game_asset._COLLECTION] = new
        new.name = root.name + ' Game Asset'
        for obj in new.objects:
            number = obj[game_mesh.MARK]
            obj.name = obj.data.name = f'{bpy.path.clean_name(root.name)}_LOD{number}'
        name = bpy.path.clean_name(root.name)
        material = next(iter(new.objects)).data.materials[0]
        material.name = name + '_Game'
        for node in material.node_tree.nodes:
            if node.type == 'TEX_IMAGE' and node.image:
                node.image.name = name + '_' + node.label
                node.image.filepath_raw = '//' + bpy.path.clean_name(node.image.name) + '.png'
        game_asset.show(root, 1)
        bpy.context.view_layer.update()

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        if self.log is not None:
            self.log.close()
        self.folder.cleanup()


def _write(path, **values):
    temporary = path / 'progress.new'
    temporary.write_text(json.dumps(values))
    for attempt in range(100):
        try:
            os.replace(temporary, path / 'progress.json')
            return
        except PermissionError:
            # Windows refuses for a moment while Job.progress reads the old file.
            if attempt == 99:
                raise
            time.sleep(.02)


def _work(path, package, root_name):
    # Load this installation even when it is installed as a Blender extension.
    spec = importlib.util.spec_from_file_location('designblender', package / '__init__.py',
                                                  submodule_search_locations=[str(package)])
    addon = importlib.util.module_from_spec(spec)
    sys.modules['designblender'] = addon
    spec.loader.exec_module(addon)
    addon.register()
    from designblender.blender import finish_armature, game_asset, game_bake
    try:
        bpy.ops.wm.open_mainfile(filepath=str(path / 'source.blend'))
        for name, filename, width, height in json.loads((path / 'images.json').read_text()):
            image = bpy.data.images.get(name)
            if image is None:  # Blender also drops images used only by orphan materials.
                continue
            if tuple(image.size) != (width, height):
                image.scale(width, height)
            image.pixels.foreach_set(np.load(path / filename, allow_pickle=False))
            image.update()
        root = bpy.data.objects[root_name]
        settings = root.designblender_game
        for step in game_asset.make(root, int(settings.size), list(settings.triangles)[:settings.levels], settings.occlusion):
            if isinstance(step, game_bake.Bake):
                with bpy.context.temp_override(**step.context):
                    bpy.ops.object.bake(**step.options)
            else:
                _write(path, progress=float(step[0]), text=step[1])
        collection = game_asset.collection(root)
        # Library loading must not bring back a copy of the source garment or rig.
        del collection[game_asset._ROOT]
        for obj in collection.objects:
            obj.parent = None
            if finish_armature._RIG in obj:
                del obj[finish_armature._RIG]
            for modifier in obj.modifiers:
                if modifier.type == 'ARMATURE':
                    modifier.object = None
        bpy.ops.wm.save_as_mainfile(filepath=str(path / 'result.blend'))
        _write(path, progress=1, text='Ready', collection=collection.name)
    except Exception as error:
        _write(path, progress=0, text='Stopped', error=str(error))
        traceback.print_exc()
        raise


if __name__ == '__main__':
    folder, package, root_name = sys.argv[sys.argv.index('--') + 1:]
    _work(Path(folder), Path(package), root_name)
