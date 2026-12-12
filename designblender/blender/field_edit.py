# SPDX-License-Identifier: Apache-2.0
"""Keep the saved garment intact while a drag or a field shows a preview."""

from typing import NamedTuple

import bpy
import numpy as np

from ..core import document
from . import animation_cache, shape_object, store

pending = {}


class Edit:
    """One preview per garment. Work on copies of meshes that can change."""

    def __init__(self, root, *, prints=False):
        from . import finished_mesh, fold_tools, game_asset
        if root in pending:
            pending[root].commit()
        self.root = root
        self.text = root[store.PROPERTY]
        self.last = None
        self.obj = shape_object.find(root)
        self.originals = set(root.children)
        self.meshes = {}
        self.uvs = {}
        self.placement_stamp = None
        self.clear_cloth = False
        self.invalidate_run = False
        self.details_changed = False
        if prints:
            # Prints also work during simulation, which keeps the same mesh.
            for obj in (self.obj, finished_mesh.find(root)):
                if obj and obj.mode == 'OBJECT' and 'Pattern' in obj.data.uv_layers:
                    uv = np.empty(len(obj.data.loops)*2, np.float32)
                    obj.data.uv_layers['Pattern'].uv.foreach_get('vector', uv)
                    self.uvs[obj.data] = uv
        self.finished = bool(root.get(finished_mesh._SHOW))
        self.level = game_asset.shown(root)
        self.folds = root.get(fold_tools._PROPERTY)
        self.cache = None
        if animation_cache.enabled(self.obj):
            modifier = animation_cache.modifier_for(self.obj)
            self.cache = self.obj[animation_cache.PROPERTY], modifier.show_viewport, modifier.show_render
        self.hidden = set()
        pending[root] = self

    def protect(self, obj):
        if obj in self.originals and obj.mode != 'EDIT' and obj not in self.meshes:
            self.meshes[obj] = obj.data
            obj.data = obj.data.copy()

    def move(self, positions, *, only=None):
        self.protect(self.obj)
        shape_object.move(self.obj, positions, only=only)

    def restore(self):
        from . import finished_mesh, fold_tools, game_asset
        root = self.root
        if pending.get(root) is not self:
            return
        self.last = None
        self.clear_cloth = False
        # The artwork shader reads piece indices from the cloth during save.
        if self.obj in self.meshes:
            shape_object._replace_mesh(self.obj, self.meshes.pop(self.obj))
        elif self.obj is None and shape_object.find(root):
            shape_object.clear(root)
        if root[store.PROPERTY] != self.text:
            store.save(root, document.loads(self.text))
            root[store.PROPERTY] = self.text
        if self.folds is not None:
            root[fold_tools._PROPERTY] = self.folds
        for obj, mesh in self.meshes.items():
            shape_object._replace_mesh(obj, mesh)
        for mesh, uv in self.uvs.items():
            mesh.uv_layers['Pattern'].uv.foreach_set('vector', uv)
            mesh.update()
        if self.cache:
            self.obj[animation_cache.PROPERTY], viewport, render = self.cache
            modifier = animation_cache.modifier_for(self.obj)
            if modifier:
                modifier.show_viewport, modifier.show_render = viewport, render
        if self.level != game_asset.shown(root) or self.finished != bool(root.get(finished_mesh._SHOW)):
            if self.level:
                game_asset.show(root, self.level)
            else:
                finished_mesh.show(root, self.finished)
        self.hidden.clear()
        self.invalidate_run = False
        self.details_changed = False
        self.commit()

    def commit(self):
        from . import finish_animation, surface_parts
        root = self.root
        if pending.get(root) is not self:
            return
        del pending[root]
        if self.last and self.last != self.text:
            store._report_changes(self.text, document.loads(self.last))
        if self.invalidate_run:
            from . import seam_view
            seam_view.invalidate_run(root)
        for mesh in self.meshes.values():
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        if self.cache:
            animation_cache._staging.discard(root)
            if not animation_cache.enabled(self.obj) and finish_animation.active(root):
                finish_animation.stop(root, 'Animation is out of date. Simulate again.')
            elif self.details_changed:
                finish_animation.stop(root, 'Details changed. Use Follow Animation again.')
        if self.hidden:
            surface_parts.refresh(root)
        if self.clear_cloth:
            shape_object.clear(root)


def defer_remove(root, obj):
    """Keep user modifiers and the baked mesh until the edit sticks."""
    edit = pending.get(root)
    if edit is None or obj not in edit.originals:
        return False
    edit.hidden.add(obj)
    obj.hide_viewport = obj.hide_render = True
    return True


def normalized(value):
    """Compare at RNA's float32 precision without rounding the saved document."""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(np.float32(value))
    return tuple(float(np.float32(c)) for c in value)


class FieldEdit(NamedTuple):
    key: tuple
    original: object
    snapshot: object
    stamp: object
    displayed: object = None

    def commit(self):
        if isinstance(self.snapshot, Edit):
            self.snapshot.commit()

    def continuing(self, key, stamp):
        """Other fields, documents or external edits end this edit."""
        if self.key == key and self.stamp == stamp:
            if not isinstance(self.snapshot, Edit) or pending.get(self.snapshot.root) is self.snapshot:
                return self
        self.commit()

    def restores(self, value):
        return normalized(value) == self.original

    def advanced(self, stamp, displayed=None):
        return self._replace(stamp=stamp, displayed=displayed)
