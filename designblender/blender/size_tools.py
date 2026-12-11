# SPDX-License-Identifier: Apache-2.0
"""Size controls and the selected size's 3D preview."""

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from ..core import checks, document, editing, sizes
from . import edit_tools, pattern_editor, shape_object, state, store


def _redraw(self, context):
    state.redraw(context)


class SizeSettings(PropertyGroup):
    nested: BoolProperty(name='Show All Sizes', description='Thin colored outlines behind the current size', update=_redraw)
    x: FloatProperty(name='X Change', subtype='DISTANCE', unit='LENGTH', precision=4)
    y: FloatProperty(name='Y Change', subtype='DISTANCE', unit='LENGTH', precision=4)
    each_step: BoolProperty(name='Each Size Step', description='Apply the change once for each place away from the base in the list')
    length: FloatProperty(name='Length Change', subtype='DISTANCE', unit='LENGTH', precision=4)
    mirror_x: BoolProperty(name='Mirror X')
    mirror_y: BoolProperty(name='Mirror Y')
    copied_x: FloatProperty()
    copied_y: FloatProperty()
    copied_root: StringProperty()
    copied: BoolProperty()


class DESIGNBLENDER_OT_size(Operator):
    """Choose or manage named sizes; shape edits change the current size"""

    bl_idname = 'designblender.size'
    bl_label = 'Size'
    bl_options = {'REGISTER', 'UNDO'}

    action: EnumProperty(items=tuple((s, s.title(), '') for s in
        ('SWITCH', 'ADD', 'DUPLICATE', 'RENAME', 'REMOVE', 'UP', 'DOWN', 'BASE', 'POINTS', 'LENGTH', 'COPY', 'PASTE', 'SELECT_SEAM', 'EVEN')))
    name: StringProperty(name='Size Name')
    seam: StringProperty()
    source: StringProperty(name='Copy From Point')

    @classmethod
    def poll(cls, context):
        from . import simulate
        return state.root(context) is not None and not simulate.running()

    def invoke(self, context, event):
        garment = state.garment(context)
        if self.action in {'ADD', 'DUPLICATE', 'RENAME'}:
            self.name = garment.current_size if self.action == 'RENAME' else f'Size {len(garment.sizes) + 1}'
            return context.window_manager.invoke_props_dialog(self)
        return self.execute(context)

    def draw(self, context):
        self.layout.prop(self, 'name')

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        settings = context.scene.designblender_sizes
        current = garment.current_size
        try:
            if self.action == 'SWITCH':
                sizes.switch(garment, self.name)
            elif self.action == 'ADD':
                sizes.add(garment, self.name)
                sizes.switch(garment, self.name)
            elif self.action == 'DUPLICATE':
                sizes.add(garment, self.name, source=current)
                sizes.switch(garment, self.name)
            elif self.action == 'RENAME':
                sizes.rename(garment, current, self.name)
            elif self.action == 'REMOVE':
                sizes.remove(garment, current)
            elif self.action in {'UP', 'DOWN'}:
                index = [s.name for s in garment.sizes].index(current)
                sizes.reorder(garment, current, index + (-1 if self.action == 'UP' else 1))
            elif self.action == 'BASE':
                sizes.set_base(garment, current)
            elif self.action == 'POINTS':
                sizes.set_changes(garment, sorted(edit_tools._selected_points(garment)), settings.x, settings.y,
                                  each_step=settings.each_step)
            elif self.action == 'LENGTH':
                edges = [e.id for p in garment.pieces for e in p.outline if e.id in state.selection]
                if not edges:
                    raise document.DocumentError('Select an edge or connected chain')
                sizes.change_length(garment, [document.Span(e) for e in edges], settings.length,
                                    each_step=settings.each_step)
            elif self.action == 'COPY':
                points = edit_tools._selected_points(garment)
                if len(points) != 1:
                    raise document.DocumentError('Select one point to copy its change')
                if garment.current_size == garment.base_size:
                    raise document.DocumentError('Choose another size to copy changes from the base')
                point = next(iter(points))
                current_point = sizes.capture(garment).points[point]
                base_point = garment.size_base.points[point]
                settings.copied_x, settings.copied_y = (a - b for a, b in zip(current_point, base_point))
                settings.copied_root, settings.copied = str(root.session_uid), True
                state.redraw(context)
                return {'FINISHED'}
            elif self.action == 'PASTE':
                if not settings.copied or settings.copied_root != str(root.session_uid):
                    raise document.DocumentError('Copy a point change in this garment first')
                sizes.set_changes(garment, edit_tools._selected_points(garment),
                    settings.copied_x * (-1 if settings.mirror_x else 1),
                    settings.copied_y * (-1 if settings.mirror_y else 1))
            elif self.action == 'SELECT_SEAM':
                sizes.switch(garment, self.name)
            elif self.action == 'EVEN':
                sizes.even_seam(garment, self.name, self.seam)
            # Build before saving, so an invalid mesh leaves the document untouched.
            document.validate(garment)
            starting = shape_object.starting_shape(root, garment)
            mesh, positions, _ = starting
            if garment.current_size != current and checks.check_cloth_crossings(positions, mesh.triangles, mesh.chains).count:
                raise ValueError(f'Cloth would cross itself in size {garment.current_size!r}. '
                    'In Placement, select all pieces and click Reset, then switch size again. '
                    'Adjust Placement if pieces still overlap.')
            shape_object.sync(root, garment, starting=starting)
            store.save(root, garment)
        except (ValueError, KeyError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if self.action == 'SELECT_SEAM':
            state.selection.clear()
            state.selection.add(self.seam)
        state.redraw(context)
        return {'FINISHED'}


class DESIGNBLENDER_OT_sizes_percent(Operator):
    """Make a starting set of sizes by scaling each piece about its own origin"""

    bl_idname = 'designblender.sizes_percent'
    bl_label = 'Make Sizes from Percent'
    bl_options = {'REGISTER', 'UNDO'}

    names: StringProperty(name='Size Names', default='S, M, L')
    percents: StringProperty(name='Percents', default='95, 100, 105')

    @classmethod
    def poll(cls, context):
        return DESIGNBLENDER_OT_size.poll(context)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        root = state.root(context)
        garment = store.load(root)
        try:
            names = [s.strip() for s in self.names.split(',')]
            percentages = [float(s.strip()) for s in self.percents.split(',')]
            if len(names) != len(percentages) or len(set(names)) != len(names):
                raise ValueError('Give one percent for each unique size name')
            if len(garment.sizes) == 1 and 100 in percentages:
                sizes.rename(garment, garment.base_size, names[percentages.index(100)])
            sizes.from_percent(garment, dict(zip(names, percentages)))
            store.save(root, garment)
        except (ValueError, KeyError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        state.redraw(context)
        return {'FINISHED'}


def _button(layout, text, action, **values):
    op = layout.operator(DESIGNBLENDER_OT_size.bl_idname, text=text)
    op.action = action
    for name, value in values.items():
        setattr(op, name, value)
    return op


_seam_cache = None


class DESIGNBLENDER_PT_sizes(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'Pattern'
    bl_label = 'Sizes'
    bl_order = 100
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return pattern_editor.is_pattern_editor(context) and state.garment(context) is not None

    def draw(self, context):
        global _seam_cache
        layout = self.layout
        garment = state.garment(context)
        settings = context.scene.designblender_sizes
        layout.label(text=f'Current size: {garment.current_size}', icon='MOD_CLOTH')
        for size in garment.sizes:
            row = layout.row(align=True)
            op = row.operator(DESIGNBLENDER_OT_size.bl_idname,
                text=size.name + (' (base)' if size.name == garment.base_size else ''),
                depress=size.name == garment.current_size)
            op.action, op.name = 'SWITCH', size.name
        row = layout.row(align=True)
        for text, action in (('Add', 'ADD'), ('Duplicate', 'DUPLICATE'), ('Remove', 'REMOVE')):
            _button(row, text, action)
        row = layout.row(align=True)
        for text, action in (('Rename', 'RENAME'), ('Up', 'UP'), ('Down', 'DOWN')):
            _button(row, text, action)
        if garment.current_size != garment.base_size:
            _button(layout, 'Use Current as Base', 'BASE')
        layout.prop(settings, 'nested')
        layout.operator(DESIGNBLENDER_OT_sizes_percent.bl_idname)
        box = layout.box()
        box.label(text='Changes from base')
        box.prop(settings, 'each_step')
        row = box.row(align=True)
        row.prop(settings, 'x')
        row.prop(settings, 'y')
        _button(box, 'Set Selected Points', 'POINTS')
        box.prop(settings, 'length')
        _button(box, 'Set Selected Edge Length Change', 'LENGTH')
        row = box.row(align=True)
        row.prop(settings, 'mirror_x')
        row.prop(settings, 'mirror_y')
        _button(box, 'Copy Selected Point Change', 'COPY')
        row = box.row()
        row.enabled = settings.copied and settings.copied_root == str(state.root(context).session_uid)
        _button(row, 'Paste Change to Selected Points', 'PASTE')
        root = state.root(context)
        key = root.session_uid, root[store.PROPERTY]
        if _seam_cache is None or _seam_cache[0] != key:
            saved = store.load(root)
            owners = saved.edge_owners()
            labels = {seam.id: tuple(' + '.join(dict.fromkeys(owners[s.edge][0].name for s in side))
                                    for side in (seam.a, seam.b)) for seam in saved.seams}
            _seam_cache = key, sizes.seam_differences(saved), labels
        differences = _seam_cache[1]
        if differences:
            box = layout.box()
            box.label(text='Seam length differences')
            for name, seam, difference in differences:
                a, b = _seam_cache[2][seam]
                _button(box, f'{name}: {a} / {b}: {state.format_length(context, difference)}',
                        'SELECT_SEAM', name=name, seam=seam)
                _button(box, 'Even Side B', 'EVEN', name=name, seam=seam)


def _header(self, context):
    if pattern_editor.is_pattern_editor(context):
        garment = state.garment(context)
        if garment:
            self.layout.label(text='Size: ' + garment.current_size)


_CLASSES = (SizeSettings, DESIGNBLENDER_OT_size, DESIGNBLENDER_OT_sizes_percent, DESIGNBLENDER_PT_sizes)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.designblender_sizes = PointerProperty(type=SizeSettings)
    bpy.types.NODE_HT_header.append(_header)


def unregister():
    global _seam_cache
    _seam_cache = None
    bpy.types.NODE_HT_header.remove(_header)
    del bpy.types.Scene.designblender_sizes
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
