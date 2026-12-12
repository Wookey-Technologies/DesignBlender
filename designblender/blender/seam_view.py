# SPDX-License-Identifier: Apache-2.0
"""Sewing feedback from the positions already shown by Simulate."""

import blf
import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

from ..core import cloth_scale, finish, sewing
from ..core.seam_gaps import MAX_SEAM_GAP, SeamGaps, StallHistory
from . import hidden_pieces, pattern_editor, shape_object, state, store

_display = None
_others = {}
_inputs = set()  # root IDs, including garments kept still
_obstacles = {}  # body and stationary cloth names to object and mesh IDs


class Display:
    def __init__(self, root, obj, garment, mesh, positions):
        self.root, self.object = root.name, obj.name
        self.root_uid, self.object_uid = root.session_uid, obj.session_uid
        self.mesh_uid = obj.data.session_uid
        self.document, self.mesh = root[store.PROPERTY], mesh
        layers = np.array([garment.piece(pid).layer for pid in mesh.pieces])[mesh.vertex_piece]
        self.unit = cloth_scale.mesh_unit(mesh)
        self.limit = MAX_SEAM_GAP * self.unit
        runs = [c for c in sewing.sewn_runs(garment, mesh) if len(c.a)]
        self.measure = SeamGaps(runs, mesh.triangles, layers)
        # Finish checks direct pairs. Sewing also measures the outside layers
        # of shared joins and sideways slip along internal lines.
        self.surface = any(c.gap for c in runs)
        self.wide = 0
        if runs:
            indices = {sid: i for i, sid in enumerate(self.measure.seams)}
            counts = [len(c.a) for c in runs]
            self._owner = np.repeat([indices[c.seam] for c in runs], counts)
            self._gap = np.repeat([c.gap for c in runs], counts)
            self._a = np.concatenate([c.a for c in runs])
            self._b = np.concatenate([c.b for c in runs])
        owners = garment.edge_owners()
        seams = {s.id: s for s in garment.seams}
        self.names = []
        colors = []
        for sid in self.measure.seams:
            seam = seams[sid]
            names = list(dict.fromkeys(owners[s.edge][0].name for s in seam.a + seam.b))
            self.names.append(' and '.join(names))
            colors.append(pattern_editor.seam_color(seam))
        self.colors = np.array(colors, np.float32).reshape(-1, 4)
        self.pair_colors = self.colors[self.measure.drawing]
        self._opened = None
        self.history = StallHistory()
        self._name_layout = None
        self.stopped = False
        self._batches = None
        self.update(obj, positions, 0, 0, False)

    def update(self, obj, positions, step, revision, busy):
        self.gaps = self.measure.measure(positions, self.limit, sewing=True)
        if self.measure.seams:
            close = finish.within_weld_gap(positions, self._a, self._b, self._gap, self.unit)
            self.wide = len(np.unique(self._owner[~close]))
        self.history.update(step, self.gaps, revision, busy)
        opened = self.gaps.distances > self.limit
        if not np.array_equal(opened, self._opened):
            self._opened = opened
            self._pairs = self.measure.pairs[opened]
            self.line_colors = self.pair_colors[opened].reshape(-1, 4)
        self.lines = np.asarray(positions[self._pairs].reshape(-1, 3), np.float32)
        self._batches = None
        self.matrix = shape_object.world_matrix(obj)

    def freeze(self, root, obj):
        self.stopped = True
        self.document = root[store.PROPERTY]
        self.mesh_uid = obj.data.session_uid
        self.matrix = shape_object.world_matrix(obj)
        self.local = np.empty(len(obj.data.vertices) * 3, np.float32)
        obj.data.vertices.foreach_get('co', self.local)
        self.loops = np.empty(len(obj.data.loops), np.int32)
        obj.data.loops.foreach_get('vertex_index', self.loops)

    def valid(self):
        obj = bpy.data.objects.get(self.object)
        root = obj.parent if obj is not None else None
        return (root is not None and root.session_uid == self.root_uid
                and root.get(store.PROPERTY) == self.document
                and obj.session_uid == self.object_uid
                and obj.type == 'MESH' and obj.data.session_uid == self.mesh_uid
                and obj.mode == 'OBJECT' and shape_object.world_matrix(obj) == self.matrix)

    def unchanged_geometry(self, obj):
        if len(obj.data.vertices) * 3 != len(self.local) or len(obj.data.loops) != len(self.loops):
            return False
        local, loops = np.empty_like(self.local), np.empty_like(self.loops)
        obj.data.vertices.foreach_get('co', local)
        obj.data.loops.foreach_get('vertex_index', loops)
        return np.array_equal(local, self.local) and np.array_equal(loops, self.loops)

    def stall_text(self):
        stalled = np.flatnonzero(self.history.stalled)
        if not len(stalled):
            return []
        index = max(stalled, key=lambda i: self.gaps.maxima[i])
        lines = [f'{self.names[index]} seam',
                 f'Stopped closing at {cloth_scale.mm(self.gaps.maxima[index])} mm.',
                 'Something may be in the way. Move the pieces, pull the cloth by hand, '
                 'or leave more space between body parts there.']
        if self.gaps.maxima[index] <= self.limit:
            lines[0] += f' ({self.measure.seams[index]})'
            action = ('Move the pieces and simulate again.' if self.stopped else
                      'Pull the cloth clear or stop and move the pieces.')
            lines[2] = 'A fold or another layer may be blocking the join. ' + action
        if len(stalled) > 1:
            count = len(stalled) - 1
            lines.append(f'{count} other seam{"s" if count != 1 else ""} stopped closing.')
        return lines

    def name_rows(self, context):
        width = context.region.width, context.preferences.system.ui_scale
        if self._name_layout is None or self._name_layout[0] != width:
            rows = max((len(wrapped(context, f'{name} seam ({sid})'))
                        for name, sid in zip(self.names, self.measure.seams)), default=1)
            self._name_layout = width, rows
        return self._name_layout[1]


def begin(root, obj, garment, mesh, positions):
    global _display
    clear()
    _display = Display(root, obj, garment, mesh, positions)


def clear(*_):
    global _display
    _display = None
    _others.clear()
    _inputs.clear()
    _obstacles.clear()


def watch_run(run, target):
    """Track the inputs even when the garment has no seams to display."""
    _inputs.update(member.root_uid for member in [*run.members, *run.obstacles])
    objects = [bpy.data.objects[other.shape] for other in run.obstacles]
    if target is not None:
        objects.append(target)
    for obj in objects:
        _obstacles[obj.name] = obj.session_uid, obj.data.session_uid


def invalidate_run(root=None):
    """An edit makes the last run's advice unsafe, including its Undo hint."""
    from . import field_edit, simulate
    # Fit and pin changes are saved before the run publishes its message.
    if simulate._message and (root is None or root.session_uid in _inputs):
        if root in field_edit.pending:
            field_edit.pending[root].invalidate_run = True
            return
        simulate._message_owner = None
        _inputs.clear()
        _obstacles.clear()


def current(context):
    from . import field_edit
    global _display
    root = state.root(context)
    display = _others.get(root.name, _display) if root else None
    if display is None or root.name != display.root:
        return None
    if not display.valid():
        if display.stopped and root not in field_edit.pending:
            invalidate_run()
            if display is _display:
                _display = None
            else:
                _others.pop(display.root, None)
        return None
    return display


def changed(scene, depsgraph):
    """Only reread stopped geometry when Blender says it changed."""
    from . import field_edit
    global _display
    if _obstacles:
        updates = {u.id.original.session_uid for u in depsgraph.updates
                   if u.is_updated_geometry or u.is_updated_transform}
        for name, (object_id, mesh_id) in _obstacles.items():
            obj = bpy.data.objects.get(name)
            if obj is None or obj.session_uid != object_id or object_id in updates or mesh_id in updates:
                invalidate_run()
                break
    for display in list(_others.values()) + ([_display] if _display else []):
        if not display.stopped:
            continue
        obj = bpy.data.objects.get(display.object)
        if obj and obj.parent in field_edit.pending:
            continue
        if (not display.valid() or any(update.is_updated_geometry
                and update.id.original in (obj, obj.data) and not display.unchanged_geometry(obj)
                for update in depsgraph.updates)):
            invalidate_run()
            if display is _display:
                _display = None
            else:
                _others.pop(display.root, None)
        elif obj.parent.name != display.root:
            if display is not _display:
                _others[obj.parent.name] = _others.pop(display.root)
            display.root = obj.parent.name


def wrapped(context, text, *, inset=0):
    """Labels do not wrap themselves; leave room for sidebar padding."""
    scale = context.preferences.system.ui_scale or 1
    region = context.region
    # Popovers draw with the window's context, but are narrower than a sidebar.
    available = region.width / scale if getattr(region, 'type', None) == 'UI' else 220
    width = max(20, min(available, 300) - 60 - inset)
    blf.size(0, 11)
    result, line = [], ''
    for word in text.split():
        while word:
            candidate = (line + ' ' + word).strip()
            if blf.dimensions(0, candidate)[0] <= width:
                line = candidate
                break
            if line:
                result.append(line)
                line = ''
                continue
            # A single long piece name may need splitting within a word.
            low, high = 1, len(word)
            while low < high:
                middle = (low + high + 1) // 2
                if blf.dimensions(0, word[:middle])[0] <= width:
                    low = middle
                else:
                    high = middle - 1
            result.append(word[:low])
            word = word[low:]
    return result + ([line] if line else []) or ['']


def labels(layout, context, text, rows=0, *, inset=0):
    lines = wrapped(context, text, inset=inset)
    for line in lines:
        layout.label(text=line)
    for _ in range(max(0, rows - len(lines))):
        layout.label(text=' ')


def narrow(context):
    return (context.region is not None and context.region.type == 'UI'
            and context.region.width / (context.preferences.system.ui_scale or 1) < 240)


def labels_prop(layout, context, settings, field):
    """Keep a property's name and units readable in a narrow sidebar."""
    if narrow(context):
        label = settings.bl_rna.properties[field].name
        if settings.bl_rna.properties[field].type == 'BOOLEAN':
            row = layout.row(align=True)
            row.prop(settings, field, text='')
            labels(row.column(align=True), context, label)
        else:
            col = layout.column(align=True)
            labels(col, context, label)
            col.prop(settings, field, text='')
    else:
        layout.prop(settings, field)


def panel(layout, context):
    if current(context) is None:
        return
    displays = ([_display] if _display else []) + list(_others.values())
    if len(displays) > 1:
        for display in displays:
            if display.valid() and display.measure.seams:
                layout.label(text=display.root)
                _panel(layout, context, display)
    else:
        _panel(layout, context, displays[0])


def _panel(layout, context, display):
    if display is None or not display.measure.seams:
        return
    box = layout.column(align=True)
    gaps = display.gaps
    count = int(gaps.open.sum())
    if count or display.wide:
        wide = display.wide
        waiting = count - wide
        if waiting and not display.surface:
            labels(box, context, f'{waiting} seam{"s" if waiting != 1 else ""} waiting to join')
        else:
            labels(box, context, f'Sewing: {count} of {len(display.measure.seams)} seams open')
        warning = f'{wide} over finish limit' if display.surface else f'{wide} too wide to weld'
        labels(box, context, warning if wide else 'Gaps within finish limit')
        labels(box, context, f'Widest gap: {cloth_scale.mm(gaps.widest)} mm')
    else:
        labels(box, context, display.measure.summary(gaps))
        box.label(text=' ')
        box.label(text=' ')
    for index, text in enumerate(display.stall_text()):
        labels(box, context, text, rows=display.name_rows(context) if index == 0 else 0)


def draw():
    context = bpy.context
    if context.region_data is None or not context.space_data.overlay.show_overlays or current(context) is None:
        return
    displays = ([_display] if _display else []) + list(_others.values())
    for display in displays:
        _draw(context, display)


def _draw(context, display):
    if display is None or not display.valid() or not len(display.lines):
        return
    obj = bpy.data.objects.get(display.object)
    if not obj.visible_get() or not obj.visible_in_viewport_get(context.space_data):
        return
    if display._batches is None:
        outline = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        color = gpu.shader.from_builtin('POLYLINE_SMOOTH_COLOR')
        shown = np.repeat(hidden_pieces.shown_vertices(obj.parent, display.mesh)[display._pairs].all(axis=1), 2)
        if not shown.any():
            return
        batch = batch_for_shader(color, 'LINES', {'pos': display.lines[shown], 'color': display.line_colors[shown]})
        display._batches = outline, color, batch
    outline, color, batch = display._batches
    depth, blend = gpu.state.depth_test_get(), gpu.state.blend_get()
    gpu.state.depth_test_set('NONE')
    gpu.state.blend_set('ALPHA')
    try:
        viewport = gpu.state.viewport_get()[2:]
        outline.bind()
        outline.uniform_float('viewportSize', viewport)
        outline.uniform_float('lineWidth', 3)
        outline.uniform_float('color', (.025, .025, .025, .8))
        batch.draw(outline)
        color.bind()
        color.uniform_float('viewportSize', viewport)
        color.uniform_float('lineWidth', 1.3)
        batch.draw(color)
    finally:
        gpu.state.blend_set(blend)
        gpu.state.depth_test_set(depth)
