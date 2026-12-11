# SPDX-License-Identifier: Apache-2.0
"""Rebuild the guide in a real Blender window. This is not a test-suite entry.

The add-on is registered from this checkout. Only this script's Blender exits.
Raw screenshots, .blend files and the exported GLB go to --scratch.
Compressed screenshots go to docs/guide/images. No external body assets are used.
The console must end with GUIDE COMPLETE. Failures save a diagnostic in --scratch.
"""
# Run from the repository root; set GUIDE_TMP to your temporary output directory:
# TMPDIR="$GUIDE_TMP" /Applications/Blender.app/Contents/MacOS/Blender --factory-startup \
#   --enable-event-simulate --no-window-focus -p 50 50 1400 1000 \
#   --python tests/guide/make_images.py -- --scratch "$GUIDE_TMP"

import argparse
import math
from pathlib import Path
import sys
import traceback

sys.dont_write_bytecode = True

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(Path(__file__).parent)]

import designblender
from designblender.blender import body as collision_body, check_tools, pictures, shape_object, simulate, state
import picture_samples
from ui import UI, wait_for

args = argparse.ArgumentParser()
args.add_argument('--scratch', required=True, type=Path)
args.add_argument('--only', choices=('all', 'top', 'animal', 'trace'), default='all', help='Regenerate one tutorial while editing the guide')
options = args.parse_args(sys.argv[sys.argv.index('--')+1:])
SCRATCH = options.scratch.resolve()
SCRATCH.mkdir(parents=True, exist_ok=True)
IMAGES = ROOT / 'docs/guide/images'
IMAGES.mkdir(parents=True, exist_ok=True)


def ellipsoid(name, center, scale):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=1, location=center)
    obj = bpy.context.object
    obj.name = name
    obj.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    for face in obj.data.polygons:
        face.use_smooth = True
    return obj


def body(parts, name, neck_cone=False):
    objects = [ellipsoid(*part) for part in parts]
    if neck_cone:
        bpy.ops.mesh.primitive_cone_add(vertices=64, radius1=.17, radius2=.09, depth=.65,
                                       location=(.4, 0, .8))
        bpy.context.object.name = 'Tapered neck'
        objects.append(bpy.context.object)
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    obj.name = name
    # Blender's own voxel remesher gives the joined primitives a continuous skin.
    obj.data.remesh_voxel_size = .012
    bpy.ops.object.voxel_remesh()
    smooth = obj.modifiers.new('Soften joins', 'SMOOTH')
    smooth.factor, smooth.iterations = 1, 5
    bpy.ops.object.modifier_apply(modifier=smooth.name)
    for face in obj.data.polygons:
        face.use_smooth = True
    mat = bpy.data.materials.new(name + ' clay')
    mat.diffuse_color = (.30, .24, .18, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get('Principled BSDF')
    shader.inputs['Base Color'].default_value = mat.diffuse_color
    shader.inputs['Roughness'].default_value = .65
    obj.data.materials.append(mat)
    bpy.context.scene.designblender.body = obj
    return obj


def clear():
    # Include the hidden simulated surface left behind by Show > Finished.
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    state.selection.clear()
    bpy.context.scene.designblender.garment = None
    bpy.context.scene.designblender.unit = 'CM'
    bpy.context.scene.unit_settings.scale_length = 1


def photo(ui, name):
    ui.shot(name, SCRATCH, IMAGES)
    yield


def panel_photo(ui, panel, name):
    ui.area.spaces.active.show_region_ui = False
    yield
    ui.at = (ui.region.x+180, ui.region.y+ui.region.height-130)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    with ui.context():
        bpy.ops.wm.call_panel(name=panel, keep_open=True)
    yield
    yield
    yield from photo(ui, name)
    yield from ui.key('ESC')


def check(ui, name):
    import json
    from mathutils.bvhtree import BVHTree
    ui.op('check_garment')
    findings = [{'check': f.label, 'count': f.count, 'message': f.message, 'skipped': f.skipped}
                for f in check_tools._findings]
    (SCRATCH/(name + '-checks.json')).write_text(json.dumps(findings, indent=2))
    print('CHECKS', name, findings, flush=True)
    assert all(f['count'] == 0 and not f['skipped'] for f in findings), findings
    # Vertex checks alone can miss a triangle cutting through a thin body part.
    collision = collision_body.read(bpy.context, bpy.context.scene.designblender.body)
    shape = shape_object.read(shape_object.find(state.root(bpy.context)))
    a = BVHTree.FromPolygons(collision.positions.tolist(), collision.triangles.tolist(), all_triangles=True)
    b = BVHTree.FromPolygons(shape.positions.tolist(), shape.triangles.tolist(), all_triangles=True)
    crossings = a.overlap(b)
    print('BODY TRIANGLE INTERSECTIONS', name, len(crossings), flush=True)
    assert not crossings, (name, len(crossings))


def check_finished(name):
    from mathutils.bvhtree import BVHTree
    from designblender.blender import finished_mesh
    collision = collision_body.read(bpy.context, bpy.context.scene.designblender.body)
    a = BVHTree.FromPolygons(collision.positions.tolist(), collision.triangles.tolist(), all_triangles=True)
    obj = finished_mesh.find(state.root(bpy.context)).evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = obj.to_mesh()
    try:
        mesh.calc_loop_triangles()
        b = BVHTree.FromPolygons([obj.matrix_world@v.co for v in mesh.vertices],
                                 [tuple(t.vertices) for t in mesh.loop_triangles], all_triangles=True)
        count = len(a.overlap(b))
        print('FINISHED BODY TRIANGLE INTERSECTIONS', name, count, flush=True)
        assert count == 0, (name, count)
    finally:
        obj.to_mesh_clear()


def simulate_to(ui, steps, fit=None, prefix='top', stop_step=700):
    settings = bpy.context.scene.designblender_simulation
    settings.stop_when_settled = False
    settings.gravity = False
    settings.floor = False
    assert ui.op('simulate', 'INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    yield from wait_for(lambda: simulate._runner.steps >= steps or simulate._runner.state == 'settled', 'initial drape')
    # Observe sewing, then let gravity help the cloth hang and finish closing.
    def gap():
        positions = shape_object.read(shape_object.find(state.root(bpy.context))).positions
        value = max(float(np.linalg.norm(positions[a]-positions[b], axis=1).max())
                   for a, b in simulate._operator.data.seams)
        return value
    ui.shot(prefix + '-sewing', SCRATCH, SCRATCH)
    print('SEAM GAP BEFORE GRAVITY', gap(), flush=True)
    settings.gravity = True
    at = simulate._runner.steps
    yield from wait_for(lambda: simulate._runner.steps >= at+100, 'hanging the sewn garment')
    ui.shot(prefix + '-before-fit', SCRATCH, SCRATCH)
    if fit is not None:
        # Exercise the real Fit field, using the same popup interaction as tests/ui/test_fit.py.
        ui.area.spaces.active.show_region_ui = False
        yield
        ui.at = (ui.region.x + 300, ui.region.y + 400)
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        with ui.context():
            bpy.ops.wm.call_panel(name='DESIGNBLENDER_PT_simulate', keep_open=True)
        yield
        yield
        ui.at = (ui.at[0]+80, ui.at[1])
        ui.send('MOUSEMOVE', 'NOTHING')
        yield
        yield from ui.key('LEFTMOUSE')
        yield from ui.key('LEFTMOUSE')
        yield from ui.key('A', ctrl=True)
        yield from ui.type(str(fit))
        yield from ui.key('RET')
        assert abs(simulate._runner.fit_target-fit/100) < 1e-6
        yield from wait_for(lambda: abs(simulate._runner.rest_scale-fit/100) < 1e-6, 'Fit')
        print('FIT', fit, 'step', simulate._runner.steps, flush=True)
    yield from photo(ui, prefix + '-fit')
    yield from ui.key('ESC')
    # A person can stop a stable-looking drape without waiting for automatic settling.
    # Keep an explicit step target so regeneration does not depend on machine speed.
    yield from wait_for(lambda: simulate._runner.steps >= stop_step, 'draping after Fit', seconds=360)
    ui.op('stop_simulation')
    yield from wait_for(lambda: not simulate.running(), 'stopping')
    print('SIMULATION', simulate._message, flush=True)
    check(ui, prefix)


def top(ui):
    clear()
    mannequin = body([
        ('Torso', (0, 0, 1.20), (.215, .13, .33)),
        ('Shoulders', (0, 0, 1.44), (.255, .125, .09)),
        ('Neck', (0, 0, 1.56), (.075, .075, .15)),
    ], 'Dress form')
    yield from ui.view((0, 0, 1.27), 1.15)
    yield from photo(ui, 'top-body')
    yield from ui.pattern()
    ui.op('new_garment')
    ui.tool('rectangle_piece')
    yield
    yield from ui.click((-.27, 0))
    ui.move((.27, .66))
    yield
    yield from ui.type('54x66')
    yield from ui.key('RET')
    ui.tool('add_point')
    yield
    # Add Point measures from the nearer end of the currently hovered segment.
    for point, distance in [((-.24, .66), '8'), ((.24, .66), '8'),
                            ((.14, .66), '9'), ((-.14, .66), '9')]:
        ui.move(point)
        yield
        ui.send('LEFTMOUSE', 'PRESS')
        yield
        yield from ui.type(distance)
        ui.send('LEFTMOUSE', 'RELEASE')
        yield
    ui.tool('edit_shape')
    yield
    for sign in (1, -1):
        yield from ui.click((sign*.27, .66))
        settings = bpy.context.scene.designblender_fabric
        settings.point_x, settings.point_y = sign*22, 5
        yield
    ui.tool('edit_piece')
    yield
    yield from ui.click((0, .2))
    bpy.context.scene.designblender_fabric.piece_name = 'Front'
    ui.move((0, .2))
    yield
    yield from ui.key('D', shift=True)
    ui.move((.72, .2))
    yield
    yield from ui.key('X')
    yield from ui.type('72')
    yield from ui.key('RET')
    bpy.context.scene.designblender_fabric.piece_name = 'Back'
    assert len(state.garment(bpy.context).pieces) == 2
    yield from photo(ui, 'top-outline')
    ui.tool('edit_curve')
    yield
    for shift, depth in ((0, .12), (.72, .045)):
        for start, end in [((0, .66), (0, .66-depth)),
                           ((.205, .52), (.165, .52)),
                           ((-.205, .52), (-.165, .52))]:
            yield from ui.drag((start[0]+shift, start[1]), (end[0]+shift, end[1]), ctrl=True)
    yield from photo(ui, 'top-curves')
    ui.tool('sew')
    yield
    # Back is turned over in 3D, so pair opposite table sides.
    for a, b in [((.265, .08), (.72-.265, .08)),
                 ((-.265, .08), (.72+.265, .08)),
                 ((.18, .66), (.72-.18, .66)),
                 ((-.18, .66), (.72+.18, .66))]:
        yield from ui.click(a)
        yield from ui.click(b)
    assert len(state.garment(bpy.context).seams) == 4
    yield from photo(ui, 'top-seams')
    # Fabric is assigned through the same panel properties and operators as the UI.
    ui.op('apply_fabric_preset', preset='Cotton Poplin')
    bpy.context.scene.designblender_fabric.fabric_color = (.025, .23, .28)
    bpy.context.scene.designblender_fabric.garment_particle_distance = 20
    ui.tool('edit_piece')
    yield
    for click, position, rotation in [((0, .2), (0, -.18, 1.23), (90, 0, 0)),
                                      ((.72, .2), (0, .18, 1.23), (90, 0, 180))]:
        yield from ui.click(click)
        ui.op('place_free')
        settings = bpy.context.scene.designblender_placement
        settings.rotation = tuple(math.radians(v) for v in rotation)
        settings.location = position
    state.selection.clear()
    yield from ui.view((0, 0, 1.25), 1.3)
    yield from panel_photo(ui, 'DESIGNBLENDER_PT_placement', 'top-placed')
    bpy.context.scene.designblender_simulation.gravity = True
    yield from simulate_to(ui, 150, fit=104)
    yield from ui.view((0, 0, 1.22), 1.15)
    yield from photo(ui, 'top-draped')
    # Add a row along the open borders: hem, armholes and neckline.
    yield from ui.pattern()
    ui.op('frame_pattern', everything=True)
    yield
    ui.tool('edit_shape')
    yield
    g = state.garment(bpy.context)
    # Picking the sampled middle of each curved edge avoids selecting its handles.
    from designblender.core import curves, editing
    first = True
    for piece in g.pieces:
        for index in (0, 2, 4, 6):
            point = editing.to_table(piece, curves.evaluate(editing.edge_curve(piece, piece.outline[index]), .5))
            yield from ui.click(point, shift=not first)
            first = False
    ui.op('add_stitch')
    yield from photo(ui, 'top-stitch-pattern')
    yield from ui.view((0, 0, 1.22), 1.15)
    state.root(bpy.context).designblender_finish.density = 2
    state.root(bpy.context).designblender_finish.thickness = True
    ui.op('create_finished_mesh')
    check_finished('top')
    yield from photo(ui, 'top-finished')
    yield from ui.view((0, -.08, 1.44), .36, rotation=(1.25, 0, .25))
    yield from photo(ui, 'top-neck-detail')
    result = ui.op('export_sansar', filepath=str(SCRATCH/'sleeveless-top.glb'),
                   facing='-Y', fabric='COTTON', texture_size='2048')
    assert result == {'FINISHED'}, result
    bpy.ops.wm.save_as_mainfile(filepath=str(SCRATCH/'sleeveless-top.blend'))
    print('TOP COMPLETE', flush=True)


def animal(ui):
    clear()
    creature = body([
        ('Trunk', (0, 0, .5), (.5, .18, .23)),
        ('Head', (.5, 0, 1.12), (.23, .13, .13)),
        ('Front near leg', (.3, -.12, .25), (.07, .07, .3)),
        ('Front far leg', (.3, .12, .25), (.07, .07, .3)),
        ('Back near leg', (-.3, -.12, .25), (.07, .07, .3)),
        ('Back far leg', (-.3, .12, .25), (.07, .07, .3)),
    ], 'Four-legged form', neck_cone=True)
    # Put the body's origin at world zero before giving it a non-human facing and size.
    bpy.ops.object.origin_set(type='ORIGIN_CURSOR')
    creature.rotation_euler.z = math.radians(37)
    creature.scale = (.75,)*3
    creature.location = (.15, -.1, 0)
    yield from ui.view((.2, 0, .45), 1.5, rotation=(1.2, 0, -.5))
    yield from photo(ui, 'animal-body')
    yield from ui.pattern()
    ui.op('new_garment')
    for shift, name in ((0, 'A'), (.32, 'B'), (.64, 'C'), (.96, 'D')):
        ui.tool('rectangle_piece')
        yield
        yield from ui.click((shift-.10, 0))
        ui.move((shift+.10, .12))
        yield
        yield from ui.type('20x12')
        yield from ui.key('RET')
        bpy.context.scene.designblender_fabric.piece_name = name
    assert len(state.garment(bpy.context).pieces) == 4
    ui.tool('sew')
    yield
    for number in range(4):
        yield from ui.click((number*.32+.10, .02))
        yield from ui.click((((number+1)%4)*.32-.10, .02))
    assert len(state.garment(bpy.context).seams) == 4
    ui.op('apply_fabric_preset', preset='Cotton Poplin')
    bpy.context.scene.designblender_fabric.fabric_color = (.65, .17, .025)
    bpy.context.scene.designblender_fabric.garment_particle_distance = 10
    bpy.context.scene.designblender_fabric.fabric_thickness = 1
    state.selection.clear()
    ui.move((.36, .4))
    yield
    yield from photo(ui, 'animal-pattern')
    ui.tool('edit_piece')
    yield
    for point, position, rotation in [((0, .06), (.4, -.14, .90), (90, 0, 0)),
                                      ((.32, .06), (.54, 0, .90), (90, 0, 90)),
                                      ((.64, .06), (.4, .14, .90), (90, 0, 180)),
                                      ((.96, .06), (.26, 0, .90), (90, 0, 270))]:
        yield from ui.click(point)
        ui.op('place_free')
        s = bpy.context.scene.designblender_placement
        s.rotation = tuple(math.radians(v) for v in rotation)
        s.location = position
    state.selection.clear()
    yield from ui.view((.2, 0, .45), 1.5, rotation=(1.2, 0, -.5))
    root = state.root(bpy.context)
    with ui.context():
        bpy.ops.object.select_all(action='DESELECT')
        root.select_set(True)
        bpy.context.view_layer.objects.active = root
        # Ordinary Blender transforms on the whole garment, before Simulate.
        bpy.ops.transform.resize(value=(.75,)*3)
        # The rotate operator's value has the opposite sign to object Euler Z here.
        bpy.ops.transform.rotate(value=-math.radians(37), orient_axis='Z')
        bpy.ops.transform.translate(value=(.15, -.1, 0))
    assert abs(root.rotation_euler.z-creature.rotation_euler.z) < 1e-6
    yield from photo(ui, 'animal-placed')
    yield from simulate_to(ui, 150, fit=104, prefix='animal')
    yield from ui.view((.2, 0, .45), 1.4, rotation=(1.2, 0, -.5))
    yield from photo(ui, 'animal-draped')
    bpy.ops.wm.save_as_mainfile(filepath=str(SCRATCH/'animal-neck-tube.blend'))
    print('ANIMAL COMPLETE', flush=True)


def trace(ui):
    """Follow docs/guide/trace-a-picture.md with photographs of a known pattern."""
    from designblender.core import curves, editing, pictures as core

    def add(name, seen):
        clear()
        picture_samples.photograph(SCRATCH / name, seen)
        yield from ui.pattern()
        assert ui.op('add_picture', filepath=str(SCRATCH / name)) == {'FINISHED'}
        yield

    def places(points, seen=picture_samples.seen_from_above):
        item = pictures.active(state.root(bpy.context))
        return core.project(core.matrix(pictures.placement(item)), seen(points))

    def zoom(point, key, steps):
        ui.move(point)
        yield
        for _ in range(steps):
            ui.send(key, 'PRESS')
            yield

    yield from add('front.jpg', picture_samples.seen_from_above)
    ui.op('size_picture', 'INVOKE_DEFAULT')
    a, b = places(picture_samples.SQUARE[:2])
    yield from ui.click(a)
    yield from ui.click(b)
    for mark in (a, b):
        yield from zoom(mark, 'WHEELUPMOUSE', 16)
        yield from ui.click(mark)
        if mark is a:
            yield from zoom(mark, 'WHEELDOWNMOUSE', 16)
    yield from ui.type('10')
    yield from photo(ui, 'trace-size')
    yield from ui.key('RET')
    ui.op('straighten_picture', 'INVOKE_DEFAULT')
    for end in places(picture_samples.GRAIN):
        yield from ui.click(end)
    yield from ui.key('RET')
    pictures.active(state.root(bpy.context)).locked = True
    ui.op('frame_pattern', everything=True)
    yield
    ui.tool('draw_piece')
    yield
    corners = places(picture_samples.FRONT)
    for corner in corners:
        yield from ui.click(corner)
    ui.move(corners[0] + (-.03, .1))
    yield
    yield from photo(ui, 'trace-outline')
    yield from ui.click(corners[0])
    ui.tool('edit_curve')
    yield
    piece = state.garment(bpy.context).pieces[0]
    for edge, curve in ((piece.outline[2].id, picture_samples.ARMHOLE), (piece.outline[4].id, picture_samples.NECK)):
        goal = places(curve)
        yield from ui.drag((goal[0] + goal[3]) / 2, places(picture_samples.along(curve, 3))[1], ctrl=True)
        for index in (1, 2, 1, 2):
            owner, current = state.garment(bpy.context).edge_owners()[edge]
            now = editing.to_table(owner, editing.edge_curve(owner, current))
            yield from ui.drag(now[index], goal[index], ctrl=True)
    yield from photo(ui, 'trace-curves')
    piece = state.garment(bpy.context).pieces[0]
    for number, edge in enumerate(piece.outline):
        path = {2: picture_samples.along(picture_samples.ARMHOLE), 4: picture_samples.along(picture_samples.NECK)}.get(
            number, picture_samples.FRONT[[number, (number + 1) % 6]])
        paper = np.hypot(*np.diff(path, axis=0).T).sum()
        drawn = curves.length(editing.edge_curve(piece, edge))
        print('TRACED EDGE', number, f'{drawn * 1000:.1f} mm, on paper {paper * 1000:.1f} mm', flush=True)
        assert abs(drawn - paper) < .003
    bpy.ops.wm.save_as_mainfile(filepath=str(SCRATCH / 'traced-front.blend'))

    yield from add('angle.jpg', picture_samples.seen_at_an_angle)
    ui.op('flatten_picture', 'INVOKE_DEFAULT')
    for corner in places(picture_samples.CORNERS, picture_samples.seen_at_an_angle):
        yield from ui.click(corner)
    yield from ui.type('42x59.4')
    yield from photo(ui, 'trace-angle')
    yield from ui.key('RET')
    yield from photo(ui, 'trace-corrected')
    square = places(picture_samples.SQUARE, picture_samples.seen_at_an_angle)
    print('CORRECTED SQUARE', np.hypot(*(square - np.roll(square, 1, axis=0)).T) * 1000, flush=True)
    print('TRACE COMPLETE', flush=True)


def run():
    ui = UI()
    if options.only in ('all', 'top'):
        yield from top(ui)
    if options.only in ('all', 'animal'):
        yield from animal(ui)
    if options.only in ('all', 'trace'):
        yield from trace(ui)
    assert sum(p.stat().st_size for p in IMAGES.glob('*.jpg')) <= 4_000_000
    print('GUIDE COMPLETE', flush=True)


def step():
    try:
        next(task)
        return .035
    except StopIteration:
        bpy.ops.wm.quit_blender()
    except Exception:
        traceback.print_exc()
        print('GUIDE FAILED', flush=True)
        if simulate._runner:
            r = simulate._runner
            print('FAILED STATE', r.state, r.steps, r.rest_scale, r.fit_target, r.tight, flush=True)
        UI().shot(options.only + '-failure', SCRATCH, SCRATCH)
        if simulate.running():
            simulate._stop()
        bpy.ops.wm.save_as_mainfile(filepath=str(SCRATCH/(options.only + '-failure.blend')))
        bpy.ops.wm.quit_blender()


bpy.context.preferences.view.show_splash = False
bpy.context.preferences.view.smooth_view = 0
designblender.register()
task = run()
bpy.app.timers.register(step, first_interval=1)
