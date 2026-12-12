# SPDX-License-Identifier: Apache-2.0
import bpy
from mathutils import Vector

from designblender.blender import finished_mesh, game_asset, game_bake, state
from blender.test_finished_mesh import flat_panels
from test_finished_mesh import _view


def test_game_asset_rejects_repainting_during_background_bake(ui):
    g, root, _ = flat_panels(.04)
    image = bpy.data.images.new("Painted mask", 8, 8, is_data=True)
    image.pixels[:] = [.7, .7, .7, 1] * 64
    image.update()
    bpy.context.scene.designblender_fabric.fabric_opacity_image = str(image.session_uid)
    root.designblender_finish.density = 0
    finished_mesh.create(root, g)
    settings = root.designblender_game
    settings.size, settings.occlusion, settings.levels = '1024', False, 1
    yield from _view(ui)
    with ui.context():
        assert bpy.ops.designblender.make_game_asset('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    while game_asset.running() and game_asset._run.job is None:
        yield
    assert game_asset.running() and image.is_dirty
    image.pixels[0] = .1
    image.update()
    while game_asset.running():
        yield
    assert not game_asset.levels(root)
    assert 'image changed' in game_asset._message, game_asset._message


def test_game_asset_modal_cancel_progress_undo_redo(ui):
    g, root, _ = flat_panels(.04)
    root.designblender_finish.density = 0
    finished_mesh.create(root, g)
    root_name = root.name
    settings = root.designblender_game
    settings.size, settings.occlusion, settings.levels = '1024', False, 2
    settings.triangles = (400, 120, 80, 40)
    yield from _view(ui)
    ui.region.data.view_location = Vector((.2, .15, 0))
    ui.region.data.view_distance = .7
    ui.screenshot('game_asset_before')
    with ui.context():
        bpy.ops.ed.undo_push(message='Before game asset')
        assert bpy.ops.designblender.make_game_asset('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    while game_asset.running() and game_asset._run.progress < .4:
        yield
    assert game_asset.running()
    ui.screenshot('game_asset_baking')
    with ui.context():
        bpy.ops.designblender.stop_game_asset()
    while game_asset.running():
        yield
    root = bpy.data.objects[root_name]
    assert not game_asset.levels(root)
    assert not any(s.get(game_bake.MARK) for s in bpy.data.scenes)
    with ui.context():
        assert bpy.ops.designblender.make_game_asset('INVOKE_DEFAULT') == {'RUNNING_MODAL'}
    while game_asset.running():
        yield
    root = bpy.data.objects[root_name]
    assert len(game_asset.levels(root)) == 2
    assert game_asset.shown(root) == 1
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    ui.at = (sidebar.x + sidebar.width//2, sidebar.y + sidebar.height//2)
    for _ in range(16):
        ui.send('WHEELDOWNMOUSE', 'PRESS')
        yield
    ui.at = (100, 400)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    ui.screenshot('game_asset_result')
    with ui.context():
        bpy.ops.ed.undo()
    yield
    root = bpy.data.objects[root_name]
    assert not game_asset.levels(root), 'making an asset must undo in one step'
    assert not finished_mesh.find(root).hide_render
    with ui.context():
        bpy.ops.ed.redo()
    yield
    root = bpy.data.objects[root_name]
    assert len(game_asset.levels(root)) == 2
    assert game_asset.shown(root) == 1
    root.designblender_game.show = 'LOD1'
    yield
    assert not game_asset.levels(root)[1].hide_render
    assert game_asset.levels(root)[0].hide_render
    finished_mesh.show(root, True)
    yield
    assert all(o.hide_render for o in game_asset.levels(root))
    assert not any(s.get(game_bake.MARK) for s in bpy.data.scenes)
