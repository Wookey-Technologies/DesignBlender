# SPDX-License-Identifier: Apache-2.0
import bpy
import numpy as np

from designblender.blender import simulate, wind
from test_simulate import set_up, shape, start, until


def test_wind_can_be_added_aimed_and_stopped_while_simulating(ui):
    set_up(.04)
    settings = bpy.context.scene.designblender_simulation
    settings.gravity = settings.stop_when_settled = False
    ui.area.ui_type = 'VIEW_3D'
    ui.area.spaces.active.show_region_ui = True
    yield
    sidebar = next(r for r in ui.area.regions if r.type == 'UI')
    sidebar.active_panel_category = 'DesignBlender'
    start(ui)
    yield from until(lambda: simulate._runner and simulate._runner.steps > 5, 'the first steps')
    with ui.context():
        assert bpy.ops.designblender.add_wind() == {'FINISHED'}
    obj = wind.sources(bpy.context)[0]
    obj.field.noise = 0
    obj.field.strength = 12
    obj.rotation_euler = (0, 0, 0)  # straight up
    yield
    yield
    np.testing.assert_allclose(simulate._operator.winds[0][0], (0, 0, 12), atol=1e-5)
    # Wind added during sewing starts on the joined cloth.
    runner = simulate._runner
    yield from until(lambda: not runner.sewing and not simulate._operator.sewing.gaps.open.any(),
                     'the joined cloth to be shown')
    since = runner.shown_steps
    before = shape().positions[:, 2].mean()
    yield from until(lambda: runner.shown_steps > since + 60, 'wind')
    yield
    assert not simulate._operator.sewing.gaps.open.any()
    assert shape().positions[:, 2].mean() > before + .03, 'the wind did not lift it'
    ui.screenshot('wind')
    settings.wind = False
    yield
    yield
    assert simulate._operator.winds == []
    with ui.context():
        bpy.ops.designblender.stop_simulation()
    yield from until(lambda: not simulate.running(), 'stopping')
