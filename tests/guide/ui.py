# SPDX-License-Identifier: Apache-2.0
"""Small event driver for the guide, following tests/ui/run.py."""
import subprocess

import bpy
from mathutils import Euler, Vector

from designblender.blender import pattern_editor, state

# Pixel crops within the large editor for the documented 1400 x 1000 window.
# Keep full canvas captures for pattern tools; focus 3D captures on cloth and controls.
_CROPS = {
    'top-body': (330, 95, 500, 670),
    'top-placed': (0, 50, 840, 700),
    'top-fit': (180, 100, 650, 650),
    'top-draped': (350, 30, 500, 830),
    'top-finished': (330, 80, 500, 650),
    'top-neck-detail': (70, 100, 1000, 700),
    'trace-size': (200, 30, 900, 800),
    'trace-outline': (200, 30, 740, 830),
    'trace-curves': (200, 30, 740, 830),
    'trace-angle': (200, 30, 740, 830),
    'trace-corrected': (200, 30, 740, 830),
    'animal-body': (370, 95, 460, 700),
    'animal-pattern': (180, 550, 960, 170),
    'animal-placed': (370, 95, 480, 700),
    'animal-fit': (180, 95, 650, 700),
    'animal-draped': (370, 95, 460, 700),
}


class UI:
    def __init__(self):
        self.window = bpy.context.window_manager.windows[0]
        self.area = max(self.window.screen.areas, key=lambda a: a.width * a.height)
        self.at = (0, 0)

    @property
    def region(self):
        return next(r for r in self.area.regions if r.type == 'WINDOW')

    def context(self):
        return bpy.context.temp_override(window=self.window, area=self.area, region=self.region)

    def op(self, name, *args, **kwargs):
        with self.context():
            return getattr(bpy.ops.designblender, name)(*args, **kwargs)

    def tool(self, name):
        with self.context():
            bpy.ops.wm.tool_set_by_id(name='designblender.' + name + '_tool')

    def move(self, point, **mods):
        x, y = pattern_editor.to_region(self.region, point)
        self.at = round(self.region.x + x), round(self.region.y + y)
        self.send('MOUSEMOVE', 'NOTHING', **mods)

    def send(self, key, value, **mods):
        self.window.event_simulate(key, value, x=self.at[0], y=self.at[1], **mods)

    def click(self, point, **mods):
        self.move(point, **mods)
        yield
        self.send('LEFTMOUSE', 'PRESS', **mods)
        yield
        self.send('LEFTMOUSE', 'RELEASE', **mods)
        yield

    def key(self, key, **mods):
        self.send(key, 'PRESS', **mods)
        yield
        self.send(key, 'RELEASE', **mods)
        yield

    def type(self, text):
        keys = dict(zip('0123456789', 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split()))
        for character in text:
            key = keys.get(character, {'-': 'MINUS', '.': 'PERIOD'}.get(character, character.upper()))
            self.window.event_simulate(key, 'PRESS', unicode=character, x=self.at[0], y=self.at[1])
            yield
            self.send(key, 'RELEASE')
            yield

    def drag(self, start, end, **mods):
        self.move(start, **mods)
        yield
        self.send('LEFTMOUSE', 'PRESS', **mods)
        yield
        for fraction in (.25, .5, .75, 1):
            self.move(tuple(a + fraction * (b-a) for a, b in zip(start, end)), **mods)
            yield
        self.send('LEFTMOUSE', 'RELEASE', **mods)
        yield

    def pattern(self):
        self.area.ui_type = pattern_editor.TREE_TYPE
        yield
        self.area.spaces.active.show_region_toolbar = True
        self.area.spaces.active.show_region_ui = False
        with self.context():
            bpy.ops.view2d.reset()
            # Frame the drawing table before any pattern exists.
            low = pattern_editor.to_region(self.region, (-.40, -.12))
            high = pattern_editor.to_region(self.region, (1.12, .72))
            bpy.ops.view2d.zoom_border(xmin=int(low[0]), ymin=int(low[1]),
                                      xmax=int(high[0]), ymax=int(high[1]),
                                      wait_for_input=False, zoom_out=False)
        yield

    def view(self, center, distance, rotation=(1.3, 0, .35), sidebar=False):
        self.area.ui_type = 'VIEW_3D'
        yield
        space = self.area.spaces.active
        space.show_region_toolbar = False
        space.show_region_ui = sidebar
        space.overlay.show_overlays = False
        space.shading.type = 'MATERIAL'
        space.shading.studiolight_rotate_z = .4
        self.region.data.view_perspective = 'ORTHO'
        self.region.data.view_rotation = Euler(rotation, 'XYZ').to_quaternion()
        self.region.data.view_location = Vector(center)
        self.region.data.view_distance = distance
        if sidebar:
            yield
            next(r for r in self.area.regions if r.type == 'UI').active_panel_category = 'DesignBlender'
        for _ in range(20):
            yield

    def shot(self, name, scratch, destination):
        """Capture the real editor, crop out other editors, compress on macOS."""
        with self.context():
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=4)
            raw = scratch / (name + '.png')
            bpy.ops.screen.screenshot(filepath=str(raw))
        # Screenshot pixels use a top-left origin. Blender area coordinates use bottom-left.
        img = bpy.data.images.load(str(raw), check_existing=False)
        height = img.size[1]
        bpy.data.images.remove(img)
        a = self.area
        x, y, width, crop_height = _CROPS.get(name, (0, 0, a.width, a.height))
        assert x+width <= a.width and y+crop_height <= a.height
        out = destination / (name + '.jpg')
        subprocess.run(['/usr/bin/sips', '--cropToHeightWidth', str(crop_height), str(width),
                        '--cropOffset', str(height-a.y-a.height+y), str(a.x+x),
                        '--setProperty', 'format', 'jpeg', '--setProperty', 'formatOptions', '78',
                        str(raw), '--out', str(out)], check=True, capture_output=True)
        assert out.stat().st_size <= 250_000, (out, out.stat().st_size)
        print('IMAGE', out.name, out.stat().st_size, flush=True)


def wait_for(condition, label, seconds=240):
    import time
    deadline = time.monotonic() + seconds
    next_log = time.monotonic() + 15
    while not condition():
        if time.monotonic() > deadline:
            raise RuntimeError('Timed out: ' + label)
        if time.monotonic() > next_log:
            from designblender.blender import simulate
            r = simulate._runner
            print('WAIT', label, (r.state, r.steps, r.rest_scale, r.fit_target, r.tight) if r else None, flush=True)
            next_log += 15
        yield
