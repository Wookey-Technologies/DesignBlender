# SPDX-License-Identifier: Apache-2.0
"""Inspect panel content as well as capturing its real Blender drawing."""
from types import SimpleNamespace

import bpy


class Layout:
    def __init__(self, parent=None):
        self.parent = parent
        self.enabled = True
        self.operator_context = "INVOKE_DEFAULT"
        self.labels = parent.labels if parent else []
        self.operators = parent.operators if parent else []

    def active(self):
        return self.enabled and (self.parent is None or self.parent.active())

    def label(self, text='', icon='NONE', **kwargs):
        self.labels.append((text, icon, self.active()))

    def operator(self, name, **kwargs):
        self.operators.append((name, kwargs.get('text'), self.active()))
        return SimpleNamespace()

    def prop(self, *args, **kwargs):
        pass

    def separator(self, **kwargs):
        pass

    def row(self, **kwargs):
        return Layout(self)

    column = box = row


def panel_content(panel, ui, **properties):
    layout = Layout()
    with ui.context():
        panel.draw(SimpleNamespace(layout=layout, **properties), bpy.context)
    return layout


def panel_picture(ui, panel, name):
    ui.at = (ui.region.x + ui.region.width // 2, ui.region.y + ui.region.height // 2)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    with ui.context():
        bpy.ops.wm.call_panel(name=panel.__name__, keep_open=False)
    for _ in range(4):
        yield
    ui.screenshot(name)
    yield from ui.key('ESC')
    ui.at = (ui.region.x + 12, ui.region.y + ui.region.height - 12)
    ui.send('MOUSEMOVE', 'NOTHING')
    yield
    yield from ui.key('ESC')
