# SPDX-License-Identifier: Apache-2.0
"""Buttons and buttonhole thread follow the visible cloth."""
from ..core import buttons
from . import surface_parts

MARK = 'designblender_buttons'
_HAS = 'designblender_has_buttons'
_MATERIALS = 'designblender_button_materials'
_COLORS = 'designblender_button_colors'
_SLOTS = 'designblender_button_slots'
NAME = 'Buttons'
ROUGHNESS = .4
SHARED = True  # parts of one color use one material


def items(garment):
    return buttons.material_items(garment)


def geometry(garment, surface, cache):
    return buttons.hardware(garment, surface)


def find(root):
    return surface_parts.find(root, MARK)


refresh = surface_parts.refresh
