# SPDX-License-Identifier: Apache-2.0
"""Independent cloth pins in each piece's flat frame."""

import copy
import math
from dataclasses import replace

import numpy as np

from . import buttons
from .document import DocumentError, Pin, validate
from .editing import EditError


def _point(value, dimensions, label):
    try:
        values = tuple(value)
    except TypeError:
        values = ()
    if len(values) != dimensions or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating))
            or not math.isfinite(v) for v in values):
        raise EditError(f'{label} must be a finite {dimensions}D point')
    return tuple(float(v) for v in values)


def problems(piece, pin):
    """Field and cloth checks used by editing and document validation."""
    if type(pin.radius) not in (int, float) or not math.isfinite(pin.radius) or pin.radius <= 0:
        yield 'Radius must be positive and finite'
    if pin.hold not in ('space', 'body'):
        yield 'Hold must be space or body'
    if type(pin.enabled) is not bool:
        yield 'Enabled must be on or off'
    try:
        position = _point(pin.position, 2, 'Position')
    except EditError as error:
        yield str(error)
    else:
        if not buttons.on_cloth(piece, position):
            yield 'Place pins inside the piece and outside its holes'
    if pin.target is not None:
        try:
            _point(pin.target, 3, 'Target')
        except EditError as error:
            yield str(error)


def _find(garment, pin_id):
    for piece in garment.pieces:
        for pin in piece.pins:
            if pin.id == pin_id:
                return piece, pin
    raise EditError(f'Unknown pin {pin_id}')


def _checked(piece, pin, changes):
    if changes.keys() - {'position', 'radius', 'hold', 'target', 'enabled'}:
        raise EditError('Unknown pin field')
    value = replace(pin, **changes)
    value.position = _point(value.position, 2, 'Position')
    if value.target is not None:
        value.target = _point(value.target, 3, 'Target')
    errors = list(problems(piece, value))
    if errors:
        raise EditError('; '.join(errors))
    return value


def _validate(garment):
    try:
        validate(garment)
    except DocumentError as error:
        raise EditError(str(error)) from error


def add(garment, piece_id, position, **values):
    """Add one pin without repeating it onto symmetric or linked cloth."""
    piece = garment.piece(piece_id)
    pin = _checked(piece, Pin(f'pin-{garment.next_id}', position), values)
    work = copy.deepcopy(garment)
    work.next_id += 1
    work.piece(piece_id).pins.append(pin)
    _validate(work)
    pin.id = garment.new_id('pin')
    piece.pins.append(pin)
    return pin


def set(garment, pin_ids, **values):
    """Set several pins atomically, keeping references to existing pins."""
    changes = []
    for pin_id in dict.fromkeys(pin_ids):
        piece, pin = _find(garment, pin_id)
        changes.append((pin, _checked(piece, pin, values)))
    work = copy.deepcopy(garment)
    for pin, checked in changes:
        _find(work, pin.id)[1].__dict__.update(checked.__dict__)
    _validate(work)
    for pin, checked in changes:
        pin.__dict__.update(checked.__dict__)


def delete(garment, pin_ids):
    wanted = frozenset(pin_ids)
    for piece in garment.pieces:
        piece.pins[:] = [pin for pin in piece.pins if pin.id not in wanted]


def pins(garment):
    """(piece ID, pin) for enabled pins on active cloth."""
    return [(piece.id, pin) for piece in garment.pieces if piece.state == 'active'
            for pin in piece.pins if pin.enabled]


from .sizes import bind as _bind_sizes
_bind_sizes(globals(), geometry=('set',), shared=('add', 'delete'))
