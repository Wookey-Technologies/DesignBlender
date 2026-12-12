# SPDX-License-Identifier: Apache-2.0
"""Combine independent garments without changing their source data."""

from dataclasses import fields, replace

import numpy as np

from . import ClothInput, SolverError
from .sewing import details


def pin(pin, offset, namespace):
    return replace(pin, id=f'{namespace}/{pin.id}', patch=_patch(pin.patch, offset))


def _patch(patch, offset):
    return replace(patch, vertices=patch.vertices + offset, triangle=patch.triangle + offset)


def combine(garments):
    """Inside to outside (name, ClothInput, keep still); return data and slices.

    A single garment takes the original path, including its array identities.
    """
    if len(garments) == 1:
        data = garments[0][1]
        return data, [slice(0, len(data.positions))]
    sewn_on = [f'{name}: {piece}' for name, data, _ in garments for piece in data.surface_names]
    thicknesses = [data.thickness for _, data, _ in garments]
    # The thickest fabric sets the space under every sewn-on piece. Seam checks
    # allow 2 mm, so a smaller difference leaves the garment's own seams closed.
    if sewn_on and max(thicknesses) - min(thicknesses) > .001:
        raise SolverError(f"{' and '.join(sewn_on)}: sewing onto internal lines needs garments whose thickest fabrics "
                          "are within 1 mm of each other. Simulate these garments separately or match their thicknesses.")
    positions, rest, triangles, metric, locked, materials = [], [], [], [], [], []
    fabrics, seams, angles, holds, pins, buttons, elastics, layers, pressures, tacks, seam_info = ([] for _ in range(11))
    folds, ranges, masses, level, offset, left = {}, [], [], 0, 0, 0.
    for index, (name, data, still) in enumerate(garments):
        count, faces = len(data.positions), len(data.triangles)
        ranges.append(slice(offset, offset + count))
        positions.append(data.positions)
        flat = data.rest.copy()
        flat[:, 0] += left - flat[:, 0].min()
        left = flat[:, 0].max() + 1
        rest.append(flat)
        triangles.append(data.triangles + offset)
        metric.append(data.metric)
        locked.append(np.ones(count, bool) if still else data.locked)
        materials.append(data.triangle_fabric + len(fabrics))
        fabrics.extend(replace(f, id=f'{index}/{f.id}', name=f'{name}: {f.name}') for f in data.fabrics)
        seams.extend((a + offset, b + offset) for a, b in data.seams)
        seam_info.extend(replace(info, id=f'{index}/{info.id}', name=f'{name}: {info.name}',
                                 gap=info.gap + max(thicknesses) - data.thickness if info.gap else 0.)
                         for info in details(data))
        angles.extend(data.seam_angles or [0.] * len(data.seams))
        folds.update(((a + offset, b + offset), angle) for (a, b), angle in data.folds.items())
        authored = np.asarray(data.layers if len(data.layers) else [0] * faces)
        levels = np.unique(authored)
        layers.extend((np.searchsorted(levels, authored) + level).tolist())
        level += len(levels)
        pressures.extend([0.] * faces if still or not len(data.pressures) else data.pressures)
        masses.extend([0.] * count if still or not len(data.point_masses) else data.point_masses)
        if not still:
            holds.extend(replace(h, vertices=h.vertices + offset) for h in data.holds)
            pins.extend(pin(p, offset, index) for p in data.pins)
            buttons.extend(replace(b, a=_patch(b.a, offset), b=_patch(b.b, offset)) for b in data.buttons)
            tacks.extend(replace(t, id=f'{index}/{t.id}', a=_patch(t.a, offset),
                                 b=None if t.b is None else _patch(t.b, offset)) for t in data.tacks)
            elastics.extend((a + offset, b + offset, length, strength) for a, b, length, strength in data.elastics)
        offset += count
    if level > 2001:
        raise SolverError('Too many cloth layers. Use fewer layers within each garment.')
    values = dict(positions=np.concatenate(positions), rest=np.concatenate(rest),
        triangles=np.concatenate(triangles), metric=np.concatenate(metric), locked=np.concatenate(locked),
        seams=seams, fabrics=fabrics, triangle_fabric=np.concatenate(materials), folds=folds,
        seam_angles=angles, holds=holds, pins=pins, buttons=buttons, elastics=elastics,
        metric_rest=any(d.metric_rest for _, d, _ in garments), layers=(np.asarray(layers) - 1000).tolist(),
        pressures=pressures if any(pressures) else [], point_masses=masses if any(masses) else [], garments=ranges, tacks=tacks,
        surface_names=[f'{name}: {piece}' for name, data, _ in garments for piece in data.surface_names],
        seam_info=seam_info)
    if values.keys() != {f.name for f in fields(ClothInput)}:
        raise RuntimeError('Handle every ClothInput field when combining garments')
    result = ClothInput(**values)
    return result, ranges


class Backend:
    """Add garment names to a refusal, keeping recovery in the chosen solver."""
    def __init__(self, backend, names):
        self.backend, self.names = backend, names

    def _start(self, method, *args):
        try:
            return getattr(self.backend, method)(*args)
        except SolverError as error:
            message = str(error).split(' seed crossing faces ', 1)[0]
            message = message.replace('Spread the layered pieces', 'Move these garments')
            raise SolverError(f'{" and ".join(self.names)}: {message}') from error

    def start(self, *args):
        return self._start('start', *args)

    def start_animation(self, *args):
        return self._start('start_animation', *args)
