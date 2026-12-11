# SPDX-License-Identifier: Apache-2.0
"""Saved Steam fields and regular sheets for brush and solver checks."""
from types import SimpleNamespace

import numpy as np

from designblender.core import steam
from designblender.core.document import new_garment
from samples import add_rectangle


def fill(piece, percent, band=None):
    field = steam.grid(piece)
    bounds = steam.coordinates(field, np.array(list(piece.points.values())))
    low, high = np.floor(bounds.min(axis=0)).astype(int)-1, np.ceil(bounds.max(axis=0)).astype(int)+1
    for i in range(low[0], high[0]+1):
        for j in range(low[1], high[1]+1):
            point = steam.nodes(field, np.array([[i, j]]))[0]
            value = percent if band is None else percent * band(point)
            if value:
                field.values[f'{i},{j}'] = round(float(value), 6)
    piece.steam = field


def sheet(n=11, width=.1):
    garment = new_garment('Steam sheet')
    p = add_rectangle(garment, 'Sheet', width, width)
    rest = np.array([(x, y) for y in np.linspace(0, width, n) for x in np.linspace(0, width, n)])
    triangles = []
    for j in range(n-1):
        for i in range(n-1):
            a = j*n+i
            triangles += [(a, a+1, a+n+1), (a, a+n+1, a+n)]
    triangles = np.array(triangles)
    mesh = SimpleNamespace(rest=rest, triangles=triangles, vertex_piece=np.zeros(n*n, int),
                           triangle_piece=np.zeros(len(triangles), int), pieces=[p.id])
    return garment, mesh, np.column_stack((rest, np.zeros(n*n)))
