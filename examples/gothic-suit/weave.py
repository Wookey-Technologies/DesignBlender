# SPDX-License-Identifier: Apache-2.0
"""Repeat maps for the suit, drawn bottom up."""

import numpy as np

from designblender.export.texture_bake import png

# Strap centers in the fitted cuff pattern, in meters.
STRAPS = (-.124, -.1045, -.085)
CUFF_LENGTH = .192


def textile(kind):
    y, x = np.mgrid[:512, :512] / 512
    rng = np.random.default_rng(320)
    nap = rng.normal(size=x.shape)
    grain = nap.copy()
    for step in (1, 2, 4, 8):
        for axis in (0, 1):
            grain = (grain + np.roll(grain, step, axis)) * .7071
    warp = np.cos(2*np.pi*(90*x + 60*y))
    weft = np.cos(2*np.pi*(72*x - 84*y))
    tone = 193 + 11*nap + 6*grain + 6*(warp+weft)
    height = .21*nap + .17*warp + .12*weft
    rough = 195 + 6*nap
    if kind == "Pintucks":
        # Fine lengthwise cords, with a soft shadow on either side.
        seam = np.abs(16*x - np.round(16*x))
        tuck = np.exp(-52*seam**2)
        height += 2.5*tuck
        tone += 24*tuck - 32*np.exp(-230*(seam-.17)**2)
    if kind == "Damask":
        # Crosses of four pointed leaves, set within a pierced lozenge.
        u, v = np.abs((np.stack((x, y))*4 + .5) % 1 - .5)
        a, b = np.maximum(u, v), np.minimum(u, v)
        leaf = np.abs((a-.182)/.128)**1.45 + (b/.068)**1.45
        lace = ((abs(leaf-1) < .36) | (abs(a+b-.4) < .014)
                | (abs(a+b-.47) < .01) | (a+b < .068)
                | (abs(np.hypot(a-.31, b-.31)-.068) < .016))
        tone = 98 + 136*lace + 10*nap + 16*warp
        rough = 203 - 110*lace + 5*nap
        height = .15*nap + 1.42*lace
    if kind in ("Calfskin", "Straps"):
        tone = 192 + 9*grain + 5*nap
        rough = 94 + 7*grain
        height = .14*grain + .06*nap
    if kind == "Straps":
        # A double welt and a line of holes on each strap.
        t = (y - 1) * CUFF_LENGTH
        d = np.min(np.abs(t[..., None] - STRAPS), axis=2) * 1000
        band = np.clip(7-d, 0, 1)
        height += 2.5*band - .9*np.exp(-4*(d-4.75)**2)
        tone += 35*band - 38*np.exp(-4*(d-6)**2)
        rough += 58*(1-band)
        hole = np.hypot((x*CUFF_LENGTH*1000+8) % 16 - 8, d)
        height -= 2.2*np.clip(2-hole, 0, 1)
        tone *= np.clip(hole-.4, .24, 1)
    dx, dy = [np.roll(height, 1, axis) - np.roll(height, -1, axis) for axis in (1, 0)]
    normal = np.stack((dx, dy, np.full_like(dx, 2.4)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)

    def gray(values):
        return np.repeat(values[..., None], 3, axis=2)

    return dict(texture=gray(tone), normal=127.5*(1 + normal), roughness=gray(rough))


def make(folder):
    paths = {}
    for kind in ("Wool", "Pintucks", "Damask", "Calfskin", "Straps"):
        paths[kind] = {}
        for slot, pixels in textile(kind).items():
            path = folder / f"{kind.lower()}-{slot}.png"
            path.write_bytes(png(pixels.clip(0, 255).astype(np.uint8)))
            paths[kind][slot] = path
    return paths
