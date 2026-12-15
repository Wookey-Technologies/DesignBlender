# SPDX-License-Identifier: Apache-2.0
"""Draw the iron-ons and seamless knit maps. Row zero is the bottom of the image."""

import numpy as np

from designblender.export.texture_bake import png


def motif(kind):
    y, x = np.mgrid[-1:1:768j, -1:1:768j]
    image = np.zeros((*x.shape, 4), dtype=np.uint8)
    ink = (17, 10, 20, 255)
    image[:, :, :3] = ink[:3]

    def oval(cx, cy, w, h, tilt=0, color=ink):
        u, v = x - cx, y - cy
        a, b = np.cos(tilt), np.sin(tilt)
        image[((a*u + b*v) / w)**2 + ((a*v - b*u) / h)**2 < 1] = color

    if kind == "paw":
        for s in (-1, 1):
            oval(s*.675, .18, .187, .257, -.47*s)
            oval(s*.249, .578, .20, .291, -.14*s)
            oval(s*.249, -.531, .32, .27, -.48*s)
        oval(0, -.328, .409, .396)
    else:
        # The cat either leans from the seam or hooks two paws over it.
        oval(0, .058, .747, .571)
        u = np.abs(x)
        image[(y > .06) & (y < 1.01*u + .11) & (u < .736 + .126*y) & (y < .927)] = ink
        if kind == "peek":
            image[(y < .06) & (y > -.97) & (u < .66 + .54*y)] = ink
        else:
            image[y < -.37, 3] = 0
            for s in (-1, 1):
                oval(s*.52, -.51, .202, .225)
                oval(s*.52, -.557, .235, .189)
        for s in (-1, 1):
            oval(s*.279, .088, .132, .138, color=(219, 230, 126, 255))
            oval(s*.279, .133, .072, .133)
            oval(s*.279 - .042, .135, .023, .025, color=(255, 255, 233, 255))
    return image.reshape(384, 2, 384, 2, 4).mean(axis=(1, 3))


def knit(rib=False):
    rng = np.random.default_rng(318)
    y, x = np.mgrid[:512, :512] * (2 * np.pi / 512)
    # Stagger the two arms of each knit stitch. Wrap the nap at both edges.
    yarn = np.cos(32*x) + .48*np.cos(40*y - 2.1*np.cos(32*x))
    if rib:
        yarn += 2.5*np.cos(12*x)
    nap = rng.standard_normal(x.shape)
    for axis in (0, 1, 1):
        nap = (nap + np.roll(nap, 1, axis)) * .7071
    # A few larger, soft flecks still show at a distance.
    fuzz = rng.standard_normal(x.shape)
    for shift in (1, 2, 4, 8, 16):
        for axis in (0, 1):
            fuzz = (fuzz + np.roll(fuzz, shift, axis)) / 2
    fuzz /= fuzz.std()
    height = yarn + .35*nap
    dx, dy = [np.roll(height, 1, a) - np.roll(height, -1, a) for a in (1, 0)]
    normal = np.stack((dx, dy, np.full_like(dx, 4)), axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)

    def gray(tone):
        return np.repeat(tone[:, :, None], 3, axis=2)

    return dict(texture=gray(233 + 8*yarn + 10*nap + 7*fuzz), roughness=gray(209 + 5*height),
                normal=127.5 * (normal + 1))


def make(folder):
    paths = {}
    images = {kind: motif(kind) for kind in ("paw", "peek", "cat")}
    images.update(knit())
    images.update({"rib_" + k: v for k, v in knit(True).items()})
    for name, pixels in images.items():
        paths[name] = folder / (name + ".png")
        paths[name].write_bytes(png(pixels.clip(0, 255).astype(np.uint8)))
    return paths
