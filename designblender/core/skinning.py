# SPDX-License-Identifier: Apache-2.0
"""Cloth weight cleanup and inversion of sampled skinning transforms."""

import numpy as np


def limit(weights):
    """Normalize the strongest four influences, keeping ties in bone order."""
    keep = np.argsort(-weights, axis=1, kind='stable')[:, :4]
    result = np.zeros_like(weights)
    np.put_along_axis(result, keep, np.take_along_axis(weights, keep, axis=1), axis=1)
    return result / np.maximum(result.sum(axis=1)[:, None], 1e-30)


def interpolate(corners, hit, weights):
    """Blend corner weights at a point on a triangle."""
    a, b, c = corners
    u, v = np.linalg.lstsq(np.column_stack((b-a, c-a)), np.asarray(hit)-a, rcond=None)[0]
    bary = np.maximum([1-u-v, u, v], 0)
    return bary @ weights / bary.sum()


def smooth(weights, edges):
    value = np.asarray(weights, float).copy()
    count = np.bincount(edges.ravel(), minlength=len(value))
    for _ in range(3):
        total = np.zeros_like(value)
        np.add.at(total, edges[:, 0], value[edges[:, 1]])
        np.add.at(total, edges[:, 1], value[edges[:, 0]])
        average = total / np.maximum(count, 1)[:, None]
        value = .8*value + .2*average
    return limit(value)


def inverse(linear, delta):
    """Keep small usable scales; refuse collapsed blends instead of exploding cloth."""
    if not np.isfinite(linear).all() or not np.isfinite(delta).all():
        raise ValueError('The body pose has invalid coordinates. Check its bone scales before attaching.')
    singular = np.linalg.svd(linear, compute_uv=False)
    if (singular[:, -1] < 1e-8).any():
        raise ValueError('Some body bones collapse the cloth in this pose. Restore their scale before attaching.')
    return np.linalg.solve(linear, delta[..., None])[..., 0]
