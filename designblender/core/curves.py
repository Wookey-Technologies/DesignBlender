# SPDX-License-Identifier: Apache-2.0
"""Straight and cubic Bezier edges in the plane.

A curve is an array-like of control points: two for a straight line, four for
a cubic Bezier (start, start handle, end handle, end). Lengths are meters.

Two ways to say where a point is on a curve:

t         the Bezier parameter, 0 to 1. Not evenly spaced along a curve.
fraction  distance from the start divided by the total length, 0 to 1.

Seams and notches should use fractions, because equal steps in fraction are
equal lengths of cloth. Functions here take t unless their name says otherwise.
"""

import math

import numpy as np

# Arc length is integrated over equal steps in t with Gauss-Legendre quadrature.
_INTERVALS = 64
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(8)
_NODES = (_NODES + 1.0) / 2.0  # moved from [-1, 1] to [0, 1]
_WEIGHTS = _WEIGHTS / 2.0


def as_curve(curve):
    """Return the control points as a float array, or raise ValueError."""
    points = np.asarray(curve, dtype=float)
    if points.shape not in ((2, 2), (4, 2)):
        raise ValueError("a curve needs 2 or 4 control points of 2 coordinates")
    if not np.isfinite(points).all():
        raise ValueError("curve control points must be finite")
    return points


def is_line(curve):
    return len(curve) == 2


def line_to_cubic(curve):
    """Return the cubic with the same shape and parameter as a straight line."""
    a, b = as_curve(curve)
    return np.array([a, a + (b - a) / 3.0, a + (b - a) * 2.0 / 3.0, b])


def reverse(curve):
    return as_curve(curve)[::-1].copy()


def evaluate(curve, t):
    """Point at t. An array of n parameters gives an (n, 2) array."""
    c = as_curve(curve)
    t = np.asarray(t, dtype=float)[..., None]
    s = 1.0 - t
    if is_line(c):
        return s * c[0] + t * c[1]
    return s**3 * c[0] + 3 * s * s * t * c[1] + 3 * s * t * t * c[2] + t**3 * c[3]


def derivative(curve, t):
    """Rate of change of the point with respect to t."""
    c = as_curve(curve)
    t = np.asarray(t, dtype=float)[..., None]
    if is_line(c):
        return np.broadcast_to(c[1] - c[0], t.shape[:-1] + (2,)).copy()
    s = 1.0 - t
    return 3 * (s * s * (c[1] - c[0]) + 2 * s * t * (c[2] - c[1]) + t * t * (c[3] - c[2]))


def tangent(curve, t):
    """Unit direction of travel at one t, or zero for a curve with no length.

    Where a handle sits on its end point the derivative vanishes, so the
    direction is taken from the next control point that differs.
    """
    c = as_curve(curve)
    size = np.ptp(c, axis=0).max()
    if size == 0.0:
        return np.zeros(2)
    d = derivative(c, float(t))
    if np.hypot(*d) <= 1e-9 * size:
        before, after = split(c, t)
        chords = [p - after[0] for p in after[1:]] + [before[-1] - p for p in before[-2::-1]]
        d = next((v for v in chords if np.hypot(*v) > 1e-9 * size), np.zeros(2))
    norm = np.hypot(*d)
    return d / norm if norm else np.zeros(2)


def split(curve, t):
    """Cut at t and return both parts, which share the cut point exactly."""
    c = as_curve(curve)
    t = float(t)
    left, right = [c[0]], [c[-1]]
    while len(c) > 1:
        c = (1.0 - t) * c[:-1] + t * c[1:]
        left.append(c[0])
        right.append(c[-1])
    return np.array(left), np.array(right[::-1])


def subcurve(curve, t0, t1):
    """The part from t0 to t1. If t0 > t1 the result runs backward."""
    if t0 > t1:
        return reverse(subcurve(curve, t1, t0))
    c = as_curve(curve)
    if t0 > 0.0:
        c = split(c, t0)[1]
        t1 = (t1 - t0) / (1.0 - t0) if t0 < 1.0 else 1.0
    return split(c, t1)[0] if t1 < 1.0 else c.copy()


def _speed(c, t):
    d = derivative(c, t)
    return np.hypot(d[..., 0], d[..., 1])


def _partial_lengths(c, start, end):
    """Length between paired arrays of parameters that are close together."""
    width = end - start
    t = start[:, None] + width[:, None] * _NODES
    return width * (_speed(c, t) @ _WEIGHTS)


def _length_table(c):
    knots = np.linspace(0.0, 1.0, _INTERVALS + 1)
    steps = _partial_lengths(c, knots[:-1], knots[1:])
    return knots, np.concatenate([[0.0], np.cumsum(steps)])


def _lengths_to(c, t, knots, total):
    i = np.clip((t * _INTERVALS).astype(int), 0, _INTERVALS - 1)
    return total[i] + _partial_lengths(c, knots[i], t)


def length(curve):
    c = as_curve(curve)
    if is_line(c):
        return float(np.hypot(*(c[1] - c[0])))
    return float(_length_table(c)[1][-1])


def t_to_fraction(curve, t):
    """Convert parameters to fractions of the length. Accepts arrays."""
    c = as_curve(curve)
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    if is_line(c):
        return t.copy()
    knots, total = _length_table(c)
    if total[-1] == 0.0:
        return t.copy()
    flat = np.atleast_1d(t)
    result = _lengths_to(c, flat.ravel(), knots, total) / total[-1]
    return np.clip(result, 0.0, 1.0).reshape(t.shape)


def fraction_to_t(curve, fraction):
    """Convert fractions of the length to parameters. Accepts arrays."""
    c = as_curve(curve)
    f = np.clip(np.asarray(fraction, dtype=float), 0.0, 1.0)
    if is_line(c):
        return f.copy()
    knots, total = _length_table(c)
    if total[-1] == 0.0:
        return f.copy()
    target = f.ravel() * total[-1]
    i = np.clip(np.searchsorted(total, target, side="right") - 1, 0, _INTERVALS - 1)
    low, high = knots[i].copy(), knots[i + 1].copy()
    step = total[i + 1] - total[i]
    part = np.divide(target - total[i], step, out=np.zeros_like(target), where=step > 0)
    t = low + (high - low) * part
    # Newton's method, falling back to bisection wherever a step would leave
    # the bracket or the curve stands still.
    for _ in range(50):
        error = _lengths_to(c, t, knots, total) - target
        if np.abs(error).max(initial=0.0) <= 1e-13 * total[-1]:
            break
        high = np.where(error > 0, t, high)
        low = np.where(error > 0, low, t)
        speed = _speed(c, t)
        newton = t - np.divide(error, speed, out=np.full_like(t, np.inf), where=speed > 0)
        t = np.where((newton > low) & (newton < high), newton, (low + high) / 2.0)
    # The ends are exact, so neighboring edges meet at the same point.
    t = np.where(f.ravel() <= 0.0, 0.0, np.where(f.ravel() >= 1.0, 1.0, t))
    return t.reshape(f.shape)


def sample(curve, segments, start=0.0, end=1.0):
    """Points that divide a fraction range into equal lengths of cloth.

    Returns segments + 1 points including both ends. If start > end the points
    run backward. Calling this with the same count on both sides of a seam
    gives matching points.
    """
    if segments < 1:
        raise ValueError("segments must be at least 1")
    return evaluate(curve, fraction_to_t(curve, np.linspace(start, end, segments + 1)))


def flatten(curve, tolerance):
    """Points of a polyline that stays within tolerance of the curve.

    Meant for drawing and hit testing. Points are evenly spaced in t, not in
    length; use sample() for cloth.
    """
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    c = as_curve(curve)
    if is_line(c):
        return c.copy()
    # Wang's bound on the distance between a cubic and its chords.
    bend = np.linalg.norm(c[:-2] - 2 * c[1:-1] + c[2:], axis=1).max()
    count = max(1, math.ceil(math.sqrt(0.75 * bend / tolerance)))
    return evaluate(c, np.linspace(0.0, 1.0, count + 1))


def _power_basis(c):
    """Coefficients of 1, t, t^2, ... for a curve."""
    if is_line(c):
        return np.array([c[0], c[1] - c[0]])
    return np.array([
        c[0],
        3 * (c[1] - c[0]),
        3 * (c[0] - 2 * c[1] + c[2]),
        c[3] - 3 * c[2] + 3 * c[1] - c[0],
    ])


def _roots_in_unit_interval(coefficients):
    """Real roots in 0..1 of a polynomial given lowest power first."""
    size = np.abs(coefficients).max()
    if size == 0.0:
        return np.empty(0)
    # Negligible leading terms would put huge, inaccurate roots in the result.
    trimmed = np.polynomial.polynomial.polytrim(coefficients / size, 1e-14)
    roots = np.polynomial.polynomial.polyroots(trimmed)
    # A double root can come back as a pair with a small imaginary part.
    roots = roots.real[np.abs(roots.imag) < 1e-5]
    return roots[(roots > 0.0) & (roots < 1.0)]


def nearest(curve, point):
    """Closest place on the curve to a point, as (t, position, distance)."""
    c = as_curve(curve)
    p = np.asarray(point, dtype=float)
    size = np.ptp(c, axis=0).max()
    candidates = np.array([0.0, 1.0])
    if size > 0.0:
        # At the closest interior point the offset is square to the curve.
        offset = _power_basis((c - p) / size)
        slope = np.polynomial.polynomial.polyder(offset)
        dot = sum(np.convolve(offset[:, k], slope[:, k]) for k in (0, 1))
        candidates = np.concatenate([candidates, _roots_in_unit_interval(dot)])
    points = evaluate(c, candidates)
    distances = np.hypot(*(points - p).T)
    best = int(np.argmin(distances))
    return float(candidates[best]), points[best], float(distances[best])


def bounds(curve):
    """Smallest box around the curve, as (minimum corner, maximum corner)."""
    c = as_curve(curve)
    points = c[[0, -1]]
    if not is_line(c):
        slope = np.polynomial.polynomial.polyder(_power_basis(c))
        turns = np.concatenate([_roots_in_unit_interval(slope[:, k]) for k in (0, 1)])
        points = np.concatenate([points, evaluate(c, turns)])
    return points.min(axis=0), points.max(axis=0)


def offset_samples(curve, distance, winding=1, samples=65):
    """Sample `(ts, points, tangents)` of the true offset of one edge."""
    if is_line(curve):
        tang = tangent(curve, 0.0)
        normal = np.array([winding * tang[1], -winding * tang[0]])
        return np.array([0.0, 1.0]), curve + distance * normal, np.array([tang, tang])
    ts = np.linspace(0.0, 1.0, samples)
    pts = evaluate(curve, ts)
    ders = derivative(curve, ts)
    norms = np.hypot(ders[:, 0], ders[:, 1])
    tang = np.zeros_like(ders)
    ok = norms > 1e-12
    tang[ok] = ders[ok] / norms[ok, None]
    for i in np.where(~ok)[0]:
        tang[i] = tangent(curve, float(ts[i]))
    normals = np.column_stack([winding * tang[:, 1], -winding * tang[:, 0]])
    return ts, pts + distance * normals, tang


def fit_cubic(p0, p3, interior, orig_ts=None):
    """Fit one cubic Bezier with endpoints `p0, p3` to true offset samples `interior`."""
    chord = p3 - p0
    chord_len = float(np.hypot(*chord))
    if chord_len <= 1e-12:
        raise ValueError("Curve endpoints are too close")
    unit = chord / chord_len
    perp = np.abs((interior[:, 0] - p0[0]) * unit[1] - (interior[:, 1] - p0[1]) * unit[0])
    if float(perp.max()) <= 1e-10:
        return line_to_cubic([p0, p3])

    d_start = float(np.hypot(*(interior[0] - p0)))
    d_end = float(np.hypot(*(p3 - interior[-1])))
    segs = np.hypot(*np.diff(interior, axis=0).T) if len(interior) > 1 else np.empty(0)
    cum = np.concatenate([[0.0], np.cumsum(segs)]) + d_start
    total = cum[-1] + d_end
    if total <= 1e-12:
        return line_to_cubic([p0, p3])

    u_chord = np.clip(cum / total, 0.0, 1.0)
    starts = [u_chord]
    if orig_ts is not None and len(orig_ts) == len(interior) and orig_ts[-1] > orig_ts[0]:
        u0, u1 = d_start / total, (total - d_end) / total
        frac = (orig_ts - orig_ts[0]) / (orig_ts[-1] - orig_ts[0])
        starts.append(np.clip(u0 + frac * (u1 - u0), 0.0, 1.0))

    best_err, best_curve = float("inf"), None
    for u_init in starts:
        u = u_init.copy()
        for _ in range(15):
            s = 1.0 - u
            b1 = 3.0 * s * s * u
            b2 = 3.0 * s * u * u
            rhs = interior - np.outer(s**3, p0) - np.outer(u**3, p3)
            q12, _, _, _ = np.linalg.lstsq(np.column_stack([b1, b2]), rhs, rcond=None)
            candidate = np.array([p0, q12[0], q12[1], p3])
            for _ in range(2):
                pts = evaluate(candidate, u)
                d1 = derivative(candidate, u)
                diff = pts - interior
                d2 = 6.0 * (
                    (1.0 - u)[:, None] * (candidate[2] - 2.0 * candidate[1] + candidate[0])
                    + u[:, None] * (candidate[3] - 2.0 * candidate[2] + candidate[1])
                )
                num = (diff * d1).sum(axis=1)
                den = (d1 * d1).sum(axis=1) + (diff * d2).sum(axis=1)
                den = np.where(den > 1e-16, den, (d1 * d1).sum(axis=1))
                step = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-20)
                u = np.clip(u - step, 0.0, 1.0)
            err = float(np.hypot(*(evaluate(candidate, u) - interior).T).max())
            if err < best_err:
                best_err, best_curve = err, candidate
    return best_curve
