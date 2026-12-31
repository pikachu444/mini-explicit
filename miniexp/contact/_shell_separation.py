# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent separation certificates for closed shell triangle fans.

The contact geometry follows the fan in _symmetric_projection.py
(OpenCourant engine/source/interfaces/int25/i25dst3_3.F). The supporting
intervals below bound travel even if the current closest feature changes.
"""

from typing import Any

import warp as wp

from miniexp.contact._edge_geometry import normal_valid
from miniexp.contact._symmetric_projection import Corners

wp.set_module_options({"fuse_fp": False, "enable_backward": False})
D = wp.float64


@wp.func
def _support_gap(a: Corners, b: Corners, direction: wp.vec3d, extent: wp.vec3d):
    # Any direction, even an inaccurately computed cross product, gives a
    # lower bound after normalization. Scale before squaring short axes.
    v = wp.abs(direction)
    scale = wp.max(v[0], wp.max(v[1], v[2]))
    if scale <= D(0.0) or not wp.isfinite(direction):
        return D(0.0), wp.vec3d()
    n = wp.normalize(direction / scale)
    lo_a = wp.dot(a[0], n)
    hi_a = lo_a
    lo_b = wp.dot(b[0], n)
    hi_b = lo_b
    for k in range(1, 4):
        u = wp.dot(a[k], n)
        v_b = wp.dot(b[k], n)
        lo_a = wp.min(lo_a, u)
        hi_a = wp.max(hi_a, u)
        lo_b = wp.min(lo_b, v_b)
        hi_b = wp.max(hi_b, v_b)
    # Each support value uses one local subtraction, up to two center
    # additions and a three-term dot. Reserve 32 binary64 epsilons for
    # both supports, subtraction and normalization, component by component.
    error = D(7.105427357601002e-15) * wp.dot(extent, wp.abs(n))
    gap = wp.max(lo_a - hi_b, lo_b - hi_a) - error
    if gap <= D(0.0) or not wp.isfinite(gap):
        return D(0.0), wp.vec3d()
    return gap, (n if lo_a > hi_b else -n)


@wp.func
def _triangle(points: Corners, count: int, i: int):
    center = points[2]
    if count == 4:
        center = D(0.25) * ((points[0] + points[2]) + (points[1] + points[3]))
    tri = Corners()
    tri[0] = points[i]
    tri[1] = points[(i + 1) % 4]
    tri[2] = center
    tri[3] = center
    return tri


@wp.func
def _triangle_gap(a: Corners, b: Corners, axis: wp.vec3d, extent: wp.vec3d):
    na = wp.cross(a[1] - a[0], a[2] - a[0])
    nb = wp.cross(b[1] - b[0], b[2] - b[0])
    best, normal = _support_gap(a, b, axis, extent)
    # Both face normals, six in-plane edge normals for coplanar triangles
    # and nine edge crosses. Keep one projection loop in generated code.
    k = int(0)
    while k < 17:
        direction = na
        if k == 1:
            direction = nb
        elif k >= 2:
            i = (k - 2) % 3
            edge = a[(i + 1) % 3] - a[i]
            if k < 5:
                direction = wp.cross(na, edge)
            elif k < 8:
                direction = wp.cross(nb, b[(i + 1) % 3] - b[i])
            else:
                j = (k - 8) // 3
                direction = wp.cross(edge, b[(j + 1) % 3] - b[j])
        gap, candidate = _support_gap(a, b, direction, extent)
        if gap > best:
            best = gap
            normal = candidate
        k += 1
    return best, normal


@wp.func
def separation(
    x: wp.array(dtype=Any), first: wp.vec4i, second: wp.vec4i, axis: wp.vec3d, distance: D,
):
    """Return a lower bound in metres and its axis, or zero if unresolved."""
    origin = wp.vec3d(x[first[0]])
    a = Corners()
    b = Corners()
    extent = wp.vec3d()
    for k in range(4):
        a[k] = wp.vec3d(x[first[k] if first[k] >= 0 else first[2]]) - origin
        b[k] = wp.vec3d(x[second[k] if second[k] >= 0 else second[2]]) - origin
        extent = wp.max(extent, wp.max(wp.abs(a[k]), wp.abs(b[k])))
    # Use all perimeter lengths so cyclic indexing cannot change the
    # normal-resolution test. A triangle repeats its last corner above.
    if not wp.isfinite(axis) or wp.length_sq(axis) == D(0.0):
        return D(0.0), wp.vec3d()
    for k in range(4):
        j = (k + 1) % 4
        if not normal_valid(a[k], a[j], b[k], b[j], distance):
            return D(0.0), wp.vec3d()
    # A separating plane of the two convex hulls also separates their
    # fans. The witness distance only decides if this cheap bound is tight.
    bound, normal = _support_gap(a, b, axis, extent)
    if bound > D(0.0) and bound >= D(0.5) * distance:
        return bound, normal
    na = 1 if first[3] < 0 else 4
    nb = 1 if second[3] < 0 else 4
    for i in range(na):
        ta = _triangle(a, na, i)
        for j in range(nb):
            tb = _triangle(b, nb, j)
            gap, candidate = _triangle_gap(ta, tb, axis, extent)
            if gap <= D(0.0):
                return D(0.0), wp.vec3d()
            if (i == 0 and j == 0) or gap < bound:
                bound = gap
                normal = candidate
    return bound, normal
