# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closest points of two closed segments in a common local frame.

Weights follow OpenCourant engine/source/interfaces/int11/i11dst3.F:126-175.
Include all four boundary features for parallel segments.
"""

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

D = wp.float64
_EPS = wp.constant(D(2.220446049250313e-16))


@wp.func
def edge_valid(p: wp.vec3d, q: wp.vec3d):
    # A large translation orthogonal to an edge does not reduce resolution
    # along that edge. Check coordinate spacing separately on each axis.
    resolved = bool(False)
    for i in range(3):
        scale = wp.max(wp.abs(p[i]), wp.abs(q[i]))
        if wp.abs(p[i] - q[i]) > _EPS * scale:
            resolved = True
    length2 = wp.length_sq(p - q)
    return resolved and wp.isfinite(length2) and length2 > D(0.0)


@wp.func
def normal_valid(s1: wp.vec3d, s2: wp.vec3d, m1: wp.vec3d, m2: wp.vec3d, distance: D):
    # Exact crossings can leave a small residual after projection and two
    # interpolations. Its direction is roundoff, not a contact normal.
    scale2 = wp.max(wp.length_sq(s1 - s2), wp.length_sq(m1 - m2))
    d2 = distance * distance
    tol = D(16.0) * _EPS
    return wp.isfinite(d2) and d2 > tol * tol * scale2


@wp.func
def _before(p: wp.vec3d, q: wp.vec3d):
    for i in range(3):
        if p[i] != q[i]:
            return p[i] < q[i]
    return False


@wp.func
def _endpoint(point: wp.vec3d, first: wp.vec3d, second: wp.vec3d, length2: D):
    # A reversed projection can change the last bit of d^2, moving a parallel
    # contact across the overlap. Always project from the same physical end.
    flip = _before(first, second)
    origin = first if flip else second
    edge = (second if flip else first) - origin
    r = point - origin
    weight = wp.clamp(wp.dot(r, edge) / length2, D(0.0), D(1.0))
    return (D(1.0) - weight if flip else weight), r - weight * edge


@wp.func
def _prefer(candidate: wp.vec3d, current: wp.vec3d, point: wp.vec3d, owner: wp.vec3d):
    d2 = wp.length_sq(candidate)
    best = wp.length_sq(current)
    return d2 < best or (d2 == best and _before(point, owner))


@wp.func
def _difference(a: D, b: D):
    # Knuth's TwoSum for a + (-b). Keep the residual in the second lane.
    diff = a - b
    z = diff - a
    return wp.vec2d(diff, (a - (diff - z)) - (b + z))


@wp.func
def _subtract(a: wp.vec2d, b: wp.vec2d):
    diff = _difference(a[0], b[0])
    return _difference(diff[0], (b[1] - a[1]) - diff[1])


@wp.func
def _product(a: wp.vec2d, b: wp.vec2d):
    # Dekker's binary64 split. Separate rounding of the partial products
    # relies on fuse_fp=False in the calling kernel as well as this module.
    x = a[0]
    y = b[0]
    split = D(134217729)  # 2^27 + 1
    sx = split * x
    sy = split * y
    hx = sx - (sx - x)
    hy = sy - (sy - y)
    lx = x - hx
    ly = y - hy
    p = x * y
    error = (((hx * hy - p) + lx * hy) + hx * ly) + lx * ly
    return wp.vec2d(p, error + (x * b[1] + y * a[1]))


@wp.func
def _line_projection(s1: wp.vec3d, s2: wp.vec3d, m1: wp.vec3d, m2: wp.vec3d, near: bool, b: D):
    # Project r onto n = u x v directly. Subtracting interpolated points
    # leaks tangential motion into the normal and can flip the strict cutoff.
    normal = wp.vec3d()
    norm2 = wp.vec2d()
    triple = wp.vec2d()
    numerator = wp.vec2d()
    for i in range(3):
        j = (i + 1) % 3
        k = (i + 2) % 3
        uj = _difference(s1[j], s2[j])
        uk = _difference(s1[k], s2[k])
        vj = _difference(m1[j], m2[j])
        vk = _difference(m1[k], m2[k])
        n = _subtract(_product(uj, vk), _product(uk, vj))
        normal[i] = n[0]
        norm2 = _subtract(norm2, -_product(n, n))
        triple = _subtract(triple, -_product(n, _difference(s2[i], m2[i])))
        if near:
            # Preserve both cross products in (u x r).n near parallelism.
            w = _subtract(_product(uj, _difference(s2[k], m2[k])), _product(uk, _difference(s2[j], m2[j])))
            numerator = _subtract(numerator, -_product(n, w))
    if near:
        b = numerator[0] / wp.length_sq(normal)
    # Carry the square-root residual through division. Rounding either
    # operand first can move an exactly representable distance across cutoff.
    norm = wp.sqrt(norm2[0])
    root = wp.vec2d(norm, D(0.0))
    root[1] = _subtract(norm2, _product(root, root))[0] / (D(2.0) * norm)
    signed = triple[0] / norm
    residual = _subtract(triple, _product(wp.vec2d(signed, D(0.0)), root))
    signed += residual[0] / norm
    axis = normal / norm
    return b, (-axis if signed < D(0.0) else axis), wp.abs(signed)


@wp.func
def _boundary(a: D, b: D, delta: wp.vec3d):
    d = wp.length(delta)
    return a, b, (delta / d if d > D(0.0) else wp.vec3d()), d


@wp.func
def closest_points(s1: wp.vec3d, s2: wp.vec3d, m1: wp.vec3d, m2: wp.vec3d):
    """Return first-node weights, main-to-secondary unit normal and distance."""
    u = s1 - s2
    v = m1 - m2
    r = s2 - m2
    uu = wp.dot(u, u)
    vv = wp.dot(v, v)
    if uu <= D(0.0) or vv <= D(0.0) or not wp.isfinite(uu) or not wp.isfinite(vv):
        # The bounds pass reports this invalid edge.
        return D(0.0), D(0.0), wp.vec3d(), D(0.0)

    b0, ds0 = _endpoint(s2, m1, m2, vv)
    b1, ds1 = _endpoint(s1, m1, m2, vv)
    a0, dm0 = _endpoint(m2, s1, s2, uu)
    a1, dm1 = _endpoint(m1, s1, s2, uu)

    # The Gram determinant uu*vv - (u.v)^2 loses all precision near
    # sqrt(eps). The cross product resolves much smaller angles.
    n = wp.cross(u, v)
    det = wp.dot(n, n)
    tol = D(4.0) * _EPS
    if det > tol * tol * uu * vv:
        free_b = wp.dot(wp.cross(u, r), n) / det
        # Compensate once the angle costs over twelve bits in the solve.
        free_b, axis, d = _line_projection(s1, s2, m1, m2, D(4096.0) * det < uu * vv, free_b)
        # First minimize over b in [0, 1] with a unbounded. If that a
        # violates a bound, the constrained optimum lies on that bound.
        offset = r - wp.clamp(free_b, D(0.0), D(1.0)) * v
        free_a = -wp.dot(offset, u) / uu
        if free_a <= D(0.0):
            return _boundary(D(0.0), b0, ds0)
        if free_a >= D(1.0):
            return _boundary(D(1.0), b1, ds1)
        if free_b <= D(0.0):
            return _boundary(a0, D(0.0), -dm0)
        if free_b >= D(1.0):
            return _boundary(a1, D(1.0), -dm1)
        return free_a, free_b, axis, d

    owner = s2
    a = D(0.0)
    b = b0
    delta = ds0
    if _prefer(ds1, delta, s1, owner):
        a = D(1.0)
        b = b1
        delta = ds1
        owner = s1
    if _prefer(dm0, delta, m2, owner):
        a = a0
        b = D(0.0)
        delta = -dm0
        owner = m2
    if _prefer(dm1, delta, m1, owner):
        a = a1
        b = D(1.0)
        delta = -dm1
    return _boundary(a, b, delta)
