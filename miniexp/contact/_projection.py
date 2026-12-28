# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Closest points and interpolation weights for node-to-segment contact.

OpenCourant engine/source/interfaces/int07/i7for3.F uses the separation
vector and H1..H4 for contact. Here the quad is a single bilinear patch,
so its weights interpolate the actual closest point even on a warped face.
"""

from functools import lru_cache
from typing import Any

import numpy as np
import warp as wp

from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@lru_cache(maxsize=2)
def get_projection(prec: Precision) -> Any:
    """Return slave minus foot, unit normal and N. A zero normal signals failure."""
    WorkV = prec.wp_vec3
    WorkW = wp.vec4d if prec.wp_float == wp.float64 else wp.vec4f
    F, V, W = wp.float64, wp.vec3d, wp.vec4d
    eps = float(np.finfo(np.float64).eps)

    @wp.func
    def face_normal(du: V, dv: V):
        # If the cross product is within roundoff of parallel tangents,
        # the direction of the normal is indeterminate.
        n = wp.cross(du, dv)
        if wp.length(n) <= F(8.0) * F(eps) * wp.length(du) * wp.length(dv):
            return V()
        return wp.normalize(n)

    @wp.func
    def closer(best: V, old: W, w: W, e: V, f: V, h: V, count: int):
        # Compare via the foot increment, not a difference of residuals.
        # Near a corner even the normal component of that difference can
        # round to zero while the projected gradient is still nonzero.
        du = w[1] - old[1]
        dv = w[2] - old[2]
        dx = du * e + dv * f
        if count == 4:
            u = old[1] + old[2]
            v = old[2] + old[3]
            du = (w[1] + w[2]) - u
            dv = (w[2] + w[3]) - v
            dx = du * (e + v * h) + dv * (f + u * h) + (du * dv) * h
        return wp.dot(dx, dx - F(2.0) * best) < F(0.0)

    @wp.func
    def try_edge(p: V, a: V, b: V, i: int, j: int, best: V, weights: W,
                 e: V, f: V, h: V, count: int):
        edge = b - a
        e2 = wp.dot(edge, edge)
        if e2 > F(0.0):
            t = wp.clamp(wp.dot(p - a, edge) / e2, F(0.0), F(1.0))
            w = W()
            w[i] = F(1.0) - t
            w[j] = t
            if closer(best, weights, w, e, f, h, count):
                return (p - a) - t * edge, w
        return best, weights

    @wp.func
    def quad_newton(r: V, e: V, f: V, h: V, u0: F, v0: F):
        # Minimize |delta|^2/2 on [0,1]^2. Only the mixed Hessian entry
        # contains curvature. Drop it if the Newton direction is indefinite.
        u = u0
        v = v0
        delta = r - u * e - v * f - (u * v) * h
        for iteration in range(24):
            du = e + v * h
            dv = f + u * h
            ab = wp.dot(du, dv)
            c = wp.dot(delta, h)
            n = wp.cross(du, dv)
            gram = wp.dot(n, n)
            det = gram + c * (F(2.0) * ab - c)
            if det <= F(0.0):
                det = gram
                c = F(0.0)
            if det <= F(0.0):
                break
            # Factor the Gram cofactors too. Normal-equation numerators
            # subtract nearly equal dot products on skewed elements.
            step_u = (wp.dot(wp.cross(delta, dv), n) + c * wp.dot(dv, delta)) / det
            step_v = (wp.dot(wp.cross(du, delta), n) + c * wp.dot(du, delta)) / det
            # Test the change in squared distance directly. Subtracting two
            # squared distances loses the last Newton corrections at finite gap.
            scale = F(1.0)
            u_prev = u
            v_prev = v
            for backtrack in range(12):
                un = wp.clamp(u + scale * step_u, F(0.0), F(1.0))
                vn = wp.clamp(v + scale * step_v, F(0.0), F(1.0))
                su = un - u
                sv = vn - v
                dx = su * du + sv * dv + (su * sv) * h
                if wp.dot(dx, dx - F(2.0) * delta) <= F(0.0):
                    u = un
                    v = vn
                    delta = r - u * e - v * f - (u * v) * h
                    break
                scale *= F(0.5)
            if wp.max(wp.abs(u - u_prev), wp.abs(v - v_prev)) <= F(2.0) * F(eps):
                break
        return u, v, delta

    @wp.func
    def local_project(r: V, e: V, c: V, d: V, count: int):
        zero = F(0.0)
        one = F(1.0)
        best = r
        w = W(one, zero, zero, zero)
        f = c if count == 3 else d
        h = (c - e) - f
        affine = count == 3 or wp.dot(h, h) == zero
        if affine:
            n = wp.cross(e, f)
            nn = wp.dot(n, n)
            if nn > zero:
                u = wp.dot(wp.cross(r, f), n) / nn
                v = wp.dot(wp.cross(e, r), n) / nn
                if u >= zero and v >= zero:
                    delta = n * (wp.dot(r, n) / nn)
                    if count == 3 and u + v <= one:
                        return delta, face_normal(e, f), W(one - (u + v), u, v, zero)
                    if count == 4 and u <= one and v <= one:
                        w = W((one - u) * (one - v), u * (one - v), u * v, (one - u) * v)
                        return delta, face_normal(e, f), w

        # Boundary extrema are exact line projections, also covering collapsed
        # edges and vertices when the interior Jacobian is singular.
        best, w = try_edge(r, V(), e, 0, 1, best, w, e, f, h, count)
        best, w = try_edge(r, e, c, 1, 2, best, w, e, f, h, count)
        if count == 3:
            best, w = try_edge(r, c, V(), 2, 0, best, w, e, f, h, count)
            return best, face_normal(e, f), w
        best, w = try_edge(r, c, d, 2, 3, best, w, e, f, h, count)
        best, w = try_edge(r, d, V(), 3, 0, best, w, e, f, h, count)
        if affine:
            return best, face_normal(e, f), w

        # A saddle can separate two minima even when the center and all
        # four corners converge to the same one. Include quadrant centers
        # and the intervening grid lines. Coordinates are scaled by the
        # patch extent, so the mixed-term threshold is dimensionless.
        seeds = 1
        if wp.length(h) > F(1.e-12) and wp.dot(wp.cross(e, f), h) != zero:
            seeds = 25
        for seed in range(seeds):
            u0 = F(0.5)
            v0 = F(0.5)
            if seeds > 1:
                u0 = F(seed % 5) * F(0.25)
                v0 = F(seed // 5) * F(0.25)
            u, v, delta = quad_newton(r, e, f, h, u0, v0)
            candidate = W((one - u) * (one - v), u * (one - v), u * v, (one - u) * v)
            if closer(best, w, candidate, e, f, h, count):
                best = delta
                w = candidate
        u = w[1] + w[2]
        v = w[2] + w[3]
        du = e + v * h
        dv = f + u * h
        # Check constrained stationarity even if the search stalled or
        # exhausted its iterations. A boundary foot must have no descent
        # direction into the patch. Coordinates here are dimensionless.
        gu = wp.clamp(u + wp.dot(du, best), zero, one) - u
        gv = wp.clamp(v + wp.dot(dv, best), zero, one) - v
        if wp.max(wp.abs(gu), wp.abs(gv)) > F(64.0) * F(eps) * (one + wp.length(r)):
            return best, V(), w
        return best, face_normal(du, dv), w

    @wp.func
    def project(p: WorkV, a: WorkV, b: WorkV, c: WorkV, d: WorkV, count: int):
        # Shift in double precision before scaling. The infinity norm needs
        # no squared lengths, even when the segment is very large or small.
        r = V(p) - V(a)
        e = V(b) - V(a)
        ac = V(c) - V(a)
        f = V(d) - V(a) if count == 4 else V()
        extent = wp.max(wp.abs(e), wp.max(wp.abs(ac), wp.abs(f)))
        scale = wp.max(extent[0], wp.max(extent[1], extent[2]))
        if scale <= F(0.0) or not wp.isfinite(scale):
            return WorkV(), WorkV(), WorkW()
        delta, normal, weights = local_project(r / scale, e / scale, ac / scale, f / scale, count)
        return WorkV(delta * scale), WorkV(normal), WorkW(weights)

    return project
