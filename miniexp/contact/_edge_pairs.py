# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Eligibility, segment sweep limits and initial geometry checks.

OpenCourant engine/source/interfaces/intsort/i11trivox.F:556-597 and
engine/source/interfaces/int11/i11dst3.F:126-175.
"""

from typing import Any

import warp as wp

from miniexp.contact._edge_cutoff import SINGULAR_RATIO_F32, remaining_gap
from miniexp.contact._edge_geometry import closest_points, normal_valid
from miniexp.contact._status import report_contact_error

wp.set_module_options({"fuse_fp": False, "enable_backward": False})
D = wp.float64


@wp.func
def eligible(s: int, m: int, side: wp.array(dtype=int), conn: wp.array2d(dtype=int)):
    if (side[s] & 1) == 0 or (side[m] & 2) == 0:
        return False
    if side[s] == 3 and side[m] == 3 and s >= m:
        return False
    return (conn[s, 0] != conn[m, 0] and conn[s, 0] != conn[m, 1]
            and conn[s, 1] != conn[m, 0] and conn[s, 1] != conn[m, 1])


@wp.func
def sweep_limit(
    ids: wp.vec4i, x: wp.array(dtype=Any), start: wp.array(dtype=Any), predicted: wp.array(dtype=Any),
    wall: wp.array(dtype=wp.vec2d), horizon: D, d: D, g: D, axis: wp.vec3d, eps: D,
    dt_min: wp.array(dtype=Any), status: wp.array(dtype=int),
):
    # The speed of every moving pair of material points is bounded by
    # the maximum of four endpoint pairs at the two kick extremes.
    speed = D(0.0)
    shift = D(0.0)
    extent = wp.vec3d()
    for i in range(2):
        for j in range(2, 4):
            u = ids[i]
            v = ids[j]
            extent = wp.max(extent, wp.max(wp.abs(wp.vec3d(x[u])), wp.abs(wp.vec3d(x[v]))))
            relative = wp.max(wp.length(wp.vec3d(start[u]) - wp.vec3d(start[v])),
                              wp.length(wp.vec3d(predicted[u]) - wp.vec3d(predicted[v])))
            if wall.shape[0] > 0:
                extra = wall[u] + wall[v]
                shift = wp.max(shift, extra[0])
                relative += extra[1]
            speed = wp.max(speed, relative)
    travel = shift + horizon * speed
    if not wp.isfinite(travel):
        report_contact_error(status, 7)
        return False
    if travel == D(0.0) or d > g + travel:
        return False
    budget = D(0.5) * d
    if shift >= budget or budget <= eps * (g + wp.dot(extent, wp.abs(axis))):
        report_contact_error(status, 7)
        return False
    if travel > budget:
        dt = type(dt_min[0])((budget - shift) / speed)
        if not wp.isfinite(dt) or dt <= type(dt_min[0])(0.0):
            report_contact_error(status, 7)
            return False
        wp.atomic_min(dt_min, 0, dt)
    return d >= g


@wp.kernel(enable_backward=False)
def check_packing(
    bvh: wp.uint64, lower: wp.array(dtype=wp.vec3f), upper: wp.array(dtype=wp.vec3f),
    conn: wp.array2d(dtype=int), side: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3f), exact: wp.array(dtype=wp.vec3d),
    gap: wp.array(dtype=wp.float32), original_gap: wp.array(dtype=D),
    status: wp.array(dtype=int),
):
    s = wp.tid()
    query = wp.bvh_query_aabb(bvh, lower[s], upper[s])
    m = int(0)
    while wp.bvh_query_next(query, m):
        if not eligible(s, m, side, conn):
            continue
        i = conn[s, 0]
        j = conn[s, 1]
        k = conn[m, 0]
        l = conn[m, 1]
        a, b, axis, d = closest_points(wp.vec3d(x[i]), wp.vec3d(x[j]), wp.vec3d(x[k]), wp.vec3d(x[l]))
        ra, rb, ref, r = closest_points(exact[i], exact[j], exact[k], exact[l])
        g = D(gap[s]) + D(gap[m])
        rg = original_gap[s] + original_gap[m]
        if d >= g and r >= rg:
            continue
        # Apply the target precision's cutoff to both representations.
        _, _, packed_live = remaining_gap(g, d, SINGULAR_RATIO_F32)
        _, _, exact_live = remaining_gap(rg, r, SINGULAR_RATIO_F32)
        valid = normal_valid(wp.vec3d(x[i]), wp.vec3d(x[j]), wp.vec3d(x[k]), wp.vec3d(x[l]), d)
        original_valid = normal_valid(exact[i], exact[j], exact[k], exact[l], r)
        if ((r < rg) != (d < g) or packed_live != exact_live or valid != original_valid
                or wp.abs(d - r) > D(1.e-4) * r
                or wp.abs((g - d) - (rg - r)) > D(1.e-4) * (rg - r)
                or (valid and wp.length(ref - axis) > D(1.e-4))
                or wp.max(wp.abs(a - ra), wp.abs(b - rb)) > D(1.e-4)):
            report_contact_error(status, 8)
            return
