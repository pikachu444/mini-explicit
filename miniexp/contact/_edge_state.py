# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""TYPE11 edge liveness and finite swept boxes.

OpenCourant engine/source/interfaces/interf/check_edge_state.F:105-221
and engine/source/interfaces/int11/i11for3.F:235-291.
"""

from typing import Any

import warp as wp

from miniexp.contact._edge_geometry import edge_valid
from miniexp.contact._status import STATUS_CONTACT_EDGE, report_contact_error

wp.set_module_options({"fuse_fp": False, "enable_backward": False})
D = wp.float64


@wp.kernel(enable_backward=False)
def refresh_edges(
    offsets: wp.array(dtype=wp.int64), parents: wp.array(dtype=int), owners: wp.array(dtype=int),
    active: wp.array(dtype=int),
):
    e = wp.tid()
    j = offsets[e]
    while j < offsets[e + 1]:
        if owners[parents[j]] == 0:
            active[e] = 0  # Never reactivate a singular or previously eroded edge.
            return
        j += wp.int64(1)


@wp.func
def mark_cutoff(s: int, m: int, side: wp.array(dtype=int), cutoff: wp.array(dtype=int)):
    # The probe sees a frozen active set. For self-contact neither endpoint
    # of the unordered pair should survive just because its ID is larger.
    wp.atomic_max(cutoff, s, 1)
    if side[s] == 3 and side[m] == 3:
        wp.atomic_max(cutoff, m, 1)


@wp.kernel(enable_backward=False)
def commit_cutoff(cutoff: wp.array(dtype=int), active: wp.array(dtype=int), removed: wp.array(dtype=int)):
    e = wp.tid()
    if cutoff[e] != 0:
        active[e] = 0
        cutoff[e] = 0
        wp.atomic_add(removed, 0, 1)
        wp.atomic_min(removed, 1, e)


@wp.kernel(enable_backward=False)
def edge_bounds(
    conn: wp.array2d(dtype=int), active: wp.array(dtype=int),
    gap: wp.array(dtype=Any), x: wp.array(dtype=Any), start: wp.array(dtype=Any),
    predicted: wp.array(dtype=Any), horizon: wp.array(dtype=Any), wall: wp.array(dtype=wp.vec2d),
    lower: wp.array(dtype=wp.vec3f), upper: wp.array(dtype=wp.vec3f), status: wp.array(dtype=int),
    packing_pad: wp.vec3d,
):
    e = wp.tid()
    lower[e] = wp.vec3f()
    upper[e] = wp.vec3f()
    if active[e] == 0 or status[2] != 0:
        return
    if not edge_valid(wp.vec3d(x[conn[e, 0]]), wp.vec3d(x[conn[e, 1]])):
        report_contact_error(status, STATUS_CONTACT_EDGE)
        return
    ref = conn[0, 0]
    dt = D(horizon[0])
    lo = wp.vec3d(x[conn[e, 0]]) - wp.vec3d(x[ref])
    hi = lo
    for i in range(2):
        n = conn[e, i]
        pos = wp.vec3d(x[n]) - wp.vec3d(x[ref])
        drift = dt * (wp.vec3d(start[n]) - wp.vec3d(start[ref]))
        kick = dt * (wp.vec3d(predicted[n]) - wp.vec3d(predicted[ref]))
        radius = D(gap[e])
        if wall.shape[0] > 0 and dt > D(0.0):
            radius += wall[n][0] + dt * wall[n][1]
        pad = wp.vec3d(radius) + packing_pad
        # Include narrowing to f32 in the moving reference frame.
        pad += D(9.5367431640625e-7) * (wp.abs(pos) + wp.abs(drift) + wp.abs(kick) + pad)
        if not wp.isfinite(pad):
            report_contact_error(status, 9)
            return
        lo = wp.min(lo, pos + wp.min(wp.vec3d(), wp.min(drift, kick)) - pad)
        hi = wp.max(hi, pos + wp.max(wp.vec3d(), wp.max(drift, kick)) + pad)
    if not wp.isfinite(wp.vec3f(lo)) or not wp.isfinite(wp.vec3f(hi)):
        report_contact_error(status, 9)
        return
    lower[e] = wp.vec3f(lo)
    upper[e] = wp.vec3f(hi)
