# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Material quadrature for TYPE25 on each pair of initial welded sheets.

The local linear energy follows OpenCourant engine/source/interfaces/int25/
i25for3e.F:290-295. The envelope over the opposing sheet is specific to mini.
"""

from typing import Any

import warp as wp

from miniexp.contact._penalty_kernels import _nodes
from miniexp.contact._shell_projection import Foot, classify, eligible
from miniexp.contact._shell_separation import separation
from miniexp.contact._status import report_contact_error
from miniexp.contact._symmetric_kernels import _BATCH_SIZE, _candidate_batch, _pair_stiffness

wp.set_module_options({"fuse_fp": False, "enable_backward": False})
D = wp.float64


@wp.struct
class Domain:
    bvh: wp.uint64
    lower: wp.array(dtype=wp.vec3f)
    upper: wp.array(dtype=wp.vec3f)
    conn: wp.array2d(dtype=int)
    edges: wp.array2d(dtype=int)
    free: wp.array(dtype=int)
    active: wp.array(dtype=int)
    labels: wp.array(dtype=int)
    sizes: wp.array(dtype=int)
    split: int
    scale: D
    cap_a: D
    cap_b: D
    mode: int
    kmin: D
    kmax: D
    fixed: D


@wp.func
def coefficients(s: Domain, a: int, b: int, half: wp.array(dtype=Any), stiffness: wp.array(dtype=Any)):
    ha = D(half[a]) * s.scale
    hb = D(half[b]) * s.scale
    gap = wp.min(ha, s.cap_a) + wp.min(hb, s.cap_b)
    ka = D(stiffness[a])
    kb = D(stiffness[b])
    if s.split == 0:
        other = wp.min(hb, s.cap_a) + wp.min(ha, s.cap_b)
        gap = D(0.5) * gap + D(0.5) * other
        if s.mode < 2:
            kb = D(0.5) * ka + D(0.5) * kb
    return gap, _pair_stiffness(kb, ka, s.mode, s.kmin, s.kmax, s.fixed)


@wp.func
def zone_share(
    s: Domain, a: int, b: int, foot: Foot, x: wp.array(dtype=Any),
    half: wp.array(dtype=Any), stiffness: wp.array(dtype=Any), pad: wp.vec3f, status: wp.array(dtype=int),
):
    # One material cell per facet on the coarser sheet. Equal counts
    # use half of each directed integral. Keep the initial quadrature
    # after erosion. Only live facets can contribute to its envelope.
    na = s.sizes[s.labels[a]]
    nb = s.sizes[s.labels[b]]
    if na == 1 and nb == 1:
        return D(1.0)
    share = D(0.0)
    for side in range(2):
        if (side == 0 and na > nb) or (side == 1 and nb > na):
            continue
        source = a if side == 0 else b
        target = b if side == 0 else a
        # Near-equality is not transitive. All targets must count ties
        # against the same maximum, including on a three-facet seam.
        max_sqrt_e = D(0.0)
        copies = int(0)
        included = bool(False)
        phase = int(0)
        while phase < 2:
            # Each query finishes before the next one uses Warp's BVH stack.
            query = wp.bvh_query_aabb(s.bvh, s.lower[source] - pad, s.upper[source] + pad)
            t = int(0)
            while wp.bvh_query_next(query, t):
                if s.active[t] == 0 or s.labels[t] != s.labels[target]:
                    continue
                left = source if side == 0 else t
                right = t if side == 0 else source
                if s.split == 0:
                    left = wp.max(source, t)
                    right = wp.min(source, t)
                if not eligible(left, right, s.split, s.conn):
                    continue
                trial = foot
                if t != target:
                    trial = classify(x, left, right, s.conn, s.edges, s.free, status)
                gap, k = coefficients(s, left, right, half, stiffness)
                p = gap - trial.distance
                if p <= D(0.0):
                    continue
                # sqrt(2 U) is linear in penetration. Each facet supplies
                # its own length uncertainty, even at a non-smooth maximum.
                root_k = wp.sqrt(k)
                candidate = root_k * p
                if phase == 0:
                    max_sqrt_e = wp.max(max_sqrt_e, candidate)
                elif max_sqrt_e - candidate <= root_k * trial.tolerance:
                    copies += 1
                    if t == target:
                        included = True
            phase += 1
        if included:
            share += D(1.0) / D(copies)
    return D(0.5) * share if na == nb else share


@wp.kernel(enable_backward=False)
def check_packing(
    s: Domain, half: wp.array(dtype=wp.float32), stiffness: wp.array(dtype=wp.float32),
    packed: wp.array(dtype=wp.vec3f), exact: wp.array(dtype=wp.vec3d),
    original: wp.array(dtype=D), raw: wp.array(dtype=D), history: bool,
    pad: wp.vec3f, status: wp.array(dtype=int),
):
    a = wp.tid() + s.split
    lo = s.lower[a] - pad
    hi = s.upper[a] + pad
    skip = int(0)
    batch, size = _candidate_batch(s.bvh, lo, hi, skip)
    slot = int(0)
    while slot < size:
        b = batch[slot]
        slot += 1
        if slot == _BATCH_SIZE:
            skip += _BATCH_SIZE
            batch, size = _candidate_batch(s.bvh, lo, hi, skip)
            slot = 0
        if not eligible(a, b, s.split, s.conn):
            continue
        f = classify(packed, a, b, s.conn, s.edges, s.free, status)
        r = classify(exact, a, b, s.conn, s.edges, s.free, status)
        # Even an inactive welded ridge must keep its intersection state.
        # If both are unresolved the runtime reports STATUS_CONTACT_EDGE,
        # including for stationary and final evaluations.
        first = _nodes(s.conn, a)
        second = _nodes(s.conn, b)
        bound, axis = separation(packed, first, second, f.unit_axis, f.distance)
        prior, original_axis = separation(exact, first, second, r.unit_axis, r.distance)
        if bound <= D(0.0) or prior <= D(0.0):
            if (bound > D(0.0)) != (prior > D(0.0)):
                report_contact_error(status, 8)
            continue
        # Both states can be disjoint and unloaded even when rounding
        # has moved a patch completely through its opposing sheet.
        if wp.dot(axis, original_axis) <= D(0.0):
            report_contact_error(status, 8)
            continue
        gap, k = coefficients(s, a, b, half, stiffness)
        reference, kr = coefficients(s, a, b, original, raw)
        p = gap - f.distance
        q = reference - r.distance
        if p <= D(0.0) and q <= D(0.0):
            continue
        if (p > D(0.0)) != (q > D(0.0)):
            report_contact_error(status, 8)
            continue
        share = zone_share(s, a, b, f, packed, half, stiffness, wp.vec3f(0.0), status)
        before = zone_share(s, a, b, r, exact, original, raw, pad, status)
        if share == D(0.0) and before == D(0.0):
            continue
        # Matching the entire local mask (including the empty set)
        # preserves both endpoint degrees and the four-slot overflow test.
        if (share != before or (history and f.edge_mask != r.edge_mask)
                or wp.abs(p - q) > D(1.e-4) * q or wp.abs(k - kr) > D(1.e-4) * kr
                or wp.length(f.unit_axis - r.unit_axis) > D(1.e-4)
                or wp.length(f.avg_axis - r.avg_axis) > D(1.e-4)
                or wp.length(f.a - r.a) > D(1.e-4) or wp.length(f.b - r.b) > D(1.e-4)):
            report_contact_error(status, 8)
        # Mean weights and resultant alone cannot detect a redistribution
        # of different directions among the same nodes.
        for i in range(4):
            if (wp.length(f.ga[i] - r.ga[i]) > D(1.e-4)
                    or wp.length(f.gb[i] - r.gb[i]) > D(1.e-4)):
                report_contact_error(status, 8)
