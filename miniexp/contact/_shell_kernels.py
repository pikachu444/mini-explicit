# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""One penalty response per shell material domain.

OpenCourant engine/source/interfaces/int25/i25for3e.F:272-295 and
i25asse.F:378-413,451-491. Use the same constant stiffness for the
whole domain and scatter each endpoint exactly once.
"""

from functools import lru_cache
from typing import Any

import numpy as np
import warp as wp

from miniexp.contact._penalty_kernels import _nodes
from miniexp.contact._shell_partition import Domain, coefficients, zone_share
from miniexp.contact._shell_projection import Foot, classify, eligible
from miniexp.contact._shell_separation import separation
from miniexp.contact._status import STATUS_CONTACT_EDGE, contact_status, free_orphan, report_contact_error
from miniexp.contact._symmetric_kernels import _BATCH_SIZE, _candidate_batch, _scatter
from miniexp.model.edge_contact import EDGE_HISTORY_SLOTS
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})
D = wp.float64


@wp.func
def _shell_response(
    ma: D, mb: D, k: D, penetration: D, rate: D, velocity: wp.vec3d, foot: Foot,
    vis: D, mu: D, dt_old: D, sweep: bool, share: D,
):
    # Same full-spring damping and stability as _pair_response. Return the
    # scalar load since the nodal gradients need not be parallel at a tie.
    mr = D(0.0)
    if ma > D(0.0) and mb > D(0.0):
        mr = wp.min(ma, mb) / (D(1.0) + wp.min(ma, mb) / wp.max(ma, mb))
    damping = wp.sqrt(k) * wp.sqrt(mr) * wp.sqrt(D(2.0))
    cn = vis * damping
    ct = damping if mu > D(0.0) else D(0.0)
    stability = k
    if dt_old > D(0.0):
        stability = wp.max(k + cn / dt_old, ct / dt_old)
    fn_raw = D(0.0)
    ft = wp.vec3d()
    if not sweep:
        fn_raw = wp.max(D(0.0), k * penetration - cn * rate)
        if mu > D(0.0):
            slip = velocity - wp.dot(velocity, foot.unit_axis) * foot.unit_axis
            speed = wp.length(slip)
            if speed > D(0.0):
                fn_norm = fn_raw * wp.length(foot.avg_axis)
                ft = -share * wp.min(ct, mu * fn_norm / speed) * slip
    return share * fn_raw, ft, share * stability, share * wp.vec2d(k, wp.max(cn, ct))


@wp.func
def _entering(
    a: int, b: int, conn: wp.array2d(dtype=int), x: wp.array(dtype=Any),
    start: wp.array(dtype=Any), predicted: wp.array(dtype=Any), wall: wp.array(dtype=wp.vec2d),
    horizon: D, bound: D, axis: wp.vec3d, gap: D, eps: D, dt: wp.array(dtype=Any), status: wp.array(dtype=int),
):
    # The closest feature can change during the drift. Bound every
    # convex combination by all corner pairs, not just today's support.
    speed = D(0.0)
    shift = D(0.0)
    extent = wp.vec3d()
    for i in range(4):
        u = conn[a, i]
        if u < 0:
            continue
        for j in range(4):
            v = conn[b, j]
            if v < 0:
                continue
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
    if travel == D(0.0) or bound > gap + travel:
        return False
    budget = D(0.5) * bound
    if shift >= budget or budget <= eps * (gap + wp.dot(extent, wp.abs(axis))):
        report_contact_error(status, 7)
        return False
    if travel > budget:
        step = type(dt[0])((budget - shift) / speed)
        if not wp.isfinite(step) or step <= type(dt[0])(0.0):
            report_contact_error(status, 7)
            return False
        wp.atomic_min(dt, 0, step)
    return True


@wp.func
def _record(
    key: wp.vec2i, ft: wp.vec3d, self_contact: bool, partner: wp.array2d(dtype=int),
    traction: wp.array2d(dtype=wp.vec3d), degree: wp.array(dtype=int), status: wp.array(dtype=int),
):
    # One free edge has precisely one live facet owner. Multiple pairs
    # can use a row, so reserve before writing, including in self-contact.
    a = key[0]
    b = key[1]
    sign = D(1.0)
    if self_contact and a > b:
        a = key[1]
        b = key[0]
        sign = D(-1.0)
    # Capacity applies to both endpoints even for directed contact.
    # Only the canonical row carries traction.
    slot = wp.atomic_add(degree, a, 1)
    if wp.atomic_add(degree, b, 1) >= EDGE_HISTORY_SLOTS:
        report_contact_error(status, 5)
    if slot >= EDGE_HISTORY_SLOTS:
        report_contact_error(status, 5)
        return
    partner[a, slot] = b
    traction[a, slot] = sign * ft


@lru_cache(maxsize=2)
def shell_kernel(prec: Precision):
    F, V = prec.wp_float, prec.wp_vec3
    eps = float(np.finfo(prec.np_float).eps)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def pairs(
        s: Domain, half: wp.array(dtype=F), stiffness: wp.array(dtype=F),
        vis: D, mu: D, dt_old: D,
        x: wp.array(dtype=V), v: wp.array(dtype=V), mass: wp.array(dtype=D),
        mask: wp.array(dtype=int), status: wp.array(dtype=int),
        normal: wp.array(dtype=wp.vec3d), friction: wp.array(dtype=wp.vec3d), nodal_k: wp.array(dtype=D),
        dt_min: wp.array(dtype=F), interval: wp.array(dtype=F), nodal_kc: wp.array(dtype=wp.vec2d),
        start: wp.array(dtype=V), predicted: wp.array(dtype=V), phases: int,
        prior_n: wp.array(dtype=wp.vec3d), prior_t: wp.array(dtype=wp.vec3d), sweep: bool,
        wall: wp.array(dtype=wp.vec2d), potential: wp.array(dtype=D), minimum: wp.array(dtype=D),
        partner: wp.array2d(dtype=int), traction: wp.array2d(dtype=wp.vec3d), degree: wp.array(dtype=int),
    ):
        a = wp.tid() + s.split
        if s.active[a] == 0 or status[2] != 0:
            return
        conn = s.conn
        skip = int(0)
        batch, size = _candidate_batch(s.bvh, s.lower[a], s.upper[a], skip)
        slot = int(0)
        while slot < size:
            b = batch[slot]
            slot += 1
            if slot == _BATCH_SIZE:
                skip += _BATCH_SIZE
                batch, size = _candidate_batch(s.bvh, s.lower[a], s.upper[a], skip)
                slot = 0
            if s.active[b] == 0 or not eligible(a, b, s.split, conn):
                continue
            foot = classify(x, a, b, conn, s.edges, s.free, status)
            gap, k = coefficients(s, a, b, half, stiffness)
            # Independently certify disjoint fan interiors and all welded
            # ridges, including seams that cannot own Iedge=1 traction.
            first = _nodes(conn, a)
            second = _nodes(conn, b)
            bound, axis = separation(x, first, second, foot.unit_axis, foot.distance)
            if bound <= D(0.0) or not wp.isfinite(foot.a) or not wp.isfinite(foot.b):
                report_contact_error(status, STATUS_CONTACT_EDGE)
                continue
            p = gap - foot.distance
            share = D(1.0)
            if sweep:
                if not _entering(a, b, conn, x, start, predicted, wall, D(interval[0]),
                                 bound, axis, gap, D(eps), dt_min, status) or p > D(0.0):
                    continue
            else:
                wp.atomic_min(minimum, 0, foot.distance)
                if p <= D(0.0):
                    continue
                share = zone_share(s, a, b, foot, x, half, stiffness, wp.vec3f(0.0), status)
                if share == D(0.0):
                    continue
            ma = D(0.0)
            mb = D(0.0)
            velocity = wp.vec3d()
            # The dashpot must be conjugate to the scattered normal force.
            # At a crease, different nodes can have different force directions.
            # Subtract one common velocity before both contractions.
            rate = D(0.0)
            ref = wp.vec3d(v[conn[b, 0]])
            for i in range(4):
                na = conn[a, i]
                nb = conn[b, i]
                if na >= 0:
                    ma += foot.a[i] * mass[na]
                    va = wp.vec3d(v[na]) - ref
                    rate += wp.dot(foot.ga[i], va)
                    velocity += foot.a[i] * va
                    # A support-plane bound can include a closed ridge.
                    # Only the force pass assigns an actual load to a node.
                    if not sweep and foot.a[i] > D(0.0) and free_orphan(mass[na], mask[na]):
                        report_contact_error(status, 6)
                if nb >= 0:
                    mb += foot.b[i] * mass[nb]
                    vb = wp.vec3d(v[nb]) - ref
                    rate -= wp.dot(foot.gb[i], vb)
                    velocity -= foot.b[i] * vb
                    if not sweep and foot.b[i] > D(0.0) and free_orphan(mass[nb], mask[nb]):
                        report_contact_error(status, 6)
            load, ft, stability, kc = _shell_response(
                ma, mb, k, p, rate, velocity, foot, vis, mu, dt_old, sweep, share)
            if not sweep and mu > D(0.0) and foot.edge_mask != 0 and phases != 1:
                bits = foot.edge_mask
                count = int(0)
                while bits != 0:
                    bits = bits & (bits - 1)
                    count += 1
                portion = ft / D(count)
                index = int(0)
                bits = foot.edge_mask
                while bits != 0:
                    if (bits & 1) != 0:
                        key = wp.vec2i(s.edges[a, index // 4], s.edges[b, index % 4])
                        _record(key, portion, s.split == 0, partner, traction, degree, status)
                    bits = bits >> 1
                    index += 1
            if (k <= D(0.0) or not wp.isfinite(kc) or not wp.isfinite(stability)
                    or not wp.isfinite(F(load)) or not wp.isfinite(V(ft))
                    or not wp.isfinite(rate) or not wp.isfinite(velocity)):
                report_contact_error(status, 7)
                continue
            if contact_status(status) >= 5:
                continue
            if not sweep:
                energy = D(0.5) * share * k * p * p
                previous = wp.atomic_add(potential, 0, energy)
                if not wp.isfinite(previous + energy):
                    report_contact_error(status, 7)
                    continue
            # Each gradient already contains its witness weights. Apply the
            # mean weights only to tangential traction and stability.
            for i in range(4):
                if conn[a, i] >= 0:
                    wa = foot.a[i]
                    _scatter(conn[a, i], D(1.0), load * foot.ga[i], wa * ft, wa * stability, wa * kc, normal, friction,
                             nodal_k, nodal_kc, phases, prior_n, prior_t, sweep)
                if conn[b, i] >= 0:
                    wb = foot.b[i]
                    _scatter(conn[b, i], D(-1.0), load * foot.gb[i], wb * ft, wb * stability, wb * kc, normal, friction,
                             nodal_k, nodal_kc, phases, prior_n, prior_t, sweep)

    return pairs
