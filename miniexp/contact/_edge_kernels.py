# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device-resident edge pair forces, instantaneous storage and stability.

OpenCourant engine/source/interfaces/int11/i11cor3.F:116-138,
int11/i11for3.F:145-436,897-980,1334-1348,1367-1523 and int11/i11ass3.F.
"""

from functools import lru_cache

import numpy as np
import warp as wp

from miniexp.contact._edge_cutoff import SINGULAR_RATIO_F32, SINGULAR_RATIO_F64, remaining_gap
from miniexp.contact._edge_geometry import closest_points, normal_valid
from miniexp.contact._edge_pairs import eligible, sweep_limit
from miniexp.contact._edge_state import mark_cutoff
from miniexp.contact._status import STATUS_CONTACT_EDGE, contact_status, free_orphan, report_contact_error
from miniexp.contact._symmetric_kernels import _scatter
from miniexp.model.edge_contact import EDGE_HISTORY_SLOTS, EMPTY_EDGE_HISTORY
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})
D = wp.float64


@wp.func
def _storage(k: D, radius: D, p: D, factor: D):
    # -y-log(1-y) loses all significant digits on first touch. Use its
    # positive Taylor series where the first omitted term is below roundoff.
    y = p / radius
    value = D(1.0) / factor
    term = value - D(1.0) - wp.log(value)
    if y < D(1.e-3):
        term = y * y * (D(0.5) + y * (D(1.0) / D(3.0) + y * (D(0.25)
               + y * (D(0.2) + y / D(6.0)))))
    return D(0.5) * k * radius * radius * term


@lru_cache(maxsize=4)
def get_edge_kernel(prec: Precision, incremental: bool):
    F, V = prec.wp_float, prec.wp_vec3
    HistoryKeys = wp.types.vector(length=EDGE_HISTORY_SLOTS, dtype=wp.int32)
    History = wp.types.matrix(shape=(EDGE_HISTORY_SLOTS, 3), dtype=F)
    epsilon = float(np.finfo(prec.np_float).eps)
    threshold = SINGULAR_RATIO_F32 if F == wp.float32 else SINGULAR_RATIO_F64

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def pairs(
        bvh: wp.uint64, lower: wp.array(dtype=wp.vec3f), upper: wp.array(dtype=wp.vec3f),
        conn: wp.array2d(dtype=int), side: wp.array(dtype=int), active: wp.array(dtype=int),
        gap: wp.array(dtype=F), stiffness: wp.array(dtype=F),
        x: wp.array(dtype=V), v: wp.array(dtype=V), mass: wp.array(dtype=D),
        bc_mask: wp.array(dtype=int), status: wp.array(dtype=int),
        dt_old: D, dt12: D, vis_n: D, vis_t: D, mu: D, kmin: D, kmax: D, dt_floor: D, cfl: D,
        history_ids: wp.array2d(dtype=int), history_force: wp.array2d(dtype=V),
        normal: wp.array(dtype=wp.vec3d), friction: wp.array(dtype=wp.vec3d), nodal_k: wp.array(dtype=D),
        dt_min: wp.array(dtype=F), interval: wp.array(dtype=F), nodal_kc: wp.array(dtype=wp.vec2d),
        start: wp.array(dtype=V), predicted: wp.array(dtype=V), phases: int,
        prior_n: wp.array(dtype=wp.vec3d), prior_t: wp.array(dtype=wp.vec3d), sweep: bool,
        wall: wp.array(dtype=wp.vec2d), probe: bool, cutoff: wp.array(dtype=int),
        potential: wp.array(dtype=D), minimum: wp.array(dtype=D), expires: bool,
    ):
        row = wp.tid()
        # Other interfaces may have reported a lower-priority contact error.
        code = contact_status(status)
        if status[2] != 0 or (code > 0 and code < 5):
            return
        used = int(0)
        old = HistoryKeys(EMPTY_EDGE_HISTORY)
        traction = History()
        if wp.static(incremental):
            if not sweep and not probe:
                # Snapshot only this row. Rebuilding it from live pairs clears
                # both a deleted edge and its references on surviving rows.
                for slot in range(EDGE_HISTORY_SLOTS):
                    old[slot] = history_ids[row, slot]
                    traction[slot] = history_force[row, slot]
                    history_ids[row, slot] = EMPTY_EDGE_HISTORY
                    history_force[row, slot] = V()
        if active[row] == 0 or (side[row] & 1) == 0:
            return
        query = wp.bvh_query_aabb(bvh, lower[row], upper[row])
        candidate = int(0)
        while wp.bvh_query_next(query, candidate):
            s = row
            m = candidate
            mirror = bool(False)
            if wp.static(incremental):
                # Each thread writes only its own history row. Revisit the
                # canonical geometry for the other row without scattering.
                if not sweep and not probe and side[row] == 3 and side[candidate] == 3 and row > candidate:
                    s = candidate
                    m = row
                    mirror = True
            if active[candidate] == 0 or not eligible(s, m, side, conn):
                continue
            ids = wp.vec4i(conn[s, 0], conn[s, 1], conn[m, 0], conn[m, 1])
            s1 = wp.vec3d(x[ids[0]])
            s2 = wp.vec3d(x[ids[1]])
            m1 = wp.vec3d(x[ids[2]])
            m2 = wp.vec3d(x[ids[3]])
            a, b, axis, d = closest_points(s1, s2, m1, m2)
            if not normal_valid(s1, s2, m1, m2, d):
                report_contact_error(status, STATUS_CONTACT_EDGE)
                continue
            g = D(gap[s]) + D(gap[m])
            if not sweep and not probe and not mirror:
                wp.atomic_min(minimum, 0, d)
            if sweep:
                if not sweep_limit(ids, x, start, predicted, wall, D(interval[0]), d, g, axis,
                                   D(epsilon), dt_min, status):
                    continue
            elif d >= g:
                continue
            p = wp.max(D(0.0), g - d)
            radius, remaining, resolved = remaining_gap(g, d, threshold)
            if not resolved:
                if probe:
                    mark_cutoff(s, m, side, cutoff)
                continue
            if probe and dt_floor == D(0.0):
                continue
            fac = radius / remaining
            ks = D(stiffness[s])
            km = D(stiffness[m])
            # Harmonic combination without an overflowing product.
            small = wp.min(ks, km)
            large = wp.max(ks, km)
            pair = small / (D(1.0) + small / large)
            pair = wp.clamp(pair, kmin, kmax)
            h = wp.vec4d(a, D(1.0) - a, b, D(1.0) - b)
            ms = h[0] * mass[ids[0]] + h[1] * mass[ids[1]]
            mm = h[2] * mass[ids[2]] + h[3] * mass[ids[3]]
            v_ref = wp.vec3d(v[ids[3]])
            velocity = (h[0] * (wp.vec3d(v[ids[0]]) - v_ref)
                        + h[1] * (wp.vec3d(v[ids[1]]) - v_ref)
                        - h[2] * (wp.vec3d(v[ids[2]]) - v_ref))
            vn = wp.dot(velocity, axis)
            secant = D(0.5) * pair * fac
            tangent = secant * fac
            inertia = wp.min(ms, mm)
            visc = wp.sqrt(D(2.0) * inertia) * wp.sqrt(secant)
            if vn < D(0.0) and vis_n > D(0.0):
                visc *= wp.sqrt(fac)
            cn = vis_n * visc
            ct = vis_t * visc
            if vis_n > D(0.0):
                cn += D(0.32) * inertia * wp.max(D(0.0), -vn) / remaining
            stability = tangent
            if dt_old > D(0.0):
                stability = wp.max(tangent + cn / dt_old, ct / dt_old)
            if not wp.isfinite(stability) or stability <= D(0.0) or not wp.isfinite(velocity):
                report_contact_error(status, 7)
                continue
            distance_dt = D(0.0)
            if vn < D(0.0):
                distance_dt = D(0.5) * remaining / (-vn)
            if probe:
                if ((vn < D(0.0) and distance_dt <= dt_floor)
                        or (inertia > D(0.0) and cfl * wp.sqrt(inertia / stability) <= dt_floor)):
                    mark_cutoff(s, m, side, cutoff)
                continue
            if not mirror and vn < D(0.0) and not sweep and wp.isfinite(F(distance_dt)):
                if F(distance_dt) <= F(0.0):
                    report_contact_error(status, 7)
                    continue
                wp.atomic_min(dt_min, 0, F(distance_dt))
            force = wp.vec3d()
            ft = wp.vec3d()
            if not sweep:
                # A prior overflow can suppress the nodal stiffness scatter.
                # Only endpoints carrying positive weight support this pair.
                if not mirror:
                    for j in range(4):
                        if h[j] > D(0.0) and free_orphan(mass[ids[j]], bc_mask[ids[j]]):
                            report_contact_error(status, 6)
                fn = wp.max(D(0.0), secant * p - cn * vn)
                force = fn * axis
                if wp.static(incremental):
                    for slot in range(EDGE_HISTORY_SLOTS):
                        if old[slot] == candidate:
                            ft = wp.vec3d(traction[slot])
                            if mirror:
                                ft = -ft
                    ft -= (stability * dt12) * velocity
                    ft -= wp.dot(ft, axis) * axis
                else:
                    ft = -ct * (velocity - vn * axis)
                trial = wp.length(ft)
                if trial > mu * fn:
                    ft *= mu * fn / trial
                if (not wp.isfinite(V(force)) or not wp.isfinite(V(ft)) or not wp.isfinite(trial)
                        or (fn > D(0.0) and V(force) == V()) or (not (ft == wp.vec3d()) and V(ft) == V())):
                    report_contact_error(status, 7)
                    continue
                if wp.static(incremental):
                    if used == EDGE_HISTORY_SLOTS:
                        report_contact_error(status, 5)
                        continue
                    if not expires:
                        history_ids[row, used] = candidate
                        history_force[row, used] = V(-ft) if mirror else V(ft)
                    used += 1
                    if mirror:
                        continue
                if contact_status(status) != 0:
                    continue
                energy = _storage(pair, radius, p, fac)
                before = wp.atomic_add(potential, 0, energy)
                if not wp.isfinite(before + energy):
                    report_contact_error(status, 7)
                    continue
            # The native nodal stability estimate doubles STIF before
            # weighting. The physical force receives no such multiplier.
            if contact_status(status) != 0:
                continue
            kc = wp.vec2d(D(2.0) * tangent, wp.max(cn, ct))
            for j in range(4):
                weight = h[j] if j < 2 else -h[j]
                _scatter(ids[j], weight, force, ft, D(2.0) * stability, kc, normal, friction,
                         nodal_k, nodal_kc, phases, prior_n, prior_t, sweep)

    return pairs
