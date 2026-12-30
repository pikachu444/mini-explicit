# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derived from OpenCourant engine/source/interfaces/int07/i7for3.F,
# i7cor3.F and i7ass3.F. Original OpenRadioss / OpenCourant work copyright
# Altair Engineering Inc., Siemens (2026), and OpenCourant contributors.

"""Current and swept node-to-segment penalty forces, friction and stability limits."""

from functools import lru_cache
from typing import Any

import numpy as np
import warp as wp

from miniexp.contact._projection import get_projection, packing_tilt, projection_error
from miniexp.contact._status import contact_status, report_contact_error
from miniexp.contact._surface_kernels import FLOAT32_CUTOFF, clear_friction_slot, incident
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def _nodes(conn: wp.array2d(dtype=wp.int32), s: int):
    return wp.vec4i(conn[s, 0], conn[s, 1], conn[s, 2], conn[s, 3])


@wp.func
def _contains(nodes: wp.vec4i, n: int):
    return n == nodes[0] or n == nodes[1] or n == nodes[2] or n == nodes[3]


@wp.func
def _next_segment(
    bvh: wp.uint64, lower: wp.vec3f, upper: wp.vec3f,
    active: wp.array(dtype=wp.int32), previous: int,
):
    # BVH traversal order varies with the device and tree rebuilds. A repeated
    # minimum needs no candidate allocation and cannot truncate crowded queries.
    query = wp.bvh_query_aabb(bvh, lower, upper)
    s = int(0)
    result = active.shape[0]
    while wp.bvh_query_next(query, s):
        if active[s] == 0:
            continue
        if previous < s and s < result:
            result = s
    return result


@lru_cache(maxsize=16)
def get_penalty_kernel(prec: Precision, penalty_law: str, friction_form: str, self_contact: bool = False) -> Any:
    """Build one specialization per precision, force law and friction law."""
    if penalty_law not in ("linear", "hyperbolic_gap"):
        raise ValueError(f"Unknown penalty_law {penalty_law!r}")
    if friction_form not in ("viscous", "incremental"):
        raise ValueError(f"Unknown friction_form {friction_form!r}")
    hyperbolic = penalty_law == "hyperbolic_gap"
    incremental = friction_form == "incremental"
    F = prec.wp_float
    V = prec.wp_vec3
    D = wp.float64
    History = wp.types.matrix(shape=(4, 3), dtype=F)
    project = get_projection(prec)
    # i7for3.F:219-223,934-970 deactivates a secondary node before the
    # divergent branch. Use a dimensionless threshold in either unit system.
    cutoff = FLOAT32_CUTOFF if F == wp.float32 else 1.0e-10
    rounding = float(8 * np.finfo(np.float32).eps)
    packing = float(.5 * np.finfo(prec.np_float).eps)
    tol = float(32 * np.finfo(np.float64).eps)

    @wp.func
    def reduce_dt(candidate: D, dt: wp.array(dtype=F), status: wp.array(dtype=wp.int32)):
        if not wp.isfinite(candidate) or F(candidate) <= F(0.0):
            report_contact_error(status, 7)
        elif wp.isfinite(F(candidate)):
            # A finite double above the working range cannot lower the cap.
            wp.atomic_min(dt, 0, F(candidate))

    @wp.func
    def closest(x: wp.array(dtype=V), n: int, ids: wp.vec4i):
        count = 3 if ids[3] < 0 else 4
        return project(x[n], x[ids[0]], x[ids[1]], x[ids[2]], x[wp.max(0, ids[3])], count)

    @wp.func
    def errors(x: wp.array(dtype=V), n: int, ids: wp.vec4i, w: wp.vec4d, face: wp.vec3d, distance: D):
        return projection_error(
            wp.vec3d(x[n]),
            wp.vec3d(x[ids[0]]), wp.vec3d(x[ids[1]]), wp.vec3d(x[ids[2]]),
            wp.vec3d(x[wp.max(0, ids[3])]), ids[3] >= 0, w, face, distance, D(tol), D(packing),
        )

    @wp.func
    def strictly_inactive(
        x: wp.array(dtype=V), n: int, ids: wp.vec4i, a: int, w: wp.vec4d,
        delta: wp.vec3d, distance: D, dr: D,
    ):
        # Differentiate half the squared distance along the parameter-space
        # line from the foot toward vertex a. A strictly positive derivative
        # locks at least one constraint needed for that weight to turn on.
        direction = (wp.vec3d(x[ids[a]]) - wp.vec3d(x[n])) + delta
        if ids[3] >= 0:
            # The bilinear chord also contains a quadratic term du*dv*h.
            du = (D(1.0) if a == 1 or a == 2 else D(0.0)) - (w[1] + w[2])
            dv = (D(1.0) if a >= 2 else D(0.0)) - (w[2] + w[3])
            h = ((wp.vec3d(x[ids[2]]) - wp.vec3d(x[ids[1]]))
                 - (wp.vec3d(x[ids[3]]) - wp.vec3d(x[ids[0]])))
            direction -= (du * dv) * h
        return -wp.dot(delta, direction) > dr * (distance + wp.length(direction))

    @wp.func
    def separated(
        x: wp.array(dtype=V), n: int, ids: wp.vec4i, gap: F, horizon: F,
        start: wp.array(dtype=V), predicted: wp.array(dtype=V), wall: wp.array(dtype=wp.vec2d),
    ):
        # Every patch point is in the vertex box. Relative drift velocity
        # interpolates the two predictor endpoints. Bound all combinations
        # of material point and time by the largest vertex displacement.
        lo = wp.vec3d(x[n]) - wp.vec3d(x[ids[0]])
        hi = lo
        travel = D(0.0)
        for a in range(4):
            j = ids[a]
            if j >= 0:
                offset = wp.vec3d(x[n]) - wp.vec3d(x[j])
                lo = wp.min(lo, offset)
                hi = wp.max(hi, offset)
                if horizon > F(0.0):
                    speed = wp.max(wp.length(wp.vec3d(start[n]) - wp.vec3d(start[j])),
                                   wp.length(wp.vec3d(predicted[n]) - wp.vec3d(predicted[j])))
                    bound = D(horizon) * speed
                    if wall.shape[0] > 0:
                        extra = wall[n] + wall[j]
                        bound += extra[0] + D(horizon) * extra[1]
                    travel = wp.max(travel, bound)
        distance = wp.length(wp.max(wp.vec3d(), wp.max(lo, -hi)))
        # Certify both no entry and the half-clearance rule before omitting
        # a nonlinear projection. Leave roundoff ties to the full test.
        limit = wp.max(D(gap) + travel, D(2.0) * travel)
        return distance > limit * (D(1.0) + D(rounding))

    @wp.func
    def shadowed(
        bvh: wp.uint64, point: wp.vec3f, conn: wp.array2d(dtype=wp.int32),
        active: wp.array(dtype=wp.int32), gap: wp.array(dtype=F),
        indptr: wp.array(dtype=wp.int64), indices: wp.array(dtype=wp.int32),
        x: wp.array(dtype=V), n: int, s: int, ids: wp.vec4i,
        face: wp.vec3d, weights: wp.vec4d, distance: D, distance_error: D, angle_error: D,
        weight_error: D, boundary: D,
    ):
        # Only an edge or vertex can be shared. A closer projection on an
        # incident coplanar face wins, with connectivity breaking exact ties.
        # Never merge separate sheets or the two sides of a crease.
        # Packing a tilted sheet can move both feet slightly inside their
        # respective triangles. Broaden the candidate search only. Retain
        # double precision when deciding which side has an interior foot.
        support = int(0)
        for a in range(4):
            if weights[a] > boundary:
                support += 1
        if support > 2:
            return False
        query = wp.bvh_query_aabb(bvh, point, point)
        other = int(0)
        while wp.bvh_query_next(query, other):
            if active[other] == 0:
                continue
            if other == s:
                continue
            if wp.static(self_contact):
                if incident(indptr, indices, n, other):
                    continue
            adjacent = _nodes(conn, other)
            own = D(0.0)
            own_node = x.shape[0]
            shared = bool(False)
            for a in range(4):
                if ids[a] < 0:
                    continue
                if _contains(adjacent, ids[a]):
                    shared = True
                else:
                    own = wp.max(own, weights[a])
                    own_node = wp.min(own_node, ids[a])
            if not shared or own > boundary:
                continue
            off, normal, w = closest(x, n, adjacent)
            if wp.dot(normal, normal) == D(0.0):
                continue
            d = wp.length(off)
            if d >= D(gap[other]):
                continue
            dr, angle, dw, other_boundary = errors(x, n, adjacent, w, normal, d)
            axis = wp.cross(face, normal)
            sine = wp.length(axis)
            if sine > angle_error + angle:
                # Use the acute angle for oppositely wound facets.
                axis = wp.sign(wp.dot(face, normal)) * (axis / sine)
                tilt = packing_tilt(x, axis, D(packing), ids, weights, face, adjacent, w, normal)
                if sine > (angle_error + angle) + tilt:
                    continue
            uncertainty = distance_error + dr
            if d - distance > uncertainty:
                continue
            if distance - d > uncertainty:
                return True
            # Distances overlap within projection roundoff. Prefer a
            # resolved interior over an edge, then break shared-feature
            # ties symmetrically, including two packed near-edge feet.
            neighbor = D(0.0)
            other_node = x.shape[0]
            for a in range(4):
                if adjacent[a] >= 0 and not _contains(ids, adjacent[a]):
                    neighbor = wp.max(neighbor, w[a])
                    other_node = wp.min(other_node, adjacent[a])
            if neighbor > other_boundary or (neighbor > dw and own <= weight_error):
                return True
            if own > weight_error and neighbor <= dw:
                continue
            # The smallest nonshared node identifies the same physical
            # owner after facet reordering, cycling or winding reversal.
            if other_node < own_node or (other_node == own_node and other < s):
                return True
        return False

    @wp.func
    def inverse_normal_mass(
        node: int, normal: wp.vec3d, mass: wp.array(dtype=wp.float64), bc_mask: wp.array(dtype=wp.int32),
    ):
        # The normal component of the free translational inverse mass.
        inv = D(0.0)
        if mass[node] > wp.float64(0.0):
            for j in range(3):
                if (bc_mask[node] & (1 << j)) == 0:
                    inv += normal[j] * normal[j] / mass[node]
        return inv

    @wp.func
    def accumulate(
        node: int, weight: D, fn: wp.vec3d, ft: wp.vec3d, k: D, kc: wp.vec2d,
        normal: wp.array(dtype=wp.vec3d), tangent: wp.array(dtype=wp.vec3d), nodal_k: wp.array(dtype=D),
        nodal_kc: wp.array(dtype=wp.vec2d), phases: int,
        prior_n: wp.array(dtype=wp.vec3d), prior_t: wp.array(dtype=wp.vec3d),
    ):
        # At activation/stop events integrate only the active half of the
        # kick. Its duration is known after the device timestep reduction.
        if (phases & 1) != 0:
            wp.atomic_add(prior_n, node, weight * fn)
            wp.atomic_add(prior_t, node, weight * ft)
        if phases != 1:
            wp.atomic_add(normal, node, weight * fn)
            wp.atomic_add(tangent, node, weight * ft)
        wp.atomic_add(nodal_k, node, wp.abs(weight) * k)
        wp.atomic_add(nodal_kc, node, wp.abs(weight) * kc)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def penalty(
        bvh_id: wp.uint64, reference_node: int, conn: wp.array2d(dtype=wp.int32),
        seg_active: wp.array(dtype=wp.int32),
        indptr: wp.array(dtype=wp.int64), indices: wp.array(dtype=wp.int32), gap: wp.array(dtype=F),
        stiffness: wp.array(dtype=F), slave_nodes: wp.array(dtype=wp.int32),
        x: wp.array(dtype=V), v: wp.array(dtype=V), mass: wp.array(dtype=wp.float64),
        status_buf: wp.array(dtype=wp.int32), dt_old: D, dt12: D, vis_n: F, vis_t: F, friction_coeff: F,
        slot_seg_id: wp.array2d(dtype=wp.int32), slot_ft: wp.array2d(dtype=V),
        slot_side: wp.array2d(dtype=wp.int32),
        f_normal: wp.array(dtype=wp.vec3d), f_tangent: wp.array(dtype=wp.vec3d),
        nodal_k: wp.array(dtype=D), dt_min_buf: wp.array(dtype=F), interval: wp.array(dtype=F), incremental_scale: F,
        nodal_kc: wp.array(dtype=wp.vec2d), start: wp.array(dtype=V), predicted: wp.array(dtype=V), bc_mask: wp.array(dtype=wp.int32),
        phases: int, prior_n: wp.array(dtype=wp.vec3d), prior_t: wp.array(dtype=wp.vec3d),
        sweep_only: bool, deactivations: wp.array(dtype=wp.int32),
        wall_bounds: wp.array(dtype=wp.vec2d), expires: bool,
    ):
        i = wp.tid()
        n = slave_nodes[i]
        # The solver replays this stage after exact active mass reassembly.
        if status_buf[2] != 0 or n < 0:
            return
        m = mass[n]
        horizon = interval[0]
        if m <= D(0.0) and (bc_mask[n] & 7) != 7:
            return
        shifted = x[n] - x[reference_node]
        sweep = horizon * (start[n] - start[reference_node])
        kick = horizon * (predicted[n] - predicted[reference_node])
        pad = F(rounding) * (wp.abs(shifted) + wp.abs(sweep) + wp.abs(kick))
        if sweep_only and wall_bounds.shape[0] > 0:
            radius = F(wall_bounds[n][0] + D(horizon) * wall_bounds[n][1])
            pad += V(radius, radius, radius) * (F(1.0) + F(rounding))
        lower = wp.vec3f(wp.min(shifted, shifted + wp.min(sweep, kick)) - pad)
        upper = wp.vec3f(wp.max(shifted, shifted + wp.max(sweep, kick)) + pad)

        if not wp.isfinite(lower) or not wp.isfinite(upper) or not wp.isfinite(pad):
            report_contact_error(status_buf, 9)
            return

        # Copy the previous contacts before insertion so that arriving low
        # segment ids cannot overwrite a still-live higher id's history.
        old_ids = wp.vec4i()
        old_side = wp.vec4i()
        old_ft = History()
        used = int(0)
        if wp.static(incremental):
            if not sweep_only:
                for j in range(4):
                    old_ids[j] = slot_seg_id[i, j]
                    old_side[j] = slot_side[i, j]
                    old_ft[j] = slot_ft[i, j]
                    clear_friction_slot(i, j, slot_seg_id, slot_side, slot_ft)

        s = int(-1)
        while True:
            s = _next_segment(bvh_id, lower, upper, seg_active, s)
            if s == seg_active.shape[0]:
                break
            # Both force and sweep traverse the same eligible set. Disjoint
            # interfaces have already passed the all-parent overlap check.
            if wp.static(self_contact):
                if incident(indptr, indices, n, s):
                    continue
            ids = _nodes(conn, s)
            if wp.static(self_contact):
                if separated(x, n, ids, gap[s], horizon, start, predicted, wall_bounds):
                    continue
            delta, face, weights = closest(x, n, ids)
            if not wp.isfinite(delta) or not wp.isfinite(face) or wp.dot(face, face) == D(0.0):
                report_contact_error(status_buf, 8)
                return
            d = wp.length(delta)
            g = D(gap[s])
            if not sweep_only and d >= g:
                continue
            if wp.static(hyperbolic):
                if d < D(cutoff) * g:
                    # One thread owns the slave, even at a shared feature.
                    if not sweep_only and slave_nodes[i] >= 0:
                        wp.atomic_add(deactivations, 0, 1)
                        wp.atomic_min(deactivations, 1, n)
                        slave_nodes[i] = -1
                    continue
            normal = face
            if d > D(0.0):
                normal = delta / d
            if sweep_only:
                if d <= D(0.0) or horizon <= F(0.0):
                    continue
                # Every patch point is a convex combination of the vertices.
                # Use a supporting plane only when it certifies a substantial
                # part of d. Otherwise use the full relative displacement norm
                # (a bilinear saddle can straddle its tangent plane).
                clearance = d
                for a in range(4):
                    j = ids[a]
                    if j >= 0:
                        offset = wp.vec3d(x[n]) - wp.vec3d(x[j])
                        clearance = wp.min(clearance, wp.dot(offset, normal))
                supported = clearance >= D(0.5) * d
                if not supported:
                    clearance = d
                speed = D(0.0)
                change = D(0.0)
                shift = D(0.0)
                for a in range(4):
                    j = ids[a]
                    if j >= 0:
                        u = wp.vec3d(start[n]) - wp.vec3d(start[j])
                        du = wp.vec3d(predicted[n]) - wp.vec3d(predicted[j]) - u
                        closing = -wp.dot(u, normal)
                        gain = -wp.dot(du, normal)
                        if not supported:
                            closing = wp.length(u)
                            gain = wp.length(du)
                        if wall_bounds.shape[0] > 0:
                            extra = wall_bounds[n] + wall_bounds[j]
                            shift = wp.max(shift, extra[0])
                            closing += extra[1]
                        speed = wp.max(speed, closing)
                        change = wp.max(change, gain)
                # OpenCourant i7for3.F:760-767 half-clearance rule, extended
                # to shift + speed*h + change*h^2/H for every h in [0,H].
                travel = (speed + change) * D(horizon)
                if shift + travel <= D(0.0):
                    continue
                if clearance > D(2.0) * g and clearance - g > shift + travel:
                    continue
                budget = D(0.5) * clearance - shift
                if budget <= D(0.0):
                    # An existing wall penetration can require an instantaneous
                    # correction even as h -> 0. No safe drift is certified.
                    report_contact_error(status_buf, 7)
                    return
                if travel > budget:
                    # Normalize by H so the discriminant has displacement units.
                    linear = speed * D(horizon)
                    quadratic = change * D(horizon)
                    denom = linear + wp.sqrt(linear * linear + D(4.0) * budget * quadratic)
                    reduce_dt(D(horizon) * (D(2.0) * budget / denom), dt_min_buf, status_buf)
                if d < g or clearance > D(2.0) * g or clearance - g > shift + travel:
                    continue
            dr, angle, dw, boundary = errors(x, n, ids, weights, face, d)
            if shadowed(bvh_id, wp.vec3f(shifted), conn, seg_active, gap,
                        indptr, indices, x, n, s, ids, face, weights, d, dr, angle, dw, boundary):
                continue
            # Center velocity differences on the largest contributor. This
            # removes rigid drift before weighting and prevents a zero-weight
            # vertex from polluting an edge or corner interpolation.
            anchor = int(0)
            for a in range(1, 4):
                if weights[a] > weights[anchor]:
                    anchor = a
            base = wp.vec3d(v[ids[anchor]])
            velocity = wp.vec3d(v[n]) - base
            magnitude = wp.dot(wp.abs(velocity), wp.abs(normal))
            interpolation_error = D(0.0)
            for a in range(4):
                if ids[a] >= 0 and a != anchor:
                    if weights[a] == D(0.0) and strictly_inactive(x, n, ids, a, weights, delta, d, dr):
                        continue
                    diff = wp.vec3d(v[ids[a]]) - base
                    component = wp.dot(wp.abs(diff), wp.abs(normal))
                    magnitude += weights[a] * component
                    # At an ambiguous boundary an exact zero weight can
                    # round up by dw. Only the unweighted normal speed
                    # contributes to vn through this change in weight.
                    interpolation_error += dw * wp.abs(wp.dot(diff, normal))
                    velocity -= weights[a] * diff
            vn = wp.dot(velocity, normal)
            # Project before guarding the branch so a rounded normal
            # velocity cannot leak into the tangential traction.
            slip = velocity - vn * normal
            # Bound cancellation before interpolation and leakage of slip
            # into the constructed normal. At a constrained foot we also
            # normalize a residual of length d. Packing is excluded here:
            # a genuine slow closure can be resolved in packed velocities.
            direction_error = angle
            if d > D(0.0) and wp.length(wp.cross(normal, face)) > angle:
                direction_error = dr / d
            vn_error = interpolation_error + angle * magnitude
            if wp.abs(vn) <= vn_error + direction_error * wp.length(slip):
                vn = D(0.0)

            # i7for3.F:934-980,1075-1116. FNI there acts on the master.
            # The slave force below has the opposite sign. MSI is the
            # secondary lumped mass (i7cor3.F:138).
            factor = D(1.0)
            if wp.static(hyperbolic):
                factor = wp.max(D(1.0), g / d)
            k0 = D(stiffness[s])
            secant = k0 * factor
            tangent = secant * factor
            inv_mass = inverse_normal_mass(n, normal, mass, bc_mask)
            for a in range(4):
                if ids[a] >= 0:
                    w = weights[a]
                    inv_mass += w * w * inverse_normal_mass(ids[a], normal, mass, bc_mask)
            if inv_mass > D(0.0):
                # Limit phase advance at the local tangent frequency. The
                # hyperbolic mode stiffens on compression and softens on release.
                phase = D(1.0)
                if wp.static(hyperbolic):
                    phase = D(0.1)
                reduce_dt(phase / (wp.sqrt(tangent) * wp.sqrt(inv_mass)), dt_min_buf, status_buf)

            cn = D(0.0)
            ct = D(0.0)
            if vis_n > F(0.0) or vis_t > F(0.0):
                scale = wp.sqrt(D(2.0) * m) * wp.sqrt(tangent if vn < D(0.0) else secant)
                if vis_n > F(0.0):
                    cn = D(vis_n) * scale
                if wp.static(not incremental):
                    # i7for3.F:1095-1097 includes explicit VisF in stiffness
                    # even when zero Coulomb friction suppresses traction.
                    if vis_t > F(0.0):
                        ct = D(vis_t) * scale
                if wp.static(hyperbolic):
                    if cn > D(0.0) or ct > D(0.0):
                        cn += D(0.32) * m * wp.max(D(0.0), -vn) / d
            elastic = tangent
            if wp.static(incremental):
                if friction_coeff > F(0.0):
                    elastic = wp.max(elastic, D(incremental_scale) * k0)
            kc = wp.vec2d(elastic, wp.max(cn, ct))
            if not wp.isfinite(kc) or not wp.isfinite(cn) or not wp.isfinite(ct):
                report_contact_error(status_buf, 7)
                return
            if sweep_only:
                # Approaching pairs outside the gap only contribute to the
                # stability budget for the first active half-kick.
                if contact_status(status_buf) >= 5:
                    continue
                wp.atomic_add(nodal_kc, n, kc)
                for a in range(4):
                    if ids[a] >= 0:
                        wp.atomic_add(nodal_kc, ids[a], wp.abs(weights[a]) * kc)
                continue
            fn = secant * (g - d) - cn * vn
            k = tangent
            if dt_old > D(0.0):
                k = wp.max(k + cn / dt_old, ct / dt_old)

            ft = wp.vec3d()
            if friction_coeff > F(0.0):
                side = 1 if wp.dot(face, delta) >= D(0.0) else -1
                if wp.static(incremental):
                    # i7for3.F:2319-2339 uses the preceding staggered DT12.
                    if used == 4:
                        report_contact_error(status_buf, 5)
                        return
                    for j in range(4):
                        if old_ids[j] == s and old_side[j] == side:
                            ft = wp.vec3d(old_ft[j])
                    ft -= (D(incremental_scale) * k0 * dt12) * velocity
                    ft -= wp.dot(ft, normal) * normal
                else:
                    ft = -ct * slip
                limit = D(friction_coeff) * wp.abs(fn)
                trial = wp.length(ft)
                if trial > limit:
                    ft *= limit / trial
                if wp.static(incremental):
                    # Read the old traction for the stop kick, but leave the
                    # cleared slots empty. A skipped deletion pass touches neither.
                    if not expires:
                        slot_seg_id[i, used] = s
                        slot_side[i, used] = side
                        slot_ft[i, used] = V(ft)
                    used += 1

            # i7for3.F:4100-4115, i7ass3.F:755-779. Shape functions put
            # the resultant at the foot. Normal forces are collinear. Offset
            # friction leaves the native couple delta x ft.
            force = fn * normal
            if not wp.isfinite(V(force)) or not wp.isfinite(V(ft)) or not wp.isfinite(k):
                report_contact_error(status_buf, 7)
                return
            if (fn != D(0.0) and V(force) == V()) or (not (ft == wp.vec3d()) and V(ft) == V()):
                report_contact_error(status_buf, 7)
                return
            if contact_status(status_buf) >= 5:
                continue
            accumulate(n, D(1.0), force, ft, k, kc, f_normal, f_tangent, nodal_k, nodal_kc,
                       phases, prior_n, prior_t)
            for a in range(4):
                if ids[a] >= 0:
                    accumulate(ids[a], -weights[a], force, ft, k, kc, f_normal, f_tangent, nodal_k, nodal_kc,
                       phases, prior_n, prior_t)

    return penalty
