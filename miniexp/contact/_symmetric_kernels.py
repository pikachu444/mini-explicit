# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device assembly for directed passes of one symmetric contact interface.

OpenCourant engine/source/interfaces/int24/i24cor3.F:489-555,591-596,
int25/i25cor3.F:1013-1081,1104-1109, int24/i24for3.F:580-655,711-742,
3452-3466,4469-4490, int25/i25for3.F:265-300,328-370,410-434,3197-3211
and int25/i25ass3.F:435-468,548-551 under the same interfaces directory.
"""

from functools import lru_cache
from typing import Any

import numpy as np
import warp as wp

from miniexp.contact._penalty_kernels import _contains, _nodes
from miniexp.contact._status import contact_status, report_contact_error
from miniexp.contact._symmetric_projection import excluded, get_signed_projection
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

D = wp.float64
_BATCH_SIZE = 16
_Candidates = wp.types.vector(length=_BATCH_SIZE, dtype=wp.int32)


@wp.kernel(enable_backward=False)
def release_spring_pairs(
    owners: wp.array(dtype=wp.int32), active: wp.array(dtype=wp.int32), faces: wp.array(dtype=wp.int32),
):
    # One spring per endpoint. Tombstone the whole sorted row on rupture.
    # incident() only queries nonnegative facets, so no CSR rebuild is needed.
    i = wp.tid()
    if active[owners[i]] == 0:
        faces[i] = -1


@wp.func
def _candidate_batch(bvh: wp.uint64, lo: wp.vec3f, hi: wp.vec3f, skip: int):
    # Warp 1.20.1 native/bvh.h:573-584 gives all CUDA queries in a
    # thread the same stack. Never resume a traversal after a shadow
    # query. Replay the immutable tree for overflow, with no pair cap.
    query = wp.bvh_query_aabb(bvh, lo, hi)
    batch = _Candidates()
    count = int(0)
    s = int(0)
    while wp.bvh_query_next(query, s):
        if count >= skip:
            batch[count - skip] = s
        count += 1
        if count == skip + _BATCH_SIZE:
            break
    return batch, count - skip


@wp.func
def _eligible(clearance: D, inside: bool, gap: D, depth: D, two_sided: bool):
    # V/A is a one-sided search depth scale only. Reject remote back faces
    # of a closed solid, retaining zero-gap contact on its exterior.
    return inside and (two_sided or clearance + gap >= -depth)


@wp.func
def _outside_box(x: wp.array(dtype=Any), n: int, ids: wp.vec4i, radius: D):
    # Every point in a fan is a convex combination of these corners.
    # The distance to this box bounds the distance to even a warped face.
    # Shift in double before testing and leave roundoff ties to projection.
    point = wp.vec3d(x[n])
    lo = wp.vec3d(x[ids[0]]) - point
    hi = lo
    for a in range(1, 4):
        if ids[a] >= 0:
            r = wp.vec3d(x[ids[a]]) - point
            lo = wp.min(lo, r)
            hi = wp.max(hi, r)
    delta = wp.max(lo, -hi)
    extent = wp.max(wp.abs(lo), wp.abs(hi))
    tol = D(2.842170943040401e-14) * wp.max(extent[0], wp.max(extent[1], extent[2]))
    return wp.max(delta[0], wp.max(delta[1], delta[2])) > radius + tol


@wp.func
def _opposing(
    x: wp.array(dtype=Any), n: int, face: wp.vec3d,
    conn: wp.array2d(dtype=wp.int32), indptr: wp.array(dtype=wp.int64),
    indices: wp.array(dtype=wp.int32), active: wp.array(dtype=wp.int32),
):
    # On a closed block the near sidewall also sees the opposite block's
    # leading corner behind its plane. It is not a second contact when
    # that corner's incident sidewall faces the same way. Evaluate the
    # strongest alignment in the actual secondary fan, never by part ID.
    if indptr.shape[0] == 0:
        return True  # An unattached node group has no incident geometry.
    aligned = D(0.0)
    opposed = D(0.0)
    i = indptr[n]
    while i < indptr[n + 1]:
        t = indices[i]
        i += wp.int64(1)
        nodes = _nodes(conn, t)
        if active[t] == 0 or not _contains(nodes, n):
            continue
        last = nodes[3] if nodes[3] >= 0 else nodes[2]
        u = wp.vec3d(x[nodes[2]]) - wp.vec3d(x[nodes[0]])
        v = wp.vec3d(x[last]) - wp.vec3d(x[nodes[1]])
        cosine = wp.dot(wp.normalize(wp.cross(u, v)), face)
        aligned = wp.max(aligned, cosine)
        opposed = wp.max(opposed, -cosine)
    return opposed >= aligned


@lru_cache(maxsize=2)
def _get_shadowed(offset: bool) -> Any:
    """Use one ownership rule for packing, force assembly and swept stability."""
    project = get_signed_projection(offset)

    @wp.func
    def shadowed(
        bvh: wp.uint64, point: wp.vec3d, pad: wp.vec3d, components: wp.array(dtype=wp.int32),
        conn: wp.array2d(dtype=wp.int32),
        active: wp.array(dtype=wp.int32), indptr: wp.array(dtype=wp.int64), indices: wp.array(dtype=wp.int32),
        x: wp.array(dtype=Any), n: int, s: int, ids: wp.vec4i, face: wp.vec3d, clearance: D, distance: D,
        main_gap: wp.array(dtype=Any), sg: D, normals: wp.array(dtype=wp.vec3d), depth: wp.array(dtype=Any),
        half: wp.array(dtype=Any), bc_mask: wp.array(dtype=wp.int32),
        other_conn: wp.array2d(dtype=wp.int32), other_ptr: wp.array(dtype=wp.int64),
        other_index: wp.array(dtype=wp.int32), other_active: wp.array(dtype=wp.int32), secondary_shell: bool,
    ):
        # The tree is built in coordinates relative to a moving reference.
        # For the exact packing check, include the coordinate rounding bound.
        radius = pad + wp.vec3d(distance * D(1.0000009536743164))
        query = wp.bvh_query_aabb(bvh, wp.vec3f(point - radius), wp.vec3f(point + radius))
        solid = D(half[s]) == D(0.0)
        t = int(0)
        while wp.bvh_query_next(query, t):
            if t == s or active[t] == 0 or excluded(indptr, indices, n, t):
                continue
            if solid and components[t] != components[s]:
                continue
            other = _nodes(conn, t)
            if _outside_box(x, n, other, distance):
                continue
            key = x.shape[0]
            other_key = x.shape[0]
            shared = int(0)
            for a in range(4):
                if ids[a] >= 0:
                    if _contains(other, ids[a]):
                        shared += 1
                    else:
                        key = wp.min(key, ids[a])
                if other[a] >= 0 and not _contains(ids, other[a]):
                    other_key = wp.min(other_key, other[a])
            # Shells can fold back into contact with themselves. Only their
            # local vertex stars compete, even on one connected sheet.
            if not solid and shared == 0:
                continue
            axis, h, d, inside, dist, g = project(x, n, other, main_gap, sg, normals, not solid, bc_mask)
            if dist > distance or not _eligible(d, inside, g, D(depth[t]), not solid):
                continue
            if clearance > D(0.0) and d != clearance:
                continue
            if solid:
                # Test physical signed heights even when the secondary is
                # thick. A nearer exterior foot can invalidate a remote wall
                # across any number of layers, including co-oriented walls.
                exterior = dist < distance and clearance + sg < D(0.0)
                if exterior and d + sg > D(0.0):
                    return True
                if not secondary_shell and not _opposing(x, n, axis, other_conn, other_ptr, other_index, other_active):
                    continue
                if exterior and d + sg == D(0.0):
                    return True
            if (d < D(0.0)) != (clearance < D(0.0)):
                continue
            if wp.dot(face, axis) <= D(0.0):
                # Across a convex ridge each physical foot is behind the
                # other's plane. A reentrant corner can load both faces.
                if not solid or clearance >= D(0.0) or shared == 1:
                    continue
                delta = (clearance + sg) * face - (d + sg) * axis
                if wp.dot(face, delta) >= D(0.0) or wp.dot(axis, delta) <= D(0.0):
                    continue
            if dist < distance or other_key < key or (other_key == key and t < s):
                return True
        return False

    return shadowed


@lru_cache(maxsize=2)
def get_symmetric_initial_kernel(offset: bool) -> Any:
    project = get_signed_projection(offset)
    shadowed = _get_shadowed(offset)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def check(
        bvh: wp.uint64, reference: int, conn: wp.array2d(dtype=wp.int32),
        indptr: wp.array(dtype=wp.int64), indices: wp.array(dtype=wp.int32),
        depth: wp.array(dtype=wp.float32), slaves: wp.array(dtype=wp.int32),
        original: wp.array(dtype=wp.vec3d), packed: wp.array(dtype=wp.vec3f),
        main_gap: wp.array(dtype=wp.float32), slave_gap: wp.array(dtype=wp.float32),
        status: wp.array(dtype=wp.int32), normals: wp.array(dtype=wp.vec3d),
        error: wp.vec3d, exact_main_gap: wp.array(dtype=D), exact_slave_gap: wp.array(dtype=D),
        exact_normals: wp.array(dtype=wp.vec3d), active: wp.array(dtype=wp.int32),
        other_conn: wp.array2d(dtype=wp.int32), other_ptr: wp.array(dtype=wp.int64),
        other_index: wp.array(dtype=wp.int32), other_active: wp.array(dtype=wp.int32), secondary_shell: bool,
        half: wp.array(dtype=wp.float32), exact_depth: wp.array(dtype=D), bc_mask: wp.array(dtype=wp.int32),
        components: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        n = slaves[i]
        point = wp.vec3d(packed[n]) - wp.vec3d(packed[reference])
        pad = error + wp.abs(wp.vec3d(packed[n]) - original[n])
        lo = wp.vec3f(point - pad)
        hi = wp.vec3f(point + pad)
        if not wp.isfinite(lo) or not wp.isfinite(hi):
            report_contact_error(status, 9)
            return
        skip = int(0)
        batch, size = _candidate_batch(bvh, lo, hi, skip)
        slot = int(0)
        while slot < size:
            s = batch[slot]
            slot += 1
            if slot == _BATCH_SIZE:
                skip += _BATCH_SIZE
                batch, size = _candidate_batch(bvh, lo, hi, skip)
                slot = 0
            if active[s] == 0 or excluded(indptr, indices, n, s):
                continue
            ids = _nodes(conn, s)
            two_sided = half[s] > wp.float32(0.0)
            sg = D(slave_gap[i])
            rgap = exact_slave_gap[i]
            face, w, d, inside, dist, g = project(packed, n, ids, main_gap, sg, normals, two_sided, bc_mask)
            ref, rw, r, within, before, rg = project(original, n, ids, exact_main_gap, rgap, exact_normals, two_sided, bc_mask)
            hit = _eligible(d, inside, g, D(depth[s]), two_sided) and d < D(0.0)
            was_hit = _eligible(r, within, rg, exact_depth[s], two_sided) and r < D(0.0)
            if hit:
                hit = (two_sided or secondary_shell or _opposing(packed, n, face, other_conn, other_ptr, other_index, other_active))
                if hit:
                    hit = not shadowed(bvh, point, pad, components,
                                       conn, active, indptr, indices, packed, n, s, ids, face, d, dist,
                                       main_gap, sg, normals, depth, half, bc_mask, other_conn, other_ptr, other_index, other_active, secondary_shell)
            if was_hit:
                was_hit = (two_sided or secondary_shell or _opposing(original, n, ref, other_conn, other_ptr, other_index, other_active))
                if was_hit:
                    was_hit = not shadowed(bvh, point, pad, components,
                                           conn, active, indptr, indices, original, n, s, ids, ref, r, before,
                                           exact_main_gap, rgap, exact_normals, exact_depth, half, bc_mask,
                                           other_conn, other_ptr, other_index, other_active, secondary_shell)
            if (not wp.isfinite(d) or not wp.isfinite(r) or not wp.isfinite(face)
                    or not wp.isfinite(ref) or wp.dot(ref, ref) == D(0.0) or wp.dot(face, face) == D(0.0)
                    # For linear penalty, relative overlap error is relative
                    # elastic force error. Enforce the Tier 1 precision limit
                    # separately for magnitude and unit direction.
                    or hit != was_hit or (hit and wp.length(face - ref) > D(1.0e-4))
                    or (hit and was_hit and wp.abs(d - r) > D(1.0e-4) * wp.abs(r))
                    or (inside and within and (dist == D(0.0)) != (before == D(0.0)))):
                report_contact_error(status, 8)
                return

    return check


@wp.func
def _pair_stiffness(a: D, b: D, mode: int, kmin: D, kmax: D, fixed: D):
    if fixed > D(0.0):
        return fixed
    # In modes 0/1 the live-node factor is dimensionless. In the other
    # modes both sides carry stiffness with dimensions force / length.
    pair = a
    if mode == 2:
        pair = D(0.5) * a + D(0.5) * b
    elif mode == 3:
        pair = wp.max(a, b)
    elif mode == 4:
        pair = wp.min(a, b)
    elif mode == 5:
        small = wp.min(a, b)
        large = wp.max(a, b)
        pair = small / (D(1.0) + small / large) if large > D(0.0) else D(0.0)
    return D(0.5) * wp.clamp(pair, kmin, kmax)


@wp.func
def _pair_response(
    ma: D, mb: D, k: D, penetration: D, velocity: wp.vec3d, axis: wp.vec3d,
    vis: D, mu: D, dt_old: D, sweep: bool, share: D,
):
    # Scale the reduced mass without forming ma*mb. Apply quadrature
    # weights after computing the damping of the full material spring.
    mr = D(0.0)
    if ma > D(0.0) and mb > D(0.0):
        mr = wp.min(ma, mb) / (D(1.0) + wp.min(ma, mb) / wp.max(ma, mb))
    damping = wp.sqrt(k) * wp.sqrt(mr) * wp.sqrt(D(2.0))
    cn = vis * damping
    ct = damping if mu > D(0.0) else D(0.0)
    kc = share * wp.vec2d(k, wp.max(cn, ct))
    stability = k
    if dt_old > D(0.0):
        stability = wp.max(k + cn / dt_old, ct / dt_old)
    force = wp.vec3d()
    friction = wp.vec3d()
    if not sweep:
        vn = wp.dot(velocity, axis)
        # Unilateral damping cannot cause adhesion or sustain friction
        # once the compressive load vanishes.
        fn = wp.max(D(0.0), k * penetration - cn * vn)
        force = share * fn * axis
        if mu > D(0.0):
            slip = velocity - vn * axis
            speed = wp.length(slip)
            if speed > D(0.0):
                friction = -share * wp.min(ct, mu * fn / speed) * slip
    return force, friction, share * stability, kc


@wp.func
def _scatter(
    n: int, h: D, force: wp.vec3d, friction: wp.vec3d, k: D, kc: wp.vec2d,
    normal: wp.array(dtype=wp.vec3d), tangent: wp.array(dtype=wp.vec3d),
    nodal_k: wp.array(dtype=D), nodal_kc: wp.array(dtype=wp.vec2d), phases: int,
    prior_n: wp.array(dtype=wp.vec3d), prior_t: wp.array(dtype=wp.vec3d), sweep: bool,
):
    wp.atomic_add(nodal_kc, n, wp.abs(h) * kc)
    if not sweep:
        wp.atomic_add(nodal_k, n, wp.abs(h) * k)
        if (phases & 1) != 0:
            wp.atomic_add(prior_n, n, h * force)
            wp.atomic_add(prior_t, n, h * friction)
        if phases != 1:
            wp.atomic_add(normal, n, h * force)
            wp.atomic_add(tangent, n, h * friction)


@lru_cache(maxsize=4)
def get_symmetric_kernel(prec: Precision, offset: bool) -> Any:
    """One launch per directed surface, with no per-candidate host state."""
    V, F = prec.wp_vec3, prec.wp_float
    project = get_signed_projection(offset)
    shadowed = _get_shadowed(offset)
    epsilon = float(np.finfo(prec.np_float).eps)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def symmetric(
        bvh: wp.uint64, reference: int, conn: wp.array2d(dtype=wp.int32), active: wp.array(dtype=wp.int32),
        indptr: wp.array(dtype=wp.int64), indices: wp.array(dtype=wp.int32), depth: wp.array(dtype=F),
        stiffness: wp.array(dtype=F), slaves: wp.array(dtype=wp.int32),
        x: wp.array(dtype=V), v: wp.array(dtype=V), mass: wp.array(dtype=D), status: wp.array(dtype=wp.int32),
        dt_old: D, vis_n: F, mu: F, normal: wp.array(dtype=wp.vec3d), tangent: wp.array(dtype=wp.vec3d),
        nodal_k: wp.array(dtype=D), dt_min: wp.array(dtype=F), interval: wp.array(dtype=F),
        nodal_kc: wp.array(dtype=wp.vec2d), start: wp.array(dtype=V), predicted: wp.array(dtype=V),
        bc_mask: wp.array(dtype=wp.int32), phases: int, prior_n: wp.array(dtype=wp.vec3d),
        prior_t: wp.array(dtype=wp.vec3d), sweep: bool, wall: wp.array(dtype=wp.vec2d),
        main_gap: wp.array(dtype=F), slave_gap: wp.array(dtype=F), slave_stiffness: wp.array(dtype=F),
        mode: int, kmin: D, kmax: D, fixed: D, normals: wp.array(dtype=wp.vec3d), potential: wp.array(dtype=D),
        other_conn: wp.array2d(dtype=wp.int32), other_ptr: wp.array(dtype=wp.int64),
        other_index: wp.array(dtype=wp.int32), other_active: wp.array(dtype=wp.int32), secondary_shell: bool,
        half: wp.array(dtype=F), components: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        n = slaves[i]
        if status[2] != 0 or n < 0:
            return
        m = mass[n]
        if m <= D(0.0) and (bc_mask[n] & 7) != 7:
            return
        horizon = interval[0]
        shifted = x[n] - x[reference]
        drift = horizon * (start[n] - start[reference])
        kick = horizon * (predicted[n] - predicted[reference])
        pad = F(9.5367431640625e-7) * (wp.abs(shifted) + wp.abs(drift) + wp.abs(kick))
        if sweep and wall.shape[0] > 0:
            pad += V(F(wall[n][0] + D(horizon) * wall[n][1]) * F(1.0000009536743164))
        lo = wp.vec3f(wp.min(shifted, shifted + wp.min(drift, kick)) - pad)
        hi = wp.vec3f(wp.max(shifted, shifted + wp.max(drift, kick)) + pad)
        if not wp.isfinite(lo) or not wp.isfinite(hi) or not wp.isfinite(pad):
            report_contact_error(status, 9)
            return
        skip = int(0)
        batch, size = _candidate_batch(bvh, lo, hi, skip)
        slot = int(0)
        while slot < size:
            s = batch[slot]
            slot += 1
            if slot == _BATCH_SIZE:
                skip += _BATCH_SIZE
                batch, size = _candidate_batch(bvh, lo, hi, skip)
                slot = 0
            if active[s] == 0 or excluded(indptr, indices, n, s):
                continue
            ids = _nodes(conn, s)
            sg = D(slave_gap[i])
            speed = D(0.0)
            shift = D(0.0)
            travel = D(0.0)
            scale = wp.abs(wp.vec3d(x[n]))
            if sweep:
                # Displacement of any material point is bounded by the
                # maximum vertex-relative travel at either predictor endpoint.
                # A solid may cross its zero-gap plane, but cannot jump over
                # the entire capture band. Shells retain a half-clearance
                # bound to prevent crossing the physical midsurface.
                for a in range(4):
                    j = ids[a]
                    if j >= 0:
                        scale = wp.max(scale, wp.abs(wp.vec3d(x[j])))
                        relative = wp.max(wp.length(wp.vec3d(start[n]) - wp.vec3d(start[j])),
                                          wp.length(wp.vec3d(predicted[n]) - wp.vec3d(predicted[j])))
                        if wall.shape[0] > 0:
                            extra = wall[n] + wall[j]
                            shift = wp.max(shift, extra[0])
                            relative += extra[1]
                        speed = wp.max(speed, relative)
                travel = D(horizon) * speed
                if shift + travel == D(0.0):
                    continue
            # BVH boxes also cover both predictor endpoints and use f32.
            # For solids a tighter current-coordinate box can rule out
            # both an active signed foot and entry during this drift.
            if sg == D(0.0) and main_gap[ids[0]] == F(0.0):
                if _outside_box(x, n, ids, wp.max(D(depth[s]), shift + travel)):
                    continue
            two_sided = half[s] > F(0.0)
            axis, w, d, inside, dist, g = project(x, n, ids, main_gap, sg, normals, two_sided, bc_mask)
            if (not wp.isfinite(axis) or wp.dot(axis, axis) == D(0.0) or not wp.isfinite(w)
                    or not wp.isfinite(d) or not wp.isfinite(dist)):
                report_contact_error(status, 8)
                return
            hit = _eligible(d, inside, g, D(depth[s]), two_sided) and d < D(0.0)
            if not hit and (not sweep or dist > g + shift + travel):
                continue
            budget = D(0.0)
            resolution = D(0.0)
            if sweep:
                budget = D(0.5) * D(depth[s])
                if two_sided:
                    budget = D(0.5) * dist
                elif hit:
                    budget = D(0.5) * (D(depth[s]) + d + g)
                resolution = D(epsilon) * (D(depth[s]) + wp.dot(scale, wp.abs(axis)))
                # Live stiffness was assembled in the force pass. If neither
                # endpoint can limit the drift, ownership has no work to do.
                if hit and budget > resolution and shift + travel <= budget:
                    continue
            if not two_sided and not secondary_shell and not _opposing(x, n, axis, other_conn, other_ptr, other_index, other_active):
                continue
            if inside and shadowed(bvh, wp.vec3d(shifted), wp.vec3d(pad), components,
                                   conn, active, indptr, indices, x, n, s, ids, axis, d, dist,
                                   main_gap, sg, normals, depth, half, bc_mask,
                                   other_conn, other_ptr, other_index, other_active, secondary_shell):
                continue
            if sweep:
                # A finite penalty cannot stop arbitrary impact energy
                # within a finite skin. Never drop a live pair at the back
                # of its capture band or spin on an unrepresentable drift.
                if shift >= budget or budget <= resolution:
                    report_contact_error(status, 7)
                    return
                if shift + travel > budget:
                    step = F((budget - shift) / speed)
                    if not wp.isfinite(step) or step <= F(0.0):
                        report_contact_error(status, 7)
                        return
                    wp.atomic_min(dt_min, 0, step)
                if hit:
                    continue
            k = _pair_stiffness(D(stiffness[s]), D(slave_stiffness[i]), mode, kmin, kmax, fixed)
            mm = D(0.0)
            velocity = wp.vec3d()
            for a in range(4):
                j = ids[a]
                if j >= 0:
                    mm += w[a] * mass[j]
                    velocity += w[a] * (wp.vec3d(v[n]) - wp.vec3d(v[j]))
            force, friction, stability, kc = _pair_response(
                m, mm, k, -d, velocity, axis, D(vis_n), D(mu), dt_old, sweep, D(1.0))
            if (not wp.isfinite(kc) or k <= D(0.0) or not wp.isfinite(stability)
                    or not wp.isfinite(V(force)) or not wp.isfinite(V(friction))):
                report_contact_error(status, 7)
                return
            # Keep diagnosing other candidates, but never load a failed step.
            if contact_status(status) >= 5:
                continue
            if not sweep:
                energy = D(0.5) * k * d * d
                old = wp.atomic_add(potential, 0, energy)
                if not wp.isfinite(old + energy):
                    report_contact_error(status, 7)
                    return
            _scatter(n, D(1.0), force, friction, stability, kc, normal, tangent, nodal_k, nodal_kc,
                     phases, prior_n, prior_t, sweep)
            for a in range(4):
                if ids[a] >= 0:
                    _scatter(ids[a], -w[a], force, friction, stability, kc, normal, tangent, nodal_k, nodal_kc,
                             phases, prior_n, prior_t, sweep)

    return symmetric
