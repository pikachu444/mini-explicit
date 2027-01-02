# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant, original work copyright Altair Engineering Inc., Siemens
# (2026) and OpenCourant contributors, GNU AGPL v3.
#   starter/source/materials/mat/mat032/hm_read_mat32.F
#   starter/source/materials/mat/mat043/hm_read_mat43.F
#   engine/source/materials/mat/mat032/m32elas.F
#   engine/source/materials/mat/mat032/m32plas.F
#   engine/source/materials/mat/mat043/sigeps43c.F
#   engine/source/elements/shell/coque/ccoef3.F
#   engine/source/elements/sh3n/coque3n/c3coef3.F

"""Associated Hill 1948 return for native plane-stress shells.

For s=(s11,s22,t12), q²=sᵀMs and engineering shear strain, solve
s=s_trial-C M s dp/q, q=Y(p+dp). The two transverse shears stay elastic.
The section applies the shear correction symmetrically to rates and forces.
Like the iterative OpenCourant projection, diagonalize the in-plane problem.
Evaluate the actual hardening curve throughout the solve instead of freezing
its tangent at the start of the increment.

The three state columns are p [-], dp/dt [1/s] and material rate [1/s].
See the individual law modules for the input parameter tables.
"""

import math
from typing import Any

import numpy as np
import warp as wp

from miniexp.materials.base import MaterialLawSpec, midpoint_work
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


def pack_elastic(mat: Any, p: Any, prec: Precision) -> None:
    """Factor the Hill metric once per material, off the critical path."""
    mat.validate()
    r = (mat.r00 + 2 * mat.r45 + mat.r90) / 4
    h = r / (1 + r)
    a, b = h * (1 + 1 / mat.r00), h * (1 + 1 / mat.r90)
    c = h * (2 * mat.r45 + 1) * (1 / mat.r00 + 1 / mat.r90)
    metric = np.array([[a, -h, 0], [-h, b, 0], [0, 0, c]])
    if mat.iyield == 1:
        metric /= a
    nu = mat.nu
    g = mat.E / (2 * (1 + nu))
    # Tᵀ T = M and T C Tᵀ = 3G diag(modes), including engineering shear.
    elastic = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    elastic *= 2 / (3 * (1 - nu))
    try:
        root = np.linalg.cholesky(metric).T
        modes, axes = np.linalg.eigh(root @ elastic @ root.T)
        basis = axes.T @ root
        inverse = np.linalg.inv(basis)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Hill coefficients give a singular yield metric") from exc
    # Bound elastic energy for all membrane modes including biaxial strain.
    # The native uniaxial speeds sqrt(E/rho) (32 Starter) and
    # sqrt(E/((1-nu²) rho)) (43 Engine) are insufficient for this bound.
    speed = math.sqrt(max(mat.E / (1 - abs(nu)), 2 * g) / mat.rho)
    with np.errstate(over="ignore"):
        values = np.asarray([mat.E, mat.rho, g, speed, *modes], dtype=prec.np_float)
        transforms = np.asarray([basis, inverse], dtype=prec.np_float)
    if (not np.isfinite(values).all() or np.any(values <= 0)
            or not np.isfinite(transforms).all() or abs(prec.np_float(nu)) >= 1):
        raise ValueError(f"Hill parameters not representable in {prec.name}")
    p.E, p.rho, p.nu, p.G, p.c_dil = mat.E, mat.rho, nu, g, speed
    p.basis = prec.wp_mat33(*basis.ravel())
    p.inverse = prec.wp_mat33(*inverse.ravel())
    p.modes = prec.wp_vec3(*modes)


@wp.func
def _point(t: wp.float64, z: wp.vec3d, w: wp.vec3d, three_g: wp.float64):
    # t=3G dp/(q+3G dp). In these coordinates s_eq=||z/(1-t+t*w)||,
    # dp=t*s_eq/(3G), q=(1-t)*s_eq. At t=1 the trial stress is exhausted:
    # dp_hi=||z/w||/(3G) unconditionally, even for vanishing flow stress.
    # The J2 bound ||z||/(3G) would miss roots for modes below unity.
    u = wp.float64(1.0) - t
    den = wp.vec3d(u) + w * t
    v = wp.cw_div(z, den)
    norm = wp.length(v)
    weights = wp.cw_div(wp.cw_mul(v, v), den) / norm
    dq = -wp.dot(w, weights)
    ddp = (weights[0] + weights[1] + weights[2]) / three_g
    return u * norm, t * norm / three_g, dq, ddp, v * u


@wp.func
def _boundary(lo: wp.float64, hi: wp.float64, z: wp.vec3d, w: wp.vec3d,
              three_g: wp.float64, target: wp.float64, slope: wp.float64):
    # dp(t) increases. dq/dp is -3G times a weighted mean of w_i with
    # weights z_i²/(1-t+t*w_i)^3, hence also increases. A linear softening
    # segment can contain two roots. Split at its minimum to find the first.
    a, b = lo, hi
    for _ in range(60):
        mid = (a + b) * wp.float64(0.5)
        if mid == a or mid == b:
            break
        q, dp, dq, ddp, stress = _point(mid, z, w, three_g)
        if (dp < target if slope == wp.float64(0.0) else dq < slope * ddp):
            a = mid
        else:
            b = mid
    return a, b


def make_hill_spec(prec: Precision, name: str, Params: Any, pack: Any,
                   flow: Any, pack_block: Any = None, *, membrane_speed: Any = None,
                   elastic_stabilization: bool = False) -> MaterialLawSpec:
    """Flow returns the stress, tangent and next strain knot (-1 if none)."""
    f_t, m_t = prec.wp_float, prec.wp_mat33
    tabulated = pack_block is not None
    check_storage = tabulated and prec.name == "float32"
    storage_rtol = 8.0 * float(np.finfo(prec.np_float).eps)

    @wp.func
    def project(z: wp.vec3d, ep: wp.float64, rate: wp.float64, p: Params,
                data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32)):
        w = wp.vec3d(p.modes)
        three_g = wp.float64(3.0) * wp.float64(p.G)
        lo, hi = wp.float64(0.0), wp.float64(1.0)
        # A tuple assignment with ep aliases the input in Warp's loop SSA.
        # Advancing the segment must never shift the increment's origin.
        start = wp.float64(ep)
        stop = wp.float64(-1.0)
        if wp.static(tabulated):
            qmax, dp_max, dqmax, dmax, zmax = _point(hi, z, w, three_g)
            while lo < wp.float64(1.0):
                sy, h, knot = flow(start, rate, p, data, meta)
                if not wp.isfinite(sy) or not wp.isfinite(h):
                    return z, wp.float64(0.0), wp.int32(0)
                left, end = wp.float64(1.0), wp.float64(1.0)
                stop = ep + dp_max
                if knot > start and knot - ep < dp_max:
                    stop = knot
                    left, end = _boundary(lo, end, z, w, three_g, knot - ep, wp.float64(0.0))
                    if left <= lo or end == wp.float64(1.0):
                        return z, wp.float64(0.0), wp.int32(0)
                hi = end
                before = left
                if h < wp.float64(0.0):
                    before, hi = _boundary(lo, end, z, w, three_g, wp.float64(0.0), h)
                q, dp, dq, ddp, zz = _point(hi, z, w, three_g)
                # Query the exact tabulated ordinate at the knot, including
                # rate blending. ep+dp at the upper t bound can already be on
                # the next branch, whose slope is unrestricted.
                pos = stop if hi == end else wp.clamp(ep + dp, start, stop)
                y, slope, nxt = flow(pos, rate, p, data, meta)
                if not wp.isfinite(y) or not wp.isfinite(q):
                    return z, wp.float64(0.0), wp.int32(0)
                # The trial residual is positive and we only skip segments
                # with a strictly positive minimum. A small positive gap is
                # never evidence of a root. At a knot, q(end) is a lower
                # bound on q(stop), so certify the other side as well.
                if q <= wp.max(wp.float64(0.0), y):
                    if hi == end and dp > stop - ep and end < wp.float64(1.0):
                        q_left, dl, dql, ddl, zl = _point(left, z, w, three_g)
                        if not wp.isfinite(q_left) or q_left > y:
                            return z, wp.float64(0.0), wp.int32(0)
                    elif hi < end and (ep + dp < start or ep + dp > stop):
                        return z, wp.float64(0.0), wp.int32(0)
                    break
                if h < wp.float64(0.0):
                    # q and Y both decrease. q(hi)-Y(before) bounds the
                    # unresolved minimum from below, even at a sharp corner.
                    qa, da, dqa, dda, za = _point(before, z, w, three_g)
                    ya, ha, ka = flow(wp.clamp(ep + da, start, stop), rate, p, data, meta)
                    if not wp.isfinite(ya) or q <= ya:
                        return z, wp.float64(0.0), wp.int32(0)
                # At full relaxation an extrapolated negative strength is
                # clipped to zero. Check this endpoint after earlier roots.
                if end == wp.float64(1.0):
                    y_end, h_end, k_end = flow(stop, rate, p, data, meta)
                    if not wp.isfinite(y_end) or y_end > wp.float64(0.0):
                        return z, wp.float64(0.0), wp.int32(0)
                    hi = end
                    break
                # Keep the lower side so a root just after the knot cannot
                # be skipped. Overlapping knot brackets fail closed above.
                lo = left
                start = knot

        # Apply the stress tolerance only inside the certified bracket.
        tol = wp.float64(1.0e-12) * wp.length(z)
        t = hi
        if wp.static(tabulated):
            if hi < wp.float64(1.0):
                t = (lo + hi) * wp.float64(0.5)
        for it in range(96):
            q_t, dep, dq_t, ddep, returned = _point(t, z, w, three_g)
            if wp.static(tabulated):
                if ep + dep < start or ep + dep > stop:
                    break
            y_t, tangent, next_knot = flow(ep + dep, rate, p, data, meta)
            if not wp.isfinite(y_t) or not wp.isfinite(dep):
                break
            residual = q_t - wp.max(wp.float64(0.0), y_t)
            if wp.abs(residual) <= tol:
                if wp.static(check_storage):
                    # Distinct packed knots can still bracket a root that
                    # cannot be stored. Check the same p and rate that the
                    # next yield query will read, before committing history.
                    saved_y, saved_h, saved_k = flow(
                        wp.float64(f_t(ep + dep)), wp.float64(f_t(rate)), p, data, meta)
                    gap = wp.abs(q_t - wp.max(wp.float64(0.0), saved_y))
                    if not wp.isfinite(saved_y) or gap > tol + wp.float64(storage_rtol) * q_t:
                        break
                return returned, dep, wp.int32(1)
            if residual > wp.float64(0.0):
                lo = t
            else:
                hi = t
            df = dq_t - tangent * ddep
            candidate = wp.float64(-1.0)
            if df < wp.float64(0.0):
                candidate = t - residual / df
            if candidate <= lo or candidate >= hi or it % 4 == 3:
                candidate = (lo + hi) * wp.float64(0.5)
            t = candidate
        return z, wp.float64(0.0), wp.int32(0)

    @wp.func
    def update_stress(sig: m_t, D: m_t, dt: f_t, p: Params, state: wp.array2d(dtype=f_t),
                      ip: wp.int32, data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32)):
        if dt <= f_t(0.0):
            return sig, f_t(0.0), wp.int32(1)
        ep = wp.float64(state[ip, 0])
        if ep < wp.float64(0.0) or not wp.isfinite(ep):
            return sig, f_t(0.0), wp.int32(0)
        d = wp.mat33d(D)
        nu = wp.float64(p.nu)
        normal = wp.float64(dt) * wp.float64(p.E) / (wp.float64(1.0) - nu * nu)
        shear = wp.float64(2.0) * wp.float64(p.G) * wp.float64(dt)
        trial = wp.vec3d(wp.float64(sig[0, 0]) + normal * (d[0, 0] + nu * d[1, 1]),
                         wp.float64(sig[1, 1]) + normal * (d[1, 1] + nu * d[0, 0]),
                         wp.float64(sig[0, 1]) + shear * d[0, 1])
        z = wp.mat33d(p.basis) * trial
        q = wp.length(z)
        # Maximum absolute principal in-plane rate (sigeps43c.F:181-184).
        rate = wp.float64(0.5) * (wp.abs(d[0, 0] + d[1, 1]) + wp.length(
            wp.vec2d(d[0, 0] - d[1, 1], wp.float64(2.0) * d[0, 1])))
        y, h, knot = flow(ep, rate, p, data, meta)
        if not wp.isfinite(q) or not wp.isfinite(y) or not wp.isfinite(f_t(rate)):
            return sig, f_t(0.0), wp.int32(0)
        dep = wp.float64(0.0)
        s = trial
        if q > wp.max(y, wp.float64(0.0)):
            new_z, inc, ok = project(z, ep, rate, p, data, meta)
            if ok == 0:
                return sig, f_t(0.0), wp.int32(0)
            dep = inc
            s = wp.mat33d(p.inverse) * new_z
        xz = f_t(wp.float64(sig[0, 2]) + shear * d[0, 2])
        yz = f_t(wp.float64(sig[1, 2]) + shear * d[1, 2])
        new = m_t(f_t(s[0]), f_t(s[2]), xz, f_t(s[2]), f_t(s[1]), yz, xz, yz, f_t(0.0))
        work = f_t(midpoint_work(sig, new, D, dt))
        ep_dot = f_t(dep / wp.float64(dt))
        if (not wp.isfinite(new) or not wp.isfinite(work)
                or not wp.isfinite(ep_dot) or not wp.isfinite(f_t(ep + dep))):
            return sig, f_t(0.0), wp.int32(0)
        state[ip, 0] = f_t(ep + dep)
        state[ip, 1] = ep_dot
        state[ip, 2] = f_t(rate)
        return new, work, wp.int32(1)

    @wp.func
    def sound_speed(p: Params) -> f_t:
        return p.c_dil

    @wp.func
    def tangent_shear(p: Params, state: wp.array2d(dtype=f_t), ip: wp.int32) -> f_t:
        return p.G

    @wp.func
    def yield_stress(p: Params, state: wp.array2d(dtype=f_t), ip: wp.int32,
                     data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32)) -> f_t:
        y, h, k = flow(wp.float64(state[ip, 0]), wp.float64(state[ip, 2]), p, data, meta)
        return f_t(wp.max(y, wp.float64(0.0)))

    @wp.func
    def hardening_modulus(p: Params, state: wp.array2d(dtype=f_t), ip: wp.int32,
                          data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32)) -> f_t:
        y, h, k = flow(wp.float64(state[ip, 0]), wp.float64(state[ip, 2]), p, data, meta)
        return f_t(h)

    @wp.func
    def qeph_poisson(p: Params) -> f_t:
        return p.nu

    return MaterialLawSpec(
        law_type=name, n_state=3, n_plastic_state=3, is_plane_stress=True,
        qeph_poisson=qeph_poisson, qeph_elastic_stabilization=elastic_stabilization,
        membrane_speed=membrane_speed,
        param_struct=Params, pack_params=pack, pack_block_params=pack_block,
        update_stress=update_stress, sound_speed=sound_speed, tangent_shear=tangent_shear,
        yield_stress=yield_stress, hardening_modulus=hardening_modulus,
    )
