# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/elements/sh3n/coque3n/c3coef3.F
#   - engine/source/elements/shell/coque/shell_strain_material_kernel.cu
#   - engine/source/elements/sh3n/coquedk/cncoef3.F
#   - engine/source/materials/mat_share/mulawc.F90
#   - engine/source/materials/mat/mat002/m2cplr.F
#   - engine/source/elements/shell/coquez/czfintn.F
#   - engine/source/elements/shell/coquez/czforc3.F
#   - engine/source/elements/shell/coqini.F
#   - engine/source/elements/shell/coque/layini.F
#   - starter/source/elements/shell/coque/corthdir.F
#   - engine/source/materials/mat/mat025/mat25_tsaiwu_c.F90
#   - engine/source/materials/mat/mat025/sigeps25c.F
#   - engine/source/elements/sh3n/coque3n/c3dt3.F
#   - engine/source/elements/shell/coque/cforc3.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Integrate shell stress resultants and latch failed fibers on the device."""

from typing import Any

import warp as wp

from miniexp.elements._shell_common import (
    _get_prop_struct, make_gauss_pt, make_plane_stress_evaluator, stress_norm,
)
from miniexp.materials.base import midpoint_work

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def add_deletion_work(
    work: wp.float64, energy_buf: wp.array(dtype=wp.float64),
    status_buf: wp.array(dtype=wp.int32), eid: wp.int32,
):
    # Constitutive work was accepted before failure. Released resultants
    # do not generate further membrane damping or hourglass work.
    if wp.isfinite(work):
        wp.atomic_add(energy_buf, 0, work)
    else:
        wp.atomic_max(status_buf, 0, 1)
        wp.atomic_min(status_buf, 1, eid)


@wp.func
def courant_damping(d: Any):
    # OpenCourant engine/source/elements/sh3n/coquedk/cndt3.F:82-85.
    # The reciprocal form avoids cancellation for large damping.
    one = type(d)(1.0)
    return one / (wp.sqrt(one + d * d) + d)


def make_membrane_viscosity(prec, mat_spec, *, rotate_stress=False):
    """MULAWC 542–565, 3024–3054, 3096–3099. DM acts on resultants only."""
    f_t, vec3_t, mat33_t = prec.wp_float, prec.wp_vec3, prec.wp_mat33
    Result = wp.types.vector(length=8, dtype=f_t)

    MatParams = mat_spec.param_struct
    PropParams = _get_prop_struct(prec, mat_spec.is_plane_stress)
    membrane_speed = mat_spec.membrane_speed
    evolving = mat_spec.bt_wave_state is not None
    if not evolving and membrane_speed is None:
        raise ValueError(f"Membrane viscosity Dm is unsupported for {mat_spec.law_type}")

    @wp.func
    def rotate(stress: vec3_t, transform: mat33_t) -> vec3_t:
        zero = f_t(0.0)
        sig = mat33_t(stress[0], stress[2], zero, stress[2], stress[1], zero,
                      zero, zero, zero)
        out = transform * sig * wp.transpose(transform)
        return vec3_t(out[0, 0], out[1, 1], out[0, 1])

    @wp.func
    def add_viscosity(
        e: wp.int32, viscous: wp.array(dtype=vec3_t), rate: Result, res: Result,
        area: f_t, dt: f_t, mat: MatParams, prop: PropParams,
        old_to_mid: mat33_t, mid_to_cur: mat33_t,
        wave: vec3_t = vec3_t(),
    ) -> tuple[Result, wp.float64]:
        if dt <= f_t(0.0) or prop.dm == f_t(0.0):
            return res, wp.float64(0.0)
        if wp.static(evolving):
            ssp, rho, thk = wave[0], wave[1], wave[2]
        else:
            ssp = membrane_speed(mat, prop)
            rho, thk = mat.rho, prop.thickness
        dm = prop.dm
        # ONEP414 in common_source/modules/constant_mod.F is exactly 1.414.
        scale = f_t(1.414) * dm * ssp * wp.sqrt(area) * rho
        old = viscous[e]
        if wp.static(rotate_stress):
            old = rotate(old, old_to_mid)
        new = scale * vec3_t(rate[0] + f_t(0.5) * rate[1], rate[1] + f_t(0.5) * rate[0],
                             rate[2] / f_t(3.0))
        de = wp.vec3d(wp.float64(rate[0]), wp.float64(rate[1]), wp.float64(rate[2])) * wp.float64(dt)
        # MULAWC:565 defines vol0 from current area and initial thickness.
        vol = wp.float64(area) * wp.float64(thk)
        work = wp.float64(0.5) * vol * wp.dot(wp.vec3d(old) + wp.vec3d(new), de)
        if wp.static(rotate_stress):
            new = rotate(new, mid_to_cur)
        viscous[e] = new
        result = res
        for i in range(3):
            result[i] = res[i] + thk * new[i]
        return result, work

    return add_viscosity


def make_section(mat_spec, call_mat_update, fail_spec, prec, hg_cols, *, rotate_stress=False,
                 type1_integration=False, thickness_index=None):
    """Return an integrator with outcomes 0 rollback, 1 active, 2 accepted deletion."""
    f_t, mat33_t, vec3_t = prec.wp_float, prec.wp_mat33, prec.wp_vec3
    MatParams, FailParams = mat_spec.param_struct, fail_spec.param_struct
    oriented = mat_spec.is_plane_stress
    PropParams = _get_prop_struct(prec, oriented)
    n_state, n_fail = mat_spec.n_state, fail_spec.n_fail_state
    State = wp.types.vector(length=max(1, n_state), dtype=f_t)
    # Two Gauss samples per ply integrate Q, zQ and z^2 Q exactly within
    # each layer. Native midpoint slices differ for bending/nonlinear states.
    History = wp.types.matrix(shape=(18 if oriented else 9, 9 + n_state + n_fail), dtype=f_t)
    Result = wp.types.vector(length=8, dtype=f_t)
    mat_g, fail_check = mat_spec.tangent_shear, fail_spec.check_failure
    progressive = fail_spec.progressive_shell_rupture
    in_plane_failure = fail_spec.shell_in_plane_stress
    physical_hg = hg_cols == 12 and not mat_spec.qeph_elastic_stabilization
    plastic_hg = physical_hg and mat_spec.n_plastic_state > 0
    flow_stress = mat_spec.yield_stress
    has_flow = physical_hg and flow_stress is not None
    hard_mod = mat_spec.hardening_modulus
    has_hard = physical_hg and hard_mod is not None
    elastic_shear = type1_integration and mat_spec.elastic_transverse_shear
    trial_factors = mat_spec.shell_trial_factors
    trial_hg = type1_integration and plastic_hg and trial_factors is not None
    rate_update = mat_spec.type1_rate_update if type1_integration else None
    use_section_rate = rate_update is not None
    gauss_pt = make_gauss_pt(prec)
    eval_plane_stress_ip = None if oriented else make_plane_stress_evaluator(
        mat_spec, call_mat_update, prec, rate_update=rate_update, thickness_index=thickness_index,
    )

    @wp.func
    def rate_squared(x: f_t, y: f_t, shear: f_t) -> f_t:
        return x*x + y*y + x*y + f_t(0.25)*shear*shear

    @wp.func
    def linear_point(n: wp.int32, k: wp.int32) -> tuple[f_t, f_t, f_t]:
        # COQINI, LAYINI and MULAWC:767-779,2811-2820. Integrate the
        # piecewise-linear stress and its first moment independently.
        if n == 1:
            return f_t(0.0), f_t(1.0), f_t(0.0)
        h = f_t(1.0) / f_t(n - 1)
        xi = f_t(2*k - (n - 1)) * f_t(0.5) * h
        if k == 0 or k == n - 1:
            return xi, h * f_t(0.5), xi * h * (f_t(0.5) - h / f_t(3.0))
        return xi, h, xi * h

    @wp.func
    def mises(sig: mat33_t) -> wp.float64:
        full = wp.mat33d(sig)
        dev = full - wp.trace(full) / wp.float64(3.0) * wp.identity(n=3, dtype=wp.float64)
        return wp.sqrt(wp.float64(1.5)) * stress_norm(dev)

    @wp.func
    def ply_frame(axis: vec3_t, c: f_t, s: f_t) -> mat33_t:
        # CORTHDIR: positive phi rotates about the oriented shell normal.
        # Rows map element components to material components, including
        # the xz/yz pair. The inverse is the transpose, also for bending.
        x = axis[0] * c - axis[1] * s
        y = axis[1] * c + axis[0] * s
        zero = f_t(0.0)
        return mat33_t(x, y, zero, -y, x, zero, zero, zero, f_t(1.0))

    @wp.func
    def symmetric(t: mat33_t) -> mat33_t:
        # The two dot products for a rotated shear may differ by an ulp.
        # Use the same components as the section resultant and flow law.
        return mat33_t(t[0, 0], t[0, 1], t[0, 2],
                       t[0, 1], t[1, 1], t[1, 2],
                       t[0, 2], t[1, 2], t[2, 2])

    @wp.func
    def native_update(
        sig: mat33_t, rate: mat33_t, latched: wp.int32, dt: f_t,
        mat_p: MatParams, state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[mat33_t, f_t, wp.int32]:
        if wp.static(progressive):
            if latched != 0:
                # MAT25_TSAIWU_C:224-235. Already failed points no longer
                # update the plastic history. Their residual stress still
                # contributes work over subsequent strain increments.
                decayed = f_t(0.8) * sig
                for i in range(3):
                    for j in range(3):
                        if wp.abs(decayed[i, j]) < f_t(1.0e-20):
                            decayed[i, j] = f_t(0.0)
                return decayed, f_t(midpoint_work(sig, decayed, rate, dt)), wp.int32(1)
        return call_mat_update(
            sig, rate, mat33_t(), wp.identity(n=3, dtype=f_t),
            dt, mat_p, state, ip, aux_f, aux_i,
        )

    @wp.func
    def integrate(
        e: wp.int32, elem_ids: wp.array(dtype=wp.int32), rate: Result,
        area: f_t, dt_old: f_t, max_ipts: wp.int32, prop_p: PropParams,
        mat_p: MatParams, fail_p: FailParams, aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32), active: wp.array(dtype=wp.int32),
        stress: wp.array(dtype=mat33_t), state: wp.array2d(dtype=f_t),
        fail_state: wp.array2d(dtype=f_t), hg_state: wp.array2d(dtype=f_t),
        status_buf: wp.array(dtype=wp.int32), old_to_mid: mat33_t, mid_to_cur: mat33_t,
        axis: vec3_t = vec3_t(1.0, 0.0, 0.0),
    ) -> tuple[Result, wp.float64, vec3_t, wp.int32]:
        d_exx, d_eyy, d_gxy = rate[0], rate[1], rate[2]
        d_kxx, d_kyy, d_kxy = rate[3], rate[4], rate[5]
        d_gxz, d_gyz = rate[6], rate[7]
        n_ipts = prop_p.n_ipts
        if wp.static(thickness_index is not None):
            thk = prop_p.thickness * (f_t(1.0) + state[e * max_ipts, thickness_index])
        else:
            thk = prop_p.thickness
        section_rate = f_t(0.0)
        if wp.static(use_section_rate):
            # CZFORC3:579-588 integrates the squared rate through thickness.
            # Both shear and twist here are engineering rates.
            membrane = rate_squared(d_exx, d_eyy, d_gxy)
            bending = rate_squared(d_kxx, d_kyy, d_kxy)
            section_rate = wp.sqrt(f_t(4.0)*membrane/f_t(3.0) + thk*thk*bending/f_t(9.0))
        live_wt, etse_sum, sigy_sum = f_t(0.0), f_t(0.0), wp.float64(0.0)
        fac_b = f_t(1.0)
        s_sh = wp.sqrt(prop_p.ashear) if n_ipts > 1 else f_t(0.0)
        d_xz_in = s_sh * f_t(0.5) * d_gxz
        d_yz_in = s_sh * f_t(0.5) * d_gyz

        n_xx = f_t(0.0)
        n_yy = f_t(0.0)
        n_xy = f_t(0.0)
        q_xz = f_t(0.0)
        q_yz = f_t(0.0)
        m_xx = f_t(0.0)
        m_yy = f_t(0.0)
        m_xy = f_t(0.0)
        dE_int = wp.float64(0.0)
        n_failed = wp.int32(0)
        history = History()

        for k in range(n_ipts):
            ip = e * max_ipts + k
            # A later fiber can reject the whole section. Save the original
            # tensor before rotating it, including any latched fiber.
            sig_old = stress[ip]
            if dt_old > f_t(0.0):
                for i in range(3):
                    for j in range(3):
                        history[k, 3*i+j] = sig_old[i, j]
                for c in range(wp.static(n_state)):
                    history[k, 9+c] = state[ip, c]
                for c in range(wp.static(n_fail)):
                    history[k, 9+n_state+c] = fail_state[ip, c]
            latched = wp.int32(0)
            if wp.static(n_fail) >= 1 and fail_state[ip, 0] >= f_t(1.0):
                if wp.static(progressive):
                    latched = wp.int32(1)
                else:
                    stress[ip] = mat33_t(f_t(0.0))
                    n_failed = n_failed + 1
                    continue
            if wp.static(type1_integration):
                xi, wt_gl, wm = linear_point(n_ipts, k)
                z_k, wt_k = thk * xi, thk * wt_gl
                moment_wt = thk * thk * wm
            elif wp.static(oriented):
                z_k, wt_k = prop_p.points[k, 0], prop_p.points[k, 1]
                wt_gl = wt_k / thk
                moment_wt = wt_k * z_k
            else:
                zeta, wt_gl = gauss_pt(n_ipts, k)
                z_k = f_t(0.5) * thk * zeta
                wt_k = f_t(0.5) * thk * wt_gl
                moment_wt = wt_k * z_k

            etse = f_t(1.0)
            sigy = f_t(0.0)
            if wp.static(has_flow):
                sigy = flow_stress(mat_p, state, ip, aux_f, aux_i)
            if dt_old > f_t(0.0):
                if wp.static(rotate_stress):
                    sig_old = old_to_mid * sig_old * wp.transpose(old_to_mid)
                old_st = State()
                for c in range(wp.static(n_state)):
                    old_st[c] = history[k, 9+c]

                d_xx_k = d_exx + z_k * d_kxx
                d_yy_k = d_eyy + z_k * d_kyy
                d_xy_k = f_t(0.5) * (d_gxy + z_k * d_kxy)
                if wp.static(oriented):
                    r = ply_frame(axis, prop_p.points[k, 2], prop_p.points[k, 3])
                    d = mat33_t(d_xx_k, d_xy_k, d_xz_in,
                                d_xy_k, d_yy_k, d_yz_in,
                                d_xz_in, d_yz_in, f_t(0.0))
                    sig_ply_old = symmetric(r * sig_old * wp.transpose(r))
                    sig_new, d_ie_ip, ok_ip = native_update(
                        sig_ply_old, symmetric(r * d * wp.transpose(r)),
                        latched, dt_old, mat_p, state, ip, aux_f, aux_i,
                    )
                    if not (wp.isfinite(sig_old) and wp.isfinite(sig_new) and wp.isfinite(d_ie_ip)):
                        ok_ip = wp.int32(0)
                else:
                    g_ref_ip = mat_g(mat_p, state, ip)
                    # M2CPLR:123-127,233-239,365-374. The return sees only
                    # in-plane stresses. Preserve the full trial for rollback.
                    trial = sig_old
                    dxz, dyz = d_xz_in, d_yz_in
                    if wp.static(elastic_shear):
                        trial[0, 2] = f_t(0.0)
                        trial[2, 0] = f_t(0.0)
                        trial[1, 2] = f_t(0.0)
                        trial[2, 1] = f_t(0.0)
                        dxz, dyz = f_t(0.0), f_t(0.0)
                    sig_new, d_ie_ip, ok_ip = eval_plane_stress_ip(
                        trial, d_xx_k, d_yy_k, d_xy_k, dxz, dyz,
                        dt_old, g_ref_ip, mat_p, state, ip, aux_f, aux_i, old_st, section_rate,
                    )
                    if wp.static(elastic_shear):
                        tx = sig_old[0, 2] + f_t(2.0)*g_ref_ip*d_xz_in*dt_old
                        ty = sig_old[1, 2] + f_t(2.0)*g_ref_ip*d_yz_in*dt_old
                        sig_new[0, 2] = tx
                        sig_new[2, 0] = tx
                        sig_new[1, 2] = ty
                        sig_new[2, 1] = ty
                        if not wp.isfinite(sig_new):
                            ok_ip = wp.int32(0)
                if wp.static(thickness_index is not None):
                    updated = prop_p.thickness * (f_t(1.0) + state[ip, thickness_index])
                    if not wp.isfinite(updated) or updated <= f_t(0.0):
                        ok_ip = wp.int32(0)
                if ok_ip == 0:
                    for prev in range(k + 1):
                        idx = e * max_ipts + prev
                        saved = mat33_t()
                        for i in range(3):
                            for j in range(3):
                                saved[i, j] = history[prev, 3*i+j]
                        stress[idx] = saved
                        for c in range(wp.static(n_state)):
                            state[idx, c] = history[prev, 9+c]
                        for c in range(wp.static(n_fail)):
                            fail_state[idx, c] = history[prev, 9+n_state+c]
                    wp.atomic_max(status_buf, 0, 4)
                    wp.atomic_min(status_buf, 3, elem_ids[e])
                    return Result(), wp.float64(0.0), vec3_t(), wp.int32(0)

                dE_int = dE_int + wp.float64(area) * wp.float64(wt_k) * wp.float64(d_ie_ip)
                if wp.static(type1_integration):
                    # The material work already includes wt_k*z_k times
                    # curvature. Replace that coefficient by the exact WM.
                    pair = wp.mat33d(sig_old) + wp.mat33d(sig_new)
                    power = pair[0, 0]*wp.float64(d_kxx) + pair[1, 1]*wp.float64(d_kyy)
                    power += pair[0, 1]*wp.float64(d_kxy)
                    diff = wp.float64(moment_wt) - wp.float64(wt_k)*wp.float64(z_k)
                    correction = wp.float64(0.5)*diff*power
                    if wp.static(elastic_shear):
                        correction += wp.float64(wt_k) * (
                            pair[0, 2]*wp.float64(d_xz_in) + pair[1, 2]*wp.float64(d_yz_in))
                    dE_int += wp.float64(area)*wp.float64(dt_old)*correction
                failure_stress = sig_new
                if wp.static(in_plane_failure):
                    # Transverse shear still contributes to work and resultants.
                    failure_stress = mat33_t(
                        sig_new[0, 0], sig_new[0, 1], f_t(0.0),
                        sig_new[1, 0], sig_new[1, 1], f_t(0.0),
                        f_t(0.0), f_t(0.0), f_t(0.0),
                    )
                event = fail_check(failure_stress, state, fail_state, ip, dt_old, fail_p)
                if wp.static(progressive):
                    # IOFF=6 counts a capped directional damage event (2)
                    # even if the other direction can still sustain load.
                    if latched != 0 or event == 1:
                        fail_state[ip, 0] = f_t(1.0)
                        n_failed = n_failed + 1
                    elif event == 2:
                        n_failed = n_failed + 1
                else:
                    if event != 0:
                        stress[ip] = mat33_t(f_t(0.0))
                        if wp.static(n_fail) >= 1:
                            fail_state[ip, 0] = f_t(1.0)
                        n_failed = n_failed + 1
                        continue
                if wp.static(oriented):
                    # Map the increment back, so roundoff in R^T R cannot
                    # rescale a prestress on every cycle of a long hold.
                    sig_new = sig_old + wp.transpose(r) * (sig_new - sig_ply_old) * r
                    sig_new[2, 2] = f_t(0.0)
                sigy_old = sigy
                if wp.static(trial_hg):
                    sigy, trial_h = trial_factors(mat_p, old_st[0], state, ip, aux_f, aux_i)
                elif wp.static(has_flow):
                    sigy = flow_stress(mat_p, state, ip, aux_f, aux_i)
                if wp.static(plastic_hg):
                    # Tangent ratio H/(H+E) in m2cplr.F:274-280 at fixed current
                    # material rate so strain-rate strengthening never adds HG stiffness.
                    dep = state[ip, 0] - old_st[0]
                    if dep > f_t(0.0):
                        if wp.static(trial_hg):
                            h = wp.float64(trial_h)
                            etse = f_t(h / (h + wp.float64(mat_p.E)))
                        elif wp.static(has_hard):
                            h_val = wp.float64(hard_mod(mat_p, state, ip, aux_f, aux_i))
                            etse = f_t(h_val / (h_val + wp.float64(mat_p.E))) if h_val > wp.float64(0.0) else f_t(0.0)
                        else:
                            dseq = mises(sig_new) - mises(sig_old)
                            if wp.static(has_flow):
                                dseq = wp.min(dseq, wp.float64(sigy) - wp.float64(sigy_old))
                            etse = f_t(0.0)
                            if dseq > wp.float64(0.0):
                                etse = f_t(dseq / (dseq + wp.float64(mat_p.E) * wp.float64(dep)))
                if wp.static(rotate_stress):
                    sig_new = mid_to_cur * sig_new * wp.transpose(mid_to_cur)
                if wp.static(oriented):
                    sig_new = symmetric(sig_new)
                stress[ip] = sig_new
            else:
                sig_new = sig_old

            if wp.static(physical_hg):
                if wp.static(trial_hg):
                    # MULAWC:2836-2845 averages trial factors by live count.
                    wt_gl = f_t(1.0)
                live_wt += wt_gl
                etse_sum += wt_gl * etse
                fac_b = wp.min(fac_b, etse)
                sigy_sum += wp.float64(wt_gl) * wp.float64(sigy)
            n_xx = n_xx + wt_k * sig_new[0, 0]
            n_yy = n_yy + wt_k * sig_new[1, 1]
            n_xy = n_xy + wt_k * sig_new[0, 1]
            q_xz = q_xz + wt_k * s_sh * sig_new[0, 2]
            q_yz = q_yz + wt_k * s_sh * sig_new[1, 2]
            m_xx = m_xx + moment_wt * sig_new[0, 0]
            m_yy = m_yy + moment_wt * sig_new[1, 1]
            m_xy = m_xy + moment_wt * sig_new[0, 1]

        # At full section failure, immediately release mass and forces per
        # solver deletion contract. SIGEPS25C instead fades element OFF.
        if dt_old > f_t(0.0) and n_failed >= n_ipts:
            active[e] = 0
            for k in range(n_ipts):
                stress[e * max_ipts + k] = mat33_t(f_t(0.0))
            for hc in range(wp.static(hg_cols)):
                hg_state[e, hc] = f_t(0.0)
            wp.atomic_max(status_buf, 2, 1)
            return Result(), dE_int, vec3_t(), wp.int32(2)

        fac_m, sigy_eff = f_t(1.0), f_t(1.0e30)
        if wp.static(physical_hg) and live_wt > f_t(0.0):
            fac_m = etse_sum / live_wt
            if wp.static(has_flow):
                sigy_eff = f_t(sigy_sum / wp.float64(live_wt))
        factors = vec3_t(fac_m, fac_b, sigy_eff)
        return Result(n_xx, n_yy, n_xy, m_xx, m_yy, m_xy, q_xz, q_yz), dE_int, factors, wp.int32(1)

    return integrate
