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
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Integrate shell stress resultants and latch failed fibers on the device."""

import warp as wp

from miniexp.elements._shell_common import (
    _get_prop_struct, make_gauss_pt, make_plane_stress_evaluator, stress_norm,
)

wp.set_module_options({"fuse_fp": False})


def make_section(mat_spec, call_mat_update, fail_spec, prec, hg_cols, *, rotate_stress=False):
    f_t, mat33_t, vec3_t = prec.wp_float, prec.wp_mat33, prec.wp_vec3
    MatParams, FailParams = mat_spec.param_struct, fail_spec.param_struct
    PropParams = _get_prop_struct(prec)
    n_state, n_fail = mat_spec.n_state, fail_spec.n_fail_state
    State = wp.types.vector(length=max(1, n_state), dtype=f_t)
    # All shell properties are validated for 1..9 points before launch.
    History = wp.types.matrix(shape=(9, 9 + n_state + n_fail), dtype=f_t)
    Result = wp.types.vector(length=8, dtype=f_t)
    mat_g, fail_check = mat_spec.tangent_shear, fail_spec.check_failure
    physical_hg = hg_cols == 12
    plastic_hg = physical_hg and mat_spec.n_plastic_state > 0
    flow_stress = mat_spec.yield_stress
    has_flow = physical_hg and flow_stress is not None
    hard_mod = mat_spec.hardening_modulus
    has_hard = physical_hg and hard_mod is not None
    gauss_pt = make_gauss_pt(prec)
    eval_plane_stress_ip = make_plane_stress_evaluator(mat_spec, call_mat_update, prec)

    @wp.func
    def mises(sig: mat33_t) -> wp.float64:
        full = wp.mat33d(sig)
        dev = full - wp.trace(full) / wp.float64(3.0) * wp.identity(n=3, dtype=wp.float64)
        return wp.sqrt(wp.float64(1.5)) * stress_norm(dev)

    @wp.func
    def integrate(
        e: wp.int32, elem_ids: wp.array(dtype=wp.int32), rate: Result,
        area: f_t, dt_old: f_t, max_ipts: wp.int32, prop_p: PropParams,
        mat_p: MatParams, fail_p: FailParams, aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32), active: wp.array(dtype=wp.int32),
        stress: wp.array(dtype=mat33_t), state: wp.array2d(dtype=f_t),
        fail_state: wp.array2d(dtype=f_t), hg_state: wp.array2d(dtype=f_t),
        status_buf: wp.array(dtype=wp.int32), old_to_mid: mat33_t, mid_to_cur: mat33_t,
    ) -> tuple[Result, wp.float64, vec3_t, wp.int32]:
        d_exx, d_eyy, d_gxy = rate[0], rate[1], rate[2]
        d_kxx, d_kyy, d_kxy = rate[3], rate[4], rate[5]
        d_gxz, d_gyz = rate[6], rate[7]
        thk, n_ipts = prop_p.thickness, prop_p.n_ipts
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
            # Latch already-failed fibers so they never carry stress or accumulate work.
            if wp.static(n_fail) >= 1 and fail_state[ip, 0] >= f_t(1.0):
                stress[ip] = mat33_t(f_t(0.0))
                n_failed = n_failed + 1
                continue
            zeta, wt_gl = gauss_pt(n_ipts, k)
            z_k = f_t(0.5) * thk * zeta
            wt_k = f_t(0.5) * thk * wt_gl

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
                g_ref_ip = mat_g(mat_p, state, ip)

                sig_new, d_ie_ip, ok_ip = eval_plane_stress_ip(
                    sig_old, d_xx_k, d_yy_k, d_xy_k, d_xz_in, d_yz_in,
                    dt_old, g_ref_ip, mat_p, state, ip, aux_f, aux_i, old_st,
                )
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
                if fail_check(sig_new, state, fail_state, ip, dt_old, fail_p) != 0:
                    sig_new = mat33_t(f_t(0.0))
                    stress[ip] = sig_new
                    if wp.static(n_fail) >= 1:
                        fail_state[ip, 0] = f_t(1.0)
                    n_failed = n_failed + 1
                    continue
                sigy_old = sigy
                if wp.static(has_flow):
                    sigy = flow_stress(mat_p, state, ip, aux_f, aux_i)
                if wp.static(plastic_hg):
                    # Tangent ratio H/(H+E) in m2cplr.F:274-280 at fixed current
                    # material rate so strain-rate strengthening never adds HG stiffness.
                    dep = state[ip, 0] - old_st[0]
                    if dep > f_t(0.0):
                        if wp.static(has_hard):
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
                stress[ip] = sig_new
            else:
                sig_new = sig_old

            if wp.static(physical_hg):
                live_wt += wt_gl
                etse_sum += wt_gl * etse
                fac_b = wp.min(fac_b, etse)
                sigy_sum += wp.float64(wt_gl) * wp.float64(sigy)
            n_xx = n_xx + wt_k * sig_new[0, 0]
            n_yy = n_yy + wt_k * sig_new[1, 1]
            n_xy = n_xy + wt_k * sig_new[0, 1]
            q_xz = q_xz + wt_k * s_sh * sig_new[0, 2]
            q_yz = q_yz + wt_k * s_sh * sig_new[1, 2]
            m_xx = m_xx + wt_k * z_k * sig_new[0, 0]
            m_yy = m_yy + wt_k * z_k * sig_new[1, 1]
            m_xy = m_xy + wt_k * z_k * sig_new[0, 1]

        # Delete element once all through-thickness integration points have failed
        if dt_old > f_t(0.0) and n_failed >= n_ipts:
            active[e] = 0
            for k in range(n_ipts):
                stress[e * max_ipts + k] = mat33_t(f_t(0.0))
            for hc in range(wp.static(hg_cols)):
                hg_state[e, hc] = f_t(0.0)
            wp.atomic_max(status_buf, 2, 1)
            return Result(), wp.float64(0.0), vec3_t(), wp.int32(0)

        fac_m, sigy_eff = f_t(1.0), f_t(1.0e30)
        if wp.static(physical_hg) and live_wt > f_t(0.0):
            fac_m = etse_sum / live_wt
            if wp.static(has_flow):
                sigy_eff = f_t(sigy_sum / wp.float64(live_wt))
        factors = vec3_t(fac_m, fac_b, sigy_eff)
        return Result(n_xx, n_yy, n_xy, m_xx, m_yy, m_xy, q_xz, q_yz), dE_int, factors, wp.int32(1)

    return integrate
