# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat034/sigeps34.F
#   - engine/source/materials/mat/mat034/sigeps34c.F
#   - starter/source/materials/mat/mat034/hm_read_mat34.F
#   - starter/source/materials/time_step/dt34law.F
#   - engine/source/materials/visc/visc_prony.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""LAW34 Boltzmann & multi-term Prony series viscoelastic material.

Governing equations (corotational / Hughes-Winget objective rate):
  sigma(t) = K_inf * tr(eps(t)) * I + 2 * G_inf * dev(eps(t))
           + sum_{k=1}^{M} [ h_k(t) + q_k(t) * I ]

  Each Maxwell branch evolves independently via the exact exponential
  integrator under piecewise-constant midpoint strain rate D:
    h_k^{rot} = Q * h_k^n * Q^T  (symmetrized)
    h_k^{n+1} = exp(-beta_k * dt) * h_k^{rot}
              + 2 * G_k * dt * phi1(beta_k * dt) * dev(D)
    q_k^{n+1} = exp(-beta_kk * dt) * q_k^n
              + K_k * dt * phi1(beta_kk * dt) * tr(D)
  where phi1(x) = (1 - exp(-x)) / x (Taylor-guarded near zero).

  Instantaneous moduli used for the Courant bound:
    G_0 = G_inf + sum G_k,   K_0 = K_inf + sum K_k
    c_dil = sqrt((K_0 + 4/3 * G_0) / rho)

  Note on OpenCourant LAW34 / /VISC/PRONY correspondence:
    OpenCourant sigeps34.F stores viscous strain UVAR(1..6) for a single
    Boltzmann shear branch (G_v = G_0 - G_inf) and optionally adds a foam
    air-pressure term (P0, Phi, Gamma0). Here we store symmetric deviatoric
    overstress h_k and volumetric overstress q_k directly so 1-term Boltzmann
    (/MAT/LAW34) and multi-term shear+bulk Prony (/VISC/PRONY) share one exact,
    branch-free objective kernel. Note that OpenCourant excludes /VISC/PRONY
    viscous stress (SV1..SV6) work from INTERNAL ENERGY, whereas miniexp
    integrates total Cauchy stress work via midpoint_work so KE + IE is conserved.
    In float32 with G_0 >> G_inf (e.g. Maxwell fluid G_inf = 0), incremental
    telescoping sigma + (h_new - h_rot) can retain O(eps32 * G_0 * eps_peak)
    residual stress after long relaxation.

State variables (n_state = 42 = MAX_PRONY_TERMS(6) * 7):
  For branch k in [0, 5] with offset off = 7 * k:
    state[ip, off + 0..5] = h_k (xx, yy, zz, xy, yz, zx) deviatoric overstress
    state[ip, off + 6]    = q_k volumetric overstress
  Single-branch BT with Ithick=1 reserves otherwise unused state[ip, 7]
  for t/t0 - 1. The BT frame convects the branch, so local Q is identity.

Parameters (consistent mass-length-time units, e.g. SI):
  | Name        | Description                                  | SI Unit  |
  |-------------|----------------------------------------------|----------|
  | rho         | Initial mass density (> 0)                   | kg/m^3   |
  | K_inf       | Equilibrium (long-term) bulk modulus (> 0)   | Pa       |
  | G_inf       | Equilibrium (long-term) shear modulus (>= 0) | Pa       |
  | prony_shear | Up to 6 (G_k, beta_k) pairs (G_k>=0, beta>0) | Pa, 1/s  |
  | prony_bulk  | Up to 6 (K_k, beta_kk) pairs (K_k>=0,beta>0) | Pa, 1/s  |
"""

import functools
import math
from typing import Any

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.materials.base import MaterialLawSpec, check_parameter_range, midpoint_work
from miniexp.model import MAX_PRONY_TERMS, PRONY_STATE_PER_TERM, ViscoelasticMaterial
from miniexp.precision import Precision


@functools.lru_cache(maxsize=4)
def make_law34_spec(prec: Precision) -> MaterialLawSpec:
    f_t = prec.wp_float
    m_t = prec.wp_mat33
    vec6_t = wp.types.vector(length=MAX_PRONY_TERMS, dtype=f_t)
    n_state = MAX_PRONY_TERMS * PRONY_STATE_PER_TERM

    @wp.struct
    class Law34Params:
        rho: f_t
        K_inf: f_t
        G_inf: f_t
        K0: f_t
        G0: f_t
        c_dil: f_t
        n_terms: wp.int32
        G_k: vec6_t
        beta_k: vec6_t
        K_k: vec6_t
        beta_kk: vec6_t

    phi1_thresh = 1.0e-3 if prec.name == "float64" else 0.1

    @wp.func
    def phi1(x: Any, threshold: Any):
        # Precision-aware threshold avoids cancellation in (1 - exp(-x)) / x.
        if x < threshold:
            return type(x)(1.0) - x * (
                type(x)(0.5)
                - x * (
                    type(x)(1.0) / type(x)(6.0)
                    - x * (type(x)(1.0) / type(x)(24.0) - x * (type(x)(1.0) / type(x)(120.0)))
                )
            )
        return (type(x)(1.0) - wp.exp(-x)) / x

    @wp.func
    def update_stress(
        sigma: m_t,
        D: m_t,
        L: m_t,
        Q: m_t,
        dt: f_t,
        params: Law34Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, wp.int32]:
        if dt <= f_t(0.0):
            return sigma, f_t(0.0), wp.int32(1)

        third = f_t(1.0) / f_t(3.0)
        eye = wp.identity(n=3, dtype=f_t)
        trD = wp.trace(D)
        D_dev = D - (trD * third) * eye

        d_sig = (params.K_inf * trD * dt) * eye + (f_t(2.0) * params.G_inf * dt) * D_dev
        Qt = wp.transpose(Q)

        for k in range(params.n_terms):
            off = 7 * k
            gk = params.G_k[k]
            if gk > f_t(0.0):
                h_xx = state[ip, off + 0]
                h_yy = state[ip, off + 1]
                h_zz = state[ip, off + 2]
                h_xy = state[ip, off + 3]
                h_yz = state[ip, off + 4]
                h_zx = state[ip, off + 5]
                h = m_t(
                    h_xx, h_xy, h_zx,
                    h_xy, h_yy, h_yz,
                    h_zx, h_yz, h_zz,
                )
                h_rot = Q * h * Qt
                h_rot = f_t(0.5) * (h_rot + wp.transpose(h_rot))
                x = params.beta_k[k] * dt
                decay = wp.exp(-x)
                fac = f_t(2.0) * gk * dt * phi1(x, f_t(phi1_thresh))
                h_new = decay * h_rot + fac * D_dev
                h_new = h_new - (wp.trace(h_new) * third) * eye
                d_sig = d_sig + (h_new - h_rot)
                if not (wp.isfinite(h_new) and wp.isfinite(d_sig)):
                    return sigma, f_t(0.0), wp.int32(0)
                state[ip, off + 0] = h_new[0, 0]
                state[ip, off + 1] = h_new[1, 1]
                state[ip, off + 2] = h_new[2, 2]
                state[ip, off + 3] = h_new[0, 1]
                state[ip, off + 4] = h_new[1, 2]
                state[ip, off + 5] = h_new[0, 2]

            kk = params.K_k[k]
            if kk > f_t(0.0):
                q_old = state[ip, off + 6]
                xk = params.beta_kk[k] * dt
                decay_k = wp.exp(-xk)
                fack = kk * dt * phi1(xk, f_t(phi1_thresh))
                q_new = decay_k * q_old + fack * trD
                d_sig = d_sig + (q_new - q_old) * eye
                if not (wp.isfinite(q_new) and wp.isfinite(d_sig)):
                    return sigma, f_t(0.0), wp.int32(0)
                state[ip, off + 6] = q_new

        sig_new = sigma + d_sig
        sig_new = f_t(0.5) * (sig_new + wp.transpose(sig_new))
        d_ie = f_t(midpoint_work(sigma, sig_new, D, dt))
        if not (wp.isfinite(sig_new) and wp.isfinite(d_ie)):
            return sigma, f_t(0.0), wp.int32(0)
        return sig_new, d_ie, wp.int32(1)

    Terms = wp.types.vector(length=MAX_PRONY_TERMS, dtype=wp.float64)

    @wp.func
    def uniaxial_update(
        sigma: m_t, D: m_t, dt: f_t, params: Law34Params,
        state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, f_t, wp.int32]:
        # Axisymmetry gives h_yy = h_zz = -h_xx/2 in the truss frame.
        # First collect the step moduli and changes due to history alone.
        step, rate = wp.float64(dt), wp.float64(D[0, 0])
        bulk = wp.float64(params.K_inf) * step
        shear = wp.float64(params.G_inf) * step
        dq, dh = wp.float64(0.0), wp.float64(0.0)
        g, b, decay_g, decay_b = Terms(), Terms(), Terms(), Terms()
        for k in range(params.n_terms):
            off = 7 * k
            x = wp.float64(params.beta_k[k]) * step
            y = wp.float64(params.beta_kk[k]) * step
            pg = phi1(x, wp.float64(1.e-3))
            pb = phi1(y, wp.float64(1.e-3))
            g[k] = wp.float64(params.G_k[k]) * step * pg
            b[k] = wp.float64(params.K_k[k]) * step * pb
            shear += g[k]
            bulk += b[k]
            # x*phi1(x) resolves tiny decay increments even when exp(-x) rounds to one.
            dh -= x * pg * wp.float64(state[ip, off])
            dq -= y * pb * wp.float64(state[ip, off + 6])
            decay_g[k] = wp.exp(-x)
            decay_b[k] = wp.exp(-y)

        # T = Dxx + 2 Dlat, U = Dxx - Dlat. Solve both independently:
        # T + 2U = 3 Dxx and bulk*T + dq = (2/3)*shear*U + dh/2.
        # Reconstructing U by subtraction loses the auxetic limit, T the stiff bulk limit.
        two, three = wp.float64(2.0), wp.float64(3.0)
        denom = two * (bulk + shear / three)
        trace = (two * shear * rate - two * dq + dh) / denom
        diff = (three * bulk * rate + dq - dh / two) / denom
        lateral = f_t((trace - diff) / three)
        axial = m_t()
        # Eliminate T from 3*(bulk*T + dq) and normalize before multiplying moduli.
        delta = (two * shear / denom) * (three * bulk * rate + dq) + (three * bulk / denom) * dh
        axial[0, 0] = f_t(wp.float64(sigma[0, 0]) + delta)
        work = f_t(midpoint_work(sigma, axial, D, dt))
        if not (wp.isfinite(axial) and wp.isfinite(lateral) and wp.isfinite(work)):
            return sigma, f_t(0.0), f_t(0.0), wp.int32(0)
        for k in range(params.n_terms):
            off = 7 * k
            h = f_t(decay_g[k] * wp.float64(state[ip, off]) + (wp.float64(4.0) / three) * g[k] * diff)
            q = f_t(decay_b[k] * wp.float64(state[ip, off + 6]) + b[k] * trace)
            if not (wp.isfinite(h) and wp.isfinite(q)):
                # The truss kernel restores the point's original history on failure.
                return sigma, f_t(0.0), f_t(0.0), wp.int32(0)
            state[ip, off] = h
            state[ip, off + 1] = -f_t(0.5) * h
            state[ip, off + 2] = -f_t(0.5) * h
            state[ip, off + 6] = q
        return axial, lateral, work, wp.int32(1)

    @wp.func
    def young_modulus(params: Law34Params) -> f_t:
        bulk, shear = wp.float64(params.K0), wp.float64(params.G0)
        return f_t(wp.float64(9.0) * (bulk / (wp.float64(3.0) * bulk + shear)) * shear)

    @wp.func
    def sound_speed(params: Law34Params) -> f_t:
        return params.c_dil

    @wp.func
    def tangent_shear(
        params: Law34Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
    ) -> f_t:
        return params.G0

    def pack_params(mat: ViscoelasticMaterial) -> Any:
        if not math.isfinite(mat.rho) or mat.rho <= 0.0:
            raise ValueError(f"ViscoelasticMaterial rho must be > 0, got {mat.rho}")
        if not math.isfinite(mat.K_inf) or mat.K_inf <= 0.0:
            raise ValueError(f"ViscoelasticMaterial K_inf must be > 0, got {mat.K_inf}")
        if not math.isfinite(mat.G_inf) or mat.G_inf < 0.0:
            raise ValueError(f"ViscoelasticMaterial G_inf must be >= 0, got {mat.G_inf}")
        if len(mat.prony_shear) > MAX_PRONY_TERMS:
            raise ValueError(
                f"ViscoelasticMaterial {mat.mat_id} supports at most {MAX_PRONY_TERMS} "
                f"shear Prony terms, got {len(mat.prony_shear)}"
            )
        if len(mat.prony_bulk) > MAX_PRONY_TERMS:
            raise ValueError(
                f"ViscoelasticMaterial {mat.mat_id} supports at most {MAX_PRONY_TERMS} "
                f"bulk Prony terms, got {len(mat.prony_bulk)}"
            )

        g_list = [0.0] * MAX_PRONY_TERMS
        b_list = [0.0] * MAX_PRONY_TERMS
        k_list = [0.0] * MAX_PRONY_TERMS
        bk_list = [0.0] * MAX_PRONY_TERMS
        G0 = float(mat.G_inf)
        K0 = float(mat.K_inf)

        for i, (gi, bi) in enumerate(mat.prony_shear):
            if not (math.isfinite(gi) and math.isfinite(bi)):
                raise ValueError(f"Non-finite shear Prony term {(gi, bi)} in mat {mat.mat_id}")
            if gi < 0.0:
                raise ValueError(f"Shear Prony modulus G_k must be >= 0, got {gi}")
            if gi > 0.0 and bi <= 0.0:
                raise ValueError(f"Shear Prony decay beta_k must be > 0 when G_k > 0, got {bi}")
            if bi < 0.0:
                raise ValueError(f"Shear Prony decay beta_k must be >= 0, got {bi}")
            g_list[i] = float(gi)
            b_list[i] = float(bi)
            G0 += float(gi)

        for i, (ki, bki) in enumerate(mat.prony_bulk):
            if not (math.isfinite(ki) and math.isfinite(bki)):
                raise ValueError(f"Non-finite bulk Prony term {(ki, bki)} in mat {mat.mat_id}")
            if ki < 0.0:
                raise ValueError(f"Bulk Prony modulus K_k must be >= 0, got {ki}")
            if ki > 0.0 and bki <= 0.0:
                raise ValueError(f"Bulk Prony decay beta_kk must be > 0 when K_k > 0, got {bki}")
            if bki < 0.0:
                raise ValueError(f"Bulk Prony decay beta_kk must be >= 0, got {bki}")
            k_list[i] = float(ki)
            bk_list[i] = float(bki)
            K0 += float(ki)

        if not (math.isfinite(G0) and G0 > 0.0):
            raise ValueError(f"ViscoelasticMaterial instantaneous G0 must be > 0, got {G0}")
        if not (math.isfinite(K0) and K0 > 0.0):
            raise ValueError(f"ViscoelasticMaterial instantaneous K0 must be > 0, got {K0}")

        speed = math.sqrt((K0 + (4.0 / 3.0) * G0) / float(mat.rho))
        check_parameter_range([mat.rho, mat.K_inf, mat.G_inf, K0, G0, speed,
                               *g_list, *b_list, *k_list, *bk_list], prec, "LAW34")
        p = Law34Params()
        p.rho = float(mat.rho)
        p.K_inf = float(mat.K_inf)
        p.G_inf = float(mat.G_inf)
        p.K0 = K0
        p.G0 = G0
        p.c_dil = speed
        p.n_terms = max(len(mat.prony_shear), len(mat.prony_bulk))
        p.G_k = vec6_t(*g_list)
        p.beta_k = vec6_t(*b_list)
        p.K_k = vec6_t(*k_list)
        p.beta_kk = vec6_t(*bk_list)
        return p

    return MaterialLawSpec(
        law_type="law34_viscoelastic",
        n_state=n_state,
        param_struct=Law34Params,
        pack_params=pack_params,
        update_stress=update_stress,
        sound_speed=sound_speed,
        tangent_shear=tangent_shear,
        young_modulus=young_modulus,
        uniaxial_update=uniaxial_update,
        needs_kinematics=True,
        bt_thickness_index=7,
    )
