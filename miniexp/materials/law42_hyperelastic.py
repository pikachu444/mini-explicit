# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
# OpenCourant engine/source/materials/mat/mat042/sigeps42c.F
# OpenCourant starter/source/elements/shell/coque/set_elgroup_param.F
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat042/sigeps42.F
#   - starter/source/materials/mat/mat042/hm_read_mat42.F
#   - starter/source/materials/time_step/dt42law.F
#   - hm_cfg_files/config/CFG/radioss2025/MAT/matl42_Ogden.cfg
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""LAW42: Compressible hyperelastic Ogden / Mooney-Rivlin / Neo-Hookean rubber.

Governing equations (OpenCourant sigeps42.F):
  Isochoric Ogden strain energy density in terms of deviatoric principal
  stretches lambda_bar_j = J^(-1/3) * lambda_j (J = det(F)):
    Psi_iso = sum_{i=1}^{N} (mu_i / alpha_i) * (sum_{j=1}^3 lambda_bar_j^alpha_i - 3)
    d_j     = lambda_bar_j * dPsi_iso/dlambda_bar_j = sum_{i=1}^{N} mu_i * lambda_bar_j^alpha_i
    d_mean  = (d_1 + d_2 + d_3) / 3

  Initial shear modulus:
    GMAX    = sum_{i=1}^{N} mu_i * alpha_i = 2 * mu_0
    K       = GMAX * (1 + nu) / (3 * (1 - 2 * nu))   (default if bulk_modulus is None)

  Volumetric stress contribution (iform):
    iform == 1 (standard): Psi_vol = (1/2) * K * (J - 1)^2   -> dw_dJ = K * (J - 1)
    iform == 2 (modified): Psi_vol = K * (J - 1 - ln J)      -> dw_dJ = K * (1 - 1/J)

  Principal Cauchy stresses:
    sigma_j = (d_j - d_mean) / J + dw_dJ

  Deformation gradient evolution (midpoint Cayley trapezoidal update;
  preserves orthogonality for pure skew-symmetric spin W):
    F_{n+1} = (I - 0.5 * dt * L)^{-1} * (I + 0.5 * dt * L) * F_n
    B       = F_{n+1} * F_{n+1}^T   (symmetrized)
    Eigen-decomposition B = V * diag(lambda_j^2) * V^T via 3x3 symmetric Jacobi.

  Optional tension cutoff (sigma_cut > 0):
    Biot stress T_j = J * sigma_j / lambda_j.
    If latched or any T_j > sigma_cut, zero principal stresses and latch cutoff = 1.
    Note: unlike OpenCourant's element deactivation flag OFF=0, miniexp keeps the
    element active and leaves element deletion solely to composable FailureLawSpec.

  Dynamic Courant sound speed (sigeps42.F:209-255, 349):
    P_FAC  = max(1, NU_1 / max(1e-20, lam_min)) if K > 24*GMAX and lam_min < 0.2 else 1
    P      = P_FAC * K   (where NU_1 = 40 * (0.5 - (3K - GMAX) / (6K + GMAX)))
    C_j    = sum_{i=1}^{N} mu_i * alpha_i * (lbar_j^alpha_i + (1/3) * sum_k lbar_k^alpha_i)
    ETI    = max(1, (0.81 * 0.5 / GMAX) * max_j C_j)
    GTMAX  = GMAX * ETI
    c_dil  = sqrt((2/3 * GTMAX + P) / rho)

State variables (n_state = 12, zero-initialized = undeformed intact state):
  state[ip, 0..8] = H = F - I (row-major: H00, H01, H02, H10, H11, H12, H20, H21, H22)
  state[ip, 9]    = gt_max (current dynamic shear stiffness; 0 -> GMAX)
  state[ip, 10]   = cutoff_flag (0.0 intact, 1.0 tension cutoff latched)
  state[ip, 11]   = p_eff (effective bulk modulus P = P_FAC * K; 0 -> K)

  BT single-point Neo-Hookean only (another layout in the same 12 columns):
  [0:3] = corotated logarithmic strains xx, yy, xy (tensor shear),
  [7] = t/t0 - 1, [8] = log(lambda3), [9] = GTMAX (Pa), [11] = J - 1.
  Cauchy stress is mu*dev(exp(2*eps)/J^(2/3))/J + K*(J-1)*I.
  The section solves sigma_zz=0 in the logarithmic thickness increment.

Parameters (consistent mass-length-time units, e.g. SI):
  | Name         | Description                                       | SI Unit |
  |--------------|---------------------------------------------------|---------|
  | rho          | Initial mass density (> 0)                        | kg/m^3  |
  | nu           | Poisson's ratio in [0, 0.5) (default 0.495)       | -       |
  | ogden_terms  | 1..10 (mu_i, alpha_i) pairs, sum(mu_i*alpha_i)>0  | Pa, -   |
  | iform        | Volumetric form: 1 standard, 2 modified           | -       |
  | sigma_cut    | Tensile Biot cutoff stress (0 = disabled)         | Pa      |
  | bulk_modulus | Optional explicit bulk modulus K (> 0)            | Pa      |
"""

import functools
import math
from typing import Any, List

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.materials._jacobi import make_jacobi_eig3
from miniexp.materials.base import MaterialLawSpec, check_parameter_range, midpoint_work
from miniexp.model import HyperelasticMaterial, MAX_OGDEN_TERMS
from miniexp.precision import Precision


@functools.lru_cache(maxsize=4)
def make_law42_spec(prec: Precision) -> MaterialLawSpec:
    f_t = prec.wp_float
    v_t = prec.wp_vec3
    m_t = prec.wp_mat33
    jacobi_eig3 = make_jacobi_eig3(prec)
    eig_rel_tol = 1.0e-14 if prec.name == "float64" else 1.0e-6

    @wp.struct
    class Law42Params:
        rho: f_t
        K: f_t
        GMAX: f_t
        sigma_cut: f_t
        iform: wp.int32
        term_off: wp.int32
        n_terms: wp.int32

    @wp.func
    def exp_minus_one(x: wp.float64) -> wp.float64:
        # Keep the thickness residual resolvable near an unloaded state.
        if wp.abs(x) < wp.float64(1.e-4):
            return x * (wp.float64(1.) + x * (wp.float64(.5) + x * (
                wp.float64(1.)/wp.float64(6.) + x/wp.float64(24.))))
        return wp.exp(x) - wp.float64(1.)

    @wp.func
    def bt_update(
        sigma: m_t, D: m_t, L: m_t, Q: m_t, dt: f_t, p: Law42Params,
        state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, wp.int32]:
        # SIGEPS42C:167–229, 295–322. Ismstr=2 uses integrated logarithmic
        # strains. An in-plane spectral decomposition leaves shear transverse
        # to the membrane elastic. Work in double before storing each trial.
        h = wp.float64(dt)
        x = wp.float64(state[ip, 0]) + h * wp.float64(D[0, 0])
        y = wp.float64(state[ip, 1]) + h * wp.float64(D[1, 1])
        xy = wp.float64(state[ip, 2]) + h * wp.float64(D[0, 1])
        z = wp.float64(state[ip, 8]) + h * wp.float64(D[2, 2])
        third = wp.float64(1.) / wp.float64(3.)
        half = wp.float64(.5)
        log_j = x + y + z
        j = wp.exp(log_j)
        if not (wp.isfinite(j) and j > wp.float64(0.) and wp.exp(z) > wp.float64(0.)):
            return sigma, f_t(0.), wp.int32(0)
        a = half * (x + y)
        d = half * (x - y)
        r = wp.sqrt(d*d + xy*xy)
        shift = third * log_j
        b1 = exp_minus_one(wp.float64(2.) * (a + r - shift))
        b2 = exp_minus_one(wp.float64(2.) * (a - r - shift))
        b3 = exp_minus_one(wp.float64(2.) * (z - shift))
        mean = third * (b1 + b2 + b3)
        mu = half * wp.float64(p.GMAX)
        scale = mu / j
        pressure = wp.float64(p.K) * exp_minus_one(log_j)
        mid = scale * (half * (b1+b2) - mean) + pressure
        split = wp.float64(0.)
        if r > wp.float64(0.):
            split = half * scale * (b1 - b2) / r
        tx = sigma[0, 2] + p.GMAX * dt * D[0, 2]
        ty = sigma[1, 2] + p.GMAX * dt * D[1, 2]
        sig = m_t(f_t(mid + split*d), f_t(split*xy), tx,
                  f_t(split*xy), f_t(mid - split*d), ty,
                  tx, ty, f_t(scale*(b3 - mean) + pressure))
        gt = f_t(mu * (wp.float64(2.) + wp.max(b1, wp.max(b2, b3)) + mean))
        work = f_t(midpoint_work(sigma, sig, D, dt))
        jm1 = f_t(exp_minus_one(log_j))
        if not (wp.isfinite(sig) and wp.isfinite(gt) and wp.isfinite(work)
                and wp.isfinite(jm1) and jm1 > f_t(-1.)):
            return sigma, f_t(0.), wp.int32(0)
        state[ip, 0] = f_t(x)
        state[ip, 1] = f_t(y)
        state[ip, 2] = f_t(xy)
        state[ip, 8] = f_t(z)
        state[ip, 9] = gt
        state[ip, 11] = jm1
        return sig, work, wp.int32(1)

    @wp.func
    def bt_wave_state(p: Law42Params, state: wp.array2d(dtype=f_t), ip: wp.int32) -> tuple[f_t, f_t]:
        # SIGEPS42C:321–327 uses reference density for the Courant bound,
        # but sends the current density to MULAWC for membrane damping.
        ratio = p.GMAX / p.K
        nu = (f_t(3.) - ratio) / (f_t(6.) + ratio)
        gt = wp.max(p.GMAX, state[ip, 9])
        return wp.sqrt(gt / ((f_t(1.) - nu) * p.rho)), p.rho / (f_t(1.) + state[ip, 11])

    @wp.func
    def update_stress(
        sigma: m_t,
        D: m_t,
        L: m_t,
        Q: m_t,
        dt: f_t,
        params: Law42Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, wp.int32]:
        if dt <= f_t(0.0):
            return sigma, f_t(0.0), wp.int32(1)

        third = f_t(1.0) / f_t(3.0)
        eye = wp.identity(n=3, dtype=f_t)

        # Reconstruct F_old = I + H_old (zero-initialized state => exact identity)
        F_old = m_t(
            f_t(1.0) + state[ip, 0], state[ip, 1], state[ip, 2],
            state[ip, 3], f_t(1.0) + state[ip, 4], state[ip, 5],
            state[ip, 6], state[ip, 7], f_t(1.0) + state[ip, 8],
        )

        # Midpoint Cayley trapezoidal update (orthogonal for pure skew spin W)
        half_Ldt = f_t(0.5) * dt * L
        A = eye - half_Ldt
        det_A = wp.determinant(A)
        if not (wp.isfinite(det_A) and det_A > f_t(1.0e-12)):
            return sigma, f_t(0.0), wp.int32(0)
        F_new = wp.inverse(A) * (eye + half_Ldt) * F_old

        J = wp.determinant(F_new)
        if not (wp.isfinite(J) and J > f_t(1.0e-12)):
            return sigma, f_t(0.0), wp.int32(0)

        # Left Cauchy-Green tensor B = F * F^T
        B = F_new * wp.transpose(F_new)
        B = f_t(0.5) * (B + wp.transpose(B))

        eigs, V = jacobi_eig3(B)
        e_max = wp.max(eigs[0], wp.max(eigs[1], eigs[2]))
        e_min = wp.min(eigs[0], wp.min(eigs[1], eigs[2]))
        if not (wp.isfinite(e_min) and wp.isfinite(e_max) and e_max > f_t(0.0) and e_min > f_t(eig_rel_tol) * e_max):
            return sigma, f_t(0.0), wp.int32(0)
        lam0 = wp.sqrt(eigs[0])
        lam1 = wp.sqrt(eigs[1])
        lam2 = wp.sqrt(eigs[2])

        j_m13 = wp.exp(-third * wp.log(J))
        lb0 = lam0 * j_m13
        lb1 = lam1 * j_m13
        lb2 = lam2 * j_m13
        ln0 = wp.log(lb0)
        ln1 = wp.log(lb1)
        ln2 = wp.log(lb2)

        d0 = f_t(0.0)
        d1 = f_t(0.0)
        d2 = f_t(0.0)
        c0 = f_t(0.0)
        c1 = f_t(0.0)
        c2 = f_t(0.0)

        for i in range(params.n_terms):
            mu_i = aux_f[params.term_off + 2 * i]
            al_i = aux_f[params.term_off + 2 * i + 1]
            if al_i != f_t(0.0):
                p0 = wp.exp(al_i * ln0)
                p1 = wp.exp(al_i * ln1)
                p2 = wp.exp(al_i * ln2)
            else:
                p0 = f_t(1.0)
                p1 = f_t(1.0)
                p2 = f_t(1.0)
            d0 = d0 + mu_i * p0
            d1 = d1 + mu_i * p1
            d2 = d2 + mu_i * p2

            ma = mu_i * al_i
            if ma != f_t(0.0):
                p_mean = (p0 + p1 + p2) * third
                c0 = c0 + ma * (p0 + p_mean)
                c1 = c1 + ma * (p1 + p_mean)
                c2 = c2 + ma * (p2 + p_mean)

        # Extreme-compression bulk stiffening P_FAC (sigeps42.F:209-215, 239)
        p_fac = f_t(1.0)
        if params.K > f_t(24.0) * params.GMAX:
            lam_min = wp.min(lam0, wp.min(lam1, lam2))
            if lam_min < f_t(0.2):
                nu_1 = f_t(40.0) * (
                    f_t(0.5) - (f_t(3.0) * params.K - params.GMAX) / (f_t(6.0) * params.K + params.GMAX)
                )
                p_fac = wp.max(f_t(1.0), nu_1 / wp.max(f_t(1.0e-20), lam_min))
        p_eff = p_fac * params.K

        # Volumetric stress (sigeps42.F:278-294)
        inv_J = f_t(1.0) / J
        if params.iform == 1:
            dw_dJ = p_eff * (J - f_t(1.0))
        else:
            dw_dJ = p_eff * (f_t(1.0) - inv_J)

        d_mean = (d0 + d1 + d2) * third
        s0 = (d0 - d_mean) * inv_J + dw_dJ
        s1 = (d1 - d_mean) * inv_J + dw_dJ
        s2 = (d2 - d_mean) * inv_J + dw_dJ

        # Optional tension cutoff on principal Biot stress T_j = J * sigma_j / lambda_j
        cutoff = state[ip, 10]
        if params.sigma_cut > f_t(0.0):
            if cutoff != f_t(0.0):
                s0 = f_t(0.0)
                s1 = f_t(0.0)
                s2 = f_t(0.0)
            else:
                t0 = J * s0 / lam0
                t1 = J * s1 / lam1
                t2 = J * s2 / lam2
                if t0 > params.sigma_cut or t1 > params.sigma_cut or t2 > params.sigma_cut:
                    s0 = f_t(0.0)
                    s1 = f_t(0.0)
                    s2 = f_t(0.0)
                    cutoff = f_t(1.0)

        # Transform principal Cauchy stresses back to global axes
        v0 = v_t(V[0, 0], V[1, 0], V[2, 0])
        v1 = v_t(V[0, 1], V[1, 1], V[2, 1])
        v2 = v_t(V[0, 2], V[1, 2], V[2, 2])
        sig_new = s0 * wp.outer(v0, v0) + s1 * wp.outer(v1, v1) + s2 * wp.outer(v2, v2)
        sig_new = f_t(0.5) * (sig_new + wp.transpose(sig_new))

        # Dynamic shear stiffness GTMAX for Courant dt (sigeps42.F:242-255)
        c_max = wp.max(c0, wp.max(c1, c2))
        amax = (f_t(0.81) * f_t(0.5) / params.GMAX) * c_max
        eti = wp.max(f_t(1.0), amax)
        gt_max = params.GMAX * eti
        d_ie = f_t(midpoint_work(sigma, sig_new, D, dt))
        if not (
            wp.isfinite(sig_new)
            and wp.isfinite(d_ie)
            and wp.isfinite(gt_max)
            and wp.isfinite(p_eff)
        ):
            return sigma, f_t(0.0), wp.int32(0)

        state[ip, 0] = F_new[0, 0] - f_t(1.0)
        state[ip, 1] = F_new[0, 1]
        state[ip, 2] = F_new[0, 2]
        state[ip, 3] = F_new[1, 0]
        state[ip, 4] = F_new[1, 1] - f_t(1.0)
        state[ip, 5] = F_new[1, 2]
        state[ip, 6] = F_new[2, 0]
        state[ip, 7] = F_new[2, 1]
        state[ip, 8] = F_new[2, 2] - f_t(1.0)
        state[ip, 9] = gt_max
        state[ip, 10] = cutoff
        state[ip, 11] = p_eff

        return sig_new, d_ie, wp.int32(1)

    @wp.func
    def sound_speed(
        params: Law42Params, state: wp.array2d(dtype=f_t), ip: wp.int32
    ) -> f_t:
        gt = state[ip, 9]
        if gt <= f_t(0.0):
            gt = params.GMAX
        p_eff = state[ip, 11]
        if p_eff <= f_t(0.0):
            p_eff = params.K
        two_third = f_t(2.0) / f_t(3.0)
        return wp.sqrt((two_third * gt + p_eff) / params.rho)

    @wp.func
    def tangent_shear(
        params: Law42Params, state: wp.array2d(dtype=f_t), ip: wp.int32
    ) -> f_t:
        gt = state[ip, 9]
        if gt <= f_t(0.0):
            gt = params.GMAX
        return f_t(0.5) * gt

    def _validate_and_compute(mat: HyperelasticMaterial) -> tuple[float, float, List[tuple[float, float]]]:
        if not math.isfinite(mat.rho) or mat.rho <= 0.0:
            raise ValueError(f"HyperelasticMaterial mat {mat.mat_id} rho must be > 0, got {mat.rho}")
        if not math.isfinite(mat.nu) or not (0.0 <= mat.nu < 0.5):
            raise ValueError(f"HyperelasticMaterial mat {mat.mat_id} nu must be in [0, 0.5), got {mat.nu}")
        if mat.iform not in (1, 2):
            raise ValueError(f"HyperelasticMaterial mat {mat.mat_id} iform must be 1 or 2, got {mat.iform}")
        if not math.isfinite(mat.sigma_cut) or mat.sigma_cut < 0.0:
            raise ValueError(
                f"HyperelasticMaterial mat {mat.mat_id} sigma_cut must be finite and >= 0, got {mat.sigma_cut}"
            )
        terms = [(float(mu), float(al)) for mu, al in mat.ogden_terms if float(mu) != 0.0]
        if not (1 <= len(terms) <= MAX_OGDEN_TERMS):
            raise ValueError(
                f"HyperelasticMaterial mat {mat.mat_id} requires 1..{MAX_OGDEN_TERMS} non-zero Ogden terms, got {len(terms)}"
            )
        gmax = 0.0
        for mu_i, al_i in terms:
            if not (math.isfinite(mu_i) and math.isfinite(al_i)):
                raise ValueError(f"HyperelasticMaterial mat {mat.mat_id} contains non-finite Ogden term ({mu_i}, {al_i})")
            if al_i == 0.0:
                raise ValueError(f"HyperelasticMaterial mat {mat.mat_id} Ogden exponent alpha cannot be 0 when mu != 0")
            gmax += mu_i * al_i
        if not math.isfinite(gmax) or gmax <= 0.0:
            raise ValueError(
                f"HyperelasticMaterial mat {mat.mat_id} requires sum(mu_i * alpha_i) > 0, got {gmax}"
            )
        if mat.bulk_modulus is not None:
            K = float(mat.bulk_modulus)
            if not math.isfinite(K) or K <= 0.0:
                raise ValueError(f"HyperelasticMaterial mat {mat.mat_id} bulk_modulus must be > 0, got {K}")
        else:
            K = gmax * (1.0 + float(mat.nu)) / (3.0 * (1.0 - 2.0 * float(mat.nu)))
        check_parameter_range([mat.rho, K, gmax, mat.sigma_cut, *(x for pair in terms for x in pair)],
                              prec, "LAW42")
        return gmax, K, terms

    def pack_params(mat: HyperelasticMaterial) -> Any:
        # Scalar fallback; block kernels always use pack_block_params to populate term_off/n_terms.
        gmax, K, _terms = _validate_and_compute(mat)
        p = Law42Params()
        p.rho = float(mat.rho)
        p.K = K
        p.GMAX = gmax
        p.sigma_cut = float(mat.sigma_cut)
        p.iform = int(mat.iform)
        return p

    def pack_block_params(
        materials: List[HyperelasticMaterial], device: str, prec_arg: Precision
    ) -> tuple[Any, Any, Any]:
        aux_f_list: List[float] = []
        packed: List[Any] = []
        for mat in materials:
            gmax, K, terms = _validate_and_compute(mat)
            p = Law42Params()
            p.rho = float(mat.rho)
            p.K = K
            p.GMAX = gmax
            p.sigma_cut = float(mat.sigma_cut)
            p.iform = int(mat.iform)
            p.term_off = len(aux_f_list)
            p.n_terms = len(terms)
            for mu_i, al_i in terms:
                aux_f_list.append(mu_i)
                aux_f_list.append(al_i)
            packed.append(p)

        mat_arr = wp.array(packed, dtype=Law42Params, device=device)
        aux_f = wp.array(np.asarray(aux_f_list, dtype=prec_arg.np_float), dtype=f_t, device=device)
        aux_i = wp.zeros(1, dtype=wp.int32, device=device)
        return mat_arr, aux_f, aux_i

    return MaterialLawSpec(
        law_type="law42_hyperelastic",
        n_state=12,
        param_struct=Law42Params,
        pack_params=pack_params,
        update_stress=update_stress,
        sound_speed=sound_speed,
        tangent_shear=tangent_shear,
        pack_block_params=pack_block_params,
        needs_kinematics=True,
        needs_state_sound_speed=True,
        bt_thickness_index=7, bt_update=bt_update, bt_wave_state=bt_wave_state,
        # SET_ELGROUP_PARAM:98–103 for BT without an explicit Dm.
        has_membrane_viscosity=True, bt_default_dm=.03,
    )
