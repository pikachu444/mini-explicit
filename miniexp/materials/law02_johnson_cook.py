# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat002/m2law.F
#   - engine/source/materials/mat/mat002/sigeps02g.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""LAW2: Johnson-Cook isotropic elasto-plastic material (von Mises radial return).

Governing equations:
  sigma_trial = sigma^{rot} + lam * tr(D) * dt * I + 2G * D * dt
  p = -tr(sigma_trial) / 3,   s_trial = dev(sigma_trial)
  sigma_eq = sqrt(3/2 * s_trial : s_trial)
  sigma_y(ep, ep_dot) = (A + B * ep^n) * (1 + C * ln(max(ep_dot / eps0_dot, 1)))
  Radial return solves:
    f(d_ep) = sigma_eq - 3G * d_ep - sigma_y(ep + d_ep, d_ep / dt) = 0
  State variables (n_state = 2):
    state[ip, 0] = eps_p      (accumulated equivalent plastic strain)
    state[ip, 1] = eps_p_dot  (equivalent plastic strain rate)

Parameters:
  | Name      | Description                | Unit    |
  |-----------|----------------------------|---------|
  | rho       | Mass density               | kg/m^3  |
  | E         | Young's modulus            | Pa      |
  | nu        | Poisson's ratio            | -       |
  | A         | Initial yield stress       | Pa      |
  | B         | Hardening modulus          | Pa      |
  | n         | Hardening exponent         | -       |
  | C         | Strain-rate coefficient    | -       |
  | eps0_dot  | Reference strain rate      | 1/s     |
  | sigma_max | Max yield cap (0=disabled) | Pa      |

OpenCourant correspondence: LAW2 (engine/source/materials/mat/mat002/m2law.F).
"""

import functools
import math

import warp as wp

from miniexp.materials.base import MaterialLawSpec
from miniexp.model import JohnsonCookMaterial
from miniexp.precision import Precision


@functools.lru_cache(maxsize=4)
def make_law02_spec(prec: Precision) -> MaterialLawSpec:
    f_t = prec.wp_float
    m_t = prec.wp_mat33
    nr_tol = 1e-10 if prec.name == "float64" else 1e-5

    @wp.struct
    class Law02Params:
        rho: f_t
        E: f_t
        nu: f_t
        K: f_t
        G: f_t
        lam: f_t
        c_dil: f_t
        A: f_t
        B: f_t
        n: f_t
        C: f_t
        eps0_dot: f_t
        sigma_max: f_t

    @wp.func
    def yield_stress(ep: f_t, ep_dot: f_t, p: Law02Params) -> f_t:
        sy = p.A
        if p.B > f_t(0.0):
            if ep > f_t(0.0):
                sy = sy + p.B * wp.pow(ep, p.n)
            elif p.n == f_t(0.0):
                sy = sy + p.B
        if p.C != f_t(0.0) and p.eps0_dot > f_t(0.0):
            ratio = ep_dot / p.eps0_dot
            if ratio > f_t(1.0):
                sy = sy * (f_t(1.0) + p.C * wp.log(ratio))
        if p.sigma_max > f_t(0.0):
            sy = wp.min(sy, p.sigma_max)
        return sy

    @wp.func
    def update_stress(
        sigma: m_t,
        D: m_t,
        dt: f_t,
        params: Law02Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
    ) -> tuple[m_t, f_t]:
        if dt <= f_t(0.0):
            return sigma, f_t(0.0)

        third = f_t(1.0) / f_t(3.0)
        eye = wp.identity(n=3, dtype=f_t)
        d_vol = wp.trace(D) * dt
        sigma_tr = sigma + (params.lam * d_vol) * eye + (f_t(2.0) * params.G * dt) * D

        tr_tr = wp.trace(sigma_tr)
        mean_sig = tr_tr * third
        s_tr = sigma_tr - mean_sig * eye
        s_eq = wp.sqrt(wp.max(f_t(0.0), f_t(1.5) * wp.ddot(s_tr, s_tr)))

        ep_old = state[ip, 0]
        sy0 = yield_stress(ep_old, f_t(0.0), params)

        if s_eq <= sy0 or s_eq <= f_t(0.0):
            state[ip, 1] = f_t(0.0)
            d_ie = f_t(0.5) * wp.ddot(sigma + sigma_tr, D) * dt
            return sigma_tr, d_ie

        three_G = f_t(3.0) * params.G

        if params.B == f_t(0.0) and params.C == f_t(0.0):
            d_ep = wp.max(f_t(0.0), (s_eq - sy0) / three_G)
        else:
            # Safeguarded Newton-Raphson with guaranteed bracket convergence
            # (64 iterations handles steep power laws such as n=0.1 near ep=0).
            d_ep_lo = f_t(0.0)
            d_ep_hi = wp.max(f_t(0.0), (s_eq - sy0) / three_G)
            d_ep = f_t(0.5) * d_ep_hi
            inv_dt = f_t(1.0) / dt
            tol = f_t(nr_tol) * wp.max(s_eq, f_t(1.0))

            for _ in range(64):
                ep_cur = ep_old + d_ep
                ep_dot = d_ep * inv_dt
                sy = yield_stress(ep_cur, ep_dot, params)
                f_val = s_eq - three_G * d_ep - sy
                if wp.abs(f_val) <= tol or (d_ep_hi - d_ep_lo) <= f_t(nr_tol) * wp.max(d_ep_hi, f_t(1e-12)):
                    break
                if f_val > f_t(0.0):
                    d_ep_lo = d_ep
                else:
                    d_ep_hi = d_ep

                # Analytical derivative df/d(d_ep) = -3G - d(sy)/d(d_ep)
                if params.sigma_max > f_t(0.0) and sy >= params.sigma_max:
                    df = -three_G
                else:
                    h_hard = f_t(0.0)
                    if params.B > f_t(0.0) and ep_cur > f_t(0.0):
                        h_hard = params.B * params.n * wp.pow(ep_cur, params.n - f_t(1.0))
                    rate_fac = f_t(1.0)
                    d_rate = f_t(0.0)
                    if params.C != f_t(0.0) and params.eps0_dot > f_t(0.0):
                        ratio = ep_dot / params.eps0_dot
                        if ratio > f_t(1.0):
                            rate_fac = f_t(1.0) + params.C * wp.log(ratio)
                            d_rate = params.C / wp.max(d_ep, f_t(1e-30))
                    base_sig = params.A
                    if params.B > f_t(0.0) and ep_cur > f_t(0.0):
                        base_sig = base_sig + params.B * wp.pow(ep_cur, params.n)
                    df = -three_G - (h_hard * rate_fac + base_sig * d_rate)

                if df < f_t(0.0):
                    d_ep_next = d_ep - f_val / df
                else:
                    d_ep_next = f_t(-1.0)
                if d_ep_next <= d_ep_lo or d_ep_next >= d_ep_hi:
                    d_ep = f_t(0.5) * (d_ep_lo + d_ep_hi)
                else:
                    d_ep = d_ep_next

            # Final bracket consistency check
            d_ep = wp.max(d_ep_lo, wp.min(d_ep_hi, d_ep))

        scale = f_t(1.0) - (three_G * d_ep) / s_eq
        if scale < f_t(0.0):
            scale = f_t(0.0)
        sigma_new = scale * s_tr + mean_sig * eye

        state[ip, 0] = ep_old + d_ep
        state[ip, 1] = d_ep / dt

        d_ie = f_t(0.5) * wp.ddot(sigma + sigma_new, D) * dt
        return sigma_new, d_ie

    @wp.func
    def sound_speed(params: Law02Params) -> f_t:
        return params.c_dil

    @wp.func
    def tangent_shear(
        params: Law02Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
    ) -> f_t:
        return params.G

    def pack_params(mat: JohnsonCookMaterial) -> Law02Params:
        for name, val in (
            ("rho", mat.rho),
            ("E", mat.E),
            ("nu", mat.nu),
            ("A", mat.A),
            ("B", mat.B),
            ("n", mat.n),
            ("C", mat.C),
            ("eps0_dot", mat.eps0_dot),
            ("sigma_max", mat.sigma_max),
        ):
            if not math.isfinite(val):
                raise ValueError(f"JohnsonCookMaterial {name} must be finite, got {val}")
        if mat.rho <= 0.0:
            raise ValueError(f"JohnsonCookMaterial rho must be > 0, got {mat.rho}")
        if mat.E <= 0.0:
            raise ValueError(f"JohnsonCookMaterial E must be > 0, got {mat.E}")
        if not (-1.0 < mat.nu < 0.5):
            raise ValueError(f"JohnsonCookMaterial nu must be in (-1, 0.5), got {mat.nu}")
        if mat.A < 0.0 or mat.B < 0.0 or mat.n < 0.0 or mat.C < 0.0 or mat.sigma_max < 0.0:
            raise ValueError("JohnsonCookMaterial A, B, n, C, sigma_max must be >= 0")
        if mat.eps0_dot <= 0.0:
            raise ValueError(f"JohnsonCookMaterial eps0_dot must be > 0, got {mat.eps0_dot}")
        K = mat.E / (3.0 * (1.0 - 2.0 * mat.nu))
        G = mat.E / (2.0 * (1.0 + mat.nu))
        lam = K - (2.0 / 3.0) * G
        c_dil = math.sqrt((K + (4.0 / 3.0) * G) / mat.rho)
        p = Law02Params()
        p.rho = float(mat.rho)
        p.E = float(mat.E)
        p.nu = float(mat.nu)
        p.K = K
        p.G = G
        p.lam = lam
        p.c_dil = c_dil
        p.A = float(mat.A)
        p.B = float(mat.B)
        p.n = float(mat.n)
        p.C = float(mat.C)
        p.eps0_dot = float(mat.eps0_dot)
        p.sigma_max = float(mat.sigma_max)
        return p

    return MaterialLawSpec(
        law_type="law02_johnson_cook",
        n_state=2,
        param_struct=Law02Params,
        pack_params=pack_params,
        update_stress=update_stress,
        sound_speed=sound_speed,
        tangent_shear=tangent_shear,
    )
