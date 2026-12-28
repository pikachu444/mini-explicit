# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat002/m2law.F
#   - hm_cfg_files/config/CFG/radioss2023/MAT/matl2_plas_zeril.cfg
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""LAW2 / PLAS_ZERIL: Isothermal BCC Zerilli-Armstrong elasto-plastic material.

Governing equations (exact OpenCourant m2law.F:250-290 isothermal BCC form):
  sigma_trial = sigma^{rot} + lam * tr(D) * dt * I + 2G * D * dt
  s_rate(mat_rate) = C1 * exp((-C3 + C4 * ln(max(mat_rate / eps0_dot, 1e-15))) * T_r)
  sigma_y(ep, mat_rate) = C0 + s_rate(mat_rate) + C5 * ep^n
  If sigma_max > 0:
    icc == 1 -> capped at sigma_max + s_rate(mat_rate)
    icc == 2 -> capped at sigma_max

State variables (n_state = 3):
  state[ip, 0] = eps_p      (accumulated equivalent plastic strain)
  state[ip, 1] = eps_p_dot  (equivalent plastic strain rate)
  state[ip, 2] = mat_rate   (total, plastic or deviatoric rate, 1/s)

Parameters:
  | Name      | Description                           | Unit   |
  |-----------|---------------------------------------|--------|
  | rate_mode | total, plastic or deviatoric         | -      |
  | rho       | Mass density                          | kg/m^3 |
  | E         | Young's modulus                       | Pa     |
  | nu        | Poisson's ratio                       | -      |
  | C0        | Athermal yield stress                 | Pa     |
  | C1        | Thermal/rate pre-exponential stress   | Pa     |
  | C3        | Thermal softening coefficient         | 1/K    |
  | C4        | Rate-temperature coupling coefficient | 1/K    |
  | C5        | Hardening modulus                     | Pa     |
  | n         | Hardening exponent                    | -      |
  | eps0_dot  | Reference strain rate                 | 1/s    |
  | temp_ref  | Constant reference temperature        | K      |
  | sigma_max | Max yield cap (0=disabled)            | Pa     |
  | icc       | 1=add s_rate to cap, 2=absolute cap   | -      |
  | eps_max   | Optional deletion plastic strain      | -      |

OpenCourant correspondence: LAW2 Zerilli-Armstrong option (/MAT/PLAS_ZERIL).
"""

import functools
import math

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.materials.base import (
    MaterialLawSpec, make_j2_hardening, make_j2_yield_stress, make_power_law_evaluators,
    packed_young_modulus, uniaxial_membrane_speed,
)
from miniexp.materials.return_mapping import make_j2_update
from miniexp.model import _rate_mode_code, ZerilliArmstrongMaterial
from miniexp.precision import Precision


@functools.lru_cache(maxsize=4)
def make_law02_za_spec(prec: Precision) -> MaterialLawSpec:
    f_t = prec.wp_float

    @wp.struct
    class Law02ZAParams:
        rate_mode: wp.int32
        rho: f_t
        E: f_t
        nu: f_t
        K: f_t
        G: f_t
        lam: f_t
        c_dil: f_t
        C0: f_t
        C1: f_t
        C3: f_t
        C4: f_t
        C5: f_t
        n: f_t
        eps0_dot: f_t
        temp_ref: f_t
        sigma_max: f_t
        icc: wp.int32

    @wp.func
    def evaluate(
        ep: f_t, derivative_ep: f_t, ep_dot: f_t, p: Law02ZAParams,
    ) -> tuple[f_t, f_t, f_t]:
        s_rate = f_t(0.0)
        ds_rate = f_t(0.0)
        if p.C1 != f_t(0.0) and p.eps0_dot > f_t(0.0):
            rate_ratio = ep_dot / p.eps0_dot
            ratio_eff = wp.max(rate_ratio, f_t(1e-15))
            ln_r = wp.log(ratio_eff)
            arg = (-p.C3 + p.C4 * ln_r) * p.temp_ref
            arg_clamped = wp.max(f_t(-50.0), wp.min(f_t(50.0), arg))
            s_rate = p.C1 * wp.exp(arg_clamped)
            if rate_ratio > f_t(1e-15) and arg > f_t(-50.0) and arg < f_t(50.0):
                ds_rate = s_rate * (p.C4 * p.temp_ref) / ep_dot

        hard = f_t(0.0)
        h_hard = f_t(0.0)
        if p.C5 > f_t(0.0):
            if ep > f_t(0.0):
                hard = p.C5 * f_t(wp.pow(wp.float64(ep), wp.float64(p.n)))
            elif p.n == f_t(0.0):
                hard = p.C5
            if derivative_ep > f_t(0.0):
                h_hard = p.C5 * p.n * f_t(wp.pow(wp.float64(derivative_ep), wp.float64(p.n - f_t(1.0))))

        sy = p.C0 + s_rate + hard

        if p.sigma_max > f_t(0.0):
            cap = (p.sigma_max + s_rate) if p.icc == 1 else p.sigma_max
            if sy >= cap:
                sy = cap
                h_hard = f_t(0.0)
                if p.icc == 2:
                    ds_rate = f_t(0.0)

        return sy, h_hard, ds_rate

    eval_yield, trial_factors = make_power_law_evaluators(prec, Law02ZAParams, evaluate)
    update_stress = make_j2_update(prec, Law02ZAParams, eval_yield)

    @wp.func
    def sound_speed(params: Law02ZAParams) -> f_t:
        return params.c_dil

    @wp.func
    def tangent_shear(
        params: Law02ZAParams,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
    ) -> f_t:
        return params.G

    def pack_params(mat: ZerilliArmstrongMaterial) -> Law02ZAParams:
        for name, val in (
            ("rho", mat.rho), ("E", mat.E), ("nu", mat.nu),
            ("C0", mat.C0), ("C1", mat.C1), ("C3", mat.C3), ("C4", mat.C4),
            ("C5", mat.C5), ("n", mat.n), ("eps0_dot", mat.eps0_dot),
            ("temp_ref", mat.temp_ref), ("sigma_max", mat.sigma_max),
        ):
            if not math.isfinite(val):
                raise ValueError(f"ZerilliArmstrongMaterial {name} must be finite, got {val}")
        if mat.rho <= 0.0 or mat.E <= 0.0:
            raise ValueError("ZerilliArmstrongMaterial rho and E must be > 0")
        if not (-1.0 < mat.nu < 0.5):
            raise ValueError(f"ZerilliArmstrongMaterial nu must be in (-1, 0.5), got {mat.nu}")
        if mat.C0 < 0.0 or mat.C1 < 0.0 or mat.C5 < 0.0 or mat.n < 0.0 or mat.sigma_max < 0.0:
            raise ValueError("ZerilliArmstrongMaterial C0, C1, C5, n, sigma_max must be >= 0")
        if mat.C3 < 0.0 or mat.C4 < 0.0:
            raise ValueError("ZerilliArmstrongMaterial C3 and C4 must be >= 0")
        if mat.eps0_dot <= 0.0 or mat.temp_ref <= 0.0:
            raise ValueError("ZerilliArmstrongMaterial eps0_dot and temp_ref must be > 0")
        if mat.icc not in (0, 1, 2):
            raise ValueError(f"ZerilliArmstrongMaterial icc must be 0, 1, or 2, got {mat.icc}")

        K = mat.E / (3.0 * (1.0 - 2.0 * mat.nu))
        G = mat.E / (2.0 * (1.0 + mat.nu))
        lam = K - (2.0 / 3.0) * G
        c_dil = math.sqrt((K + (4.0 / 3.0) * G) / mat.rho)
        p = Law02ZAParams()
        p.rate_mode = _rate_mode_code(mat.rate_mode)
        p.rho = float(mat.rho)
        p.E = float(mat.E)
        p.nu = float(mat.nu)
        p.K = K
        p.G = G
        p.lam = lam
        p.c_dil = c_dil
        p.C0 = float(mat.C0)
        p.C1 = float(mat.C1)
        p.C3 = float(mat.C3)
        p.C4 = float(mat.C4)
        p.C5 = float(mat.C5)
        p.n = float(mat.n)
        p.eps0_dot = float(mat.eps0_dot)
        p.temp_ref = float(mat.temp_ref)
        p.sigma_max = float(mat.sigma_max)
        p.icc = 1 if mat.icc == 0 else int(mat.icc)
        return p

    return MaterialLawSpec(
        law_type="law02_zerilli_armstrong",
        n_state=3,
        param_struct=Law02ZAParams,
        pack_params=pack_params,
        update_stress=update_stress,
        sound_speed=sound_speed,
        membrane_speed=uniaxial_membrane_speed,
        elastic_transverse_shear=True,
        type1_rate_update=make_j2_update(prec, Law02ZAParams, eval_yield, use_section_rate=True),
        shell_trial_factors=trial_factors,
        tangent_shear=tangent_shear,
        young_modulus=packed_young_modulus,
        uniaxial_update=make_j2_update(prec, Law02ZAParams, eval_yield, uniaxial=True),
        n_plastic_state=3,
        yield_stress=make_j2_yield_stress(prec, Law02ZAParams, eval_yield),
        hardening_modulus=make_j2_hardening(prec, Law02ZAParams, eval_yield),
    )
