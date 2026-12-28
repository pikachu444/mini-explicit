# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat002/m2law.F
#   - engine/source/materials/mat/mat002/m2lawp.F
#   - engine/source/materials/mat/mat002/sigeps02g.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""LAW2: Johnson-Cook isotropic elasto-plastic material (von Mises radial return).

Governing equations:
  sigma_trial = sigma^{rot} + lam * tr(D) * dt * I + 2G * D * dt
  p = -tr(sigma_trial) / 3,   s_trial = dev(sigma_trial)
  sigma_eq = sqrt(3/2 * s_trial : s_trial)
  sigma_y(ep, mat_rate) = (A + B * ep^n) * (1 + C * ln(max(mat_rate / eps0_dot, 1)))
  Radial return solves:
    f(d_ep) = sigma_eq - 3G * d_ep - sigma_y(ep + d_ep, mat_rate) = 0
  State variables (n_state = 3):
    state[ip, 0] = eps_p      (accumulated equivalent plastic strain)
    state[ip, 1] = eps_p_dot  (equivalent plastic strain rate)
    state[ip, 2] = mat_rate   (total, plastic or deviatoric rate, 1/s)

Parameters:
  | Name      | Description                | Unit    |
  |-----------|----------------------------|---------|
  | rate_mode | Material rate definition   | -       |
  | rho       | Mass density               | kg/m^3  |
  | E         | Young's modulus            | Pa      |
  | nu        | Poisson's ratio            | -       |
  | A         | Initial yield stress       | Pa      |
  | B         | Hardening modulus          | Pa      |
  | n         | Hardening exponent         | -       |
  | C         | Strain-rate coefficient    | -       |
  | eps0_dot  | Reference strain rate      | 1/s     |
  | sigma_max | Max yield cap (0=disabled) | Pa      |
  | icc       | 0/1 rate-scaled, 2 fixed cap | -     |
  | eps_max   | Optional strain limit      | -       |

OpenCourant correspondence: LAW2 (engine/source/materials/mat/mat002/m2law.F).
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
from miniexp.model import _rate_mode_code, JohnsonCookMaterial
from miniexp.precision import Precision


@functools.lru_cache(maxsize=4)
def make_law02_spec(prec: Precision) -> MaterialLawSpec:
    f_t = prec.wp_float

    @wp.struct
    class Law02Params:
        rate_mode: wp.int32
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
        icc: wp.int32

    @wp.func
    def rate_factor(p: Law02Params, rate: f_t) -> f_t:
        # m2lawp.F:237-240 also multiplies the midpoint plastic work by EPSP.
        if p.C > f_t(0.0) and rate > p.eps0_dot:
            return f_t(1.0) + p.C * wp.log(rate / p.eps0_dot)
        return f_t(1.0)

    @wp.func
    def hardening_power(strain: f_t, exponent: f_t) -> f_t:
        # CPU and CUDA powf can round differently even for a square root.
        # Evaluate both the yield and its derivative consistently before narrowing.
        return f_t(wp.pow(wp.float64(strain), wp.float64(exponent)))

    @wp.func
    def evaluate(
        ep: f_t, derivative_ep: f_t, ep_dot: f_t, p: Law02Params,
    ) -> tuple[f_t, f_t, f_t]:
        base = p.A
        hard = f_t(0.0)
        if p.B > f_t(0.0):
            if ep > f_t(0.0):
                base = base + p.B * hardening_power(ep, p.n)
            elif p.n == f_t(0.0):
                base = base + p.B
            if derivative_ep > f_t(0.0):
                hard = p.B * p.n * hardening_power(derivative_ep, p.n - f_t(1.0))

        factor = rate_factor(p, ep_dot)
        d_factor = f_t(0.0)
        if p.C > f_t(0.0) and ep_dot > p.eps0_dot:
            d_factor = p.C / ep_dot
        sy = base * factor
        # OpenCourant m2law.F:243-249,286-290 scales only the ICC=1 cap.
        if p.sigma_max > f_t(0.0):
            cap = p.sigma_max * factor if p.icc == 1 else p.sigma_max
            if sy >= cap:
                d_cap = p.sigma_max * d_factor if p.icc == 1 else f_t(0.0)
                return cap, f_t(0.0), d_cap
        return sy, hard * factor, base * d_factor

    eval_yield, trial_factors = make_power_law_evaluators(prec, Law02Params, evaluate)
    update_stress = make_j2_update(prec, Law02Params, eval_yield)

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
        if mat.icc not in (0, 1, 2):
            raise ValueError(f"JohnsonCookMaterial icc must be 0, 1, or 2, got {mat.icc}")
        if mat.eps0_dot <= 0.0:
            raise ValueError(f"JohnsonCookMaterial eps0_dot must be > 0, got {mat.eps0_dot}")
        K = mat.E / (3.0 * (1.0 - 2.0 * mat.nu))
        G = mat.E / (2.0 * (1.0 + mat.nu))
        lam = K - (2.0 / 3.0) * G
        c_dil = math.sqrt((K + (4.0 / 3.0) * G) / mat.rho)
        p = Law02Params()
        p.rate_mode = _rate_mode_code(mat.rate_mode)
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
        p.icc = int(mat.icc or 1)
        return p

    return MaterialLawSpec(
        law_type="law02_johnson_cook",
        n_state=3,
        param_struct=Law02Params,
        pack_params=pack_params,
        update_stress=update_stress,
        sound_speed=sound_speed,
        membrane_speed=uniaxial_membrane_speed,
        elastic_transverse_shear=True,
        type1_rate_update=make_j2_update(prec, Law02Params, eval_yield, use_section_rate=True),
        shell_trial_factors=trial_factors,
        tangent_shear=tangent_shear,
        young_modulus=packed_young_modulus,
        beam_work_factor=rate_factor,
        uniaxial_update=make_j2_update(prec, Law02Params, eval_yield, uniaxial=True),
        n_plastic_state=3,
        yield_stress=make_j2_yield_stress(prec, Law02Params, eval_yield),
        hardening_modulus=make_j2_hardening(prec, Law02Params, eval_yield),
    )
