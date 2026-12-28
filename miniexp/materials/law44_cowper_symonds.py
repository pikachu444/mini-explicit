# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat044/sigeps44.F
#   - starter/source/materials/mat/mat044/hm_read_mat44.F
#   - hm_cfg_files/config/CFG/radioss2026/MAT/matl44_cowper.cfg
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""LAW44: Cowper-Symonds rate-dependent elasto-plastic material.

Governing equations (exact OpenCourant LAW44 convention):
  sigma_trial = sigma^{rot} + lam * tr(D) * dt * I + 2G * D * dt
  RQ(mat_rate) = 1 + (mat_rate / C)^(1 / P)      (when C > 0; else 1)
  sigma_y(ep, mat_rate) = (A + B * ep^n) * RQ(mat_rate)
  If sigma_max > 0:
    icc == 1 -> capped at sigma_max * RQ(mat_rate)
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
  | A         | Initial yield stress                  | Pa     |
  | B         | Hardening modulus                     | Pa     |
  | n         | Hardening exponent                    | -      |
  | C         | Cowper-Symonds strain-rate parameter  | 1/s    |
  | P         | Cowper-Symonds strain-rate exponent   | -      |
  | sigma_max | Max yield cap (0=disabled)            | Pa     |
  | icc       | 1=rate effect on sigma_max, 2=no rate | -      |
  | eps_max   | Optional deletion plastic strain      | -      |

OpenCourant correspondence: LAW44 (engine/source/materials/mat/mat044/sigeps44.F).
"""

import functools
import math

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.materials.base import (
    MaterialLawSpec, make_j2_hardening, make_j2_yield_stress, packed_young_modulus, plane_stress_membrane_speed,
)
from miniexp.materials.return_mapping import make_j2_update
from miniexp.model import _rate_mode_code, CowperSymondsMaterial
from miniexp.precision import Precision


@functools.lru_cache(maxsize=4)
def make_law44_spec(prec: Precision) -> MaterialLawSpec:
    f_t = prec.wp_float

    @wp.struct
    class Law44Params:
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
        inv_C: f_t
        inv_P: f_t
        sigma_max: f_t
        icc: wp.int32

    @wp.func
    def eval_yield(
        ep: f_t,
        ep_dot: f_t,
        p: Law44Params,
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[f_t, f_t, f_t]:
        base = p.A
        h_hard = f_t(0.0)
        if p.B > f_t(0.0):
            if ep > f_t(0.0):
                base = base + p.B * wp.pow(ep, p.n)
                h_hard = p.B * p.n * wp.pow(ep, p.n - f_t(1.0))

        rq = f_t(1.0)
        drq_drate = f_t(0.0)
        if p.inv_C > f_t(0.0) and ep_dot > f_t(0.0):
            arg = p.inv_C * ep_dot
            term = wp.pow(arg, p.inv_P)
            rq = f_t(1.0) + term
            drq_drate = (p.inv_P * term) / ep_dot

        sy = base * rq

        if p.sigma_max > f_t(0.0):
            cap = p.sigma_max * rq if p.icc == 1 else p.sigma_max
            if sy >= cap:
                d_cap = p.sigma_max * drq_drate if p.icc == 1 else f_t(0.0)
                return cap, f_t(0.0), d_cap

        return sy, h_hard * rq, base * drq_drate

    update_stress = make_j2_update(prec, Law44Params, eval_yield)

    @wp.func
    def sound_speed(params: Law44Params) -> f_t:
        return params.c_dil

    @wp.func
    def tangent_shear(
        params: Law44Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
    ) -> f_t:
        return params.G

    def pack_params(mat: CowperSymondsMaterial) -> Law44Params:
        for name, val in (
            ("rho", mat.rho),
            ("E", mat.E),
            ("nu", mat.nu),
            ("A", mat.A),
            ("B", mat.B),
            ("n", mat.n),
            ("C", mat.C),
            ("P", mat.P),
            ("sigma_max", mat.sigma_max),
        ):
            if not math.isfinite(val):
                raise ValueError(f"CowperSymondsMaterial {name} must be finite, got {val}")
        if mat.rho <= 0.0 or mat.E <= 0.0:
            raise ValueError("CowperSymondsMaterial rho and E must be > 0")
        if not (-1.0 < mat.nu < 0.5):
            raise ValueError(f"CowperSymondsMaterial nu must be in (-1, 0.5), got {mat.nu}")
        if mat.A < 0.0 or mat.B < 0.0 or mat.n < 0.0 or mat.C < 0.0 or mat.sigma_max < 0.0:
            raise ValueError("CowperSymondsMaterial A, B, n, C, sigma_max must be >= 0")
        mat.check_virgin_yield()
        if mat.P <= 0.0:
            raise ValueError(f"CowperSymondsMaterial P must be > 0, got {mat.P}")
        if mat.icc not in (0, 1, 2):
            raise ValueError(f"CowperSymondsMaterial icc must be 0, 1, or 2, got {mat.icc}")

        K = mat.E / (3.0 * (1.0 - 2.0 * mat.nu))
        G = mat.E / (2.0 * (1.0 + mat.nu))
        lam = K - (2.0 / 3.0) * G
        c_dil = math.sqrt((K + (4.0 / 3.0) * G) / mat.rho)
        p = Law44Params()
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
        p.inv_C = (1.0 / float(mat.C)) if mat.C > 0.0 else 0.0
        p.inv_P = 1.0 / float(mat.P)
        p.sigma_max = float(mat.sigma_max)
        p.icc = 1 if mat.icc == 0 else int(mat.icc)
        return p

    return MaterialLawSpec(
        law_type="law44_cowper_symonds",
        n_state=3,
        param_struct=Law44Params,
        pack_params=pack_params,
        update_stress=update_stress,
        sound_speed=sound_speed,
        membrane_speed=plane_stress_membrane_speed,
        # engine/source/materials/mat/mat044/sigeps44c.F:186-187,339-345
        elastic_transverse_shear=True,
        tangent_shear=tangent_shear,
        young_modulus=packed_young_modulus,
        uniaxial_update=make_j2_update(prec, Law44Params, eval_yield, uniaxial=True),
        n_plastic_state=3,
        yield_stress=make_j2_yield_stress(prec, Law44Params, eval_yield),
        hardening_modulus=make_j2_hardening(prec, Law44Params, eval_yield),
    )
