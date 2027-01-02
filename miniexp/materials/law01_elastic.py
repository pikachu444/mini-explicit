# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat001/m1law.F
#   - engine/source/materials/mat/mat001/sigeps01g.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens, and OpenCourant contributors under GNU AGPL v3.

"""LAW1: Isotropic linear elastic material model.

Governing equations (small-strain-increment hypoelastic rate form):
  sigma^{n+1} = sigma^{rot} + (K - 2G/3) * tr(D) * dt * I + 2G * D * dt
  K = E / (3 * (1 - 2*nu))
  G = E / (2 * (1 + nu))
  c_dil = sqrt((K + 4G/3) / rho)

Parameters:
  | Name | Description        | Unit    |
  |------|--------------------|---------|
  | rho  | Mass density       | kg/m^3  |
  | E    | Young's modulus    | Pa      |
  | nu   | Poisson's ratio    | -       |

OpenCourant correspondence: LAW1 (engine/source/materials/mat/mat001/m1law.F).
"""

import functools
import math

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.materials.base import (
    MaterialLawSpec, midpoint_work, packed_young_modulus, uniaxial_membrane_speed,
)
from miniexp.model import ElasticMaterial
from miniexp.precision import Precision


@functools.lru_cache(maxsize=4)
def make_law01_spec(prec: Precision) -> MaterialLawSpec:
    f_t = prec.wp_float
    m_t = prec.wp_mat33

    @wp.struct
    class Law01Params:
        rho: f_t
        E: f_t
        nu: f_t
        K: f_t
        G: f_t
        lam: f_t
        c_dil: f_t

    @wp.func
    def update_stress(
        sigma: m_t,
        D: m_t,
        dt: f_t,
        params: Law01Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, wp.int32]:
        if dt <= f_t(0.0):
            return sigma, f_t(0.0), wp.int32(1)
        d_vol = wp.trace(D) * dt
        eye = wp.identity(n=3, dtype=f_t)
        d_sig = (params.lam * d_vol) * eye + (f_t(2.0) * params.G * dt) * D
        sigma_new = sigma + d_sig
        # Midpoint internal energy density increment: 0.5 * (sigma + sigma_new) : D * dt
        d_ie = f_t(midpoint_work(sigma, sigma_new, D, dt))
        return sigma_new, d_ie, wp.int32(1)

    @wp.func
    def uniaxial_update(
        sigma: m_t, D: m_t, dt: f_t, params: Law01Params,
        state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, f_t, wp.int32]:
        axial = m_t()
        axial[0, 0] = sigma[0, 0] + params.E * (D[0, 0] * dt)
        return axial, -params.nu * D[0, 0], f_t(midpoint_work(sigma, axial, D, dt)), wp.int32(1)

    @wp.func
    def sound_speed(params: Law01Params) -> f_t:
        return params.c_dil

    @wp.func
    def tangent_shear(
        params: Law01Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
    ) -> f_t:
        return params.G

    def pack_params(mat: ElasticMaterial) -> Law01Params:
        if mat.rho <= 0.0:
            raise ValueError(f"ElasticMaterial rho must be > 0, got {mat.rho}")
        if mat.E <= 0.0:
            raise ValueError(f"ElasticMaterial E must be > 0, got {mat.E}")
        if not (-1.0 < mat.nu < 0.5):
            raise ValueError(f"ElasticMaterial nu must be in (-1, 0.5), got {mat.nu}")
        K = mat.E / (3.0 * (1.0 - 2.0 * mat.nu))
        G = mat.E / (2.0 * (1.0 + mat.nu))
        lam = K - (2.0 / 3.0) * G
        c_dil = math.sqrt((K + (4.0 / 3.0) * G) / mat.rho)
        p = Law01Params()
        p.rho = float(mat.rho)
        p.E = float(mat.E)
        p.nu = float(mat.nu)
        p.K = K
        p.G = G
        p.lam = lam
        p.c_dil = c_dil
        return p

    return MaterialLawSpec(
        law_type="law01_elastic",
        n_state=0,
        param_struct=Law01Params,
        pack_params=pack_params,
        update_stress=update_stress,
        sound_speed=sound_speed,
        membrane_speed=uniaxial_membrane_speed,
        tangent_shear=tangent_shear,
        directional_hourglass=True,
        supports_heph=True,
        supports_tet10=True,
        supports_penta6=True,
        young_modulus=packed_young_modulus,
        uniaxial_update=uniaxial_update,
    )
