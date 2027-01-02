# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""LAW28 with equal moduli, G=E/2, and one constant symmetric cap.

OpenCourant starter/source/materials/mat/mat028/hm_read_mat28.F and
engine/source/materials/mat/mat028/sigeps28.F (trial, wave speed and clipping).
In the rotating material axes, sigma_ij <- clip(sigma_ij + E D_ij dt, ±cap)
because engineering shear increments are 2 D_ij dt. Sound speed = sqrt(E/rho).
The HEX8 Hughes-Winget increment rotates both stress and material directions.
The initial TYPE6 frame must coincide with the global frame.

State (n_state=12): 0:6 normal and engineering strains xx yy zz xy yz zx,
6:9 first and 9:12 second material direction in global coordinates.

| Name | Description                        | SI unit |
| rho  | reference density                  | kg/m³   |
| E    | common longitudinal modulus        | Pa      |
| cap  | common scaled limiting stress      | Pa      |
"""

import functools
import math

import warp as wp

from miniexp.materials.base import MaterialLawSpec, check_parameter_range, midpoint_work
from miniexp.model import HoneycombMaterial
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=4)
def make_law28_spec(prec: Precision) -> MaterialLawSpec:
    f_t, v_t, m_t = prec.wp_float, prec.wp_vec3, prec.wp_mat33

    @wp.struct
    class Law28Params:
        rho: f_t
        E: f_t
        cap: f_t
        c_dil: f_t

    @wp.func
    def update_stress(
        sigma: m_t, D: m_t, L: m_t, Q: m_t, dt: f_t,
        params: Law28Params, state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, wp.int32]:
        if dt <= f_t(0.0):
            return sigma, f_t(0.0), wp.int32(1)

        rotating = not (Q == wp.identity(n=3, dtype=f_t))
        if not rotating and D == m_t() and wp.isfinite(sigma):
            return sigma, f_t(0.0), wp.int32(1)
        a = v_t(state[ip, 6], state[ip, 7], state[ip, 8])
        b = v_t(state[ip, 9], state[ip, 10], state[ip, 11])
        initial = wp.dot(a, a) == f_t(0.0)
        if initial:
            a = v_t(f_t(1.0), f_t(0.0), f_t(0.0))
            b = v_t(f_t(0.0), f_t(1.0), f_t(0.0))
        # Re-orthogonalize after transport to limit drift during many rotations.
        x = wp.normalize(wp.mat33d(Q) * wp.vec3d(a))
        z = wp.normalize(wp.cross(x, wp.mat33d(Q) * wp.vec3d(b)))
        y = wp.cross(z, x)
        R = wp.matrix_from_cols(x, y, z)
        Rt = wp.transpose(R)
        increment = wp.mat33d(D) * wp.float64(dt)
        de = m_t(Rt * increment * R)
        # Equal E and G=E/2 imply an isotropic elastic predictor. Avoid a
        # round-trip through the stored axes on every sub-yield increment.
        predictor = wp.mat33d(sigma) + wp.float64(params.E) * increment
        trial = Rt * predictor * R
        if not wp.isfinite(trial) or not (wp.dot(z, z) > wp.float64(0.0)):
            return sigma, f_t(0.0), wp.int32(0)

        normal = v_t(state[ip, 0], state[ip, 1], state[ip, 2])
        shear = v_t(state[ip, 3], state[ip, 4], state[ip, 5])
        normal = normal + v_t(de[0, 0], de[1, 1], de[2, 2])
        shear = shear + f_t(2.0) * v_t(de[0, 1], de[1, 2], de[2, 0])
        local = wp.mat33d()
        cap = wp.float64(params.cap)
        clipped = bool(False)
        for i in range(3):
            for j in range(3):
                local[i, j] = wp.clamp(trial[i, j], -cap, cap)
                clipped = clipped or local[i, j] != trial[i, j]
        new = m_t(predictor)
        if clipped:
            # Subtracting a large excess from the predictor can lose a small cap.
            projected = R * local * Rt
            new = m_t(wp.float64(0.5) * projected + wp.float64(0.5) * wp.transpose(projected))
        work = f_t(midpoint_work(sigma, new, D, dt))
        if not (wp.isfinite(work) and wp.isfinite(new) and wp.isfinite(normal) and wp.isfinite(shear)):
            return sigma, f_t(0.0), wp.int32(0)
        for k in range(3):
            state[ip, k] = normal[k]
            state[ip, 3 + k] = shear[k]
            if initial or rotating:
                state[ip, 6 + k] = f_t(x[k])
                state[ip, 9 + k] = f_t(y[k])
        return new, work, wp.int32(1)

    @wp.func
    def sound_speed(params: Law28Params) -> f_t:
        return params.c_dil

    @wp.func
    def tangent_shear(params: Law28Params, state: wp.array2d(dtype=f_t), ip: wp.int32) -> f_t:
        return f_t(0.5) * params.E

    def pack_params(mat: HoneycombMaterial) -> Law28Params:
        mat.validate()
        speed = math.sqrt(mat.E) / math.sqrt(mat.rho)
        check_parameter_range((mat.rho, mat.E, mat.cap, speed, mat.E * 0.5), prec, "LAW28")
        if speed == 0 or prec.np_float(mat.E) * prec.np_float(0.5) == 0:
            raise ValueError(f"LAW28 wave speed or shear modulus underflows in {prec.name}")
        params = Law28Params()
        params.rho = mat.rho
        params.E = mat.E
        params.cap = mat.cap
        params.c_dil = speed
        return params

    return MaterialLawSpec(
        law_type="law28", n_state=12, param_struct=Law28Params, pack_params=pack_params,
        update_stress=update_stress, sound_speed=sound_speed, tangent_shear=tangent_shear,
        needs_kinematics=True, double_hex8_rotation=True,
    )
