# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Shared Warp @wp.func adapters specialized at build time (zero runtime branching)."""

import functools
from typing import Any

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.materials import get_material_spec
from miniexp.materials.base import MaterialLawSpec
from miniexp.precision import Precision

# Shared with the solver when rounding an assembled nodal resultant.
STATUS_LOAD_NUMERICS = 10


@wp.func
def stress_norm(sigma: Any):
    """Frobenius norm without squaring dimensional stresses before scaling."""
    scale = wp.max(wp.max(wp.abs(sigma[0])), wp.max(wp.max(wp.abs(sigma[1])), wp.max(wp.abs(sigma[2]))))
    if scale == type(scale)(0.0):
        return scale
    scaled = sigma / scale
    return scale * wp.sqrt(wp.ddot(scaled, scaled))


@functools.lru_cache(maxsize=32)
def make_material_dispatch(
    law_type: str, prec: Precision
) -> tuple[MaterialLawSpec, Any, Any]:
    """Return (mat_spec, call_mat_update, call_sound_speed) specialized on law flags.

    Hides `needs_kinematics` and `needs_state_sound_speed` behind uniform
    build-time @wp.func signatures so element kernels stay branch-free.
    """
    f_t = prec.wp_float
    mat33_t = prec.wp_mat33

    mat_spec = get_material_spec(law_type, prec)
    MatParams = mat_spec.param_struct
    mat_update = mat_spec.update_stress
    mat_cs = mat_spec.sound_speed

    if mat_spec.needs_kinematics:
        @wp.func
        def call_mat_update(
            sig: mat33_t,
            D_in: mat33_t,
            L_in: mat33_t,
            Q_in: mat33_t,
            dt_in: f_t,
            mp: MatParams,
            st: wp.array2d(dtype=f_t),
            ip: wp.int32,
            af: wp.array(dtype=f_t),
            ai: wp.array(dtype=wp.int32),
        ) -> tuple[mat33_t, f_t, wp.int32]:
            return mat_update(sig, D_in, L_in, Q_in, dt_in, mp, st, ip, af, ai)
    else:
        @wp.func
        def call_mat_update(
            sig: mat33_t,
            D_in: mat33_t,
            L_in: mat33_t,
            Q_in: mat33_t,
            dt_in: f_t,
            mp: MatParams,
            st: wp.array2d(dtype=f_t),
            ip: wp.int32,
            af: wp.array(dtype=f_t),
            ai: wp.array(dtype=wp.int32),
        ) -> tuple[mat33_t, f_t, wp.int32]:
            return mat_update(sig, D_in, dt_in, mp, st, ip, af, ai)

    if mat_spec.needs_state_sound_speed:
        @wp.func
        def call_sound_speed(
            mp: MatParams,
            st: wp.array2d(dtype=f_t),
            ip: wp.int32,
        ) -> f_t:
            return mat_cs(mp, st, ip)
    else:
        @wp.func
        def call_sound_speed(
            mp: MatParams,
            st: wp.array2d(dtype=f_t),
            ip: wp.int32,
        ) -> f_t:
            return mat_cs(mp)

    return mat_spec, call_mat_update, call_sound_speed
