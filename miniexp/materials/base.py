# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens, and OpenCourant contributors under GNU AGPL v3.

"""Material law specification container and helpers."""

from dataclasses import dataclass
from typing import Any, Callable, Optional

import warp as wp

wp.set_module_options({"fuse_fp": False})


@wp.func
def midpoint_work(sigma: Any, sigma_new: Any, D: Any, dt: Any) -> wp.float64:
    # The stress power can overflow float32 even when its time integral fits.
    stress_sum = wp.mat33d(sigma) + wp.mat33d(sigma_new)
    return wp.float64(0.5) * wp.ddot(stress_sum, wp.mat33d(D)) * wp.float64(dt)


@dataclass(frozen=True)
class MaterialLawSpec:
    """Precision-specialized material law definition bound into element kernels."""

    law_type: str
    n_state: int
    param_struct: Any
    pack_params: Callable[[Any], Any]
    # @wp.func signature:
    #   needs_kinematics=False: (sigma, D, dt, params, state, ip, aux_f, aux_i)
    #   needs_kinematics=True:  (sigma, D, L, Q, dt, params, state, ip, aux_f, aux_i)
    # Returns (sigma_new, d_ie_density, conv_ok). 1 = converged, 0 = failed with state unchanged.
    update_stress: Any
    sound_speed: Any  # @wp.func(params) or (params, state, ip) when needs_state_sound_speed=True
    tangent_shear: Any  # @wp.func(params, state, ip) -> float
    # Optional block-level packer returning (mat_params_arr, aux_f, aux_i) for tabulated laws
    pack_block_params: Optional[Callable[[Any, str, Any], tuple[Any, Any, Any]]] = None
    needs_kinematics: bool = False
    needs_state_sound_speed: bool = False
    n_plastic_state: int = 0
