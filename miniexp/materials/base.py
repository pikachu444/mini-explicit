# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens, and OpenCourant contributors under GNU AGPL v3.

"""Material law specification container and helpers."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import warp as wp

from miniexp.model.material_base import FailureModel
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def packed_young_modulus(params: Any):
    """Use the input modulus directly, even when K is tiny compared with G."""
    return params.E


@wp.func
def midpoint_work(sigma: Any, sigma_new: Any, D: Any, dt: Any) -> wp.float64:
    # The stress power can overflow float32 even when its time integral fits.
    stress_sum = wp.mat33d(sigma) + wp.mat33d(sigma_new)
    return wp.float64(0.5) * wp.ddot(stress_sum, wp.mat33d(D)) * wp.float64(dt)


def make_j2_yield_stress(prec: Precision, Params: Any, eval_yield: Any) -> Any:
    """Read the flow stress at the state committed by make_j2_update."""
    f_t = prec.wp_float

    @wp.func
    def yield_stress(
        mat_p: Params, state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> f_t:
        # Column 2 stores the selected material rate even during elastic loading.
        # Column 1 is the plastic rate and can be zero at a nonzero material rate.
        sy, _hard, _dr = eval_yield(state[ip, 0], state[ip, 2], mat_p, aux_f, aux_i)
        return sy

    return yield_stress


def make_j2_hardening(prec: Precision, Params: Any, eval_yield: Any) -> Any:
    """Read the isotropic hardening modulus d(sigy)/d(ep) at fixed current material rate."""
    f_t = prec.wp_float

    @wp.func
    def hardening_modulus(
        mat_p: Params, state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> f_t:
        _sy, hard, _dr = eval_yield(state[ip, 0], state[ip, 2], mat_p, aux_f, aux_i)
        return hard

    return hardening_modulus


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
    yield_stress: Any = None  # Optional read-only @wp.func(mat_p, state, ip, aux_f, aux_i) -> f_t
    hardening_modulus: Any = None  # Optional read-only @wp.func(mat_p, state, ip, aux_f, aux_i) -> f_t
    is_plane_stress: bool = False  # Shell-only. The update directly enforces sigma_zz = 0.
    has_membrane_viscosity: bool = False
    # Output hook (state by element and fiber, packed block state, cell fields).
    extract_shell_cell_fields: Optional[Callable[[Any, Any, Dict[str, Any]], None]] = None
    young_modulus: Any = None  # @wp.func(params) for truss and beam wave speeds
    # Truss update (sigma, D, dt, params, state, ip, aux_f, aux_i)
    # returns (axial stress tensor, lateral rate, work density, conv_ok).
    uniaxial_update: Any = None
    beam_work_factor: Any = None  # Optional @wp.func(params, material_rate) multiplying plastic work / yield


@dataclass(frozen=True)
class FailureLawSpec:
    """Precision-specialized failure criterion bound into element kernels."""

    fail_type: str
    n_fail_state: int
    param_struct: Any
    pack_params: Callable[[Optional[FailureModel]], Any]
    # 0 keeps the point, 1 latches rupture, 2 counts a directional damage cap only.
    check_failure: Any
    validate_material_pair: Optional[Callable[[Any, Optional[Any], Precision], None]] = None
    progressive_shell_rupture: bool = False
