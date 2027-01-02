# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens, and OpenCourant contributors under GNU AGPL v3.

"""Material law specification container and helpers."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import warp as wp

from miniexp.model.material_base import FailureModel
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


def check_parameter_range(values: Sequence[float], prec: Precision, label: str) -> None:
    """A nonzero modulus or decay rate must not silently switch off on upload."""
    source = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        packed = source.astype(prec.np_float)
    if not np.isfinite(packed).all() or np.any((source != 0) & (packed == 0)):
        raise ValueError(f"{label} parameters not representable in {prec.name}")


@wp.func
def packed_young_modulus(params: Any):
    """Use the input modulus directly, even when K is tiny compared with G."""
    return params.E


@wp.func
def uniaxial_membrane_speed(params: Any, prop: Any):
    """CNCOEF3B retains PM(27) when the shell law leaves SSP unchanged.

    OpenCourant engine/source/elements/sh3n/coquedk/cncoef3.F:396 and
    starter/source/materials/mat/mat001/hm_read_mat01.F:120,131,
    starter/source/materials/mat/mat002/hm_read_mat02_jc.F90:237,244 and
    starter/source/materials/mat/mat002/hm_read_mat02_zerilli.F90:200,207.
    """
    return wp.sqrt(params.E / params.rho)


@wp.func
def plane_stress_membrane_speed(params: Any, prop: Any):
    """The shell update overwrites SSP with sqrt(A11/rho) before MULAWC damping.

    OpenCourant starter/source/materials/mat/mat036/hm_read_mat36.F:300,
    starter/source/materials/mat/mat044/hm_read_mat44.F:248,280,
    engine/source/materials/mat/mat036/sigeps36c.F:187,207 and
    engine/source/materials/mat/mat044/sigeps44c.F:150,192.
    """
    nu = params.nu
    return wp.sqrt(params.E / (type(nu)(1.0) - nu * nu) / params.rho)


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


def make_power_law_evaluators(prec: Precision, Params: Any, evaluate: Any) -> tuple[Any, Any]:
    """OpenCourant engine/source/materials/mat/mat002/m2cplr.F:186-192,274-280.

    The yield stress and cap test always use incoming plastic strain. Only
    the TYPE1 trial tangent uses a shifted strain to regularize first yield.
    """
    f_t = prec.wp_float

    @wp.func
    def eval_yield(
        ep: f_t, rate: f_t, mat: Params,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[f_t, f_t, f_t]:
        return evaluate(ep, ep, rate, mat)

    @wp.func
    def trial_factors(
        mat: Params, ep: f_t, state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[f_t, f_t]:
        sy, h, _dr = evaluate(ep, ep + f_t(1.e-7), state[ip, 2], mat)
        return sy, h

    return eval_yield, trial_factors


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
    # For rotating material axes, round the HEX8 Cayley transform only after
    # transporting stress. Intermediate float32 matrices can lose orthogonality.
    double_hex8_rotation: bool = False
    needs_state_sound_speed: bool = False
    n_plastic_state: int = 0
    yield_stress: Any = None  # Optional read-only @wp.func(mat_p, state, ip, aux_f, aux_i) -> f_t
    hardening_modulus: Any = None  # Optional read-only @wp.func(mat_p, state, ip, aux_f, aux_i) -> f_t
    is_plane_stress: bool = False  # Shell-only. The update directly enforces sigma_zz = 0.
    qeph_poisson: Any = None  # Isotropic in-plane elasticity independent of the shell CFL bound.
    qeph_elastic_stabilization: bool = False  # Disable plastic HG limiting even when the section yields.
    has_membrane_viscosity: bool = False
    membrane_speed: Any = None  # @wp.func(params, shell_prop) -> SSP for Dm, independent of CFL
    elastic_transverse_shear: bool = False  # TYPE1 updates xz, yz outside the in-plane return.
    type1_rate_update: Any = None  # update_stress with an extra section-equivalent rate argument
    shell_trial_factors: Any = None  # TYPE1 unweighted mean of trial yield and tangent factors
    # Output hook (state by element and fiber, packed block state, cell fields).
    extract_shell_cell_fields: Optional[Callable[[Any, Any, Dict[str, Any]], None]] = None
    young_modulus: Any = None  # @wp.func(params) for truss and beam wave speeds
    # Truss update (sigma, D, dt, params, state, ip, aux_f, aux_i)
    # returns (axial stress tensor, lateral rate, work density, conv_ok).
    uniaxial_update: Any = None
    beam_work_factor: Any = None  # Optional @wp.func(params, material_rate) multiplying plastic work / yield
    # Directional scalar FB stiffness assumes a linear elastic shear response.
    directional_hourglass: bool = False
    supports_tet10: bool = False
    supports_penta6: bool = False
    supports_heph: bool = False  # Elastic response with a Poisson ratio in the packed parameters.
    # Single-fiber BT. The material reserves this unused column for t/t0 - 1.
    bt_thickness_index: Optional[int] = None
    bt_update: Any = None  # Alternate corotated trial with the full dispatch signature.
    bt_wave_state: Any = None  # Current (speed, density) for the Courant bound and viscosity.
    bt_default_dm: float = 0.0

    def __post_init__(self) -> None:
        index = self.bt_thickness_index
        if index is not None:
            if type(index) is not int or not 0 <= index < self.n_state:
                raise ValueError("BT thickness index must name a material state column")
            if self.is_plane_stress or self.type1_rate_update is not None:
                raise ValueError("BT thickness requires the three-dimensional secant trial")
        if not np.isfinite(self.bt_default_dm) or self.bt_default_dm < 0:
            raise ValueError("BT default Dm must be finite and nonnegative")
        if self.bt_default_dm and (not self.has_membrane_viscosity
                                   or (self.bt_wave_state is None and self.membrane_speed is None)):
            raise ValueError("BT default Dm requires membrane viscosity and a wave speed")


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
    shell_in_plane_stress: bool = False  # Shell damage uses xx, yy and xy only.
