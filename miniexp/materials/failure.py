# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat025/mat25_tsaiwu_c.F90
#   - engine/source/materials/mat/mat025/sigeps25c.F
#   - engine/source/materials/mat/mat028/sigeps28.F
#   - engine/source/materials/fail/johnson_cook/fail_johnson.F
#   - engine/source/materials/mat_share/mulaw.F90
#   - engine/source/materials/mat_share/mmain.F90
#   - engine/source/materials/fail/max_strain/fail_maxstrain_s.F
#   - hm_cfg_files/config/CFG/radioss2025/FAIL/fail_johnson.cfg
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Composable failure models separated from constitutive material laws.

Each element block specializes on (elem_type, law_type, failure_type) via Warp
closure capture so there is zero runtime branching inside element kernels.

Supported failure models:
  - `none`: no failure check (`n_fail_state = 0`)
  - `fail_honeycomb`: component strain rupture (`n_fail_state = 1`, binary)
  - `fail_composite`: LAW25 rupture latch or directional damage cap (`n_fail_state = 1`)
  - `fail_plastic_strain`: deletes element when `eps_p >= eps_p_max` (`n_fail_state = 1`: damage)
  - `fail_johnson_cook`: OpenCourant `/FAIL/JOHNSON` cumulative damage (`n_fail_state = 1`: damage)
      eps_f = max(eps_f_min, (D1 + D2 * exp(D3 * p_mean / sigma_vm)) * (1 + D4 * ln(max(1, mat_rate / eps0_dot))))
      D += d_eps_p / eps_f when eps_f > 0   (delete when D >= 1)
"""

import functools
import math
from typing import Any, Callable, Dict, Optional

import numpy as np
import warp as wp

from miniexp.materials.base import FailureLawSpec, check_parameter_range
from miniexp.model import (
    CompositeFailure, CompositeShellMaterial, FailureModel, HoneycombFailure,
    JohnsonCookFailure, PlasticStrainFailure,
)
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=4)
def make_no_failure_spec(prec: Precision) -> FailureLawSpec:
    f_t = prec.wp_float
    m_t = prec.wp_mat33

    @wp.struct
    class NoFailParams:
        dummy: wp.int32

    @wp.func
    def check_failure(
        sigma: m_t,
        state: wp.array2d(dtype=f_t),
        fail_state: wp.array2d(dtype=f_t),
        ip: wp.int32,
        dt: f_t,
        fp: NoFailParams,
    ) -> wp.int32:
        return wp.int32(0)

    def pack_params(_fail: Optional[FailureModel]) -> NoFailParams:
        p = NoFailParams()
        p.dummy = 0
        return p

    return FailureLawSpec(
        fail_type="none",
        n_fail_state=0,
        param_struct=NoFailParams,
        pack_params=pack_params,
        check_failure=check_failure,
    )


@functools.lru_cache(maxsize=4)
def make_plastic_strain_failure_spec(prec: Precision) -> FailureLawSpec:
    f_t = prec.wp_float
    m_t = prec.wp_mat33

    @wp.struct
    class PlasticStrainFailParams:
        eps_p_max: f_t

    @wp.func
    def check_failure(
        sigma: m_t,
        state: wp.array2d(dtype=f_t),
        fail_state: wp.array2d(dtype=f_t),
        ip: wp.int32,
        dt: f_t,
        fp: PlasticStrainFailParams,
    ) -> wp.int32:
        ep = state[ip, 0]
        if fp.eps_p_max > f_t(0.0):
            dmg = wp.min(f_t(1.0), wp.max(f_t(0.0), ep / fp.eps_p_max))
            fail_state[ip, 0] = dmg
            if ep >= fp.eps_p_max:
                return wp.int32(1)
        return wp.int32(0)

    def pack_params(fail: Optional[FailureModel]) -> PlasticStrainFailParams:
        p = PlasticStrainFailParams()
        if fail is None:
            p.eps_p_max = 0.0
        else:
            assert isinstance(fail, PlasticStrainFailure)
            if not math.isfinite(fail.eps_p_max) or fail.eps_p_max <= 0.0:
                raise ValueError(
                    f"PlasticStrainFailure eps_p_max must be finite and > 0, got {fail.eps_p_max}"
                )
            # A positive threshold rounded to zero silently disables deletion.
            with np.errstate(over="ignore", under="ignore"):
                limit = prec.np_float(fail.eps_p_max)
            if not 0 < limit < math.inf:
                raise ValueError(f"PlasticStrainFailure eps_p_max not representable in {prec.name}")
            p.eps_p_max = float(limit)
        return p

    return FailureLawSpec(
        fail_type="fail_plastic_strain",
        n_fail_state=1,
        param_struct=PlasticStrainFailParams,
        pack_params=pack_params,
        check_failure=check_failure,
    )


@functools.lru_cache(maxsize=4)
def make_johnson_cook_failure_spec(prec: Precision) -> FailureLawSpec:
    """Use p_mean = +tr(sigma)/3, positive in tension (fail_johnson.F:110).

    Standard ductile metals therefore use D3 <= 0. Nonpositive fracture
    strain after applying eps_f_min skips the increment (fail_johnson.F:121-123).
    """
    f_t = prec.wp_float
    m_t = prec.wp_mat33

    @wp.struct
    class JohnsonCookFailParams:
        D1: f_t
        D2: f_t
        D3: f_t
        D4: f_t
        eps0_dot: f_t
        eps_f_min: f_t

    @wp.func
    def check_failure(
        sigma: m_t,
        state: wp.array2d(dtype=f_t),
        fail_state: wp.array2d(dtype=f_t),
        ip: wp.int32,
        dt: f_t,
        fp: JohnsonCookFailParams,
    ) -> wp.int32:
        dmg = fail_state[ip, 0]
        if dt > f_t(0.0):
            d_ep = state[ip, 1] * dt
            if d_ep > f_t(0.0):
                # OpenCourant fail_johnson.F:110 uses mean stress positive in tension
                p_mean = (sigma[0, 0] + sigma[1, 1] + sigma[2, 2]) / f_t(3.0)
                eye = wp.identity(n=3, dtype=f_t)
                s_dev = sigma - p_mean * eye
                svm = wp.sqrt(wp.max(f_t(0.0), f_t(1.5) * wp.ddot(s_dev, s_dev)))
                triax = p_mean / wp.max(svm, f_t(1e-20))
                arg = wp.max(f_t(-50.0), wp.min(f_t(50.0), fp.D3 * triax))
                eps_f = fp.D1 + fp.D2 * wp.exp(arg)
                if fp.D4 != f_t(0.0) and fp.eps0_dot > f_t(0.0):
                    # Use the material rate for D4 (mulaw.F90:2323-2328 for
                    # LAW36/44, mmain.F90:2086-2090,2199-2203 for LAW2).
                    rate_eff = state[ip, 2]
                    ratio = wp.max(f_t(1.0), rate_eff / fp.eps0_dot)
                    eps_f = eps_f * (f_t(1.0) + fp.D4 * wp.log(ratio))
                eps_f = wp.max(eps_f, fp.eps_f_min)
                if eps_f > f_t(0.0):
                    dmg = wp.min(f_t(1.0), dmg + d_ep / eps_f)
                fail_state[ip, 0] = dmg
        if dmg >= f_t(1.0):
            return wp.int32(1)
        return wp.int32(0)

    def pack_params(fail: Optional[FailureModel]) -> JohnsonCookFailParams:
        if not isinstance(fail, JohnsonCookFailure):
            raise ValueError("JohnsonCookFailure parameter object is required")
        fail.validate()
        p = JohnsonCookFailParams()
        with np.errstate(over="ignore", under="ignore"):
            for name in ("D1", "D2", "D3", "D4", "eps0_dot", "eps_f_min"):
                raw = getattr(fail, name)
                value = prec.np_float(raw)
                if not np.isfinite(value) or (raw != 0 and value == 0):
                    raise ValueError(f"JohnsonCookFailure {name} not representable in {prec.name}")
                setattr(p, name, float(value))
        return p

    return FailureLawSpec(
        fail_type="fail_johnson_cook",
        # engine/source/materials/fail/johnson_cook/fail_johnson_c.F:110-119
        shell_in_plane_stress=True,
        n_fail_state=1,
        param_struct=JohnsonCookFailParams,
        pack_params=pack_params,
        check_failure=check_failure,
    )


def _check_precision(prec: Precision, *limits: float) -> None:
    """A positive rupture limit must stay positive and finite after narrowing."""
    with np.errstate(over="ignore", under="ignore"):
        if any(limit and not 0 < prec.np_float(limit) < math.inf for limit in limits):
            raise ValueError(f"LAW25 parameters not representable in {prec.name}")


def _validate_composite_pair(mat: Any, failure: Optional[FailureModel], prec: Precision) -> None:
    """Check both embedded and separately registered limits before device allocation."""
    if not isinstance(mat, CompositeShellMaterial):
        raise ValueError("CompositeFailure requires LAW25")
    if not isinstance(failure, CompositeFailure):
        raise ValueError("LAW25 Ioff=6 requires CompositeFailure in block.failures")
    if mat.failure is not None and failure is not mat.failure:
        raise ValueError("LAW25 block.failures entry must match mat.failure")
    mat.validate_failure(failure)
    _check_precision(prec, failure.eps_f1, failure.eps_f2, failure.wp_max)
    for axis, onset, limit in ((1, mat.eps_t1, failure.eps_f1),
                               (2, mat.eps_t2, failure.eps_f2)):
        if limit and prec.np_float(limit) <= prec.np_float(onset):
            raise ValueError(f"LAW25 requires eps_f{axis} > eps_t{axis} at {prec.name} precision")


@functools.lru_cache(maxsize=4)
def make_composite_failure_spec(prec: Precision) -> FailureLawSpec:
    """Ioff=6, NFIS3 in mat25_tsaiwu_c.F90 and sigeps25c.F.

    Column 0 (n_fail_state=1) latches total ply rupture. The section keeps
    the triggering stress, then reduces every component by 20% per cycle.
    Reaching dmax alone counts toward deletion but retains directional
    stiffness and does not start the 0.8 decay. Full deletion follows the
    solver's immediate mass rebuild instead of the native OFF ramp.
    """
    f_t, m_t = prec.wp_float, prec.wp_mat33

    @wp.struct
    class CompositeFailParams:
        eps_f1: f_t
        eps_f2: f_t
        wp_max: f_t

    @wp.func
    def check_failure(
        sigma: m_t, state: wp.array2d(dtype=f_t), fail_state: wp.array2d(dtype=f_t),
        ip: wp.int32, dt: f_t, fp: CompositeFailParams,
    ) -> wp.int32:
        if fail_state[ip, 0] >= f_t(1.0):
            return wp.int32(1)
        if dt > f_t(0.0):
            if ((fp.wp_max > f_t(0.0) and state[ip, 0] >= fp.wp_max)
                    or (fp.eps_f1 > f_t(0.0) and state[ip, 1] >= fp.eps_f1)
                    or (fp.eps_f2 > f_t(0.0) and state[ip, 2] >= fp.eps_f2)):
                fail_state[ip, 0] = f_t(1.0)
                return wp.int32(1)
            if state[ip, 5] >= f_t(1.0):
                return wp.int32(2)
        return wp.int32(0)

    def pack_params(failure: CompositeFailure) -> CompositeFailParams:
        if not isinstance(failure, CompositeFailure):
            raise ValueError("LAW25 Ioff=6 requires CompositeFailure")
        failure.validate()
        _check_precision(prec, failure.eps_f1, failure.eps_f2, failure.wp_max)
        p = CompositeFailParams()
        p.eps_f1 = failure.eps_f1
        p.eps_f2 = failure.eps_f2
        p.wp_max = failure.wp_max
        return p

    return FailureLawSpec(
        fail_type="fail_composite", n_fail_state=1, param_struct=CompositeFailParams,
        pack_params=pack_params, check_failure=check_failure,
        validate_material_pair=_validate_composite_pair, progressive_shell_rupture=True,
    )


@functools.lru_cache(maxsize=4)
def make_honeycomb_failure_spec(prec: Precision) -> FailureLawSpec:
    """Strict tensile and tensor shear limits (sigeps28.F:210–216)."""
    f_t, v_t, m_t = prec.wp_float, prec.wp_vec3, prec.wp_mat33

    @wp.struct
    class HoneycombFailParams:
        normal: v_t
        shear: v_t

    @wp.func
    def check_failure(
        sigma: m_t, state: wp.array2d(dtype=f_t), fail_state: wp.array2d(dtype=f_t),
        ip: wp.int32, dt: f_t, fp: HoneycombFailParams,
    ) -> wp.int32:
        if dt > f_t(0.0):
            for i in range(3):
                if ((fp.normal[i] > f_t(0.0) and state[ip, i] > fp.normal[i])
                        or (fp.shear[i] > f_t(0.0)
                            and f_t(0.5) * wp.abs(state[ip, i + 3]) > fp.shear[i])):
                    fail_state[ip, 0] = f_t(1.0)
        return wp.int32(fail_state[ip, 0])

    def pack_params(fail: HoneycombFailure) -> HoneycombFailParams:
        if not isinstance(fail, HoneycombFailure):
            raise ValueError("HoneycombFailure parameter object is required")
        fail.validate()
        check_parameter_range(fail.limits, prec, "HoneycombFailure")
        p = HoneycombFailParams()
        p.normal = v_t(*fail.limits[:3])
        p.shear = v_t(*fail.limits[3:])
        return p

    return FailureLawSpec(
        fail_type="fail_honeycomb", n_fail_state=1, param_struct=HoneycombFailParams,
        pack_params=pack_params, check_failure=check_failure,
    )


FAILURE_FACTORIES: Dict[str, Callable[[Precision], FailureLawSpec]] = {
    "none": make_no_failure_spec,
    "fail_composite": make_composite_failure_spec,
    "fail_honeycomb": make_honeycomb_failure_spec,
    "fail_plastic_strain": make_plastic_strain_failure_spec,
    "fail_johnson_cook": make_johnson_cook_failure_spec,
}


def get_failure_spec(fail_type: Optional[str], prec: Precision) -> FailureLawSpec:
    key = "none" if fail_type is None else fail_type
    if key not in FAILURE_FACTORIES:
        raise KeyError(
            f"Unsupported failure model {key!r}. Available: {sorted(FAILURE_FACTORIES)}"
        )
    return FAILURE_FACTORIES[key](prec)
