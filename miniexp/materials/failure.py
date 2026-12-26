# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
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
  - `fail_composite`: LAW25 rupture latch or directional damage cap (`n_fail_state = 1`)
  - `fail_plastic_strain`: deletes element when `eps_p >= eps_p_max` (`n_fail_state = 1`: damage)
  - `fail_johnson_cook`: OpenCourant `/FAIL/JOHNSON` cumulative damage (`n_fail_state = 1`: damage)
      eps_f = max(eps_f_min, (D1 + D2 * exp(D3 * p_mean / sigma_vm)) * (1 + D4 * ln(max(1, mat_rate / eps0_dot))))
      D += d_eps_p / eps_f when eps_f > 0   (delete when D >= 1)
"""

from dataclasses import dataclass
import functools
import math
from typing import Any, Callable, Dict, Optional

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.materials.law25_composite import make_composite_failure_spec
from miniexp.model import FailureModel, JohnsonCookFailure, PlasticStrainFailure
from miniexp.precision import Precision


@dataclass(frozen=True)
class FailureLawSpec:
    """Precision-specialized failure criterion bound into element kernels."""

    fail_type: str
    n_fail_state: int
    param_struct: Any
    pack_params: Callable[[Optional[FailureModel]], Any]
    # 0 keeps the point, 1 latches rupture, 2 counts a LAW25 damage cap only.
    check_failure: Any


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
        if fail is None:
            raise ValueError("JohnsonCookFailure parameter object is required")
        assert isinstance(fail, JohnsonCookFailure)
        for name, val in (
            ("D1", fail.D1),
            ("D2", fail.D2),
            ("D3", fail.D3),
            ("D4", fail.D4),
            ("D5", fail.D5),
            ("eps0_dot", fail.eps0_dot),
            ("eps_f_min", fail.eps_f_min),
        ):
            if not math.isfinite(val):
                raise ValueError(f"JohnsonCookFailure {name} must be finite, got {val}")
        if fail.D5 != 0.0:
            raise ValueError("JohnsonCookFailure thermal parameter D5 != 0 is not supported yet")
        if fail.eps0_dot <= 0.0:
            raise ValueError(f"JohnsonCookFailure eps0_dot must be > 0, got {fail.eps0_dot}")
        if fail.eps_f_min < 0.0:
            raise ValueError(f"JohnsonCookFailure eps_f_min must be >= 0, got {fail.eps_f_min}")
        p = JohnsonCookFailParams()
        p.D1 = float(fail.D1)
        p.D2 = float(fail.D2)
        p.D3 = float(fail.D3)
        p.D4 = float(fail.D4)
        p.eps0_dot = float(fail.eps0_dot)
        p.eps_f_min = float(fail.eps_f_min)
        return p

    return FailureLawSpec(
        fail_type="fail_johnson_cook",
        n_fail_state=1,
        param_struct=JohnsonCookFailParams,
        pack_params=pack_params,
        check_failure=check_failure,
    )


FAILURE_FACTORIES: Dict[str, Callable[[Precision], FailureLawSpec]] = {
    "none": make_no_failure_spec,
    "fail_composite": make_composite_failure_spec,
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
