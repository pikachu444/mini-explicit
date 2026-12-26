# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat036/sigeps36.F
#   - engine/source/tools/curve/vinter.F
#   - hm_cfg_files/config/CFG/radioss2017/MAT/matl36_plas_tab.cfg
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""LAW36: Tabulated piecewise-linear isotropic elasto-plastic material.

Governing equations:
  sigma_trial = sigma^{rot} + lam * tr(D) * dt * I + 2G * D * dt
  s_eq = sqrt(3/2 * dev(sigma_trial) : dev(sigma_trial))
  sigma_y(ep, mat_rate) interpolated from tabulated (ep, sigma) curves at
  increasing strain rates (linear or logarithmic rate interpolation).
  First admissible root along increasing plastic strain:
    f(d_ep) = s_eq - 3G * d_ep - sigma_y(ep + d_ep, mat_rate) = 0

State variables (n_state = 3):
  state[ip, 0] = eps_p      (accumulated equivalent plastic strain)
  state[ip, 1] = eps_p_dot  (equivalent plastic strain rate)
  state[ip, 2] = mat_rate   (total, plastic or deviatoric rate, 1/s)

Parameters:
  | Name            | Description                                   | Unit   |
  |-----------------|-----------------------------------------------|--------|
  | rate_mode       | total, plastic or deviatoric                  | -      |
  | rho             | Mass density                                  | kg/m^3 |
  | E               | Young's modulus                               | Pa     |
  | nu              | Poisson's ratio                               | -      |
  | curves          | List of (strain_rate, eps_p[], sigma[])       | 1/s,-,Pa |
  | log_rate_interp | False=linear rate interp, True=log rate interp| bool   |
  | eps_max         | Optional deletion plastic strain (0=disabled) | -      |

OpenCourant correspondence: LAW36 (engine/source/materials/mat/mat036/sigeps36.F).
"""

import functools
import math
from typing import Any, List

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.materials.base import MaterialLawSpec, make_j2_hardening, make_j2_yield_stress
from miniexp.materials.law36_bracket import log_ratio_64, make_first_interval, two_prod_64, two_sum_64
from miniexp.materials.return_mapping import make_j2_update
from miniexp.model import _rate_mode_code, TabulatedPlasticMaterial
from miniexp.precision import Precision


@functools.lru_cache(maxsize=4)
def make_law36_spec(prec: Precision) -> MaterialLawSpec:
    f_t = prec.wp_float

    @wp.struct
    class Law36Params:
        rate_mode: wp.int32
        rho: f_t
        E: f_t
        nu: f_t
        K: f_t
        G: f_t
        lam: f_t
        c_dil: f_t
        n_curves: wp.int32
        meta_offset: wp.int32
        knots_offset: wp.int32
        n_knots: wp.int32
        log_rate_interp: wp.int32

    @wp.func
    def eval_curve_64(
        ep: wp.float64,
        pts_off: wp.int32,
        n_pts: wp.int32,
        aux_f: wp.array(dtype=f_t),
    ) -> tuple[wp.float64, wp.float64, wp.int32]:
        # VINTER uses the nearest segment outside the table as well.
        j = wp.int32(0)
        end = n_pts - 1
        while end - j > 1:
            k = (j + end) // 2
            if ep <= wp.float64(aux_f[pts_off + 2 * k]):
                end = k
            else:
                j = k
        idx = pts_off + 2 * j
        xa = wp.float64(aux_f[idx])
        ya = wp.float64(aux_f[idx + 1])
        xb = wp.float64(aux_f[idx + 2])
        yb = wp.float64(aux_f[idx + 3])
        if ep == xa:
            if ya <= wp.float64(0.0):
                return wp.float64(0.0), wp.float64(0.0), wp.int32(0)
            return ya, (yb - ya) / (xb - xa), wp.int32(0)
        if ep == xb:
            if yb <= wp.float64(0.0):
                return wp.float64(0.0), wp.float64(0.0), wp.int32(0)
            return yb, (yb - ya) / (xb - xa), wp.int32(0)
        slope = (yb - ya) / (xb - xa)
        value = ya + slope * (ep - xa)
        if ep > xb:
            value = yb + slope * (ep - xb)
        if value <= wp.float64(0.0):
            return wp.float64(0.0), wp.float64(0.0), wp.int32(0)
        return value, slope, wp.int32(1)

    @wp.func
    def raw_yield_64(
        ep: wp.float64,
        ep_dot: wp.float64,
        p: Law36Params,
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[wp.float64, wp.float64, wp.float64, wp.float64, wp.int32]:
        rate_off = aux_i[p.meta_offset]
        nc = p.n_curves
        if nc <= 1 or ep_dot <= wp.float64(aux_f[rate_off]):
            p0 = aux_i[p.meta_offset + 1]
            n0 = aux_i[p.meta_offset + 2]
            y0, h0, inx0 = eval_curve_64(ep, p0, n0, aux_f)
            return y0, wp.float64(0.0), h0, wp.float64(0.0), inx0

        # sigeps36.F:417-439 extrapolates above the final strain rate.
        j = wp.int32(0)
        for k in range(1, nc - 1):
            if ep_dot >= wp.float64(aux_f[rate_off + k]):
                j = k
        r0 = wp.float64(aux_f[rate_off + j])
        r1 = wp.float64(aux_f[rate_off + j + 1])

        p0 = aux_i[p.meta_offset + 1 + 2 * j]
        n0 = aux_i[p.meta_offset + 2 + 2 * j]
        p1 = aux_i[p.meta_offset + 1 + 2 * (j + 1)]
        n1 = aux_i[p.meta_offset + 2 + 2 * (j + 1)]
        y0, h0, inx0 = eval_curve_64(ep, p0, n0, aux_f)
        y1, h1, inx1 = eval_curve_64(ep, p1, n1, aux_f)

        inexact = wp.int32(1)
        if p.log_rate_interp != 0:
            denom = log_ratio_64(r1, r0)
            rfac = log_ratio_64(ep_dot, r0) / denom
            drfac = wp.float64(1.0) / (ep_dot * denom)
        else:
            denom = r1 - r0
            rfac = (ep_dot - r0) / denom
            drfac = wp.float64(1.0) / denom
            if inx0 == 0 and inx1 == 0 and rfac * denom == ep_dot - r0:
                inexact = wp.int32(0)

        rfac = wp.max(wp.float64(0.0), rfac)
        y_diff, y_diff_err = two_sum_64(y1, -y0)
        p_hi, p_lo = two_prod_64(rfac, y_diff)
        sy, s_err = two_sum_64(y0, p_hi)
        sy_err = (s_err + p_lo) + rfac * y_diff_err
        h = h0 + rfac * (h1 - h0)
        dsy_dedot = drfac * (y1 - y0)
        return sy, sy_err, h, dsy_dedot, inexact

    @wp.func
    def eval_yield(
        ep: f_t, rate: f_t, p: Law36Params,
        data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32),
    ) -> tuple[f_t, f_t, f_t]:
        sy, sy_err, h, dr, _inx = raw_yield_64(wp.float64(ep), wp.float64(rate), p, data, meta)
        if sy + sy_err <= wp.float64(0.0):
            return f_t(0.0), f_t(0.0), f_t(0.0)
        return f_t(sy), f_t(h), f_t(dr)

    first_interval = make_first_interval(prec, Law36Params, eval_curve_64, raw_yield_64, eval_yield)
    update_stress = make_j2_update(prec, Law36Params, eval_yield, first_interval)

    @wp.func
    def sound_speed(params: Law36Params) -> f_t:
        return params.c_dil

    @wp.func
    def tangent_shear(
        params: Law36Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
    ) -> f_t:
        return params.G

    def _validate_and_elastic(mat: TabulatedPlasticMaterial) -> tuple[float, float, float, float]:
        if not math.isfinite(mat.rho) or mat.rho <= 0.0:
            raise ValueError(f"TabulatedPlasticMaterial rho must be > 0, got {mat.rho}")
        if not math.isfinite(mat.E) or mat.E <= 0.0:
            raise ValueError(f"TabulatedPlasticMaterial E must be > 0, got {mat.E}")
        if not math.isfinite(mat.nu) or not (-1.0 < mat.nu < 0.5):
            raise ValueError(f"TabulatedPlasticMaterial nu must be in (-1, 0.5), got {mat.nu}")
        if not mat.curves:
            raise ValueError(f"TabulatedPlasticMaterial {mat.mat_id} requires at least 1 curve")
        K = mat.E / (3.0 * (1.0 - 2.0 * mat.nu))
        G = mat.E / (2.0 * (1.0 + mat.nu))
        lam = K - (2.0 / 3.0) * G
        c_dil = math.sqrt((K + (4.0 / 3.0) * G) / mat.rho)
        return K, G, lam, c_dil

    def pack_params(mat: TabulatedPlasticMaterial) -> Law36Params:
        K, G, lam, c_dil = _validate_and_elastic(mat)
        p = Law36Params()
        p.rate_mode = _rate_mode_code(mat.rate_mode)
        p.rho = float(mat.rho)
        p.E = float(mat.E)
        p.nu = float(mat.nu)
        p.K = K
        p.G = G
        p.lam = lam
        p.c_dil = c_dil
        p.n_curves = len(mat.curves)
        p.meta_offset = 0
        p.log_rate_interp = 1 if mat.log_rate_interp else 0
        return p

    def pack_block_params(
        materials: List[TabulatedPlasticMaterial], device: str, prec_arg: Precision
    ) -> tuple[Any, Any, Any]:
        aux_f_list: List[float] = []
        aux_i_list: List[int] = []
        packed: List[Any] = []

        for mat in materials:
            p = pack_params(mat)
            # Validate the values as represented by the device. Neighboring
            # float64 points or rates can coincide after float32 conversion.
            with np.errstate(over="ignore"):
                rates = np.asarray([c[0] for c in mat.curves], dtype=prec_arg.np_float)
            if not np.all(np.isfinite(rates)) or np.any(rates < 0):
                raise ValueError(f"LAW36 mat {mat.mat_id} strain rates must be finite and >= 0")
            if mat.log_rate_interp and len(rates) > 1 and np.any(rates <= 0):
                raise ValueError(f"LAW36 mat {mat.mat_id} log rate interpolation requires rates > 0")
            if np.any(np.diff(rates) <= 0):
                raise ValueError(f"LAW36 mat {mat.mat_id} strain rates must be strictly increasing")

            meta_off = len(aux_i_list)
            rate_off = len(aux_f_list)
            aux_i_list.append(rate_off)
            aux_f_list.extend(rates)

            knots = set()
            for rate, eps_arr, sig_arr in mat.curves:
                with np.errstate(over="ignore"):
                    xa = np.asarray(eps_arr, dtype=prec_arg.np_float)
                    ya = np.asarray(sig_arr, dtype=prec_arg.np_float)
                if xa.ndim != 1 or ya.ndim != 1 or xa.shape != ya.shape or xa.size < 2:
                    raise ValueError(
                        f"LAW36 mat {mat.mat_id} curve (rate={rate}) requires matching 1D arrays >= 2 pts"
                    )
                if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
                    raise ValueError(f"LAW36 mat {mat.mat_id} curve values must be finite")
                if xa[0] < 0.0 or np.any(np.diff(xa) <= 0.0):
                    raise ValueError(
                        f"LAW36 mat {mat.mat_id} plastic strain abscissa must start >= 0 and strictly increase"
                    )
                if ya[0] <= 0.0 or np.any(ya < 0.0):
                    raise ValueError(f"LAW36 mat {mat.mat_id} yield stresses must be >= 0 and start > 0")
                # Include extrapolated zero crossings of each curve. Inside
                # the table all ordinates are nonnegative by construction.
                knots.update(xa.tolist())
                for i, j in ((0, 1), (-1, -2)):
                    if ya[j] > ya[i]:
                        dx = float(xa[j]) - float(xa[i])
                        zero = float(xa[i]) - float(ya[i]) * dx / (float(ya[j]) - float(ya[i]))
                        if 0 < zero < np.finfo(prec_arg.np_float).max:
                            knots.add(zero)
                pts_off = len(aux_f_list)
                aux_i_list.append(pts_off)
                aux_i_list.append(int(xa.size))
                for xv, yv in zip(xa.tolist(), ya.tolist()):
                    aux_f_list.append(xv)
                    aux_f_list.append(yv)

            p.knots_offset = len(aux_f_list)
            p.n_knots = len(knots)
            aux_f_list.extend(sorted(knots))
            p.meta_offset = meta_off
            packed.append(p)

        mat_arr = wp.array(packed, dtype=Law36Params, device=device)
        aux_f = wp.array(np.asarray(aux_f_list, dtype=prec_arg.np_float), dtype=f_t, device=device)
        aux_i = wp.array(np.asarray(aux_i_list, dtype=np.int32), dtype=wp.int32, device=device)
        return mat_arr, aux_f, aux_i

    return MaterialLawSpec(
        law_type="law36_plas_tab",
        n_state=3,
        param_struct=Law36Params,
        pack_params=pack_params,
        update_stress=update_stress,
        sound_speed=sound_speed,
        tangent_shear=tangent_shear,
        pack_block_params=pack_block_params,
        n_plastic_state=3,
        yield_stress=make_j2_yield_stress(prec, Law36Params, eval_yield),
        hardening_modulus=make_j2_hardening(prec, Law36Params, eval_yield),
    )
