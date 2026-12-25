# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/materials/mat/mat070/sigeps70.F
#   - starter/source/materials/mat/mat070/hm_read_mat70.F
#   - starter/source/materials/mat/mat070/law70_upd.F
#   - starter/source/materials/mat/mat070/m70init.F
#   - starter/source/materials/time_step/dt70law.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""LAW70: Tabulated nonlinear viscoelastic foam with unloading & hysteresis.

Governing equations (corotational / Hughes-Winget objective strain update):
  eps^{rot} = Q * eps^n * Q^T  (symmetrized)
  eps^{n+1} = eps^{rot} + D * dt
  epst      = ||eps^{n+1}||_F = sqrt(eps : eps)
  delta     = epst - epst^n

  Effective stiffness E evolves between [E0, E_max] using:
    eps_s_new = max(0, epst - yld_e / E),  AA = (E_max - E0) / eps_max
    E = clamp(E + AA * (eps_s_new - eps_s^n), E0, E_max)   (monotone on load/unload)

  Trial elastic projection from total strain (sigeps70.F:456-590):
    sig_el = lambda(E, nu) * tr(eps^{n+1}) * I + 2 * G(E, nu) * eps^{n+1}
    sig_new = (yld / ||sig_el||_F) * sig_el
  Unloading formulation (iflag):
    0: explicit unloading curve with elastic transition check (IE_CST)
    1: unloading curve ratio applied to deviatoric stress
    2: unloading curve ratio applied to full stress
    3: shape/hysteresis energy ratio applied to deviatoric stress
    4: shape/hysteresis energy ratio applied to full stress

  Courant sound speed uses conservative maximum longitudinal modulus:
    c_dil = sqrt(E_max * (1 - nu) / ((1 + nu) * (1 - 2 * nu) * rho))

  Note on OpenCourant convention difference:
    hm_read_mat70.F:379 marks LAW70 as SMALL_STRAIN (whereas miniexp updates
    strain via midpoint logarithmic increment D*dt and current volume V). At
    large strains (>10%), this produces ~1-2% difference vs native OpenCourant.
    As in OpenCourant, unload_curve > load_curve is not blocked (allows ru > 1
    in iflag 1/2). Past the last curve point, eval_curve_1d linearly
    extrapolates from the final segment (clamped >= 0).

State variables (n_state = 14):
  state[ip, 0..5] = eps (xx, yy, zz, xy, yz, zx) total symmetric strain
  state[ip, 6]    = eps_s (accumulated effective strain for E update)
  state[ip, 7]    = w_max (maximum accumulated loading energy)
  state[ip, 8]    = E (current effective Young's modulus; 0 -> init E0)
  state[ip, 9]    = epst_prev (previous Frobenius strain norm)
  state[ip, 10]   = iload_prev (+1 load, -1 unload, 0 initial)
  state[ip, 11]   = yld_prev (previous effective stress norm)
  state[ip, 12]   = w_cur (current unloading/loading energy)
  state[ip, 13]   = yld_elas_prev (previous static curve stress)

Parameters (consistent mass-length-time units, e.g. SI):
  | Name         | Description                                     | SI Unit |
  |--------------|-------------------------------------------------|---------|
  | rho          | Initial mass density (> 0)                      | kg/m^3  |
  | E0           | Initial Young's modulus (> 0)                   | Pa      |
  | nu           | Poisson's ratio in [0, 0.5)                     | -       |
  | E_max        | Max Young's modulus (0 = auto from max slope)   | Pa      |
  | eps_max      | Max curve strain (> 0, linear lock-up above)    | -       |
  | load_curve   | (eps[], sig[]) starting at (0, 0)               | -, Pa   |
  | unload_curve | Optional (eps[], sig[]) starting at (0, 0)      | -, Pa   |
  | iflag        | Unloading mode in {0, 1, 2, 3, 4}               | -       |
  | shape        | Unloading shape exponent (> 0, iflag 3/4)       | -       |
  | hys          | Hysteretic factor in (0, 1] (iflag 3/4)         | -       |
"""

import functools
import math
from typing import Any, List, Tuple

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False})

from miniexp.materials.base import MaterialLawSpec, midpoint_work
from miniexp.model import TabulatedFoamMaterial
from miniexp.precision import Precision


def _validate_foam_curve(
    mat_id: int,
    label: str,
    curve: Tuple[np.ndarray, np.ndarray],
    np_float: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore"):
        xa = np.asarray(curve[0], dtype=np_float)
        ya = np.asarray(curve[1], dtype=np_float)
    if xa.ndim != 1 or ya.ndim != 1 or xa.shape != ya.shape or xa.size < 2:
        raise ValueError(f"LAW70 mat {mat_id} {label} requires matching 1D arrays with >= 2 points")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError(f"LAW70 mat {mat_id} {label} contains non-finite values")
    if xa[0] != 0.0 or ya[0] != 0.0:
        raise ValueError(
            f"LAW70 mat {mat_id} {label} must start at (0, 0), got ({float(xa[0])}, {float(ya[0])})"
        )
    if np.any(np.diff(xa) <= 0.0):
        raise ValueError(f"LAW70 mat {mat_id} {label} strain values must strictly increase")
    if np.any(ya < 0.0):
        raise ValueError(f"LAW70 mat {mat_id} {label} stress values must be >= 0")
    return xa, ya


@functools.lru_cache(maxsize=4)
def make_law70_spec(prec: Precision) -> MaterialLawSpec:
    f_t = prec.wp_float
    m_t = prec.wp_mat33

    @wp.struct
    class Law70Params:
        rho: f_t
        E0: f_t
        nu: f_t
        E_max: f_t
        eps_max: f_t
        AA: f_t
        c_dil: f_t
        shape: f_t
        hys: f_t
        iflag: wp.int32
        load_off: wp.int32
        load_n: wp.int32
        unload_off: wp.int32
        unload_n: wp.int32

    @wp.func
    def eval_curve_1d(
        x: f_t, off: wp.int32, n_pts: wp.int32, aux_f: wp.array(dtype=f_t)
    ) -> f_t:
        x0 = aux_f[off]
        if x <= x0:
            return wp.max(f_t(0.0), aux_f[off + 1])
        lo = wp.int32(0)
        hi = n_pts - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if x <= aux_f[off + 2 * mid]:
                hi = mid
            else:
                lo = mid
        xa = aux_f[off + 2 * lo]
        ya = aux_f[off + 2 * lo + 1]
        xb = aux_f[off + 2 * hi]
        yb = aux_f[off + 2 * hi + 1]
        slope = (yb - ya) / (xb - xa)
        val = ya + slope * (x - xa)
        return wp.max(f_t(0.0), val)

    @wp.func
    def eval_with_lock(
        epst: f_t, eps_max: f_t, E_max: f_t, off: wp.int32, n_pts: wp.int32, aux_f: wp.array(dtype=f_t)
    ) -> f_t:
        if epst >= eps_max:
            return eval_curve_1d(eps_max, off, n_pts, aux_f) + E_max * (epst - eps_max)
        return eval_curve_1d(epst, off, n_pts, aux_f)

    @wp.func
    def update_stress(
        sigma: m_t,
        D: m_t,
        L: m_t,
        Q: m_t,
        dt: f_t,
        params: Law70Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, wp.int32]:
        if dt <= f_t(0.0):
            return sigma, f_t(0.0), wp.int32(1)

        third = f_t(1.0) / f_t(3.0)
        eye = wp.identity(n=3, dtype=f_t)
        Qt = wp.transpose(Q)

        eps_old = m_t(
            state[ip, 0], state[ip, 3], state[ip, 5],
            state[ip, 3], state[ip, 1], state[ip, 4],
            state[ip, 5], state[ip, 4], state[ip, 2],
        )
        eps_rot = Q * eps_old * Qt
        eps_rot = f_t(0.5) * (eps_rot + wp.transpose(eps_rot))
        d_eps = D * dt
        eps_new = eps_rot + d_eps
        eps_new = f_t(0.5) * (eps_new + wp.transpose(eps_new))

        epst = wp.sqrt(wp.ddot(eps_new, eps_new))
        epst_prev = state[ip, 9]
        delta = epst - epst_prev

        yld_max = eval_with_lock(epst, params.eps_max, params.E_max, params.load_off, params.load_n, aux_f)
        yld_min = yld_max
        if params.unload_n > 0:
            yld_min = eval_with_lock(epst, params.eps_max, params.E_max, params.unload_off, params.unload_n, aux_f)
        yld_elas = yld_max

        eps0_old = state[ip, 6]
        w_max = state[ip, 7]
        E = state[ip, 8]
        if E <= f_t(0.0):
            E = params.E0
        iload0 = wp.int32(state[ip, 10])
        yld_prev = state[ip, 11]
        w_cur = state[ip, 12]
        yld_elas_prev = state[ip, 13]

        iload = wp.int32(1)
        if delta < f_t(0.0):
            iload = wp.int32(-1)

        yld_e = yld_max
        if iload == -1 and params.iflag == 0:
            yld_e = yld_min

        eps_s_new = wp.max(f_t(0.0), epst - yld_e / E)
        dE = params.AA * (eps_s_new - eps0_old)
        eps_s = eps0_old
        if iload == 1:
            if iload0 != -1:
                E = E + wp.max(dE, f_t(0.0))
            eps_s = wp.max(eps0_old, eps_s_new)
        else:
            if iload0 != 1:
                E = E + wp.min(dE, f_t(0.0))
            eps_s = wp.min(eps0_old, eps_s_new)
        E = wp.clamp(E, params.E0, params.E_max)

        g = f_t(0.5) * E / (f_t(1.0) + params.nu)
        lam = E * params.nu / ((f_t(1.0) + params.nu) * (f_t(1.0) - f_t(2.0) * params.nu))

        d_sig = (lam * wp.trace(d_eps)) * eye + (f_t(2.0) * g) * d_eps
        dsig_norm = wp.sqrt(wp.ddot(d_sig, d_sig))
        sig_tr = sigma + d_sig
        svm_tr = wp.sqrt(wp.ddot(sig_tr, sig_tr))

        ie_cst = wp.int32(0)
        yld = yld_max
        if params.iflag == 0:
            if delta >= f_t(0.0):
                yld = wp.min(yld_max, svm_tr)
            else:
                yld = wp.min(wp.max(yld_min, svm_tr), yld_prev)
                ie_cst = wp.int32(1)
                if dsig_norm > yld_min and dsig_norm > svm_tr:
                    yld = yld_min
                    ie_cst = wp.int32(0)
        else:
            yld = yld_max
            w_cur = wp.max(f_t(0.0), w_cur + f_t(0.5) * (yld_elas + yld_elas_prev) * delta)
            w_max = wp.max(w_max, w_cur)

        # Spherical projection from total strain (sigeps70.F:456-662)
        sig_el = (lam * wp.trace(eps_new)) * eye + (f_t(2.0) * g) * eps_new
        svm_el = wp.sqrt(wp.ddot(sig_el, sig_el))
        sig_new = m_t(f_t(0.0))
        if svm_el > f_t(0.0):
            sig_new = (yld / svm_el) * sig_el

        if params.iflag == 0:
            if ie_cst == 1 and iload0 != 0 and iload0 != iload:
                iload = iload0
                eps_s = eps0_old
        elif iload == -1:
            ru = f_t(1.0)
            if params.iflag == 1 or params.iflag == 2:
                if yld_elas > f_t(0.0):
                    ru = yld_min / yld_elas
            elif (params.iflag == 3 or params.iflag == 4) and w_max > f_t(0.0):
                ratio = wp.clamp(w_cur / w_max, f_t(0.0), f_t(1.0))
                ru = f_t(1.0) - (f_t(1.0) - params.hys) * (f_t(1.0) - wp.pow(ratio, params.shape))
            if params.iflag == 1 or params.iflag == 3:
                p_m = wp.trace(sig_new) * third
                sig_new = (sig_new - p_m * eye) * ru + p_m * eye
            else:
                sig_new = sig_new * ru

        sig_new = f_t(0.5) * (sig_new + wp.transpose(sig_new))
        d_ie = f_t(midpoint_work(sigma, sig_new, D, dt))
        if not (wp.isfinite(sig_new) and wp.isfinite(d_ie) and wp.isfinite(E) and wp.isfinite(epst)):
            return sigma, f_t(0.0), wp.int32(0)

        state[ip, 0] = eps_new[0, 0]
        state[ip, 1] = eps_new[1, 1]
        state[ip, 2] = eps_new[2, 2]
        state[ip, 3] = eps_new[0, 1]
        state[ip, 4] = eps_new[1, 2]
        state[ip, 5] = eps_new[0, 2]
        state[ip, 6] = eps_s
        state[ip, 7] = w_max
        state[ip, 8] = E
        state[ip, 9] = epst
        state[ip, 10] = f_t(iload)
        state[ip, 11] = yld
        state[ip, 12] = w_cur
        state[ip, 13] = yld_elas

        return sig_new, d_ie, wp.int32(1)

    @wp.func
    def sound_speed(params: Law70Params) -> f_t:
        return params.c_dil

    @wp.func
    def tangent_shear(
        params: Law70Params, state: wp.array2d(dtype=f_t), ip: wp.int32
    ) -> f_t:
        e_cur = state[ip, 8]
        if e_cur <= f_t(0.0):
            e_cur = params.E0
        return f_t(0.5) * e_cur / (f_t(1.0) + params.nu)

    def pack_params(mat: TabulatedFoamMaterial) -> Any:
        if not math.isfinite(mat.rho) or mat.rho <= 0.0:
            raise ValueError(f"TabulatedFoamMaterial rho must be > 0, got {mat.rho}")
        if not math.isfinite(mat.E0) or mat.E0 <= 0.0:
            raise ValueError(f"TabulatedFoamMaterial E0 must be > 0, got {mat.E0}")
        if not math.isfinite(mat.nu) or not (0.0 <= mat.nu < 0.5):
            raise ValueError(f"TabulatedFoamMaterial nu must be in [0, 0.5), got {mat.nu}")
        if not math.isfinite(mat.eps_max) or mat.eps_max <= 0.0:
            raise ValueError(f"TabulatedFoamMaterial eps_max must be > 0, got {mat.eps_max}")
        if mat.iflag not in (0, 1, 2, 3, 4):
            raise ValueError(f"TabulatedFoamMaterial iflag must be in 0..4, got {mat.iflag}")
        if not math.isfinite(mat.shape) or mat.shape <= 0.0:
            raise ValueError(f"TabulatedFoamMaterial shape must be > 0, got {mat.shape}")
        if not math.isfinite(mat.hys) or not (0.0 < mat.hys <= 1.0):
            raise ValueError(f"TabulatedFoamMaterial hys must be in (0, 1], got {mat.hys}")
        p = Law70Params()
        p.rho = float(mat.rho)
        p.E0 = float(mat.E0)
        p.nu = float(mat.nu)
        p.eps_max = float(mat.eps_max)
        p.shape = float(mat.shape)
        p.hys = float(mat.hys)
        p.iflag = int(mat.iflag)
        return p

    def pack_block_params(
        materials: List[TabulatedFoamMaterial], device: str, prec_arg: Precision
    ) -> tuple[Any, Any, Any]:
        aux_f_list: List[float] = []
        packed: List[Any] = []
        for mat in materials:
            p = pack_params(mat)
            if mat.load_curve is None:
                raise ValueError(f"LAW70 mat {mat.mat_id} requires load_curve")
            lx, ly = _validate_foam_curve(mat.mat_id, "load_curve", mat.load_curve, prec_arg.np_float)
            slopes = np.diff(ly.astype(np.float64)) / np.diff(lx.astype(np.float64))
            stiff_max = float(np.max(slopes))
            if not math.isfinite(mat.E_max) or mat.E_max < 0.0:
                raise ValueError(f"LAW70 mat {mat.mat_id} E_max must be finite and >= 0, got {mat.E_max}")
            E_max = max(float(mat.E0), stiff_max) if mat.E_max == 0.0 else float(mat.E_max)
            if E_max < float(mat.E0):
                raise ValueError(
                    f"LAW70 mat {mat.mat_id} requires E_max >= E0, got E_max={E_max}, E0={mat.E0}"
                )
            p.E_max = E_max
            p.AA = (E_max - float(mat.E0)) / float(mat.eps_max)
            p.c_dil = math.sqrt(
                E_max * (1.0 - float(mat.nu))
                / ((1.0 + float(mat.nu)) * (1.0 - 2.0 * float(mat.nu)) * float(mat.rho))
            )

            p.load_off = len(aux_f_list)
            p.load_n = int(lx.size)
            for xv, yv in zip(lx.tolist(), ly.tolist()):
                aux_f_list.append(xv)
                aux_f_list.append(yv)

            if mat.unload_curve is not None:
                ux, uy = _validate_foam_curve(
                    mat.mat_id, "unload_curve", mat.unload_curve, prec_arg.np_float
                )
                p.unload_off = len(aux_f_list)
                p.unload_n = int(ux.size)
                for xv, yv in zip(ux.tolist(), uy.tolist()):
                    aux_f_list.append(xv)
                    aux_f_list.append(yv)
            elif mat.iflag in (1, 2):
                raise ValueError(f"LAW70 mat {mat.mat_id} iflag={mat.iflag} requires unload_curve")
            else:
                p.unload_off = 0
                p.unload_n = 0
            packed.append(p)

        mat_arr = wp.array(packed, dtype=Law70Params, device=device)
        aux_f = wp.array(np.asarray(aux_f_list, dtype=prec_arg.np_float), dtype=f_t, device=device)
        aux_i = wp.zeros(1, dtype=wp.int32, device=device)
        return mat_arr, aux_f, aux_i

    return MaterialLawSpec(
        law_type="law70_foam",
        n_state=14,
        param_struct=Law70Params,
        pack_params=pack_params,
        update_stress=update_stress,
        sound_speed=sound_speed,
        tangent_shear=tangent_shear,
        pack_block_params=pack_block_params,
        needs_kinematics=True,
    )
