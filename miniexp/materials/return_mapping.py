# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Rate definitions from OpenCourant engine/source/materials/mat_share/mstrain_rate.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Isotropic J2 return mapping shared by rate-dependent plastic laws.

Solve s_eq - M d_ep - sigma_y(ep + d_ep, rate) = 0. M is 3G in 3D
and E after eliminating the free transverse strains. The law supplies
sigma_y and its partial derivatives with respect to strain and rate. The
rate derivative contributes only when rate = d_ep / dt.

State columns are accumulated plastic strain, plastic strain rate and
material strain rate. Stresses and moduli are in Pa, rates in 1/s, dt in s.
"""

from typing import Any

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.materials.base import midpoint_work
from miniexp.precision import Precision


def make_j2_update(prec: Precision, Params: Any, eval_yield: Any, first_interval: Any = None,
                   *, uniaxial: bool = False, use_section_rate: bool = False,
                   filter_rate: Any = None) -> Any:
    """Specialize the update at law construction time in the cached law factory."""
    f_t = prec.wp_float
    m_t = prec.wp_mat33
    segmented = first_interval is not None
    filtered = filter_rate is not None
    min_shrink = 1e-32 if prec.name == "float64" else 1e-16
    nr_tol = 1e-10 if prec.name == "float64" else 1e-5
    bracket_tol = 1e-14 if prec.name == "float64" else 1e-6

    @wp.func
    def update_stress(
        sigma: m_t,
        D: m_t,
        dt: f_t,
        params: Params,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
        section_rate: f_t = f_t(0.0),
    ) -> tuple[m_t, f_t, wp.int32]:
        """Return stress, work density and convergence. Commit n_state = 3 only on success."""
        if dt <= f_t(0.0):
            return sigma, f_t(0.0), wp.int32(1)

        eye = wp.identity(n=3, dtype=f_t)
        third = f_t(1.0) / f_t(3.0)
        trD = wp.trace(D)
        if wp.static(uniaxial):
            # With free sides the axial plastic strain is signed d_ep. Eliminate
            # lateral elasticity before rounding the nearly cancelling Lamé terms.
            sigma_tr = m_t()
            sigma_tr[0, 0] = sigma[0, 0] + params.E * (D[0, 0] * dt)
            s_eq = wp.abs(sigma_tr[0, 0])
            modulus = params.E
        else:
            sigma_tr = sigma + (params.lam * (trD * dt)) * eye + (f_t(2.0) * params.G * dt) * D
            mean_sig = wp.trace(sigma_tr) * third
            s_tr = sigma_tr - mean_sig * eye
            s_eq = wp.sqrt(f_t(1.5) * wp.ddot(s_tr, s_tr))
            modulus = f_t(3.0) * params.G

        # mstrain_rate.F:57-79 uses tensor shear in the 3D norms. TYPE1
        # total rate is fixed across fibers and plane-stress iterations
        # (engine/source/materials/mat/mat002/sigeps02c.F:135-138).
        fixed_rate = f_t(0.0)
        if params.rate_mode == 0:
            if wp.static(use_section_rate):
                fixed_rate = section_rate
            else:
                fixed_rate = wp.sqrt(wp.ddot(D, D))
        elif params.rate_mode == 2:
            dev = D - (trD * third) * eye
            fixed_rate = wp.sqrt((f_t(2.0) * third) * wp.ddot(dev, dev))

        if wp.static(filtered):
            fixed_rate = filter_rate(fixed_rate, state[ip, 2], dt, params)

        ep_old = state[ip, 0]
        sy0, _h0, _dr0 = eval_yield(ep_old, fixed_rate, params, aux_f, aux_i)
        if not wp.isfinite(s_eq) or not wp.isfinite(sy0) or not wp.isfinite(fixed_rate):
            return sigma, f_t(0.0), wp.int32(0)
        if s_eq <= sy0:
            state[ip, 1] = f_t(0.0)
            state[ip, 2] = fixed_rate
            d_ie = f_t(midpoint_work(sigma, sigma_tr, D, dt))
            return sigma_tr, d_ie, wp.int32(1)

        # At the upper bracket the trial deviator is exhausted. This remains
        # a valid bound even for softening and nonmonotone tabulations.
        d_ep_lo = f_t(0.0)
        d_ep_hi = s_eq / modulus
        # Here s_eq > sy0 >= 0. A fixed stress floor would depend on the work units.
        tol = f_t(nr_tol) * s_eq
        d_ep = f_t(0.5) * d_ep_hi
        if wp.static(segmented):
            # LAW36 may have several roots. Restrict the solve to the first.
            d_ep_lo, d_ep_hi, d_ep = first_interval(
                ep_old, fixed_rate, dt, s_eq, modulus, d_ep_hi, tol, params, aux_f, aux_i)
            if d_ep < f_t(0.0):
                return sigma, f_t(0.0), wp.int32(0)
        dx_old = d_ep_hi - d_ep_lo
        dx = dx_old
        shrink = f_t(0.1)
        converged = wp.int32(0)
        for _ in range(128):
            rate = d_ep / dt if params.rate_mode == 1 else fixed_rate
            sy, h, dr = eval_yield(ep_old + d_ep, rate, params, aux_f, aux_i)
            f_val = s_eq - modulus * d_ep - sy
            if wp.isfinite(f_val) and wp.abs(f_val) <= tol:
                converged = wp.int32(1)
                break
            if f_val > f_t(0.0):
                d_ep_lo = d_ep
            else:
                d_ep_hi = d_ep

            # Press et al., rtsafe. Bound the Newton step by half the
            # previous span to avoid stalling on steep rate factors.
            df = -modulus - h
            if params.rate_mode == 1:
                df = df - dr / dt
            candidate = f_t(-1.0)
            if df < f_t(0.0) and wp.abs(f_t(2.0) * f_val) <= wp.abs(dx_old * df):
                candidate = d_ep - f_val / df
            if candidate > d_ep_lo and candidate < d_ep_hi:
                d_ep_new = candidate
            elif d_ep_lo > f_t(0.0) and d_ep_hi > f_t(16.0) * d_ep_lo:
                # Separate square roots avoid underflow of the product.
                d_ep_new = wp.sqrt(d_ep_lo) * wp.sqrt(d_ep_hi)
            elif d_ep_lo == f_t(0.0):
                # Double the decades searched until a positive lower bound
                # exists, retaining ordinary bisection near underflow.
                cand_log = d_ep_hi * shrink
                d_ep_new = f_t(0.5) * d_ep_hi
                if cand_log > f_t(0.0) and cand_log < d_ep_hi:
                    d_ep_new = cand_log
                    shrink = wp.max(shrink * shrink, f_t(min_shrink))
            else:
                d_ep_new = f_t(0.5) * (d_ep_lo + d_ep_hi)
            dx_old = dx
            dx = wp.abs(d_ep_new - d_ep)
            d_ep = d_ep_new

            # A tiny absolute bracket can still contain a resolvable root
            # orders of magnitude below its upper bound (ep**n with n << 1).
            if d_ep_hi - d_ep_lo <= f_t(bracket_tol) * wp.max(d_ep_hi, f_t(1.0)):
                if d_ep <= d_ep_lo or d_ep >= d_ep_hi:
                    break

        if converged == 0:
            # A strictly interior Newton step can miss a representable root
            # at an endpoint. Check in increasing order within this bracket.
            for index in range(3):
                x = d_ep
                if index == 0:
                    x = d_ep_lo
                elif index == 2:
                    x = d_ep_hi
                if x > f_t(0.0):
                    rate = x / dt if params.rate_mode == 1 else fixed_rate
                    sy_end, _h, _dr = eval_yield(ep_old + x, rate, params, aux_f, aux_i)
                    residual = s_eq - modulus * x - sy_end
                    if wp.isfinite(residual) and wp.abs(residual) <= tol:
                        d_ep = x
                        converged = wp.int32(1)
                        break
            if converged == 0:
                return sigma, f_t(0.0), wp.int32(0)
        ep_dot = d_ep / dt
        mat_rate = ep_dot if params.rate_mode == 1 else fixed_rate
        if not wp.isfinite(d_ep) or not wp.isfinite(ep_dot):
            return sigma, f_t(0.0), wp.int32(0)

        if wp.static(uniaxial):
            # Close to complete relaxation, trial - E*d_ep loses the entire
            # flow stress. Read it at the accepted root, including endpoints.
            flow, _h, _dr = eval_yield(ep_old + d_ep, mat_rate, params, aux_f, aux_i)
            sigma_new = m_t()
            sigma_new[0, 0] = wp.sign(sigma_tr[0, 0]) * flow
        else:
            scale = wp.max(f_t(0.0), f_t(1.0) - (modulus * d_ep) / s_eq)
            sigma_new = scale * s_tr + mean_sig * eye
        state[ip, 0] = ep_old + d_ep
        state[ip, 1] = ep_dot
        state[ip, 2] = mat_rate
        d_ie = f_t(midpoint_work(sigma, sigma_new, D, dt))
        return sigma_new, d_ie, wp.int32(1)

    if not uniaxial:
        return update_stress

    @wp.func
    def uniaxial_update(
        sigma: m_t, D: m_t, dt: f_t, params: Params,
        state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, f_t, wp.int32]:
        axial, work, ok = update_stress(sigma, D, dt, params, state, ip, aux_f, aux_i)
        # Isochoric plastic flow contributes half its signed axial rate to each free side.
        trial = sigma[0, 0] + params.E * (D[0, 0] * dt)
        lateral = -params.nu * D[0, 0] + (params.nu - f_t(0.5)) * wp.sign(trial) * state[ip, 1]
        return axial, lateral, work, ok

    return uniaxial_update
