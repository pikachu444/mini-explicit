# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/elements/shell/coque/shell_geometry_kernel.cu
#   - engine/source/elements/shell/coque/shell_strain_material_kernel.cu
#   - engine/source/elements/shell/coque/shell_force_assembly_kernel.cu
#   - engine/source/elements/shell/coque/cdt3.F
#   - starter/source/elements/shell/coque/cinmas.F
#   - starter/source/elements/shell/coque/corthini.F
#   - starter/source/elements/shell/coque/corthdir.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Through-thickness quadrature and iterative plane stress shared by C0, BT and QEPH."""

import functools
from typing import Any

import warp as wp

from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def stress_norm(sig: wp.mat33d) -> wp.float64:
    # Rescale before squaring. A finite stress can overflow its own precision
    # in a double contraction, which would make any residual look converged.
    peak = wp.max(wp.max(wp.abs(sig[0])), wp.max(wp.max(wp.abs(sig[1])), wp.max(wp.abs(sig[2]))))
    if peak == wp.float64(0.0):
        return peak
    scaled = sig / peak
    norm = peak * wp.sqrt(wp.ddot(scaled, scaled))
    return norm if wp.isfinite(norm) else peak


@functools.lru_cache(maxsize=4)
def _get_prop_struct(prec: Precision, oriented: bool = False) -> Any:
    f_t = prec.wp_float
    if oriented:
        vec3_t = prec.wp_vec3
        Points = wp.types.matrix(shape=(18, 4), dtype=f_t)

        @wp.struct
        class OrientedShellParams:
            thickness: f_t
            n_ipts: wp.int32
            layered_ssp: wp.int32
            ashear: f_t
            hm: f_t
            hf: f_t
            hr: f_t
            vol_min_ratio: f_t
            dm: f_t
            reference: vec3_t
            points: Points  # physical z, weight, cos(phi), sin(phi)

        return OrientedShellParams

    @wp.struct
    class Shell4PropParams:
        thickness: f_t
        n_ipts: wp.int32
        ashear: f_t
        hm: f_t
        hf: f_t
        hr: f_t
        vol_min_ratio: f_t
        dm: f_t

    return Shell4PropParams


@functools.lru_cache(maxsize=2)
def make_reference_projection(prec: Precision):
    f_t, vec3_t = prec.wp_float, prec.wp_vec3

    @wp.func
    def project(v: vec3_t, e1: vec3_t, e2: vec3_t) -> vec3_t:
        # CORTHDIR: IRP=26 uses the element frame. Otherwise the input
        # direction is unit length, and its projection must resolve in-plane.
        if wp.max(wp.abs(v)) == f_t(0.0):
            return vec3_t(f_t(1.0), f_t(0.0), f_t(0.0))
        u = vec3_t(wp.dot(v, e1), wp.dot(v, e2), f_t(0.0))
        norm = wp.length(u)
        if not (wp.isfinite(norm) and norm >= f_t(1.0e-3)):
            return vec3_t()
        return u / norm

    return project


@functools.lru_cache(maxsize=2)
def make_gauss_pt(prec: Precision):
    f_t = prec.wp_float

    @wp.func
    def gauss_pt(n: wp.int32, k: wp.int32) -> tuple[f_t, f_t]:
        """Gauss-Legendre abscissa zeta in [-1, 1] and weight w for n in 1..9 (cinmas.F)."""
        if n == 1:
            return f_t(0.0), f_t(2.0)
        if n == 2:
            a = f_t(0.5773502691896258)
            return (-a if k == 0 else a), f_t(1.0)
        if n == 3:
            a = f_t(0.7745966692414834)
            if k == 0:
                return -a, f_t(5.0) / f_t(9.0)
            if k == 1:
                return f_t(0.0), f_t(8.0) / f_t(9.0)
            return a, f_t(5.0) / f_t(9.0)
        if n == 4:
            a1 = f_t(0.8611363115940526)
            a2 = f_t(0.3399810435848563)
            w1 = f_t(0.3478548451374538)
            w2 = f_t(0.6521451548625461)
            if k == 0:
                return -a1, w1
            if k == 1:
                return -a2, w2
            if k == 2:
                return a2, w2
            return a1, w1
        if n == 5:
            a1 = f_t(0.9061798459386640)
            a2 = f_t(0.5384693101056831)
            w1 = f_t(0.2369268850561891)
            w2 = f_t(0.4786286704993665)
            w3 = f_t(0.5688888888888889)
            if k == 0:
                return -a1, w1
            if k == 1:
                return -a2, w2
            if k == 2:
                return f_t(0.0), w3
            if k == 3:
                return a2, w2
            return a1, w1
        if n == 6:
            a1 = f_t(0.9324695142031521)
            a2 = f_t(0.6612093864662645)
            a3 = f_t(0.2386191860831969)
            w1 = f_t(0.1713244923791704)
            w2 = f_t(0.3607615730481386)
            w3 = f_t(0.4679139345726910)
            if k == 0:
                return -a1, w1
            if k == 1:
                return -a2, w2
            if k == 2:
                return -a3, w3
            if k == 3:
                return a3, w3
            if k == 4:
                return a2, w2
            return a1, w1
        if n == 7:
            a1 = f_t(0.9491079123427585)
            a2 = f_t(0.7415311855993945)
            a3 = f_t(0.4058451513773972)
            w1 = f_t(0.1294849661688697)
            w2 = f_t(0.2797053914892766)
            w3 = f_t(0.3818300505051189)
            w4 = f_t(0.4179591836734694)
            if k == 0:
                return -a1, w1
            if k == 1:
                return -a2, w2
            if k == 2:
                return -a3, w3
            if k == 3:
                return f_t(0.0), w4
            if k == 4:
                return a3, w3
            if k == 5:
                return a2, w2
            return a1, w1
        if n == 8:
            a1 = f_t(0.9602898564975363)
            a2 = f_t(0.7966664774136267)
            a3 = f_t(0.5255324099163290)
            a4 = f_t(0.1834346424956498)
            w1 = f_t(0.1012285362903763)
            w2 = f_t(0.2223810344533745)
            w3 = f_t(0.3137066458778873)
            w4 = f_t(0.3626837833783620)
            if k == 0:
                return -a1, w1
            if k == 1:
                return -a2, w2
            if k == 2:
                return -a3, w3
            if k == 3:
                return -a4, w4
            if k == 4:
                return a4, w4
            if k == 5:
                return a3, w3
            if k == 6:
                return a2, w2
            return a1, w1
        # n == 9
        a1 = f_t(0.9681602395076261)
        a2 = f_t(0.8360311073266358)
        a3 = f_t(0.6133714327005904)
        a4 = f_t(0.3242534234038089)
        w1 = f_t(0.0812743883615744)
        w2 = f_t(0.1806481606948574)
        w3 = f_t(0.2606106964029354)
        w4 = f_t(0.3123470770400029)
        w5 = f_t(0.3302393550012598)
        if k == 0:
            return -a1, w1
        if k == 1:
            return -a2, w2
        if k == 2:
            return -a3, w3
        if k == 3:
            return -a4, w4
        if k == 4:
            return f_t(0.0), w5
        if k == 5:
            return a4, w4
        if k == 6:
            return a3, w3
        if k == 7:
            return a2, w2
        return a1, w1

    return gauss_pt


def make_plane_stress_evaluator(mat_spec, call_mat_update, prec: Precision, *, rate_update=None,
                                thickness_index=None):
    f_t, mat33_t = prec.wp_float, prec.wp_mat33
    MatParams = mat_spec.param_struct
    n_state = mat_spec.n_state
    State = wp.types.vector(length=max(1, n_state), dtype=f_t)
    # Tight plane-stress residual tolerance normalized by stress scale
    double = prec.name == "float64"
    ps_rel_tol = 1.0e-11 if double else 1.0e-5
    sep_tol = 1.0e-12 if double else 1.0e-5
    denom_tol = 1.0e-20 if double else 1.0e-6
    perturb = 1.0e-3 if double else 0.05
    # The nested return map may take different Newton paths on opposite
    # sides of yield. Allow up to one secant evaluation per significand bit
    # while the rate still moves. Keep the stress acceptance test unchanged.
    max_secant = 53 if double else 24
    use_section_rate = rate_update is not None

    @wp.func
    def trial(
        sig: mat33_t, D: mat33_t, dt: f_t, mat: MatParams,
        state: wp.array2d(dtype=f_t), ip: wp.int32, af: wp.array(dtype=f_t),
        ai: wp.array(dtype=wp.int32), section_rate: f_t,
    ):
        if wp.static(use_section_rate):
            return rate_update(sig, D, dt, mat, state, ip, af, ai, section_rate)
        else:
            result, work, ok = call_mat_update(
                sig, D, mat33_t(), wp.identity(n=3, dtype=f_t), dt, mat, state, ip, af, ai,
            )
            if wp.static(thickness_index is not None):
                # OpenCourant engine/source/materials/mat/mat034/sigeps34c.F:119.
                # Single-layer t_new=t_old*(1+dt*Dzz). The trial history
                # rolls back with all other state before each secant retry.
                old = state[ip, thickness_index]
                state[ip, thickness_index] = old + (f_t(1.0) + old) * (D[2, 2] * dt)
            return result, work, ok

    @wp.func
    def eval_plane_stress_ip(
        sig_old: mat33_t,
        d_xx: f_t,
        d_yy: f_t,
        d_xy: f_t,
        d_xz: f_t,
        d_yz: f_t,
        dt: f_t,
        g_ref: f_t,
        mat_p: MatParams,
        state: wp.array2d(dtype=f_t),
        ip: wp.int32,
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
        old_st: State,
        section_rate: f_t = f_t(0.0),
    ) -> tuple[mat33_t, f_t, wp.int32]:
        """Solve sigma_zz = 0 via scale-invariant secant with local state backup/restore."""
        # Scale stress and strain-rate tolerances by material modulus / active D norm (unit-invariant).
        stress_floor = wp.float64(1.0e-6) * wp.max(wp.float64(g_ref), wp.float64(1.0e-30))
        d_norm = wp.abs(d_xx) + wp.abs(d_yy) + wp.abs(d_xy) + wp.abs(d_xz) + wp.abs(d_yz)
        # A hold still advances stateful laws (relaxation, plastic rate reset).
        # Reusing a stale plastic rate would apply Johnson damage twice.
        if wp.static(n_state == 0) and d_norm <= f_t(0.0) and wp.isfinite(sig_old):
            old_scale = wp.max(stress_floor, stress_norm(wp.mat33d(sig_old)))
            if wp.abs(wp.float64(sig_old[2, 2])) <= wp.float64(ps_rel_tol) * old_scale:
                return sig_old, f_t(0.0), wp.int32(1)

        # Trial 0: initial Poisson-like guess d_zz_0 = -0.45 * (d_xx + d_yy)
        d_sum = d_xx + d_yy
        d_zz_0 = f_t(-0.45) * d_sum
        D0 = mat33_t(
            d_xx, d_xy, d_xz,
            d_xy, d_yy, d_yz,
            d_xz, d_yz, d_zz_0,
        )
        sig0, ie0, ok0 = trial(sig_old, D0, dt, mat_p, state, ip, aux_f, aux_i, section_rate)
        if ok0 == 0 or not (wp.isfinite(sig0) and wp.isfinite(ie0)):
            return sig_old, f_t(0.0), wp.int32(0)

        r0 = sig0[2, 2]
        scale0 = wp.max(stress_floor, stress_norm(wp.mat33d(sig0)))
        if wp.abs(wp.float64(r0)) <= wp.float64(ps_rel_tol) * scale0:
            return sig0, ie0, wp.int32(1)

        # Trial 1: scale-invariant perturbed guess
        d_zz_1 = f_t(-0.9) * d_sum
        # Near trace-free bending, roundoff can separate the two rate guesses
        # without resolving a stress difference at the current prestress.
        rate_scale = wp.max(d_norm, f_t(1.0e-6) / wp.max(dt, f_t(1.0e-30)))
        if wp.abs(d_zz_1 - d_zz_0) <= f_t(sep_tol) * wp.max(d_norm, f_t(1.0e-30)):
            d_zz_1 = d_zz_0 + f_t(perturb) * rate_scale

        for c in range(wp.static(n_state)):
            state[ip, c] = old_st[c]
        D1 = mat33_t(
            d_xx, d_xy, d_xz,
            d_xy, d_yy, d_yz,
            d_xz, d_yz, d_zz_1,
        )
        sig1, ie1, ok1 = trial(sig_old, D1, dt, mat_p, state, ip, aux_f, aux_i, section_rate)
        if ok1 == 0 or not (wp.isfinite(sig1) and wp.isfinite(ie1)):
            return sig_old, f_t(0.0), wp.int32(0)

        r1 = sig1[2, 2]
        scale1 = wp.max(stress_floor, stress_norm(wp.mat33d(sig1)))
        if wp.abs(wp.float64(r1)) <= wp.float64(ps_rel_tol) * scale1:
            return sig1, ie1, wp.int32(1)

        # Secant iterations (linear elastic converges in 1 iteration to machine precision)
        retried = wp.int32(0)
        for _it in range(wp.static(max_secant)):
            denom = wp.float64(r1) - wp.float64(r0)
            if wp.abs(denom) <= wp.float64(denom_tol) * wp.max(scale0, scale1):
                if retried != 0:
                    break
                retried = wp.int32(1)
                d_zz_2 = d_zz_1 + f_t(0.1) * rate_scale
            else:
                d_zz_2 = d_zz_1 - f_t(wp.float64(r1) / denom) * (d_zz_1 - d_zz_0)
            if not wp.isfinite(d_zz_2) or d_zz_2 == d_zz_1:
                break
            for c in range(wp.static(n_state)):
                state[ip, c] = old_st[c]
            D2 = mat33_t(
                d_xx, d_xy, d_xz,
                d_xy, d_yy, d_yz,
                d_xz, d_yz, d_zz_2,
            )
            sig2, ie2, ok2 = trial(sig_old, D2, dt, mat_p, state, ip, aux_f, aux_i, section_rate)
            if ok2 == 0 or not (wp.isfinite(sig2) and wp.isfinite(ie2)):
                return sig_old, f_t(0.0), wp.int32(0)
            d_zz_0 = d_zz_1
            r0 = r1
            scale0 = scale1
            d_zz_1 = d_zz_2
            r1 = sig2[2, 2]
            sig1 = sig2
            ie1 = ie2
            scale1 = wp.max(stress_floor, stress_norm(wp.mat33d(sig1)))
            if wp.abs(wp.float64(r1)) <= wp.float64(ps_rel_tol) * scale1:
                return sig1, ie1, wp.int32(1)

        return sig_old, f_t(0.0), wp.int32(0)

    return eval_plane_stress_ip
