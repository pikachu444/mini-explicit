# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant references (Altair Engineering Inc., Siemens and contributors)
#   starter/source/elements/beam/peveci.F
#   starter/source/elements/spring/r4buf3.F
#   engine/source/elements/beam/pevec3.F
#   engine/source/elements/spring/r1len3.F
#   engine/source/elements/spring/r2len3.F
#   engine/source/materials/mat/mat001/m1lawt.F

"""Section frames, uniaxial constitutive constraint and stability helpers."""

from typing import Any

import warp as wp

from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def init_local_y(e_x: Any, orient_vec: Any, fallback: wp.vec3d, parallel_tol: wp.float64):
    """Project the supplied director. Only an absent director permits an automatic axis."""
    axis = wp.normalize(wp.vec3d(e_x))
    ref = wp.vec3d(orient_vec)
    peak = wp.max(wp.abs(ref))
    if peak > wp.float64(0.0):
        ref = wp.normalize(ref / peak)
    else:
        ref = wp.vec3d(0.0, 1.0, 0.0)
        if wp.length(wp.cross(axis, ref)) < parallel_tol:
            ref = fallback  # peveci.F uses global Z, r4buf3.F uses global X.
    proj = wp.cross(wp.cross(axis, ref), axis)
    norm = wp.length(proj)
    if not (wp.isfinite(norm) and norm > wp.float64(0.0)) or (peak > wp.float64(0.0) and norm < wp.float64(1.0e-3)):
        return type(e_x)(), wp.int32(0)
    return type(e_x)(proj / norm), wp.int32(1)


@wp.func
def update_corot_frame(e_x: Any, e_y_prev: Any, w1: Any, w2: Any, dt: Any):
    """Transport the director onto the new chord, then apply the mean axial spin."""
    # The double cross is a projection and avoids subtracting nearly equal vectors.
    proj = wp.cross(wp.cross(e_x, e_y_prev), e_x)
    if wp.length_sq(proj) < type(dt)(1.0e-12):
        ref = type(e_x)(wp.vec3d(0.0, 0.0, 1.0))
        if wp.abs(e_x[2]) > type(dt)(0.999999):
            ref = type(e_x)(wp.vec3d(0.0, 1.0, 0.0))
        proj = wp.cross(wp.cross(e_x, ref), e_x)
    y = wp.normalize(proj)
    theta = type(dt)(0.5) * (wp.dot(w1, e_x) + wp.dot(w2, e_x)) * dt
    y_new = wp.normalize(wp.cos(theta) * y + wp.sin(theta) * wp.cross(e_x, y))
    return y_new, wp.cross(e_x, y_new)


@wp.func
def damped_spring_dt(m: Any, k: Any, c: Any):
    """Stable step for a damped mode with total lumped mass or inertia m."""
    mass, stiffness, damping = wp.float64(m), wp.float64(k), wp.float64(c)
    # Callers skip unconstrained modes. Normalize before squaring so the
    # result is invariant under a common change of mass units.
    impedance = wp.sqrt(mass) * wp.sqrt(stiffness)
    scale = wp.max(impedance, damping)
    z, d = impedance / scale, damping / scale
    return type(m)((mass / scale) / (wp.sqrt(z * z + d * d) + d))


def make_uniaxial_stress_evaluator(mat_spec, prec: Precision):
    """Enforce the free-side constraint, iterating only for plastic rate feedback."""
    f_t, mat33_t, vec3_t = prec.wp_float, prec.wp_mat33, prec.wp_vec3
    MatParams = mat_spec.param_struct
    n_state = mat_spec.n_state
    State = wp.types.vector(length=max(1, n_state), dtype=f_t)
    constrained = mat_spec.uniaxial_update
    if constrained is None:
        raise ValueError("Truss materials must supply a uniaxial_update hook")
    plastic = mat_spec.n_plastic_state > 0
    rel_tol = 1.0e-11 if prec.name == "float64" else 1.0e-5

    @wp.func
    def eval_uniaxial(
        sig_old: mat33_t, d_xx: f_t, dt: f_t, young: f_t, mat_p: MatParams,
        state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[mat33_t, f_t, f_t, wp.int32]:
        if dt <= f_t(0.0):
            return sig_old, f_t(0.0), f_t(0.0), wp.int32(1)
        if not (wp.isfinite(young) and young > f_t(0.0)):
            return sig_old, f_t(0.0), f_t(0.0), wp.int32(0)

        if wp.static(not plastic):
            D = wp.diag(vec3_t(d_xx, f_t(0.0), f_t(0.0)))
            sig, lat, work, ok = constrained(sig_old, D, dt, mat_p, state, ip, aux_f, aux_i)
            if not (wp.isfinite(sig) and wp.isfinite(lat) and wp.isfinite(work)):
                return sig_old, f_t(0.0), f_t(0.0), wp.int32(0)
            return sig, lat, work, ok
        else:
            # Zero and complete relaxation bound the lateral plastic increment.
            lat = -mat_p.nu * d_xx
            trial_x = sig_old[0, 0] + young * (d_xx * dt)
            relaxed = lat + (mat_p.nu - f_t(0.5)) * (trial_x / young) / dt
            lo, hi = wp.min(lat, relaxed), wp.max(lat, relaxed)
            backup = State()
            for c in range(wp.static(n_state)):
                backup[c] = state[ip, c]
            for iteration in range(64):
                for c in range(wp.static(n_state)):
                    state[ip, c] = backup[c]
                D = wp.diag(vec3_t(d_xx, lat, lat))
                sig, target, work, ok = constrained(sig_old, D, dt, mat_p, state, ip, aux_f, aux_i)
                if ok == 0 or not (wp.isfinite(sig) and wp.isfinite(work) and wp.isfinite(target)):
                    break
                tol = f_t(rel_tol) * wp.max(wp.abs(target), wp.abs(d_xx))
                if mat_p.rate_mode == 1 or wp.abs(target - lat) <= tol:
                    return sig, target, work, wp.int32(1)
                # A strongly rate-sensitive law can alternate between
                # elastic and plastic trials. Bisect on leaving the bracket.
                if target > lat:
                    lo = lat
                else:
                    hi = lat
                lat = target
                if lat <= lo or lat >= hi:
                    lat = f_t(0.5) * lo + f_t(0.5) * hi
            for c in range(wp.static(n_state)):
                state[ip, c] = backup[c]
            return sig_old, f_t(0.0), f_t(0.0), wp.int32(0)

    return eval_uniaxial
