# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant references (Altair Engineering Inc., Siemens and contributors)
#   starter/source/elements/beam/pmass.F
#   starter/source/elements/beam/peveci.F
#   engine/source/elements/beam/pforc3.F
#   engine/source/elements/beam/ppxpy3.F
#   engine/source/elements/beam/pevec3.F
#   engine/source/elements/beam/pdefo3.F
#   engine/source/elements/beam/pcurv3.F
#   engine/source/elements/beam/pfint3.F
#   engine/source/elements/beam/pdamp3.F
#   engine/source/materials/mat/mat001/m1lawp.F
#   engine/source/materials/mat/mat002/m2lawp.F
#   engine/source/materials/mat/mat044/sigeps44p.F

"""Two-node co-rotational beam with elastic shear and a resultant yield surface."""

import functools
from typing import Any

import warp as wp

from miniexp.elements._bar1d_common import init_local_y, update_corot_frame
from miniexp.elements._kernel_common import make_material_dispatch
from miniexp.materials.failure import get_failure_spec
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def _endpoint_mass(rho: wp.float64, ratio: wp.float64, length: wp.float64, p: Any):
    """pmass.F spherical inertia. The reference mass pair also controls the modal step."""
    area = wp.float64(p.area)
    large = wp.float64(wp.max(p.iyy, p.izz))
    small = wp.float64(wp.min(p.iyy, p.izz))
    s = area * length * length / (wp.float64(12.0) * large)
    half = wp.float64(0.5) * rho * length
    mass = half * area
    span = wp.float64(1.2) * length
    inertia = wp.float64(1.2) * mass * span * span / wp.float64(12.0) + half * large
    if s < wp.float64(1.0):
        phi = (small / large) * wp.float64(1.2) * ratio / s
        kphi = (wp.float64(4.0) + phi) / (wp.float64(1.0) + phi)
        inertia *= wp.max(wp.float64(1.0), kphi / (wp.float64(1.0) + s))
    return mass, wp.max(inertia, half * wp.float64(p.ixx))


@functools.lru_cache(maxsize=2)
def make_beam_geometry(prec: Precision):
    f_t, vec = prec.wp_float, prec.wp_vec3

    @wp.struct
    class BeamParams:
        area: f_t
        ixx: f_t
        iyy: f_t
        izz: f_t
        dm: f_t
        df: f_t
        vol_min_ratio: f_t
        reference: vec
        ismstr: wp.int32
        ishear: wp.int32

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def init_beam_geom(
        conn: wp.array2d(dtype=wp.int32), ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=wp.vec3d), pid: wp.array(dtype=wp.int32), props: wp.array(dtype=BeamParams),
        len0: wp.array(dtype=wp.float64), director: wp.array(dtype=vec), status: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        dx = x[conn[e, 1]] - x[conn[e, 0]]
        length = wp.length(dx)
        represented = f_t(wp.length(wp.vec3d(vec(x[conn[e, 1]]) - vec(x[conn[e, 0]]))))
        if not (length > wp.float64(0.0) and wp.isfinite(length)
                and represented > f_t(0.0) and wp.isfinite(represented)
                and wp.isfinite(f_t(1.0) / represented) and wp.isfinite(f_t(1.0) / f_t(length))):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        ref = director[e]
        if wp.max(wp.abs(ref)) == f_t(0.0):
            ref = props[pid[e]].reference
        ey, ok = init_local_y(dx / length, wp.vec3d(ref), wp.vec3d(0.0, 0.0, 1.0), wp.float64(1.e-10))
        if ok == 0:
            wp.atomic_max(status, 0, 2)
            wp.atomic_min(status, 3, ids[e])
            return
        len0[e] = length
        director[e] = vec(ey)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def beam_reassemble_active_mass(
        conn: wp.array2d(dtype=wp.int32), mid: wp.array(dtype=wp.int32), pid: wp.array(dtype=wp.int32),
        props: wp.array(dtype=BeamParams), density: wp.array(dtype=wp.float64),
        ratio: wp.array(dtype=wp.float64), len0: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
        mass: wp.array(dtype=wp.float64), rot_mass: wp.array(dtype=wp.float64), count: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        m, j = _endpoint_mass(density[mid[e]], ratio[mid[e]], len0[e], props[pid[e]])
        for i in range(2):
            node = conn[e, i]
            wp.atomic_add(mass, node, m)
            wp.atomic_add(rot_mass, node, j)
            wp.atomic_add(count, node, 1)

    return BeamParams, init_beam_geom, beam_reassemble_active_mass


@wp.func
def _viscous_limit(stiffness: Any, damping: Any, inv_mass: wp.float64):
    """Central differences with damping evaluated at the previous half step."""
    b = wp.float64(damping) * inv_mass
    omega2 = wp.float64(stiffness) * inv_mass
    return wp.float64(4.0) / (wp.sqrt(b * b + wp.float64(4.0) * omega2) + b)


@wp.func
def _modal_step(m: wp.float64, j: wp.float64, length: Any, chord: Any,
                force_k: Any, moment_k: Any, force_c: Any, moment_c: Any, p: Any):
    """Two equal endpoint masses. Each coupled shear/mean-rotation mode has rank one."""
    span = wp.float64(length)
    two = wp.float64(2.0)
    axial = two / (m * span)
    rotational = two / (j * span)
    # A small-strain member uses the reference span for the velocity gradient
    # but its current chord for the shear moment arm. Bound both lengths.
    coupled = axial + wp.max(span, wp.float64(chord)) / (two * j)
    shear_k = wp.max(force_k[1], force_k[2])
    max_omega2 = wp.max(wp.float64(force_k[0]) * axial, wp.float64(wp.max(moment_k)) * rotational)
    critical = two / wp.sqrt(wp.max(max_omega2, wp.float64(shear_k) * coupled))
    d = wp.sqrt(two) * wp.float64(wp.max(p.dm, p.df))
    # Rationalized sqrt(1 + d^2) - d avoids cancellation at high damping.
    bound = critical / (wp.sqrt(wp.float64(1.0) + d * d) + d)
    # pdamp3.F scales shear damping with EA, even when Ky or Kz is tiny.
    # The uniform multiplier alone can therefore overestimate the stable step.
    if d > wp.float64(0.0):
        bound = wp.min(bound, _viscous_limit(force_k[0], force_c[0], axial))
        bound = wp.min(bound, _viscous_limit(shear_k, force_c[1], coupled))
        for i in range(3):
            bound = wp.min(bound, _viscous_limit(moment_k[i], moment_c[i], rotational))
    return bound


@wp.func
def _section_rates(u: Any, a: Any, b: Any, length: Any, dt: Any):
    """pcurv3.F:85-108 corrects rotations before subtracting their shear contribution."""
    half = type(dt)(0.5)
    # Only implicit small displacement disables these terms in pcurv3.F.
    h = half * dt
    spin = half * h * (a[0] + b[0])
    y = u[1] + h * u[2] * u[0]
    z = u[2] + h * u[1] * u[0]
    a = type(a)(a[0] - h * (u[1] * a[1] + u[2] * a[2]),
                a[1] - spin * (a[2] - y), a[2] + spin * (a[1] + z))
    b = type(b)(b[0] - h * (u[1] * b[1] + u[2] * b[2]),
                b[1] - spin * (b[2] - y), b[2] + spin * (b[1] + z))
    u = type(u)(u[0] - h * (u[1] * u[1] + u[2] * u[2]), y, z)
    rates = type(u)(u[0], u[1] - half * (a[2] + b[2]), u[2] + half * (a[1] + b[1]))
    return rates, (b - a) / length


@wp.func
def _equivalent(axial: Any, moments: Any, p: Any):
    """m2lawp.F excludes transverse shear from the yield function."""
    m = wp.vec3d(moments)
    normal = wp.float64(axial) / wp.float64(p.area)
    twist = m[0] * m[0] / wp.float64(p.ixx) / wp.float64(p.area)
    bending = (m[1] * m[1] / wp.float64(p.iyy) + m[2] * m[2] / wp.float64(p.izz)) / wp.float64(p.area)
    eq2 = normal * normal + wp.float64(3.0) * (twist + bending)
    return type(axial)(wp.sqrt(eq2)), type(axial)(wp.sqrt(twist + bending))


@wp.func
def _work_terms(axial: Any, moments: Any, old_axial: Any, old_moments: Any,
                axial_k: Any, moment_k: Any, area: Any):
    # m2lawp.F:215-240, sigeps44p.F:235-260. For trial T and returned s*T,
    # midpoint work less elastic energy is (old+s*T).K^-1.(1-s)*T/2.
    # Factor before subtracting to retain small plastic increments.
    strain = wp.float64(axial) / wp.float64(axial_k)
    curvature = wp.cw_div(wp.vec3d(moments), wp.vec3d(moment_k))
    half = wp.float64(0.5) / wp.float64(area)
    trial = half * (wp.float64(axial) * strain + wp.dot(wp.vec3d(moments), curvature))
    old = half * (wp.float64(old_axial) * strain + wp.dot(wp.vec3d(old_moments), curvature))
    return trial, old


def _make_return_mapping(mat_spec: Any, prec: Precision):
    """Couple the midpoint work increment to the end-of-step yield and rate."""
    f_t = prec.wp_float
    Params = mat_spec.param_struct
    flow = mat_spec.yield_stress
    hardening = mat_spec.hardening_modulus
    work_factor = mat_spec.beam_work_factor
    has_factor = work_factor is not None
    rel_tol = 1.0e-10 if prec.name == "float64" else 1.0e-5
    roundoff = 8.0 * (2.0**-52 if prec.name == "float64" else 2.0**-23)

    @wp.func
    def radial_return(
        eq: f_t, trial: wp.float64, old: wp.float64, dt: f_t, rate: f_t, mat: Params, state: wp.array2d(dtype=f_t),
        e: wp.int32, aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ):
        ep = state[e, 0]
        old_rate = state[e, 2]
        if mat.rate_mode == 1:
            rate = f_t(0.0)
        if not (wp.isfinite(eq) and wp.isfinite(rate) and wp.isfinite(trial) and wp.isfinite(old)):
            return f_t(0.0), wp.int32(0)
        state[e, 2] = rate
        yield0 = flow(mat, state, e, aux_f, aux_i)
        if not wp.isfinite(yield0):
            state[e, 2] = old_rate
            return f_t(0.0), wp.int32(0)
        if eq <= yield0:
            state[e, 1] = f_t(0.0)
            return f_t(1.0), wp.int32(1)
        lo = f_t(0.0)
        hi = f_t(0.0)
        dep = f_t(0.0)
        q = wp.float64(eq)
        compliance = trial / q
        for _ in range(160):
            state[e, 0] = ep + dep
            if mat.rate_mode == 1:
                state[e, 2] = dep / dt
            sy = flow(mat, state, e, aux_f, aux_i)
            y = wp.float64(sy)
            factor = wp.float64(1.0)
            if wp.static(has_factor):
                factor = wp.float64(work_factor(mat, state[e, 2]))
            # Cancel s/Y = 1/q analytically, including the virgin zero-yield limit.
            history = wp.float64(0.0)
            if old != wp.float64(0.0):
                history = old / y
            weight = factor * (compliance + history)
            residual = ((q - y) / q) * weight - wp.float64(dep)
            # A reversal can give nonpositive midpoint plastic work.
            if weight <= wp.float64(0.0):
                residual = -wp.float64(dep)
            # Scale by plastic work, not elastic strain. Fractional hardening
            # can put q-Y below one ulp. Only accept that roundoff floor once
            # a positive root has been localized in strain as well.
            tolerance = wp.float64(rel_tol) * wp.float64(dep)
            if lo > f_t(0.0) and hi > lo and wp.float64(hi - lo) <= tolerance:
                tolerance = wp.max(tolerance, wp.float64(roundoff) * wp.abs(weight))
            if (wp.isfinite(residual) and wp.isfinite(weight)
                    and wp.abs(residual) <= tolerance
                    and wp.isfinite(dep / dt) and wp.isfinite(state[e, 0])):
                state[e, 1] = dep / dt
                return wp.min(f_t(1.0), sy / eq), wp.int32(1)
            if residual > wp.float64(0.0):
                lo = dep
                # The first work estimate bounds the root for positive old
                # work and fixed rate. Expand for reversal or rate feedback.
                if dep == hi:
                    hi = wp.max(f_t(2.0) * hi, dep + f_t(residual))
                    dep = hi
                    continue
            else:
                hi = dep
            # The material tangent is at fixed rate. Bracketing safeguards
            # Newton when the implicit plastic-rate contribution dominates.
            slope = compliance / q
            if old != wp.float64(0.0):
                slope += history / y
            tangent = wp.float64(1.0) + factor * slope * wp.float64(hardening(mat, state, e, aux_f, aux_i))
            next_dep = f_t(0.5) * (lo + hi)
            # Fractional hardening can put the root hundreds of decades
            # below the elastic upper bound. Search in log space until the
            # positive bracket is narrow enough for ordinary bisection.
            if lo == f_t(0.0):
                probe = f_t(1.0e-4) * hi
                if probe > f_t(0.0):
                    next_dep = probe
            elif hi > f_t(16.0) * lo:
                next_dep = wp.sqrt(lo) * wp.sqrt(hi)
            if tangent > wp.float64(0.0):
                candidate = dep + f_t(residual / tangent)
                if candidate > lo and candidate < hi and wp.abs(candidate - dep) >= f_t(0.1) * (hi - lo):
                    next_dep = candidate
            dep = next_dep
        state[e, 0] = ep
        state[e, 2] = old_rate
        return f_t(0.0), wp.int32(0)

    return radial_return


@functools.lru_cache(maxsize=32)
def _build_beam_kernels(law_type: str, failure_type: str | None, prec: Precision) -> dict[str, Any]:
    f_t, vec, mat33 = prec.wp_float, prec.wp_vec3, prec.wp_mat33
    Props, init_geom, assemble_mass = make_beam_geometry(prec)
    mat_spec, _, _ = make_material_dispatch(law_type, prec)
    young_modulus = mat_spec.young_modulus
    shear = mat_spec.tangent_shear
    fail_spec = get_failure_spec(failure_type, prec)
    fail_check = fail_spec.check_failure
    Mat, Fail = mat_spec.param_struct, fail_spec.param_struct
    n_state = mat_spec.n_state
    plastic = mat_spec.yield_stress is not None or mat_spec.hardening_modulus is not None
    if (plastic or mat_spec.n_plastic_state) and (
            mat_spec.yield_stress is None or mat_spec.hardening_modulus is None
            or mat_spec.n_plastic_state < 3 or n_state < mat_spec.n_plastic_state
            or not hasattr(Mat(), "rate_mode")):
        raise ValueError("Beam plasticity requires yield and hardening hooks, rate_mode and three plastic state columns")
    if young_modulus is None:
        raise ValueError("Beam materials must supply a young_modulus hook")
    radial_return = _make_return_mapping(mat_spec, prec) if plastic else None

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def beam_internal_forces(
        conn: wp.array2d(dtype=wp.int32), ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=vec), v: wp.array(dtype=wp.vec3d), omega: wp.array(dtype=vec),
        f: wp.array(dtype=vec), moment: wp.array(dtype=vec),
        mid: wp.array(dtype=wp.int32), pid: wp.array(dtype=wp.int32),
        mats: wp.array(dtype=Mat), aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
        failures: wp.array(dtype=Fail), props: wp.array(dtype=Props),
        density: wp.array(dtype=wp.float64), ratio: wp.array(dtype=wp.float64),
        len0: wp.array(dtype=wp.float64), director: wp.array(dtype=vec), active: wp.array(dtype=wp.int32),
        resultants: wp.array2d(dtype=f_t), state: wp.array2d(dtype=f_t), fail_state: wp.array2d(dtype=f_t),
        dt: f_t, cfl: f_t, dt_min_buf: wp.array(dtype=f_t),
        energy_buf: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        i, j = conn[e, 0], conn[e, 1]
        p, mat = props[pid[e]], mats[mid[e]]
        dx = x[j] - x[i]
        length = f_t(wp.length(wp.vec3d(dx)))
        young, g = young_modulus(mat), shear(mat, state, e)
        if not (length > p.vol_min_ratio * f_t(len0[e]) and wp.isfinite(length)
                and wp.isfinite(f_t(1.0) / length) and young > f_t(0.0) and g > f_t(0.0)):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        ex = dx / length
        ey, ez = update_corot_frame(ex, director[e], omega[i], omega[j], dt)
        frame = wp.matrix_from_cols(ex, ey, ez)
        local = wp.transpose(frame)
        small = p.ismstr == 1 or p.ismstr == 3
        span = f_t(len0[e]) if small else length
        rates, curv = _section_rates(local * vec(v[j] - v[i]) / span,
                                     local * omega[i], local * omega[j], span, dt)
        # m1lawp.F pairs y shear with z bending and vice versa.
        ky = f_t(12.0) * young * p.izz / (span * span)
        kz = f_t(12.0) * young * p.iyy / (span * span)
        if p.ishear == 0:
            s = (f_t(5.0) / f_t(6.0)) * g * p.area
            ky = ky * (s / (s + ky))
            kz = kz * (s / (s + kz))
        force_k = vec(young * p.area, ky, kz)
        moment_k = vec(g * p.ixx, young * p.iyy, young * p.izz)
        m, inertia = _endpoint_mass(density[mid[e]], ratio[mid[e]], len0[e], p)
        force_c, moment_c = wp.vec3d(), wp.vec3d()
        if p.dm > f_t(0.0) or p.df > f_t(0.0):
            # The impedance can fit float32 even when its square overflows.
            twice_rho = wp.float64(2.0) * density[mid[e]]
            ze = wp.sqrt(twice_rho * wp.float64(young))
            zg = wp.sqrt(twice_rho * wp.float64(g))
            force_c = (wp.float64(p.area) * wp.float64(span) * ze) * wp.vec3d(vec(p.dm, p.df, p.df))
            moment_c = (wp.float64(p.df) * wp.float64(span)) * wp.vec3d(
                wp.float64(p.ixx) * zg, wp.float64(p.iyy) * ze, wp.float64(p.izz) * ze)
        stable = cfl * f_t(_modal_step(m, inertia, span, length, force_k, moment_k, force_c, moment_c, p))
        old_f = vec(resultants[e, 0], resultants[e, 1], resultants[e, 2])
        old_m = vec(resultants[e, 3], resultants[e, 4], resultants[e, 5])
        df = wp.cw_mul(force_k, rates * dt)
        dm = wp.cw_mul(moment_k, curv * dt)
        force = old_f + df
        couple = old_m + dm
        if not (stable > f_t(0.0) and wp.isfinite(stable) and wp.isfinite(force) and wp.isfinite(couple)):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        visc_f, visc_m = vec(), vec()
        if dt > f_t(0.0):
            if wp.static(plastic):
                eq, tau = _equivalent(force[0], couple, p)
                trial, old = _work_terms(force[0], couple, old_f[0], old_m, force_k[0], moment_k, p.area)
                # Section equivalent strain increment from the same resultant
                # norm. Deviatoric mode removes the trace of the normal strains.
                factor = f_t(2.0) / f_t(3.0) if mat.rate_mode == 2 else f_t(1.0)
                eq_inc, _tau_inc = _equivalent(
                    df[0] * factor, vec(dm[0], dm[1] * factor, dm[2] * factor), p)
                scale, ok = radial_return(eq, trial, old, dt, eq_inc / young / dt, mat, state, e, aux_f, aux_i)
                if ok == 0:
                    wp.atomic_max(status, 0, 4)
                    wp.atomic_min(status, 3, ids[e])
                    return
                force[0] = force[0] * scale
                couple = couple * scale
                # Preserve both mean stress N/(3A) and resultant von Mises
                # stress when passing the section state to a 3D failure hook.
                sigma = mat33()
                sigma[0, 0] = force[0] / p.area
                sigma[0, 1] = scale * tau
                sigma[1, 0] = scale * tau
                if fail_check(sigma, state, fail_state, e, dt, failures[mid[e]]) != 0:
                    active[e] = 0
                    for k in range(6):
                        resultants[e, k] = f_t(0.0)
                    for k in range(wp.static(n_state)):
                        state[e, k] = f_t(0.0)
                    wp.atomic_max(status, 2, 1)
                    return
            # pdamp3.F contributes to nodal power, never the stored resultants.
            visc_f = vec(wp.cw_mul(force_c, wp.vec3d(rates)))
            visc_m = vec(wp.cw_mul(moment_c, wp.vec3d(curv)))
        work_f = frame * (force + visc_f)
        work_m = frame * (couple + visc_m)
        # A common moment at each end cancels the couple of the shear forces.
        arm = f_t(0.5) * wp.cross(dx, work_f)
        avg_f = wp.float64(0.5) * (wp.vec3d(old_f) + wp.vec3d(force)) + wp.vec3d(visc_f)
        avg_m = wp.float64(0.5) * (wp.vec3d(old_m) + wp.vec3d(couple)) + wp.vec3d(visc_m)
        # PPXPY3 replaces L by L0 for small-strain gradients. Recover actual
        # end translations and rotations before accumulating their work. The
        # assembled shear couple still acts through the current chord.
        work_rate = wp.float64(span) * (
            wp.dot(avg_f, wp.vec3d(rates)) + wp.dot(avg_m, wp.vec3d(curv)))
        if small:
            spin = wp.float64(0.5) * (wp.vec3d(omega[i]) + wp.vec3d(omega[j]))
            shear_arm = avg_f[1] * wp.vec3d(ez) - avg_f[2] * wp.vec3d(ey)
            work_rate -= (wp.float64(length) - wp.float64(span)) * wp.dot(shear_arm, spin)
        work = wp.float64(dt) * work_rate
        if not (wp.isfinite(work) and wp.isfinite(work_f) and wp.isfinite(work_m) and wp.isfinite(arm)):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        director[e] = ey
        for k in range(3):
            resultants[e, k] = force[k]
            resultants[e, k + 3] = couple[k]
        wp.atomic_add(f, i, work_f)
        wp.atomic_add(f, j, -work_f)
        wp.atomic_add(moment, i, arm + work_m)
        wp.atomic_add(moment, j, arm - work_m)
        wp.atomic_add(energy_buf, 0, work)
        wp.atomic_min(dt_min_buf, 0, stable)

    return {
        "init_geom": init_geom, "reassemble_active_mass": assemble_mass,
        "internal_forces": beam_internal_forces, "mat_spec": mat_spec,
        "fail_spec": fail_spec, "prop_struct": Props,
    }
