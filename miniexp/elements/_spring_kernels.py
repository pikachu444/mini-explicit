# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant references (Altair Engineering Inc., Siemens and contributors)
#   starter/source/elements/spring/rmass.F
#   starter/source/elements/spring/rinit3.F
#   starter/source/elements/spring/r4buf3.F
#   engine/source/elements/spring/rforc3.F
#   engine/source/elements/spring/r1def3.F
#   engine/source/elements/spring/r1cum3.F
#   engine/source/elements/spring/r1len3.F
#   engine/source/elements/spring/redef3.F90
#   engine/source/tools/curve/vinter.F
#   engine/source/elements/spring/r4evec3.F
#   engine/source/elements/spring/r4def3.F
#   engine/source/elements/spring/r4cum3.F
#   engine/source/elements/spring/r2len3.F

"""Axial and co-rotating six-DOF spring kernels."""

import functools

import warp as wp

from miniexp.elements._bar1d_common import damped_spring_dt, init_local_y, update_corot_frame
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=4)
def _spring_geometry(prec: Precision, rotational: bool):
    f_t, vec = prec.wp_float, prec.wp_vec3

    if rotational:
        @wp.struct
        class SpringBeamParams:
            mass: f_t
            inertia: f_t
            kt: vec
            kr: vec
            ct: vec
            cr: vec
            reference: vec
            ileng: wp.int32

        Params = SpringBeamParams
    else:
        @wp.struct
        class AxialSpringParams:
            mass: f_t
            k: f_t
            c: f_t
            a_scale: f_t
            delta_min: f_t
            delta_max: f_t
            ileng: wp.int32

        Params = AxialSpringParams

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def init_geom(
        conn: wp.array2d(dtype=wp.int32), ids: wp.array(dtype=wp.int32),
        x0: wp.array(dtype=wp.vec3d), len0: wp.array(dtype=wp.float64), working_len0: wp.array(dtype=wp.float64),
        prop_idx: wp.array(dtype=wp.int32), props: wp.array(dtype=Params),
        e_y: wp.array(dtype=vec), status: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        a, b = x0[conn[e, 0]], x0[conn[e, 1]]
        reference_length = wp.length(b - a)
        # A position-based spring must start unloaded even when converting its
        # endpoints to float32. Only extension uses the represented chord.
        # Preserve the input length for mass, inertia and Ileng scaling.
        chord = wp.vec3d(vec(b)) - wp.vec3d(vec(a))
        length = wp.length(chord)
        if not (wp.isfinite(reference_length) and reference_length > wp.float64(0.0)
                and wp.isfinite(f_t(length)) and f_t(length) > f_t(0.0)
                and wp.isfinite(f_t(1.0) / f_t(length))
                and wp.isfinite(f_t(1.0) / f_t(reference_length))):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        len0[e] = reference_length
        # Round only after subtracting lengths. At small transverse deflections
        # the extension is second order and may be below one float32 length ULP.
        working_len0[e] = length
        if wp.static(rotational):
            ref = e_y[e]
            if wp.max(wp.abs(ref)) == f_t(0.0):
                ref = props[prop_idx[e]].reference
            y, ok = init_local_y(chord / length, wp.vec3d(ref), wp.vec3d(1.0, 0.0, 0.0), wp.float64(1.e-5))
            if ok == 0:
                wp.atomic_max(status, 0, 2)
                wp.atomic_min(status, 3, ids[e])
                return
            e_y[e] = vec(y)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def reassemble_active_mass(
        conn: wp.array2d(dtype=wp.int32), prop_idx: wp.array(dtype=wp.int32),
        props: wp.array(dtype=Params), len0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32), mass: wp.array(dtype=wp.float64),
        count: wp.array(dtype=wp.int32), rot_mass: wp.array(dtype=wp.float64),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        p = props[prop_idx[e]]
        half = wp.float64(0.5)
        if p.ileng != 0:
            half *= len0[e]
        for a in range(2):
            i = conn[e, a]
            wp.atomic_add(mass, i, half * wp.float64(p.mass))
            wp.atomic_add(count, i, 1)
            if wp.static(rotational):
                wp.atomic_add(rot_mass, i, half * wp.float64(p.inertia))

    return Params, init_geom, reassemble_active_mass


@functools.lru_cache(maxsize=4)
def _build_spring4_kernels(prec: Precision, tabulated: bool = False):
    f_t, vec = prec.wp_float, prec.wp_vec3
    Params, init_geom, mass_kernel = _spring_geometry(prec, False)

    @wp.func
    def curve_point(table: wp.array2d(dtype=f_t), lo: int, end: int, x: wp.float64):
        # VINTER2 limits the interval index, leaving endpoint extrapolation linear.
        hi = end - 1
        while hi - lo > 1:
            mid = lo + (hi - lo) // 2
            if x < wp.float64(table[mid, 0]):
                hi = mid
            else:
                lo = mid
        x0, y0 = wp.float64(table[lo, 0]), wp.float64(table[lo, 1])
        t = (x - x0) / (wp.float64(table[hi, 0]) - x0)
        return y0 + t * (wp.float64(table[hi, 1]) - y0), lo

    @wp.func
    def elastic_response(
        p: Params, pid: int, old: wp.float64, new: wp.float64, scale: wp.float64,
        table: wp.array2d(dtype=f_t), offsets: wp.array(dtype=wp.int32),
    ):
        """Return current elastic force and its signed integral over physical extension."""
        half = wp.float64(0.5)
        if wp.static(not tabulated):
            k = wp.float64(p.k) / scale
            return k * new, half * k * (old + new) * (new - old)
        else:
            first, end = offsets[pid], offsets[pid + 1]
            stride = scale * wp.float64(p.a_scale)
            low, high = wp.min(old, new), wp.max(old, new)
            left, lo = curve_point(table, first, end, low / stride)
            right, hi = curve_point(table, first, end, high / stride)
            # Walk only crossed interior knots, in the same order for both directions.
            # At the two extrapolated ends the adjacent segment slope is unchanged.
            area = wp.float64(0.0)
            x, y = low, left
            for knot in range(lo + 1, hi + 1):
                xk, yk = stride * wp.float64(table[knot, 0]), wp.float64(table[knot, 1])
                area += half * (y + yk) * (xk - x)
                x, y = xk, yk
            area += half * (y + right) * (high - x)
            if new < old:
                return left, -area
            return right, area

    @wp.func
    def free_mobility(
        node: int, direction: wp.vec3d, mass: wp.array(dtype=wp.float64),
        bc_mask: wp.array(dtype=wp.int32), local_mass: wp.float64,
    ):
        # Direct handler calls without solver buffers use the two free endpoint masses.
        if mass.shape[0] == 0:
            return direction / local_mass
        free = direction
        for axis in range(3):
            if (bc_mask[node] & (1 << axis)) != 0:
                free[axis] = wp.float64(0.0)
        return free / mass[node]

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def internal_forces(
        conn: wp.array2d(dtype=wp.int32), ids: wp.array(dtype=wp.int32),
        prop_idx: wp.array(dtype=wp.int32), props: wp.array(dtype=Params),
        len0: wp.array(dtype=wp.float64), working_len0: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
        state: wp.array2d(dtype=f_t), resultants: wp.array2d(dtype=f_t),
        x: wp.array(dtype=vec), f: wp.array(dtype=vec), dt: f_t, cfl: f_t,
        dt_min: wp.array(dtype=f_t), energy: wp.array(dtype=wp.float64),
        status: wp.array(dtype=wp.int32), table: wp.array2d(dtype=f_t), offsets: wp.array(dtype=wp.int32),
        v: wp.array(dtype=vec), mass: wp.array(dtype=wp.float64), bc_mask: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        i, j = conn[e, 0], conn[e, 1]
        dx = wp.vec3d(x[j]) - wp.vec3d(x[i])
        length = wp.length(dx)
        if not wp.isfinite(f_t(length)):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        pid = prop_idx[e]
        p = props[pid]
        # DL in r1def3.F is the physical extension, even for strain-based curves.
        dl = f_t(length - working_len0[e])
        if dt > f_t(0.0) and (dl < p.delta_min or dl > p.delta_max):
            active[e] = 0
            state[e, 0] = f_t(0.0)
            resultants[e, 0] = f_t(0.0)
            wp.atomic_max(status, 2, 1)
            return
        dv = wp.vec3d(v[j]) - wp.vec3d(v[i])
        # Other elements or loads can overwhelm this spring's local predictor.
        # A drift that has turned the chord by >=90 degrees is unresolved.
        previous = dx - wp.float64(dt) * dv
        if (length <= wp.float64(1.0e-12) * len0[e] or not wp.isfinite(dv)
                or wp.dot(previous, dx) <= wp.float64(0.0)):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        scale = len0[e] if p.ileng != 0 else wp.float64(1.0)
        old, new = wp.float64(state[e, 0]), wp.float64(dl)
        elastic, work = elastic_response(p, pid, old, new, scale, table, offsets)
        axial = f_t(elastic)
        # Unlike redef3.F90:1142, integrate the elastic curve segment by
        # segment and use the current increment's velocity for dissipation.
        if dt > f_t(0.0):
            viscous = (wp.float64(p.c) / scale) * (new - old) / wp.float64(dt)
            axial = f_t(elastic + viscous)
            work += viscous * (new - old)
        force = axial * vec(dx / length)
        # Rotation of a tensioned chord supplies a transverse tangent R/L,
        # even when the axial curve has zero slope.
        k = wp.max(wp.float64(p.k) / scale, elastic / length)
        m = wp.float64(p.mass) * scale
        constrained = k > wp.float64(0.0) or p.c > f_t(0.0)
        dt_e = f_t(1.0)
        if constrained:
            c = wp.float64(p.c) / scale
            dt_e = cfl * f_t(damped_spring_dt(m, k, c))
        # Reserve half the chord: a drift inside that ball turns the axis
        # by at most 30 degrees. Include closing and transverse velocity,
        # plus the spring's own acceleration on unconstrained components.
        direction, half_mass = dx / length, wp.float64(0.5) * m
        mobility = free_mobility(i, direction, mass, bc_mask, half_mass)
        mobility += free_mobility(j, direction, mass, bc_mask, half_mass)
        accel = wp.abs(wp.float64(axial)) * wp.length(mobility)
        speed = wp.length(dv)
        if accel > wp.float64(0.0) or speed > wp.float64(0.0):
            # Positive root of speed*h + accel*(dt_old+h)*h/2 = budget.
            budget = wp.float64(0.5) * wp.min(wp.float64(cfl), wp.float64(1.0)) * length
            b = speed + wp.float64(0.5) * accel * wp.float64(dt)
            drift_dt = wp.float64(2.0) * budget / (b + wp.sqrt(b*b + wp.float64(2.0)*accel*budget))
            # At a common offset two closing endpoints can round back onto
            # themselves indefinitely. Remove shared translation per axis
            # before testing the displacement budget at the current coordinates.
            if dt > f_t(0.0) and speed > wp.float64(0.0) and wp.dot(dx, dv) < wp.float64(0.0):
                vi, vj = wp.vec3d(v[i]), wp.vec3d(v[j])
                common = wp.vec3d()
                for axis in range(3):
                    common[axis] = wp.clamp(wp.float64(0.0), wp.min(vi[axis], vj[axis]),
                                           wp.max(vi[axis], vj[axis]))
                trial_i = x[i] + vec(((vi - common) / speed) * budget)
                trial_j = x[j] + vec(((vj - common) / speed) * budget)
                if wp.max(wp.abs(trial_i - x[i])) == f_t(0.0) and wp.max(wp.abs(trial_j - x[j])) == f_t(0.0):
                    wp.atomic_max(status, 0, 1)
                    wp.atomic_min(status, 1, ids[e])
                    return
            if not constrained or drift_dt < wp.float64(dt_e):
                dt_e = f_t(drift_dt)
                constrained = True
        if not (wp.isfinite(force) and wp.isfinite(work)
                and wp.isfinite(dt_e) and dt_e > f_t(0.0)):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        state[e, 0] = dl
        resultants[e, 0] = axial
        wp.atomic_add(f, i, force)
        wp.atomic_sub(f, j, force)
        wp.atomic_add(energy, 0, work)
        if constrained:
            wp.atomic_min(dt_min, 0, dt_e)

    return dict(prop_struct=Params, init_geom=init_geom, reassemble_active_mass=mass_kernel,
                internal_forces=internal_forces)


@functools.lru_cache(maxsize=2)
def _build_spring13_kernels(prec: Precision):
    f_t, vec = prec.wp_float, prec.wp_vec3
    Params, init_geom, mass_kernel = _spring_geometry(prec, True)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def internal_forces(
        conn: wp.array2d(dtype=wp.int32), ids: wp.array(dtype=wp.int32),
        prop_idx: wp.array(dtype=wp.int32), props: wp.array(dtype=Params),
        len0: wp.array(dtype=wp.float64), working_len0: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
        state: wp.array2d(dtype=f_t), resultants: wp.array2d(dtype=f_t),
        x: wp.array(dtype=vec), f: wp.array(dtype=vec), dt: f_t, cfl: f_t,
        dt_min: wp.array(dtype=f_t), energy: wp.array(dtype=wp.float64),
        status: wp.array(dtype=wp.int32), e_y: wp.array(dtype=vec), v: wp.array(dtype=vec),
        omega: wp.array(dtype=vec), moment: wp.array(dtype=vec),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        i, j = conn[e, 0], conn[e, 1]
        dx = wp.vec3d(x[j]) - wp.vec3d(x[i])
        dv = v[j] - v[i]
        half_dt = f_t(0.5) * dt
        mid = dx - wp.float64(half_dt) * wp.vec3d(dv)
        length, mid_length = wp.length(dx), wp.length(mid)
        if (not wp.isfinite(f_t(length)) or not wp.isfinite(f_t(mid_length))
                or wp.min(length, mid_length) <= wp.float64(1.0e-12) * len0[e]):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        p = props[prop_idx[e]]
        scale = len0[e] if p.ileng != 0 else wp.float64(1.0)
        lam, lm = f_t(scale), f_t(mid_length)
        ex, mx = vec(dx / length), vec(mid / mid_length)
        w1, w2 = omega[i], omega[j]
        wbar = f_t(0.5) * (w1 + w2)
        # r4evec3.F uses the same midpoint axial spin for both frames.
        my, mz = update_corot_frame(mx, e_y[e], w1, w2, half_dt)
        spin = wp.dot(wbar, mx) * ex
        ey, ez = update_corot_frame(ex, e_y[e], spin, spin, dt)
        q_old = vec(state[e, 0], state[e, 1], state[e, 2])
        theta_old = vec(state[e, 3], state[e, 4], state[e, 5])
        dl = f_t(length - working_len0[e])
        dq = vec(dl - q_old[0],
                 lm * (f_t(2.0) * wp.atan(wp.dot(dv, my) * half_dt / lm) - wp.dot(wbar, mz) * dt),
                 lm * (f_t(2.0) * wp.atan(wp.dot(dv, mz) * half_dt / lm) + wp.dot(wbar, my) * dt))
        dw = w2 - w1
        dtheta = dt * vec(wp.dot(dw, mx), wp.dot(dw, my), wp.dot(dw, mz))
        q = q_old + dq
        q[0] = dl
        theta = theta_old + dtheta
        force = wp.cw_mul(p.kt, q)
        couple = wp.cw_mul(p.kr, theta)
        if dt > f_t(0.0):
            force += wp.cw_mul(p.ct, dq / dt)
            couple += wp.cw_mul(p.cr, dtheta / dt)
        force = force / lam
        couple = couple / lam
        fg = force[0] * ex + force[1] * ey + force[2] * ez
        mg = couple[0] * ex + couple[1] * ey + couple[2] * ez
        # The two equal shear moments cancel the moment of the force pair.
        arm = f_t(0.5) * f_t(length) * (force[1] * ez - force[2] * ey)
        m1, m2 = mg + arm, arm - mg
        kt, ct = wp.vec3d(p.kt) / scale, wp.vec3d(p.ct) / scale
        mean_f = wp.cw_mul(kt, wp.float64(0.5) * (wp.vec3d(q_old) + wp.vec3d(q)))
        mean_m = wp.cw_mul(wp.vec3d(p.kr) / scale, wp.float64(0.5) * (wp.vec3d(theta_old) + wp.vec3d(theta)))
        if dt > f_t(0.0):
            mean_f += wp.cw_mul(ct, wp.vec3d(dq) / wp.float64(dt))
            mean_m += wp.cw_mul(wp.vec3d(p.cr) / scale, wp.vec3d(dtheta) / wp.float64(dt))
        work = wp.dot(mean_f, wp.vec3d(dq)) + wp.dot(mean_m, wp.vec3d(dtheta))
        mass = wp.float64(p.mass) * scale
        inertia = wp.float64(p.inertia) * scale
        # r4def3.F adds the full squared chord contribution before r2len3.F.
        kr = wp.float64(wp.max(p.kr)) / scale + length * length * wp.max(kt[1], kt[2])
        cr = wp.float64(wp.max(p.cr)) / scale + length * length * wp.max(ct[1], ct[2])
        # A transverse spring acts on both translations and both rotations.
        # Its rank-one mode has inverse mass 4/M + L^2/J. The helper takes
        # four times the modal mass, since it expects total endpoint mass.
        shear_mass = wp.float64(1.0) / (wp.float64(1.0) / mass
            + wp.float64(0.25) * length * length / inertia)
        limit = f_t(0.0)
        for mode in range(4):
            m, k, c = mass, wp.max(kt), wp.max(ct)
            if mode == 1:
                m, k, c = inertia, kr, cr
            elif mode >= 2:
                m, k, c = shear_mass, kt[mode - 1], ct[mode - 1]
            if k > wp.float64(0.0) or c > wp.float64(0.0):
                candidate = cfl * f_t(damped_spring_dt(m, k, c))
                if not (wp.isfinite(candidate) and candidate > f_t(0.0)):
                    wp.atomic_max(status, 0, 1)
                    wp.atomic_min(status, 1, ids[e])
                    return
                if limit == f_t(0.0) or candidate < limit:
                    limit = candidate
        if not (wp.isfinite(ey) and wp.isfinite(q) and wp.isfinite(theta)
                and wp.isfinite(force) and wp.isfinite(couple) and wp.isfinite(work)
                and wp.isfinite(fg) and wp.isfinite(m1) and wp.isfinite(m2)):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, ids[e])
            return
        e_y[e] = ey
        for a in range(3):
            resultants[e, a] = force[a]
            resultants[e, a + 3] = couple[a]
            state[e, a] = q[a]
            state[e, a + 3] = theta[a]
        wp.atomic_add(energy, 0, work)
        wp.atomic_add(f, i, fg)
        wp.atomic_sub(f, j, fg)
        wp.atomic_add(moment, i, m1)
        wp.atomic_add(moment, j, m2)
        if limit > f_t(0.0):
            wp.atomic_min(dt_min, 0, limit)

    return dict(prop_struct=Params, init_geom=init_geom, reassemble_active_mass=mass_kernel,
                internal_forces=internal_forces)
