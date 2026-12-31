# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant common_source/interf/{i2rep,i2pen_rot,i2loceq}.F and
# engine/source/interfaces/interf/i2for25.F, lines 296-475.
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.
"""Corotating tied springs with a moment-balanced, work-conjugate transfer."""

import functools

import warp as wp

from miniexp.contact._status import report_contact_error
from miniexp.contact._tied_kernels import STATUS_TIED_NUMERICS
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

D = wp.float64


@wp.func
def _moment_bound(b: wp.vec3d, r: wp.vec3d):
    return wp.sqrt((b[1]*b[1]+b[2]*b[2])*r[0]*r[0] + (b[2]*b[2]+b[0]*b[0])*r[1]*r[1])


@wp.func
def _diagonal(b: wp.vec3d, r: wp.vec3d):
    return wp.vec3d(-b[2]*r[1], b[2]*r[0], b[0]*r[1]-b[1]*r[0])


@functools.lru_cache(maxsize=2)
def penalty_tied_kernels(prec: Precision) -> tuple:
    vec, scalar = prec.wp_vec3, prec.wp_float

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def assemble(
        secondary: wp.array(dtype=wp.int32), main: wp.array2d(dtype=wp.int32),
        h: wp.array2d(dtype=D), stiffness: wp.array(dtype=D), damping: wp.array(dtype=D),
        stabilized: wp.array(dtype=D), displacement: wp.array(dtype=wp.vec3d),
        x: wp.array(dtype=vec), v: wp.array(dtype=vec), mass: wp.array(dtype=D), dt: D,
        force: wp.array(dtype=wp.vec3d), nodal: wp.array(dtype=D),
        bound: wp.array(dtype=wp.vec2d), energy: wp.array(dtype=D), status: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        s = secondary[i]
        # I2REP, with differences formed before sums to avoid origin dependence.
        xa = wp.vec3d(x[main[i, 0]])
        xb = wp.vec3d(x[main[i, 1]])
        xc = wp.vec3d(x[main[i, 2]])
        xd = wp.vec3d(x[main[i, 3]])
        axis = (xb - xa) + (xc - xd)
        side = (xc - xb) + (xd - xa)
        z = wp.normalize(wp.cross(axis, side))
        u = wp.normalize(wp.normalize(axis) + wp.cross(wp.normalize(side), z))
        frame = wp.matrix_from_rows(u, wp.cross(z, u), z)
        for j in range(4):
            here = wp.vec3d(x[main[i, j]])
            edge = wp.vec3d(x[main[i, (j+1)%4]]) - here
            back = wp.vec3d(x[main[i, (j+3)%4]]) - here
            jac = wp.dot(wp.cross(edge, back), z)
            corner_mass = mass[main[i, j]]
            if (jac <= D(0.0) or not wp.isfinite(jac)
                    or corner_mass <= D(0.0) or not wp.isfinite(corner_mass)):
                report_contact_error(status, STATUS_TIED_NUMERICS)
                return

        # b is the current main foot relative to the secondary. I2PEN_ROT
        # has zero initial arm and STBRK for this supported projection.
        b = wp.vec3d()
        for j in range(4):
            b += h[i, j] * (wp.vec3d(x[main[i, j]]) - wp.vec3d(x[s]))
        b = frame * b
        ra = frame * (xa - xc)
        rb = frame * (xd - xb)
        det = ra[1]*rb[0] - ra[0]*rb[1]
        rxx = wp.dot(u, axis)
        ryy = wp.dot(wp.cross(z, u), side)
        if det == D(0.0) or rxx <= D(0.0) or ryy <= D(0.0):
            report_contact_error(status, STATUS_TIED_NUMERICS)
            return
        # I2LOCEQ is linear in the spring force. ax,ay correct in-plane
        # moments; a and d give the two pairs of opposing normal forces.
        # The in-plane corrections have zero moment about x and y because
        # both signed edge sums lie in the I2REP plane.
        ax = b[1] / ryy
        ay = b[0] / rxx
        a = _diagonal(b, rb) / det
        d = -_diagonal(b, ra) / det
        plane = wp.max(wp.abs(ax), wp.abs(ay))
        stifm = wp.max(plane, wp.max(_moment_bound(b, ra), _moment_bound(b, rb)) / wp.abs(det))
        # Unlike the uncorrected v_s-Hv of the zero-initial-arm native
        # branch, use the transpose of the actual force redistribution.
        # This annihilates superposed spin even after finite slip.
        rate = wp.vec3d()
        for j in range(4):
            du = frame * (wp.vec3d(v[s]) - wp.vec3d(v[main[i, j]]))
            sx = wp.where(j < 2, ax, -ax)
            sy = wp.where(j == 0 or j == 3, ay, -ay)
            pair = wp.where(j == 0, a, wp.where(j == 1, -d, wp.where(j == 2, -a, d)))
            rate += h[i, j]*du + wp.vec3d(sx*du[0], sy*du[1], D(0.0)) + du[2]*pair
        delta = displacement[i] + dt * rate
        k = stiffness[i]
        c = damping[i]
        load = k*delta + c*rate
        stored = D(0.5)*k*wp.dot(delta, delta)
        loss = dt*c*wp.dot(rate, rate)
        if (not wp.isfinite(load) or not wp.isfinite(stored) or not wp.isfinite(loss)
                or loss < D(0.0) or dt < D(0.0)):
            report_contact_error(status, STATUS_TIED_NUMERICS)
            return
        displacement[i] = delta
        before = wp.atomic_add(energy, 0, stored)
        previous = wp.atomic_add(energy, 1, loss)
        if not wp.isfinite(before + stored) or not wp.isfinite(previous + loss):
            report_contact_error(status, STATUS_TIED_NUMERICS)

        # If B_j maps a local force to node j, Cauchy-Schwarz bounds
        # |sum B_j^T v_j|^2 by sum ||B_j|| times sum ||B_j|| |v_j|^2.
        # Sum the resulting spring and damper diagonals over all ties.
        total_norm = D(2.0) + D(4.0)*plane + D(2.0)*(wp.length(a)+wp.length(d))
        diagonal = total_norm * wp.vec2d(k, c)
        reaction = wp.vec3d()
        for j in range(4):
            node = main[i, j]
            sx = wp.where(j < 2, ax, -ax)
            sy = wp.where(j == 0 or j == 3, ay, -ay)
            pair = wp.where(j == 0, a, wp.where(j == 1, -d, wp.where(j == 2, -a, d)))
            local = h[i, j]*load + wp.vec3d(sx*load[0], sy*load[1], wp.dot(pair, load))
            value = wp.transpose(frame) * local
            reaction += value
            wp.atomic_add(force, node, value)
            wp.atomic_add(nodal, node, (wp.abs(h[i, j])+stifm)*stabilized[i])
            wp.atomic_add(bound, node, (wp.abs(h[i, j])+plane+wp.length(pair))*diagonal)
        wp.atomic_add(force, s, -reaction)
        wp.atomic_add(nodal, s, stabilized[i])
        wp.atomic_add(bound, s, diagonal)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def add(
        force: wp.array(dtype=wp.vec3d), nodal: wp.array(dtype=D),
        bound: wp.array(dtype=wp.vec2d), mass: wp.array(dtype=D), f: wp.array(dtype=vec),
        peak_rate: wp.array(dtype=D), status: wp.array(dtype=wp.int32),
    ):
        n = wp.tid()
        if nodal[n] == D(0.0) and bound[n][0] == D(0.0):
            return
        m = mass[n]
        value = vec(wp.vec3d(f[n]) + force[n])
        if not wp.isfinite(value) or not wp.isfinite(m) or m <= D(0.0) or not wp.isfinite(bound[n]):
            report_contact_error(status, STATUS_TIED_NUMERICS)
            return
        f[n] = value
        # Central difference stability K dt^2 + 2 C dt <= 4 m, plus the
        # reference accumulated nodal stability stiffness from I2FOR25.
        kd = D(0.25)*bound[n][0]/m
        cd = D(0.25)*bound[n][1]/m
        rate = wp.max(cd + wp.sqrt(cd*cd + kd), wp.sqrt(D(0.5)*nodal[n]/m))
        if not wp.isfinite(rate) or rate <= D(0.0) or not wp.isfinite(nodal[n]):
            report_contact_error(status, STATUS_TIED_NUMERICS)
            return
        wp.atomic_max(peak_rate, 0, rate)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def limit(
        peak_rate: wp.array(dtype=D), cfl: D, dt: wp.array(dtype=scalar),
        status: wp.array(dtype=wp.int32),
    ):
        # Reciprocal addition is conservative for two damped restrictions
        # since each linear and quadratic term contracts at least linearly.
        step = scalar(D(1.0) / (D(1.0)/D(dt[0]) + peak_rate[0]/cfl))
        if not wp.isfinite(step) or step <= scalar(0.0) or peak_rate[0] <= D(0.0):
            report_contact_error(status, STATUS_TIED_NUMERICS)
            return
        dt[0] = step

    return assemble, add, limit
