# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/engine/resol.F
#   - engine/source/assembly/accele.F
#   - engine/source/assembly/velocity.F
#   - engine/source/assembly/displacement.F
#   - engine/source/loads/general/grav/gravit.F
#   - engine/source/loads/general/force.F90
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure Warp nodal time-integration & diagnostic kernels (ZERO host orchestration)."""

import functools
from typing import Any, Dict

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.contact._status import contact_status, free_orphan, report_contact_error
from miniexp.elements._kernel_common import STATUS_LOAD_NUMERICS
from miniexp.precision import Precision

# bc_mask bits 0..5 hold fixed translations and rotations. Bits 6..8
# identify translations already kicked by the prescribed-motion kernel.
MOTION_SHIFT = 6


@functools.lru_cache(maxsize=4)
def _get_solver_kernels(prec: Precision) -> Dict[str, Any]:
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def zero_forces_and_dt(
        f: wp.array(dtype=vec3_t),
        dt_min_buf: wp.array(dtype=f_t),
        dt_max: f_t,
    ):
        tid = wp.tid()
        f[tid] = vec3_t(f_t(0.0), f_t(0.0), f_t(0.0))
        if tid == 0:
            dt_min_buf[0] = dt_max

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def add_loads(
        load_nodes: wp.array(dtype=wp.int32),
        load_forces: wp.array(dtype=vec3_t),
        scale: f_t,
        external: wp.array(dtype=wp.vec3d),
    ):
        tid = wp.tid()
        nid = load_nodes[tid]
        wp.atomic_add(external, nid, wp.vec3d(load_forces[tid]) * wp.float64(scale))

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def add_gravity(
        nodes: wp.array(dtype=wp.int32),
        acceleration: wp.vec3d,
        mass: wp.array(dtype=wp.float64),
        external: wp.array(dtype=wp.vec3d),
        status: wp.array(dtype=wp.int32),
    ):
        i = nodes[wp.tid()]
        force = acceleration * mass[i]
        for k in range(3):
            if acceleration[k] != wp.float64(0.0) and mass[i] > wp.float64(0.0) and f_t(force[k]) == f_t(0.0):
                wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)
                return
        wp.atomic_add(external, i, force)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def add_pressure(
        faces: wp.array(dtype=wp.vec4i),
        pressure: wp.float64,
        x: wp.array(dtype=vec3_t),
        drift_error: wp.array(dtype=vec3_t),
        external: wp.array(dtype=wp.vec3d),
        status: wp.array(dtype=wp.int32),
    ):
        face = faces[wp.tid()]
        # Ordered diagonals give twice the current signed area vector. With
        # n4=n3 the same expression is the oriented triangle cross product.
        a = wp.vec3d(x[face[0]])
        b = wp.vec3d(x[face[1]])
        c = wp.vec3d(x[face[2]])
        d = wp.vec3d(x[face[3]])
        if drift_error:
            # Both initial packing and compensated drift store rounded minus
            # intended position. Recover the low bits before taking differences
            # so common translation cannot flip a small face's normal.
            a -= wp.vec3d(drift_error[face[0]])
            b -= wp.vec3d(drift_error[face[1]])
            c -= wp.vec3d(drift_error[face[2]])
            d -= wp.vec3d(drift_error[face[3]])
        normal = wp.cross(c - a, d - b)
        triangle = face[2] == face[3]
        scale = wp.max(wp.abs(normal))
        if not wp.isfinite(normal) or scale == wp.float64(0.0):
            wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)
            return
        if not triangle:
            # A collapsed corner or fold invalidates a single face normal.
            direction = normal / scale
            projections = wp.vec4d(
                wp.dot(direction, wp.cross(b - a, d - a)),
                wp.dot(direction, wp.cross(c - b, a - b)),
                wp.dot(direction, wp.cross(d - c, b - c)),
                wp.dot(direction, wp.cross(a - d, c - d)),
            )
            if not wp.isfinite(projections) or wp.min(projections) <= wp.float64(0.0):
                wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)
                return
        if not external:
            # Final synchronization checks only the geometry after the last drift.
            return
        divisor = wp.float64(6.0) if triangle else wp.float64(8.0)
        force = normal * pressure / divisor
        for k in range(3):
            if pressure != wp.float64(0.0) and normal[k] != wp.float64(0.0) and f_t(force[k]) == f_t(0.0):
                wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)
                return
        wp.atomic_add(external, face[0], force)
        wp.atomic_add(external, face[1], force)
        wp.atomic_add(external, face[2], force)
        if not triangle:
            wp.atomic_add(external, face[3], force)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def resolve_loads(
        external: wp.array(dtype=wp.vec3d),
        f: wp.array(dtype=vec3_t),
        status: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        # Round the resultant once. Work must use exactly this same load,
        # independently of subsequent contact and constraint forces.
        applied = vec3_t(external[i])
        total = f[i] + applied
        if not wp.isfinite(applied) or not wp.isfinite(total):
            wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)
            return
        external[i] = wp.vec3d(applied)
        f[i] = total

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def accumulate_load_work(
        external: wp.array(dtype=wp.vec3d),
        v: wp.array(dtype=wp.vec3d),
        x: wp.array(dtype=vec3_t),
        mass: wp.array(dtype=wp.float64),
        dt: wp.float64,
        energy_buf: wp.array(dtype=wp.float64),
        status: wp.array(dtype=wp.int32), dependent: wp.array(dtype=wp.int32),
    ):
        nid = wp.tid()
        if dependent and dependent[nid] != 0:
            # The body restore kernel accounts for finite-rotation drifts.
            return
        if not wp.isfinite(v[nid]) or not wp.isfinite(x[nid]):
            wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)
            return
        # An orphan can retain velocity but no longer responds to the load.
        if mass[nid] <= wp.float64(0.0):
            return
        dw = wp.dot(external[nid], v[nid] * dt)
        if dw != wp.float64(0.0):
            previous = wp.atomic_add(energy_buf, 2, dw)
            if not wp.isfinite(previous + dw):
                wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def predict_contact_velocity(
        v: wp.array(dtype=wp.vec3d), force: wp.array(dtype=vec3_t),
        mass: wp.array(dtype=wp.float64), bc_mask: wp.array(dtype=wp.int32),
        dt_min: wp.array(dtype=f_t), dt_old: wp.float64, cap: f_t,
        horizon: wp.array(dtype=f_t), start: wp.array(dtype=wp.vec3d), predicted: wp.array(dtype=wp.vec3d),
        event: int, prior_n: wp.array(dtype=wp.vec3d), prior_t: wp.array(dtype=wp.vec3d),
        normal: wp.array(dtype=wp.vec3d), tangent: wp.array(dtype=wp.vec3d), status: wp.array(dtype=wp.int32),
    ):
        # For any accepted h in [0,H], the drift velocity interpolates these
        # two endpoints. Freeze H before any swept pair can reduce dt_min.
        i = wp.tid()
        h = wp.min(cap, dt_min[0])
        if i == 0:
            horizon[0] = h
        before = wp.vec3d(force[i])
        after = before
        if event != 0:
            before += prior_n[i] + prior_t[i]
            after += normal[i] + tangent[i]
        lo = v[i]
        hi = lo
        if mass[i] > wp.float64(0.0):
            for j in range(3):
                if (bc_mask[i] & (1 << j)) == 0:
                    lo[j] += wp.float64(0.5) * dt_old * before[j] / mass[i]
                    hi[j] = lo[j] + wp.float64(0.5) * wp.float64(h) * after[j] / mass[i]
        start[i] = lo
        predicted[i] = hi
        if not wp.isfinite(start[i]) or not wp.isfinite(predicted[i]):
            # Keep the failed predictor out of the BVH and preserve its cause.
            start[i] = wp.vec3d()
            predicted[i] = wp.vec3d()
            report_contact_error(status, 7)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def limit_contact_dt(
        mass: wp.array(dtype=wp.float64),
        nodal_k: wp.array(dtype=wp.float64),
        nodal_kc: wp.array(dtype=wp.vec2d),
        force: wp.array(dtype=vec3_t),
        normal: wp.array(dtype=wp.vec3d), friction: wp.array(dtype=wp.vec3d),
        prior_n: wp.array(dtype=wp.vec3d), prior_t: wp.array(dtype=wp.vec3d),
        assemble: bool, energy: wp.array(dtype=wp.float64),
        dt_min: wp.array(dtype=f_t),
        cfl: f_t,
        bc_mask: wp.array(dtype=wp.int32),
        status: wp.array(dtype=wp.int32),
    ):
        # OpenCourant engine/source/time_step/dtnoda.F, nodal stiffness limit.
        i = wp.tid()
        # Combine all interfaces once, before predicting a sweep. At a window
        # boundary the split kick must wait for the accepted timestep.
        if assemble and contact_status(status) < 5:
            force[i] = force[i] + vec3_t(normal[i] + friction[i])
        # This also runs at final synchronization, after the last work reduction.
        if i == 0 and (not wp.isfinite(energy[5]) or not wp.isfinite(energy[6])):
            report_contact_error(status, 7)
        if (not wp.isfinite(nodal_k[i]) or not wp.isfinite(nodal_kc[i]) or not wp.isfinite(force[i])
                or not wp.isfinite(vec3_t(normal[i])) or not wp.isfinite(vec3_t(friction[i]))
                or not wp.isfinite(vec3_t(prior_n[i])) or not wp.isfinite(vec3_t(prior_t[i]))):
            report_contact_error(status, 7)
            return
        if free_orphan(mass[i], bc_mask[i]):
            # A retained free orphan cannot carry the master reaction.
            if nodal_k[i] > wp.float64(0.0):
                report_contact_error(status, 6)
            force[i] = vec3_t()
        elif mass[i] > wp.float64(0.0) and nodal_kc[i][0] > wp.float64(0.0):
            stiffness = wp.max(nodal_k[i], nodal_kc[i][0])
            root_m = wp.sqrt(mass[i])
            root_two = wp.sqrt(wp.float64(2.0))
            dt = root_two * root_m / wp.sqrt(stiffness)
            # Supplement dtnoda with the central-difference stability root
            # k*dt^2 + 2*c*dt = 2*m. The old-step viscosity correction alone
            # cannot prevent energy injection for two light sliding bodies.
            k = wp.float64(nodal_kc[i][0])
            c = wp.float64(nodal_kc[i][1])
            # Normalize by the larger of c and sqrt(2mk) without ever
            # forming m*k or c*c. Only square ratios in [0,1].
            damped = dt
            if c > wp.float64(0.0):
                c_scaled = c / root_m
                root_2k = root_two * wp.sqrt(k)
                if c_scaled > root_2k:
                    ratio = root_2k / c_scaled
                    damped = (mass[i] / c) * (wp.float64(2.0) / (
                        wp.float64(1.0) + wp.sqrt(wp.float64(1.0) + ratio * ratio)))
                else:
                    ratio = c_scaled / root_2k
                    damped = (root_two * root_m / wp.sqrt(k)) / (
                        ratio + wp.sqrt(wp.float64(1.0) + ratio * ratio))
            candidate = wp.float64(cfl) * wp.min(dt, damped)
            if not wp.isfinite(candidate) or f_t(candidate) <= f_t(0.0):
                report_contact_error(status, 7)
            elif wp.isfinite(f_t(candidate)):
                wp.atomic_min(dt_min, 0, f_t(candidate))

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def assemble_window_kick(
        force: wp.array(dtype=vec3_t), normal: wp.array(dtype=wp.vec3d), friction: wp.array(dtype=wp.vec3d),
        prior_n: wp.array(dtype=wp.vec3d), prior_t: wp.array(dtype=wp.vec3d), previous: wp.float64, following: wp.float64,
        status: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        if contact_status(status) >= 5:
            return
        normal[i] = previous * prior_n[i] + following * normal[i]
        friction[i] = previous * prior_t[i] + following * friction[i]
        # Reuse the consumed prior force for the split kick. Rounding its
        # time-weighted force to float32 loses impulses at adjacent events.
        prior_n[i] = wp.vec3d(force[i]) + (normal[i] + friction[i])
        force[i] = vec3_t(prior_n[i])
        if not wp.isfinite(force[i]) or not wp.isfinite(vec3_t(normal[i])) or not wp.isfinite(vec3_t(friction[i])):
            report_contact_error(status, 7)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def accumulate_contact_work(
        normal: wp.array(dtype=wp.vec3d),
        friction: wp.array(dtype=wp.vec3d),
        mass: wp.array(dtype=wp.float64),
        before: wp.array(dtype=wp.vec3d),
        after: wp.array(dtype=wp.vec3d),
        dt_half: wp.float64,
        energy: wp.array(dtype=wp.float64),
        x: wp.array(dtype=vec3_t), status: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        if not wp.isfinite(x[i]) or not wp.isfinite(after[i]):
            report_contact_error(status, 7)
            return
        if mass[i] > wp.float64(0.0):
            # Signed work of each impulse over the staggered velocity update.
            half = wp.float64(0.5)
            mid = half * before[i] + half * after[i]
            # A large force times velocity may overflow even when the impulse
            # and its work are finite. Scale before forming the dot product.
            jn = dt_half * normal[i]
            jt = dt_half * friction[i]
            wp.atomic_add(energy, 5, wp.dot(jn, mid))
            wp.atomic_add(energy, 6, wp.dot(jt, mid))

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def project_bc_velocity(
        v: wp.array(dtype=wp.vec3d),
        bc_mask: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        mask = bc_mask[tid]
        if mask == 0:
            return
        vi = v[tid]
        vx = wp.float64(0.0) if (mask & 1) != 0 else vi[0]
        vy = wp.float64(0.0) if (mask & 2) != 0 else vi[1]
        vz = wp.float64(0.0) if (mask & 4) != 0 else vi[2]
        v[tid] = wp.vec3d(vx, vy, vz)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def compute_acceleration_and_bc(
        f: wp.array(dtype=vec3_t),
        mass: wp.array(dtype=wp.float64),
        bc_mask: wp.array(dtype=wp.int32),
        v: wp.array(dtype=wp.vec3d),
        a: wp.array(dtype=wp.vec3d),
    ):
        tid = wp.tid()
        m = mass[tid]
        if m > wp.float64(0.0):
            ai = wp.vec3d(f[tid]) / m
        else:
            ai = wp.vec3d()

        mask = bc_mask[tid]
        vi = v[tid]
        ax = ai[0]
        ay = ai[1]
        az = ai[2]
        vx = vi[0]
        vy = vi[1]
        vz = vi[2]
        if (mask & 1) != 0:
            ax = wp.float64(0.0)
            vx = wp.float64(0.0)
        if (mask & 2) != 0:
            ay = wp.float64(0.0)
            vy = wp.float64(0.0)
        if (mask & 4) != 0:
            az = wp.float64(0.0)
            vz = wp.float64(0.0)
        a[tid] = wp.vec3d(ax, ay, az)
        if mask != 0:
            v[tid] = wp.vec3d(vx, vy, vz)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def leapfrog_step(
        a: wp.array(dtype=wp.vec3d),
        v: wp.array(dtype=wp.vec3d),
        x: wp.array(dtype=vec3_t),
        bc_mask: wp.array(dtype=wp.int32),
        dt_half: wp.float64,
        dt: wp.float64,
        dependent: wp.array(dtype=wp.int32),
        drift_error: wp.array(dtype=vec3_t),
        status: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        if dependent:
            if dependent[tid] != 0:
                return
        mask = bc_mask[tid]
        before = v[tid]
        vi = before + dt_half * a[tid]
        # Do not reconstruct an imposed velocity via v + k*a. Cancellation
        # during reversal could lose the target even with the correct a.
        driven = mask >> MOTION_SHIFT
        vx = before[0] if (driven & 1) != 0 else vi[0]
        vy = before[1] if (driven & 2) != 0 else vi[1]
        vz = before[2] if (driven & 4) != 0 else vi[2]
        if (mask & 1) != 0:
            vx = wp.float64(0.0)
        if (mask & 2) != 0:
            vy = wp.float64(0.0)
        if (mask & 4) != 0:
            vz = wp.float64(0.0)
        v_new = wp.vec3d(vx, vy, vz)
        v[tid] = v_new
        updated = x[tid]
        if drift_error:
            err = drift_error[tid]
            for k in range(3):
                # Leave stationary axes at the same rounding tie. Combine the
                # small increments before adding the potentially large origin.
                if v_new[k] != wp.float64(0.0):
                    delta = dt * v_new[k] - wp.float64(err[k])
                    origin = wp.float64(x[tid][k])
                    updated[k] = f_t(origin + delta)
                    err[k] = f_t(0.0)
                    if wp.isfinite(updated[k]):
                        err[k] = f_t((wp.float64(updated[k]) - origin) - delta)
            drift_error[tid] = err
        else:
            for k in range(3):
                if v_new[k] != wp.float64(0.0):
                    updated[k] = f_t(wp.float64(x[tid][k]) + dt * v_new[k])
        x[tid] = updated
        if not wp.isfinite(v_new) or not wp.isfinite(updated):
            wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)

    # Float64 diagnostic accumulators (even during float32 simulations) to avoid drift at 1M nodes
    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def compute_kinetic_energy_f64(
        mass: wp.array(dtype=wp.float64),
        v: wp.array(dtype=wp.vec3d),
        ke_out: wp.array(dtype=wp.float64),
    ):
        tid = wp.tid()
        # A small mass can make KE finite even when |v|² overflows. Apply
        # the half before the dot so twice the energy need not fit either.
        vi = wp.sqrt(mass[tid]) * v[tid]
        ke_i = wp.dot(wp.float64(0.5) * vi, vi)
        wp.atomic_add(ke_out, 0, ke_i)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def compute_rot_kinetic_energy_f64(
        rot_mass: wp.array(dtype=wp.float64),
        omega: wp.array(dtype=vec3_t),
        ke_out: wp.array(dtype=wp.float64),
    ):
        tid = wp.tid()
        wi = wp.sqrt(rot_mass[tid]) * wp.vec3d(omega[tid])
        wp.atomic_add(ke_out, 0, wp.dot(wp.float64(0.5) * wi, wi))

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def tied_diagnostics(
        mass: wp.array(dtype=wp.float64), effective: wp.array(dtype=wp.float64),
        x: wp.array(dtype=vec3_t), v: wp.array(dtype=wp.vec3d),
        inertia: wp.array(dtype=wp.float64), omega: wp.array(dtype=vec3_t),
        effective_inertia: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64),
    ):
        # Orbital angular momentum about the global origin and spin with
        # either the physical or the condensed scalar nodal inertia.
        i = wp.tid()
        vi = v[i]
        xi = wp.vec3d(x[i])
        physical_l = wp.cross(xi, mass[i] * vi)
        effective_l = wp.cross(xi, effective[i] * vi)
        scaled_v = wp.sqrt(effective[i]) * vi
        ke = wp.dot(wp.float64(0.5) * scaled_v, scaled_v)
        if inertia:
            wi = wp.vec3d(omega[i])
            physical_l += inertia[i] * wi
            effective_l += effective_inertia[i] * wi
            scaled_w = wp.sqrt(effective_inertia[i]) * wi

            ke += wp.dot(wp.float64(0.5) * scaled_w, scaled_w)
        wp.atomic_add(out, 0, ke)
        for axis in range(3):
            wp.atomic_add(out, 1 + axis, physical_l[axis])
            wp.atomic_add(out, 4 + axis, effective_l[axis])

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def compute_linear_momentum_f64(
        mass: wp.array(dtype=wp.float64),
        v: wp.array(dtype=wp.vec3d),
        mom_out: wp.array(dtype=wp.vec3d),
    ):
        tid = wp.tid()
        wp.atomic_add(mom_out, 0, mass[tid] * v[tid])

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def clamp_orphaned_mass(
        mass: wp.array(dtype=wp.float64),
        base_point_mass: wp.array(dtype=wp.float64),
        node_elem_count: wp.array(dtype=wp.int32),
        status_buf: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        if node_elem_count[tid] <= 0:
            mass[tid] = base_point_mass[tid]
            if not (wp.isfinite(base_point_mass[tid]) and base_point_mass[tid] >= wp.float64(0.0)):
                wp.atomic_max(status_buf, 0, 1)
        elif not (wp.isfinite(mass[tid]) and mass[tid] > wp.float64(0.0)):
            wp.atomic_max(status_buf, 0, 1)
        if tid == 0:
            status_buf[2] = 0

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def zero_moments(moment: wp.array(dtype=vec3_t)):
        tid = wp.tid()
        moment[tid] = vec3_t(f_t(0.0), f_t(0.0), f_t(0.0))

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def project_bc_rot_velocity(
        omega: wp.array(dtype=vec3_t),
        bc_mask: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        mask = bc_mask[tid] & 56
        if mask == 0:
            return
        wi = omega[tid]
        wx = f_t(0.0) if (mask & 8) != 0 else wi[0]
        wy = f_t(0.0) if (mask & 16) != 0 else wi[1]
        wz = f_t(0.0) if (mask & 32) != 0 else wi[2]
        omega[tid] = vec3_t(wx, wy, wz)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def compute_rot_acceleration_and_bc(
        moment: wp.array(dtype=vec3_t),
        rot_mass: wp.array(dtype=wp.float64),
        bc_mask: wp.array(dtype=wp.int32),
        omega: wp.array(dtype=vec3_t),
        alpha: wp.array(dtype=vec3_t),
    ):
        tid = wp.tid()
        im = rot_mass[tid]
        if im > wp.float64(0.0):
            ai = vec3_t(wp.vec3d(moment[tid]) / im)
        else:
            ai = vec3_t(f_t(0.0), f_t(0.0), f_t(0.0))
        mask = bc_mask[tid] & 56
        wi = omega[tid]
        ax, ay, az = ai[0], ai[1], ai[2]
        wx, wy, wz = wi[0], wi[1], wi[2]
        if (mask & 8) != 0:
            ax = f_t(0.0)
            wx = f_t(0.0)
        if (mask & 16) != 0:
            ay = f_t(0.0)
            wy = f_t(0.0)
        if (mask & 32) != 0:
            az = f_t(0.0)
            wz = f_t(0.0)
        alpha[tid] = vec3_t(ax, ay, az)
        if mask != 0:
            omega[tid] = vec3_t(wx, wy, wz)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def leapfrog_rot_step(
        alpha: wp.array(dtype=vec3_t),
        omega: wp.array(dtype=vec3_t),
        bc_mask: wp.array(dtype=wp.int32),
        dt_half: f_t, dependent: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        if dependent and dependent[tid] != 0:
            return
        mask = bc_mask[tid] & 56
        wi = omega[tid] + dt_half * alpha[tid]
        wx = f_t(0.0) if (mask & 8) != 0 else wi[0]
        wy = f_t(0.0) if (mask & 16) != 0 else wi[1]
        wz = f_t(0.0) if (mask & 32) != 0 else wi[2]
        omega[tid] = vec3_t(wx, wy, wz)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def clamp_orphaned_rot_mass(
        rot_mass: wp.array(dtype=wp.float64),
        node_elem_count: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        if node_elem_count[tid] <= 0:
            rot_mass[tid] = wp.float64(0.0)

    return {
        "zero_forces_and_dt": zero_forces_and_dt,
        "add_loads": add_loads,
        "add_gravity": add_gravity,
        "add_pressure": add_pressure,
        "resolve_loads": resolve_loads,
        "accumulate_load_work": accumulate_load_work,
        "limit_contact_dt": limit_contact_dt,
        "predict_contact_velocity": predict_contact_velocity,
        "assemble_window_kick": assemble_window_kick,
        "accumulate_contact_work": accumulate_contact_work,
        "project_bc_velocity": project_bc_velocity,
        "compute_acceleration_and_bc": compute_acceleration_and_bc,
        "leapfrog_step": leapfrog_step,
        "compute_kinetic_energy_f64": compute_kinetic_energy_f64,
        "tied_diagnostics": tied_diagnostics,
        "compute_linear_momentum_f64": compute_linear_momentum_f64,
        "clamp_orphaned_mass": clamp_orphaned_mass,
        "zero_moments": zero_moments,
        "project_bc_rot_velocity": project_bc_rot_velocity,
        "compute_rot_acceleration_and_bc": compute_rot_acceleration_and_bc,
        "leapfrog_rot_step": leapfrog_rot_step,
        "compute_rot_kinetic_energy_f64": compute_rot_kinetic_energy_f64,
        "clamp_orphaned_rot_mass": clamp_orphaned_rot_mass,
    }

