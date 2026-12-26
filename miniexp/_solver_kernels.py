# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/engine/resol.F
#   - engine/source/assembly/accele.F
#   - engine/source/assembly/velocity.F
#   - engine/source/assembly/displacement.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure Warp nodal time-integration & diagnostic kernels (ZERO host orchestration)."""

import functools
from typing import Any, Dict

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.precision import Precision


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
    def add_constant_loads(
        load_nodes: wp.array(dtype=wp.int32),
        load_forces: wp.array(dtype=vec3_t),
        f: wp.array(dtype=vec3_t),
    ):
        tid = wp.tid()
        nid = load_nodes[tid]
        wp.atomic_add(f, nid, load_forces[tid])

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def accumulate_load_work(
        load_nodes: wp.array(dtype=wp.int32),
        load_forces: wp.array(dtype=vec3_t),
        v: wp.array(dtype=vec3_t),
        mass: wp.array(dtype=wp.float64),
        dt: f_t,
        energy_buf: wp.array(dtype=wp.float64),
    ):
        tid = wp.tid()
        nid = load_nodes[tid]
        # An orphan can retain velocity but no longer responds to the load.
        if mass[nid] <= wp.float64(0.0):
            return
        dw = wp.dot(wp.vec3d(load_forces[tid]), wp.vec3d(v[nid])) * wp.float64(dt)
        wp.atomic_add(energy_buf, 2, dw)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def project_bc_velocity(
        v: wp.array(dtype=vec3_t),
        bc_mask: wp.array(dtype=wp.int32),
    ):
        tid = wp.tid()
        mask = bc_mask[tid]
        if mask == 0:
            return
        vi = v[tid]
        vx = f_t(0.0) if (mask & 1) != 0 else vi[0]
        vy = f_t(0.0) if (mask & 2) != 0 else vi[1]
        vz = f_t(0.0) if (mask & 4) != 0 else vi[2]
        v[tid] = vec3_t(vx, vy, vz)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def compute_acceleration_and_bc(
        f: wp.array(dtype=vec3_t),
        mass: wp.array(dtype=wp.float64),
        bc_mask: wp.array(dtype=wp.int32),
        v: wp.array(dtype=vec3_t),
        a: wp.array(dtype=vec3_t),
    ):
        tid = wp.tid()
        m = mass[tid]
        if m > wp.float64(0.0):
            ai = vec3_t(wp.vec3d(f[tid]) / m)
        else:
            ai = vec3_t(f_t(0.0), f_t(0.0), f_t(0.0))

        mask = bc_mask[tid]
        vi = v[tid]
        ax = ai[0]
        ay = ai[1]
        az = ai[2]
        vx = vi[0]
        vy = vi[1]
        vz = vi[2]
        if (mask & 1) != 0:
            ax = f_t(0.0)
            vx = f_t(0.0)
        if (mask & 2) != 0:
            ay = f_t(0.0)
            vy = f_t(0.0)
        if (mask & 4) != 0:
            az = f_t(0.0)
            vz = f_t(0.0)
        a[tid] = vec3_t(ax, ay, az)
        if mask != 0:
            v[tid] = vec3_t(vx, vy, vz)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def leapfrog_step(
        a: wp.array(dtype=vec3_t),
        v: wp.array(dtype=vec3_t),
        x: wp.array(dtype=vec3_t),
        bc_mask: wp.array(dtype=wp.int32),
        dt_half: f_t,
        dt: f_t,
    ):
        tid = wp.tid()
        mask = bc_mask[tid]
        vi = v[tid] + dt_half * a[tid]
        vx = vi[0]
        vy = vi[1]
        vz = vi[2]
        if (mask & 1) != 0:
            vx = f_t(0.0)
        if (mask & 2) != 0:
            vy = f_t(0.0)
        if (mask & 4) != 0:
            vz = f_t(0.0)
        v_new = vec3_t(vx, vy, vz)
        v[tid] = v_new
        x[tid] = x[tid] + dt * v_new

    # Float64 diagnostic accumulators (even during float32 simulations) to avoid drift at 1M nodes
    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def compute_kinetic_energy_f64(
        mass: wp.array(dtype=wp.float64),
        v: wp.array(dtype=vec3_t),
        ke_out: wp.array(dtype=wp.float64),
    ):
        tid = wp.tid()
        vi = wp.vec3d(v[tid])
        ke_i = wp.float64(0.5) * mass[tid] * wp.dot(vi, vi)
        wp.atomic_add(ke_out, 0, ke_i)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def compute_linear_momentum_f64(
        mass: wp.array(dtype=wp.float64),
        v: wp.array(dtype=vec3_t),
        mom_out: wp.array(dtype=wp.vec3d),
    ):
        tid = wp.tid()
        wp.atomic_add(mom_out, 0, mass[tid] * wp.vec3d(v[tid]))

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
        dt_half: f_t,
    ):
        tid = wp.tid()
        mask = bc_mask[tid] & 56
        wi = omega[tid] + dt_half * alpha[tid]
        wx = f_t(0.0) if (mask & 8) != 0 else wi[0]
        wy = f_t(0.0) if (mask & 16) != 0 else wi[1]
        wz = f_t(0.0) if (mask & 32) != 0 else wi[2]
        omega[tid] = vec3_t(wx, wy, wz)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def compute_rot_kinetic_energy_f64(
        rot_mass: wp.array(dtype=wp.float64),
        omega: wp.array(dtype=vec3_t),
        ke_out: wp.array(dtype=wp.float64),
    ):
        tid = wp.tid()
        wi = wp.vec3d(omega[tid])
        ke_i = wp.float64(0.5) * rot_mass[tid] * wp.dot(wi, wi)
        wp.atomic_add(ke_out, 0, ke_i)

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
        "add_constant_loads": add_constant_loads,
        "accumulate_load_work": accumulate_load_work,
        "project_bc_velocity": project_bc_velocity,
        "compute_acceleration_and_bc": compute_acceleration_and_bc,
        "leapfrog_step": leapfrog_step,
        "compute_kinetic_energy_f64": compute_kinetic_energy_f64,
        "compute_linear_momentum_f64": compute_linear_momentum_f64,
        "clamp_orphaned_mass": clamp_orphaned_mass,
        "zero_moments": zero_moments,
        "project_bc_rot_velocity": project_bc_rot_velocity,
        "compute_rot_acceleration_and_bc": compute_rot_acceleration_and_bc,
        "leapfrog_rot_step": leapfrog_rot_step,
        "compute_rot_kinetic_energy_f64": compute_rot_kinetic_energy_f64,
        "clamp_orphaned_rot_mass": clamp_orphaned_rot_mass,
    }

