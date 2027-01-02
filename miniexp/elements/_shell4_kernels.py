# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/elements/shell/coque/shell_geometry_kernel.cu
#   - engine/source/elements/shell/coque/shell_strain_material_kernel.cu
#   - engine/source/elements/shell/coque/shell_force_assembly_kernel.cu
#   - engine/source/elements/shell/coque/cdt3.F
#   - starter/source/elements/shell/coque/cinmas.F
#   - starter/source/materials/globmat.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure Warp kernels for 4-node Belytschko-Tsay / Mindlin-Reissner shells.

Features:
  - Convected orthonormal local triad (e1, e2, e3) per CNVEC3 (exact rigid-motion objectivity).
  - Through-thickness Gauss-Legendre quadrature (1..9 IPs or two per ply for laminates).
  - Flattened IP layout `ip = e * max_ipts + k` and atomic section rollback.
  - Native plane stress in material axes or safeguarded secant enforcement for 3D laws.
  - Symmetric sqrt(ashear) transverse shear scaling preserving exact energy balance.
  - Combined viscous + corotated stiffness membrane/bending/rotational hourglass control.
  - Lumped rotational inertia I_node = m_node * (t^2 / 12 + A / 9) matching cinmas.F.
"""

import functools
from typing import Any, Dict, Optional

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.elements._kernel_common import make_material_dispatch
from miniexp.materials.failure import get_failure_spec
from miniexp.precision import Precision
from miniexp.elements._shell_common import _get_prop_struct, make_reference_projection
from miniexp.elements._shell_section import (
    add_deletion_work, courant_damping, make_membrane_viscosity, make_section,
)


@functools.lru_cache(maxsize=4)
def _make_quad_reference(prec: Precision, oriented: bool):
    f_t, vec3_t = prec.wp_float, prec.wp_vec3
    PropParams = _get_prop_struct(prec, oriented)
    project = make_reference_projection(prec)

    @wp.func
    def local_frame(
        x0: vec3_t, x1: vec3_t, x2: vec3_t, x3: vec3_t
    ) -> tuple[vec3_t, vec3_t, vec3_t, wp.int32]:
        """Convected orthonormal triad (e1, e2, e3) per CNVEC3 (shell_geometry_kernel.cu)."""
        e1_raw = (x1 - x0) + (x2 - x3)
        e2_raw = (x2 - x1) + (x3 - x0)
        # CNVEC3 bisects directions, so independent positive rescaling cancels
        # in the length ratio. Avoid squaring an area in physical units.
        peak1, peak2 = wp.max(wp.abs(e1_raw)), wp.max(wp.abs(e2_raw))
        if not (wp.isfinite(peak1) and wp.isfinite(peak2) and peak1 > f_t(0.0) and peak2 > f_t(0.0)):
            return vec3_t(), vec3_t(), vec3_t(), wp.int32(0)
        e1_raw = e1_raw / peak1
        e2_raw = e2_raw / peak2
        e3_raw = wp.cross(e1_raw, e2_raw)
        n3 = wp.length(e3_raw)
        if not (wp.isfinite(n3) and n3 > f_t(0.0)):
            return vec3_t(), vec3_t(), vec3_t(), wp.int32(0)
        e3 = e3_raw / n3

        s1 = wp.dot(e1_raw, e1_raw)
        s2 = wp.dot(e2_raw, e2_raw)
        if not (wp.isfinite(s1) and wp.isfinite(s2) and s1 > f_t(0.0) and s2 > f_t(0.0)):
            return vec3_t(), vec3_t(), vec3_t(), wp.int32(0)
        ratio = wp.sqrt(s1 / s2)
        e1_sym = e1_raw + wp.cross(e2_raw, e3) * ratio
        n1 = wp.length(e1_sym)
        if not (wp.isfinite(n1) and n1 > f_t(0.0)):
            return vec3_t(), vec3_t(), vec3_t(), wp.int32(0)
        e1 = e1_sym / n1
        e2 = wp.cross(e3, e1)
        return e1, e2, e3, wp.int32(1)

    @wp.func
    def shape_derivs_and_area(
        x0: vec3_t, x1: vec3_t, x2: vec3_t, x3: vec3_t,
        e1: vec3_t, e2: vec3_t,
    ) -> tuple[f_t, f_t, f_t, f_t, f_t, f_t, f_t, f_t, f_t, f_t, f_t]:
        """Local 2D coordinates, 1-point B-matrix components, and area (CDERI3)."""
        d1 = x1 - x0
        d2 = x2 - x0
        d3 = x3 - x0
        xl1 = wp.dot(e1, d1)
        yl1 = wp.dot(e2, d1)
        xl2 = wp.dot(e1, d2)
        yl2 = wp.dot(e2, d2)
        xl3 = wp.dot(e1, d3)
        yl3 = wp.dot(e2, d3)

        px1 = f_t(0.5) * (yl1 - yl3)
        py1 = f_t(0.5) * (xl3 - xl1)
        px2 = f_t(0.5) * yl2
        py2 = f_t(-0.5) * xl2
        area = f_t(2.0) * (py2 * px1 - py1 * px2)
        return area, px1, py1, px2, py2, xl1, yl1, xl2, yl2, xl3, yl3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def init_shell4_geom(
        conn: wp.array2d(dtype=wp.int32),
        elem_ids: wp.array(dtype=wp.int32),
        elem_prop_idx: wp.array(dtype=wp.int32),
        prop_params_arr: wp.array(dtype=PropParams),
        x: wp.array(dtype=wp.vec3d),
        area0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32),
        status_buf: wp.array(dtype=wp.int32),
        orientation: wp.array(dtype=vec3_t),
    ):
        e = wp.tid()
        x0 = vec3_t(x[conn[e, 0]])
        x1 = vec3_t(x[conn[e, 1]])
        x2 = vec3_t(x[conn[e, 2]])
        x3 = vec3_t(x[conn[e, 3]])
        e1, e2, _e3, ok = local_frame(x0, x1, x2, x3)
        if ok == 0:
            active[e] = 0
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        area, _px1, _py1, _px2, _py2, _xl1, _yl1, _xl2, _yl2, _xl3, _yl3 = shape_derivs_and_area(
            x0, x1, x2, x3, e1, e2
        )
        l_min_sq = wp.min(
            wp.min(wp.dot(x1 - x0, x1 - x0), wp.dot(x2 - x1, x2 - x1)),
            wp.min(wp.dot(x3 - x2, x3 - x2), wp.dot(x0 - x3, x0 - x3)),
        )
        prop_p = prop_params_arr[elem_prop_idx[e]]
        area0[e] = wp.float64(area)
        if not (wp.isfinite(area) and area > f_t(0.0) and l_min_sq > f_t(0.0) and prop_p.thickness > f_t(0.0)):
            active[e] = 0
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        if wp.static(oriented):
            axis = project(prop_p.reference, e1, e2)
            if wp.dot(axis, axis) == f_t(0.0):
                active[e] = 0
                wp.atomic_max(status_buf, 0, 2)
                wp.atomic_min(status_buf, 1, elem_ids[e])
                return
            orientation[e] = axis
        active[e] = 1

    return local_frame, shape_derivs_and_area, init_shell4_geom


@functools.lru_cache(maxsize=8)
def make_quad_geometry(prec: Precision, inertia_divisor: float, oriented: bool = False):
    # BT and QEPH share the reference geometry but use different nodal inertias.
    local_frame, shape_derivs_and_area, init_shell4_geom = _make_quad_reference(prec, oriented)
    PropParams = _get_prop_struct(prec, oriented)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def shell4_reassemble_active_mass(
        conn: wp.array2d(dtype=wp.int32),
        elem_mat_idx: wp.array(dtype=wp.int32),
        elem_prop_idx: wp.array(dtype=wp.int32),
        density: wp.array(dtype=wp.float64),
        prop_params_arr: wp.array(dtype=PropParams),
        area0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32),
        mass: wp.array(dtype=wp.float64),
        rot_mass: wp.array(dtype=wp.float64),
        node_elem_count: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        rho = density[elem_mat_idx[e]]
        thk = wp.float64(prop_params_arr[elem_prop_idx[e]].thickness)
        a0 = area0[e]
        m_node = wp.float64(0.25) * rho * a0 * thk
        # Isotropic lumped rotational inertia (cinmas.F / shell_force_assembly_kernel.cu:364)
        i_node = m_node * (thk * thk / wp.float64(12.0) + a0 / wp.float64(inertia_divisor))
        for a in range(4):
            nid = conn[e, a]
            wp.atomic_add(mass, nid, m_node)
            wp.atomic_add(rot_mass, nid, i_node)
            wp.atomic_add(node_elem_count, nid, 1)

    return local_frame, shape_derivs_and_area, init_shell4_geom, shell4_reassemble_active_mass


@functools.lru_cache(maxsize=32)
def _build_shell4_kernels(
    law_type: str, failure_type: Optional[str], prec: Precision,
    *, type1_integration: bool = False, variable_thickness: bool = False,
) -> Dict[str, Any]:
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3
    mat33_t = prec.wp_mat33

    mat_spec, call_mat_update, call_sound_speed = make_material_dispatch(law_type, prec)
    thickness_index = mat_spec.bt_thickness_index
    if variable_thickness and (thickness_index is None or not type1_integration):
        raise ValueError("Ithick=1 needs a compatible TYPE1 membrane law")
    if mat_spec.needs_kinematics and thickness_index is None:
        raise ValueError(
            f"shell4 currently requires laws with needs_kinematics=False; "
            f"{law_type!r} is not yet supported on shell4"
        )
    MatParams = mat_spec.param_struct
    mat_g = mat_spec.tangent_shear
    wave_state = mat_spec.bt_wave_state
    if mat_spec.bt_update is not None:
        call_mat_update = mat_spec.bt_update

    fail_spec = get_failure_spec(failure_type, prec)
    FailParams = fail_spec.param_struct
    oriented = mat_spec.is_plane_stress
    PropParams = _get_prop_struct(prec, oriented)
    Result = wp.types.vector(length=8, dtype=f_t)
    integrate = make_section(
        mat_spec, call_mat_update, fail_spec, prec, 5, type1_integration=type1_integration,
        thickness_index=thickness_index if variable_thickness else None,
    )
    has_dm = mat_spec.has_membrane_viscosity
    add_viscosity = make_membrane_viscosity(prec, mat_spec) if has_dm else None
    local_frame, shape_derivs_and_area, init_shell4_geom, shell4_reassemble_active_mass = (
        make_quad_geometry(prec, 9.0, oriented)
    )

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def shell4_internal_forces(
        conn: wp.array2d(dtype=wp.int32),
        elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=vec3_t),
        v: wp.array(dtype=wp.vec3d),
        omega: wp.array(dtype=vec3_t),
        f: wp.array(dtype=vec3_t),
        moment: wp.array(dtype=vec3_t),
        elem_mat_idx: wp.array(dtype=wp.int32),
        elem_prop_idx: wp.array(dtype=wp.int32),
        mat_params_arr: wp.array(dtype=MatParams),
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
        fail_params_arr: wp.array(dtype=FailParams),
        prop_params_arr: wp.array(dtype=PropParams),
        area0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32),
        stress: wp.array(dtype=mat33_t),
        state: wp.array2d(dtype=f_t),
        fail_state: wp.array2d(dtype=f_t),
        hg_state: wp.array2d(dtype=f_t),
        max_ipts: wp.int32,
        dt_old: f_t,
        cfl: f_t,
        dt_min_buf: wp.array(dtype=f_t),
        energy_buf: wp.array(dtype=wp.float64),
        status_buf: wp.array(dtype=wp.int32),
        orientation: wp.array(dtype=vec3_t),
        viscous: wp.array(dtype=vec3_t),
    ):
        e = wp.tid()
        if active[e] == 0:
            return

        n0, n1, n2, n3 = conn[e, 0], conn[e, 1], conn[e, 2], conn[e, 3]
        x0, x1, x2, x3 = x[n0], x[n1], x[n2], x[n3]
        # Remove translation before rounding the midpoint, strain and hourglass rates.
        origin = v[n0]
        v0 = vec3_t()
        v1, v2, v3 = vec3_t(v[n1] - origin), vec3_t(v[n2] - origin), vec3_t(v[n3] - origin)
        w0, w1, w2, w3 = omega[n0], omega[n1], omega[n2], omega[n3]

        mat_p = mat_params_arr[elem_mat_idx[e]]
        fail_p = fail_params_arr[elem_mat_idx[e]]
        prop_p = prop_params_arr[elem_prop_idx[e]]
        a0 = f_t(area0[e])
        if wp.static(variable_thickness):
            # OpenCourant engine/source/elements/shell/coque/ccoef3.F:71–87.
            # Use the committed thickness for the entire step. Mass stays referential.
            thk = prop_p.thickness * (f_t(1.0) + state[e * max_ipts, thickness_index])
        else:
            thk = prop_p.thickness
        n_ipts = prop_p.n_ipts

        # 1. Convected local frame & geometry at current x (for force scatter, HG, and dt)
        e1, e2, e3, ok_f = local_frame(x0, x1, x2, x3)
        if ok_f == 0:
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        area, px1, py1, px2, py2, xl1, yl1, xl2, yl2, xl3, yl3 = shape_derivs_and_area(
            x0, x1, x2, x3, e1, e2
        )
        if not (wp.isfinite(area) and area > prop_p.vol_min_ratio * a0):
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        inv_a = f_t(1.0) / area
        b0x, b0y = px1 * inv_a, py1 * inv_a
        b1x, b1y = px2 * inv_a, py2 * inv_a
        b2x, b2y = -b0x, -b0y
        b3x, b3y = -b1x, -b1y

        # 2. Midpoint frame for objective strain rates (v, omega live at t - dt_old/2)
        if dt_old > f_t(0.0):
            half_dt = f_t(0.5) * dt_old
            x0m, x1m = x0 - half_dt * v0, x1 - half_dt * v1
            x2m, x3m = x2 - half_dt * v2, x3 - half_dt * v3
            e1m, e2m, e3m, ok_m = local_frame(x0m, x1m, x2m, x3m)
            if ok_m == 0:
                wp.atomic_max(status_buf, 0, 1)
                wp.atomic_min(status_buf, 1, elem_ids[e])
                return
            am, px1m, py1m, px2m, py2m, _xl1m, _yl1m, _xl2m, _yl2m, _xl3m, _yl3m = shape_derivs_and_area(
                x0m, x1m, x2m, x3m, e1m, e2m
            )
            if not (wp.isfinite(am) and am > prop_p.vol_min_ratio * a0):
                wp.atomic_max(status_buf, 0, 1)
                wp.atomic_min(status_buf, 1, elem_ids[e])
                return
            inv_am = f_t(1.0) / am
            b0xm, b0ym = px1m * inv_am, py1m * inv_am
            b1xm, b1ym = px2m * inv_am, py2m * inv_am
            b2xm, b2ym = -b0xm, -b0ym
            b3xm, b3ym = -b1xm, -b1ym
        else:
            e1m, e2m, e3m = e1, e2, e3
            b0xm, b0ym, b1xm, b1ym = b0x, b0y, b1x, b1y
            b2xm, b2ym, b3xm, b3ym = b2x, b2y, b3x, b3y

        # Local translational & rotational velocities (midpoint frame for strain, current for HG)
        vxm0, vym0, vzm0 = wp.dot(e1m, v0), wp.dot(e2m, v0), wp.dot(e3m, v0)
        vxm1, vym1, vzm1 = wp.dot(e1m, v1), wp.dot(e2m, v1), wp.dot(e3m, v1)
        vxm2, vym2, vzm2 = wp.dot(e1m, v2), wp.dot(e2m, v2), wp.dot(e3m, v2)
        vxm3, vym3, vzm3 = wp.dot(e1m, v3), wp.dot(e2m, v3), wp.dot(e3m, v3)
        rxm0, rym0 = wp.dot(e1m, w0), wp.dot(e2m, w0)
        rxm1, rym1 = wp.dot(e1m, w1), wp.dot(e2m, w1)
        rxm2, rym2 = wp.dot(e1m, w2), wp.dot(e2m, w2)
        rxm3, rym3 = wp.dot(e1m, w3), wp.dot(e2m, w3)

        # 3. Membrane, curvature, and transverse shear strain rates (CDEFO3 + CCURV3)
        d_exx = b0xm * vxm0 + b1xm * vxm1 + b2xm * vxm2 + b3xm * vxm3
        d_eyy = b0ym * vym0 + b1ym * vym1 + b2ym * vym2 + b3ym * vym3
        d_gxy = (
            b0ym * vxm0 + b1ym * vxm1 + b2ym * vxm2 + b3ym * vxm3
            + b0xm * vym0 + b1xm * vym1 + b2xm * vym2 + b3xm * vym3
        )
        d_kxx = b0xm * rym0 + b1xm * rym1 + b2xm * rym2 + b3xm * rym3
        d_kyy = -(b0ym * rxm0 + b1ym * rxm1 + b2ym * rxm2 + b3ym * rxm3)
        d_kxy = (
            b0ym * rym0 + b1ym * rym1 + b2ym * rym2 + b3ym * rym3
            - (b0xm * rxm0 + b1xm * rxm1 + b2xm * rxm2 + b3xm * rxm3)
        )
        rx_av = f_t(0.25) * (rxm0 + rxm1 + rxm2 + rxm3)
        ry_av = f_t(0.25) * (rym0 + rym1 + rym2 + rym3)
        d_gxz = (b0xm * vzm0 + b1xm * vzm1 + b2xm * vzm2 + b3xm * vzm3) + ry_av
        d_gyz = (b0ym * vzm0 + b1ym * vzm1 + b2ym * vzm2 + b3ym * vzm3) - rx_av

        rate = Result(d_exx, d_eyy, d_gxy, d_kxx, d_kyy, d_kxy, d_gxz, d_gyz)
        axis = vec3_t()
        if wp.static(oriented):
            # BT's bisector basis convects with the shell. Do not re-project
            # the global reference direction as the element rotates.
            axis = orientation[e]
        res, dE_int, _factor, ok = integrate(
            e, elem_ids, rate, area, dt_old, max_ipts, prop_p, mat_p, fail_p,
            aux_f, aux_i, active, stress, state, fail_state, hg_state, status_buf,
            wp.identity(n=3, dtype=f_t), wp.identity(n=3, dtype=f_t), axis,
        )
        if ok == 2:
            add_deletion_work(dE_int, energy_buf, status_buf, elem_ids[e])
            if wp.static(has_dm):
                viscous[e] = vec3_t()
        if ok != 1:
            return
        wave = vec3_t()
        if wp.static(wave_state is not None):
            c_sound, density = wave_state(mat_p, state, e * max_ipts)
            wave = vec3_t(c_sound, density, thk)
        else:
            c_sound = call_sound_speed(mat_p, state, e * max_ipts)
        if wp.static(has_dm):
            res, visc_work = add_viscosity(
                e, viscous, rate, res, area, dt_old, mat_p, prop_p,
                wp.identity(n=3, dtype=f_t), wp.identity(n=3, dtype=f_t), wave,
            )
            dE_int += visc_work
        n_xx, n_yy, n_xy = res[0], res[1], res[2]
        m_xx, m_yy, m_xy = res[3], res[4], res[5]
        q_xz, q_yz = res[6], res[7]

        # 5. Internal nodal forces and moments in local frame (CFINT3)
        fx0 = -area * (n_xx * b0x + n_xy * b0y)
        fy0 = -area * (n_yy * b0y + n_xy * b0x)
        fz0 = -area * (q_xz * b0x + q_yz * b0y)
        fx1 = -area * (n_xx * b1x + n_xy * b1y)
        fy1 = -area * (n_yy * b1y + n_xy * b1x)
        fz1 = -area * (q_xz * b1x + q_yz * b1y)
        fx2 = -area * (n_xx * b2x + n_xy * b2y)
        fy2 = -area * (n_yy * b2y + n_xy * b2x)
        fz2 = -area * (q_xz * b2x + q_yz * b2y)
        fx3 = -area * (n_xx * b3x + n_xy * b3y)
        fy3 = -area * (n_yy * b3y + n_xy * b3x)
        fz3 = -area * (q_xz * b3x + q_yz * b3y)

        q4_x = f_t(0.25) * area * q_xz
        q4_y = f_t(0.25) * area * q_yz
        mx0 = area * (m_yy * b0y + m_xy * b0x) + q4_y
        my0 = -area * (m_xx * b0x + m_xy * b0y) - q4_x
        mx1 = area * (m_yy * b1y + m_xy * b1x) + q4_y
        my1 = -area * (m_xx * b1x + m_xy * b1y) - q4_x
        mx2 = area * (m_yy * b2y + m_xy * b2x) + q4_y
        my2 = -area * (m_xx * b2x + m_xy * b2y) - q4_x
        mx3 = area * (m_yy * b3y + m_xy * b3x) + q4_y
        my3 = -area * (m_xx * b3x + m_xy * b3y) - q4_x

        # 6. Orthogonal Belytschko-Tsay viscous + stiffness hourglass control
        rho_cur = mat_p.rho * (a0 / area)
        if wp.static(variable_thickness):
            rho_cur *= prop_p.thickness / thk
        g_eff = mat_g(mat_p, state, e * max_ipts)
        dE_hg = wp.float64(0.0)
        xh = -xl1 + xl2 - xl3
        yh = -yl1 + yl2 - yl3
        g0 = f_t(1.0) - b0x * xh - b0y * yh
        g1 = f_t(-1.0) - b1x * xh - b1y * yh
        g2 = f_t(1.0) - b2x * xh - b2y * yh
        g3 = f_t(-1.0) - b3x * xh - b3y * yh

        has_hg = prop_p.hm > f_t(0.0) or prop_p.hf > f_t(0.0) or prop_p.hr > f_t(0.0)
        if has_hg:
            vx0, vy0, vz0 = wp.dot(e1, v0), wp.dot(e2, v0), wp.dot(e3, v0)
            vx1, vy1, vz1 = wp.dot(e1, v1), wp.dot(e2, v1), wp.dot(e3, v1)
            vx2, vy2, vz2 = wp.dot(e1, v2), wp.dot(e2, v2), wp.dot(e3, v2)
            vx3, vy3, vz3 = wp.dot(e1, v3), wp.dot(e2, v3), wp.dot(e3, v3)
            rx0, ry0 = wp.dot(e1, w0), wp.dot(e2, w0)
            rx1, ry1 = wp.dot(e1, w1), wp.dot(e2, w1)
            rx2, ry2 = wp.dot(e1, w2), wp.dot(e2, w2)
            rx3, ry3 = wp.dot(e1, w3), wp.dot(e2, w3)
            sqrt_a = wp.sqrt(area)
            thk2 = thk * thk
            thk3 = thk2 * thk
            # Membrane (m), out-of-plane bending (b), and rotational (r) HG modes
            q_xm = g0 * vx0 + g1 * vx1 + g2 * vx2 + g3 * vx3
            q_ym = g0 * vy0 + g1 * vy1 + g2 * vy2 + g3 * vy3
            q_zb = g0 * vz0 + g1 * vz1 + g2 * vz2 + g3 * vz3
            q_xr = g0 * rx0 + g1 * rx1 + g2 * rx2 + g3 * rx3
            q_yr = g0 * ry0 + g1 * ry1 + g2 * ry2 + g3 * ry3

            km = prop_p.hm * (f_t(2.0) * g_eff * thk / f_t(12.0))
            cm = prop_p.hm * f_t(0.25) * rho_cur * c_sound * thk * sqrt_a
            kb = prop_p.hf * (f_t(2.0) * g_eff * thk3 / (f_t(12.0) * area))
            cb = prop_p.hf * f_t(0.25) * rho_cur * c_sound * thk2
            kr = prop_p.hr * (f_t(2.0) * g_eff * thk3 / f_t(12.0))
            # Match OpenCourant CHVIS3 t2a = thk^2 * area so cr * q_xr has exact [M L^2 / T] Moment units.
            cr = prop_p.hr * f_t(0.25) * f_t(0.072169) * rho_cur * c_sound * thk2 * area
            # A single midsurface point carries membrane modes only.
            if n_ipts == 1:
                kb, cb, kr, cr = f_t(0.0), f_t(0.0), f_t(0.0), f_t(0.0)

            s0_o, s1_o, s2_o, s3_o, s4_o = (
                hg_state[e, 0], hg_state[e, 1], hg_state[e, 2], hg_state[e, 3], hg_state[e, 4]
            )
            s0_n = s0_o + km * dt_old * q_xm
            s1_n = s1_o + km * dt_old * q_ym
            s2_n = s2_o + kb * dt_old * q_zb
            s3_n = s3_o + kr * dt_old * q_xr
            s4_n = s4_o + kr * dt_old * q_yr
            hg_state[e, 0] = s0_n
            hg_state[e, 1] = s1_n
            hg_state[e, 2] = s2_n
            hg_state[e, 3] = s3_n
            hg_state[e, 4] = s4_n

            qm_x = s0_n + cm * q_xm
            qm_y = s1_n + cm * q_ym
            qb_z = s2_n + cb * q_zb
            qr_x = s3_n + cr * q_xr
            qr_y = s4_n + cr * q_yr

            fx0 = fx0 - g0 * qm_x; fx1 = fx1 - g1 * qm_x; fx2 = fx2 - g2 * qm_x; fx3 = fx3 - g3 * qm_x
            fy0 = fy0 - g0 * qm_y; fy1 = fy1 - g1 * qm_y; fy2 = fy2 - g2 * qm_y; fy3 = fy3 - g3 * qm_y
            fz0 = fz0 - g0 * qb_z; fz1 = fz1 - g1 * qb_z; fz2 = fz2 - g2 * qb_z; fz3 = fz3 - g3 * qb_z
            mx0 = mx0 - g0 * qr_x; mx1 = mx1 - g1 * qr_x; mx2 = mx2 - g2 * qr_x; mx3 = mx3 - g3 * qr_x
            my0 = my0 - g0 * qr_y; my1 = my1 - g1 * qr_y; my2 = my2 - g2 * qr_y; my3 = my3 - g3 * qr_y

            if dt_old > f_t(0.0):
                dE_hg = wp.float64(dt_old) * (
                    wp.float64(f_t(0.5) * (s0_o + s0_n) + cm * q_xm) * wp.float64(q_xm)
                    + wp.float64(f_t(0.5) * (s1_o + s1_n) + cm * q_ym) * wp.float64(q_ym)
                    + wp.float64(f_t(0.5) * (s2_o + s2_n) + cb * q_zb) * wp.float64(q_zb)
                    + wp.float64(f_t(0.5) * (s3_o + s3_n) + cr * q_xr) * wp.float64(q_xr)
                    + wp.float64(f_t(0.5) * (s4_o + s4_n) + cr * q_yr) * wp.float64(q_yr)
                )

        # 7. Rotate forces and moments to global frame & scatter
        f0_g = fx0 * e1 + fy0 * e2 + fz0 * e3
        f1_g = fx1 * e1 + fy1 * e2 + fz1 * e3
        f2_g = fx2 * e1 + fy2 * e2 + fz2 * e3
        f3_g = fx3 * e1 + fy3 * e2 + fz3 * e3
        m0_g = mx0 * e1 + my0 * e2
        m1_g = mx1 * e1 + my1 * e2
        m2_g = mx2 * e1 + my2 * e2
        m3_g = mx3 * e1 + my3 * e2

        # 8. Courant stable time step (CDLEN3 / cdt3.F)
        al1 = wp.dot(x1 - x0, x1 - x0)
        al2 = wp.dot(x2 - x1, x2 - x1)
        al3 = wp.dot(x3 - x2, x3 - x2)
        al4 = wp.dot(x0 - x3, x0 - x3)
        d1_sq = wp.dot(x2 - x0, x2 - x0)
        d2_sq = wp.dot(x3 - x1, x3 - x1)
        diag_max = wp.sqrt(wp.max(d1_sq, d2_sq))
        l_min = wp.sqrt(wp.min(wp.min(al1, al2), wp.min(al3, al4)))
        if not (wp.isfinite(diag_max) and diag_max > f_t(0.0)):
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        l_dyn = area / diag_max
        l_char = wp.min(l_dyn, l_min)
        # 3D dilatational speed or the plane-stress law's stiffness bound.
        dt_e = cfl * l_char / c_sound
        if wp.static(has_dm):
            dt_e *= courant_damping(prop_p.dm)

        if not (
            wp.isfinite(dt_e) and dt_e > f_t(0.0) and wp.isfinite(dE_int)
            and wp.isfinite(f0_g) and wp.isfinite(f1_g) and wp.isfinite(f2_g) and wp.isfinite(f3_g)
            and wp.isfinite(m0_g) and wp.isfinite(m1_g) and wp.isfinite(m2_g) and wp.isfinite(m3_g)
        ):
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return

        wp.atomic_add(f, n0, f0_g)
        wp.atomic_add(f, n1, f1_g)
        wp.atomic_add(f, n2, f2_g)
        wp.atomic_add(f, n3, f3_g)
        wp.atomic_add(moment, n0, m0_g)
        wp.atomic_add(moment, n1, m1_g)
        wp.atomic_add(moment, n2, m2_g)
        wp.atomic_add(moment, n3, m3_g)
        if dt_old > f_t(0.0):
            wp.atomic_add(energy_buf, 0, dE_int)
            if has_hg:
                wp.atomic_add(energy_buf, 1, dE_hg)
        wp.atomic_min(dt_min_buf, 0, dt_e)

    return {
        "init_geom": init_shell4_geom,
        "reassemble_active_mass": shell4_reassemble_active_mass,
        "internal_forces": shell4_internal_forces,
        "mat_spec": mat_spec,
        "fail_spec": fail_spec,
        "prop_struct": PropParams,
    }
