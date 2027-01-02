# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/elements/sh3n/coque3n/c3deri3.F
#   - engine/source/elements/sh3n/coque3n/c3defo3.F
#   - engine/source/elements/sh3n/coque3n/c3evec3.F (C3EVEC3, C3SROTO3)
#   - engine/source/elements/sh3n/coque3n/c3curv3.F
#   - engine/source/elements/sh3n/coque3n/c3fint3.F
#   - starter/source/elements/sh3n/coque3n/c3inmas.F
#   - starter/source/materials/globmat.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Three-node C0 shells with projected transverse shear and no hourglass modes."""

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
def make_tri3_geometry(prec: Precision, oriented: bool):
    f_t, vec3_t, mat33_t = prec.wp_float, prec.wp_vec3, prec.wp_mat33
    PropParams = _get_prop_struct(prec, oriented)
    project = make_reference_projection(prec)

    @wp.func
    def geometry(a: vec3_t, b: vec3_t) -> tuple[mat33_t, f_t, vec3_t, vec3_t]:
        e1 = wp.normalize(a)
        e3 = wp.normalize(wp.cross(a, b))
        e2 = wp.cross(e3, e1)
        x2, x3, y3 = wp.length(a), wp.dot(e1, b), wp.dot(e2, b)
        area = f_t(0.5) * x2 * y3
        px = f_t(-0.5) * y3
        py1, py2 = f_t(0.5) * (x3 - x2), f_t(-0.5) * x3
        return (wp.matrix_from_rows(e1, e2, e3), area,
                vec3_t(px, -px, f_t(0.0)), vec3_t(py1, py2, -py1 - py2))

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def init_tri3_geom(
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
        area = f_t(0.5) * wp.length(wp.cross(x1 - x0, x2 - x0))
        area0[e] = wp.float64(area)
        # The cross product is zero also when any two vertices coincide.
        if not (wp.isfinite(area) and area > f_t(0.0)):
            active[e] = 0
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        if wp.static(oriented):
            frame, _area, _px, _py = geometry(x1 - x0, x2 - x0)
            axis = project(prop_params_arr[elem_prop_idx[e]].reference, frame[0], frame[1])
            if wp.dot(axis, axis) == f_t(0.0):
                active[e] = 0
                wp.atomic_max(status_buf, 0, 2)
                wp.atomic_min(status_buf, 1, elem_ids[e])
                return
            orientation[e] = axis

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def tri3_reassemble_active_mass(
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
        m_node = rho * a0 * thk / wp.float64(3.0)
        # Isotropic lumped rotational inertia (c3inmas.F:1113)
        i_node = m_node * (thk * thk / wp.float64(12.0) + wp.float64(2.0) * a0 / wp.float64(9.0))
        for a in range(3):
            nid = conn[e, a]
            wp.atomic_add(mass, nid, m_node)
            wp.atomic_add(rot_mass, nid, i_node)
            wp.atomic_add(node_elem_count, nid, 1)

    return geometry, init_tri3_geom, tri3_reassemble_active_mass


@functools.lru_cache(maxsize=32)
def _build_tri3_kernels(
    law_type: str, failure_type: Optional[str], ish3n: int, prec: Precision, section_viscosity: bool = False,
    *, type1_integration: bool = False,
) -> Dict[str, Any]:
    if ish3n not in (1, 2):
        raise ValueError(f"Unsupported Ish3n={ish3n}")
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3
    mat33_t = prec.wp_mat33

    mat_spec, call_mat_update, call_sound_speed = make_material_dispatch(law_type, prec)
    if mat_spec.needs_kinematics:
        raise ValueError(
            f"tri3 currently requires laws with needs_kinematics=False; "
            f"{law_type!r} is not yet supported on tri3"
        )
    MatParams = mat_spec.param_struct

    fail_spec = get_failure_spec(failure_type, prec)
    FailParams = fail_spec.param_struct
    oriented = mat_spec.is_plane_stress
    PropParams = _get_prop_struct(prec, oriented)
    geometry, init_tri3_geom, tri3_reassemble_active_mass = make_tri3_geometry(prec, oriented)
    Result = wp.types.vector(length=8, dtype=f_t)
    mat_g = mat_spec.tangent_shear
    integrate = make_section(
        mat_spec, call_mat_update, fail_spec, prec, 0, rotate_stress=True, type1_integration=type1_integration,
    )
    has_dm = mat_spec.has_membrane_viscosity or section_viscosity
    add_viscosity = make_membrane_viscosity(prec, mat_spec, rotate_stress=True) if has_dm else None

    @wp.func
    def rotation(c: f_t, s: f_t) -> mat33_t:
        u = wp.normalize(vec3_t(c, s, f_t(0.0)))
        return wp.matrix_from_cols(u, vec3_t(-u[1], u[0], f_t(0.0)),
                                   vec3_t(f_t(0.0), f_t(0.0), f_t(1.0)))

    @wp.func
    def polar(px0: vec3_t, py0: vec3_t, px1: vec3_t, py1: vec3_t) -> mat33_t:
        # In each C3EVEC3 edge frame the columns of X/2 are
        # (py[2],0), (-py[1],-px[0]). For F = X1 inv(X0), the proper
        # polar rotation is proportional to (tr F, F21-F12). The positive
        # determinant denominator cancels. The moving normals supply the
        # out-of-plane part of the rotation, including finite rigid tilt.
        return rotation(-py1[2] * px0[0] - px1[0] * py0[2],
                        py1[1] * py0[2] - py1[2] * py0[1])

    @wp.func
    def shear(px: vec3_t, py: vec3_t) -> tuple[vec3_t, vec3_t, vec3_t, vec3_t]:
        # c3curv3.F:80-95. Each column multiplies one nodal angular rate.
        # Keeping A in these weights makes their transpose the c3fint3 moments.
        p, u, v = px[0], py[0], py[1]
        a, b = f_t(2.0) * u + v, u + f_t(2.0) * v
        c = f_t(1.0) / f_t(3.0)
        sx = c * p * vec3_t(-p, p, f_t(0.0))
        sy = c * p * vec3_t(b + u + v, a + u + v, u + v)
        tx = -c * p * vec3_t(a, b, f_t(3.0) * (u + v))
        ty = c * vec3_t(u * b, -v * a, v * v - u * u)
        return sx, sy, tx, ty

    @wp.func
    def stability_limit(
        area: f_t, a0: f_t, prop: PropParams, cs2: f_t, cd: f_t,
        px: vec3_t, py: vec3_t, sx: vec3_t, sy: vec3_t, tx: vec3_t, ty: vec3_t,
    ) -> f_t:
        # Bound eigenvalues of M^(-1/2) K M^(-1/2) in units 3G/(rho A0).
        # H = A sum(grad N_i outer grad N_i) has det H = 3/4 for every
        # triangle. In its principal axes h1,h2, the membrane modes are
        # tr H and the eigenvalues of [[d h1, l sqrt(h1 h2)], [..., d h2]],
        # with d = E/((1-nu^2)G), l = d-2 from the plane-stress reduction.
        xx, yy, xy = wp.dot(px, px) / area, wp.dot(py, py) / area, wp.dot(px, py) / area
        d = f_t(4.0) * (f_t(1.0) - cs2 / (cd * cd))
        l = d - f_t(2.0)
        gap2 = (xx - yy) * (xx - yy) + f_t(4.0) * xy * xy
        normal = f_t(0.5) * (d * (xx + yy) + wp.sqrt(d * d * gap2 + f_t(3.0) * l * l))
        membrane = wp.max(xx + yy, normal)

        # With one central fiber the only nonzero block is membrane.
        # Otherwise the two shear rows couple w, rx and ry. Their weighted
        # 2x2 Gram matrix has the same nonzero spectrum as the shear block.
        # Bending is a scaled membrane operator on (ry,-rx). Weyl's bound
        # on their sum preserves the O(L/c) step for thin elements.
        t2 = prop.thickness * prop.thickness / f_t(12.0)
        j = t2 + f_t(2.0) * a0 / f_t(9.0)
        sxx = xx + (wp.dot(sx, sx) + wp.dot(sy, sy)) / (area * j)
        syy = yy + (wp.dot(tx, tx) + wp.dot(ty, ty)) / (area * j)
        sxy = xy + (wp.dot(sx, tx) + wp.dot(sy, ty)) / (area * j)
        sgap = wp.sqrt((sxx - syy) * (sxx - syy) + f_t(4.0) * sxy * sxy)
        transverse = prop.ashear * f_t(0.5) * (sxx + syy + sgap) + membrane * t2 / j
        largest = membrane if prop.n_ipts == 1 else wp.max(membrane, transverse)
        return f_t(2.0) * wp.sqrt(a0 / (f_t(3.0) * cs2 * largest))

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def tri3_internal_forces(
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

        i, j, k = conn[e, 0], conn[e, 1], conn[e, 2]
        prop = prop_params_arr[elem_prop_idx[e]]
        mat = mat_params_arr[elem_mat_idx[e]]
        fail = fail_params_arr[elem_mat_idx[e]]
        a, b = x[j] - x[i], x[k] - x[i]
        da, db = vec3_t(v[j] - v[i]), vec3_t(v[k] - v[i])
        half = f_t(0.5) * dt_old
        frame, area, px, py = geometry(a, b)
        mid, am, bx, by = geometry(a - half * da, b - half * db)
        _old, ao, ox, oy = geometry(a - dt_old * da, b - dt_old * db)
        limit = prop.vol_min_ratio * f_t(area0[e])
        if not (wp.isfinite(area) and wp.isfinite(am) and wp.isfinite(ao)
                and area > limit and am > limit and ao > limit):
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return

        dv1, dv2 = mid * da, mid * db
        inv = f_t(1.0) / am
        dx = (bx[1] * inv) * dv1
        dy = (by[1] * dv1 + by[2] * dv2) * inv
        r = wp.matrix_from_cols(mid * omega[i], mid * omega[j], mid * omega[k])
        sx, sy, tx, ty = shear(bx, by)
        rx, ry = r[0], r[1]
        gx = dx[2] + (wp.dot(sx, rx) + wp.dot(sy, ry)) * inv
        gy = dy[2] + (wp.dot(tx, rx) + wp.dot(ty, ry)) * inv
        kx = wp.dot(bx, ry) * inv
        ky = -wp.dot(by, rx) * inv
        kxy = (wp.dot(by, ry) - wp.dot(bx, rx)) * inv

        # C3SROTO3 changes stress components between frames. Here the
        # constitutive update lives at the midpoint, so transport both the
        # old stress and the newly integrated tensor. Applying c3defo3.F's
        # endpoint spin correction as well would count material spin twice.
        old_to_mid = polar(ox, oy, bx, by)
        mid_to_cur = polar(bx, by, px, py)
        if wp.static(ish3n == 2):
            # Ish3n=1 composes two half-step polar rotations. Ish3n=2
            # splits their angular defect symmetrically so their product
            # equals the full-step polar factor, even with noncoaxial strain.
            total = polar(ox, oy, px, py)
            pair = old_to_mid + wp.transpose(mid_to_cur) * total
            old_to_mid = rotation(pair[0, 0], pair[1, 0])
            mid_to_cur = total * wp.transpose(old_to_mid)

        rate = Result(dx[0], dy[1], dy[0] + dx[1], kx, ky, kxy, gx, gy)
        axis = vec3_t()
        if wp.static(oriented):
            # The edge basis need not turn with the material. Transport
            # its axis by the same incremental polar factors as the stress.
            axis = wp.normalize(old_to_mid * orientation[e])
        res, work, _fac, ok = integrate(
            e, elem_ids, rate, am, dt_old, max_ipts, prop, mat, fail,
            aux_f, aux_i, active, stress, state, fail_state, hg_state, status_buf,
            old_to_mid, mid_to_cur, axis,
        )
        if ok == 2:
            add_deletion_work(work, energy_buf, status_buf, elem_ids[e])
            if wp.static(has_dm):
                viscous[e] = vec3_t()
        if ok != 1:
            return
        if wp.static(has_dm):
            res, visc_work = add_viscosity(
                e, viscous, rate, res, area, dt_old, mat, prop,
                old_to_mid, mid_to_cur,
            )
            work += visc_work
        if wp.static(oriented):
            if dt_old > f_t(0.0):
                orientation[e] = wp.normalize(mid_to_cur * axis)

        length = f_t(2.0) * area / wp.max(wp.max(wp.length(a), wp.length(b)), wp.length(a - b))
        ux, uy, vx, vy = shear(px, py)
        cd = call_sound_speed(mat, state, e * max_ipts)
        cs2 = mat_g(mat, state, e * max_ipts) / mat.rho
        if wp.static(oriented):
            # Each ply satisfies D:C:D <= rho*cd^2*(D:D). The isotropic
            # envelope nu=0, G=rho*cd^2/2 dominates every rotated ply.
            # Its through-thickness integral has B=0 even for unsymmetric
            # layups because the same bound applies over the entire section.
            cs2 = f_t(0.5) * cd * cd
        stable = stability_limit(area, f_t(area0[e]), prop, cs2, cd, px, py, ux, uy, vx, vy)
        dt_e = cfl * wp.min(length / cd, stable)
        if wp.static(has_dm):
            dt_e *= courant_damping(prop.dm)
        nx, ny, nxy = res[0], res[1], res[2]
        # Negative transpose of the current-configuration strain operator.
        # The A-weighted derivatives cancel the 1/A in that operator.
        for node in range(3):
            p, q = px[node], py[node]
            force = vec3_t(p * nx + q * nxy, q * ny + p * nxy,
                           p * res[6] + q * res[7])
            torque = vec3_t(-q * res[4] - p * res[5] + ux[node] * res[6] + vx[node] * res[7],
                            p * res[3] + q * res[5] + uy[node] * res[6] + vy[node] * res[7],
                            f_t(0.0))
            if not (wp.isfinite(force) and wp.isfinite(torque) and wp.isfinite(work)
                    and wp.isfinite(dt_e) and dt_e > f_t(0.0)):
                wp.atomic_max(status_buf, 0, 1)
                wp.atomic_min(status_buf, 1, elem_ids[e])
                return
            wp.atomic_add(f, conn[e, node], wp.transpose(frame) * (-force))
            wp.atomic_add(moment, conn[e, node], wp.transpose(frame) * (-torque))
        wp.atomic_add(energy_buf, 0, work)
        wp.atomic_min(dt_min_buf, 0, dt_e)

    return {
        "init_geom": init_tri3_geom,
        "reassemble_active_mass": tri3_reassemble_active_mass,
        "internal_forces": tri3_internal_forces,
        "mat_spec": mat_spec,
        "fail_spec": fail_spec,
        "prop_struct": PropParams,
    }
