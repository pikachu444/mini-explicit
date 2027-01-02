# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/elements/shell/coquez/czcoork3.F
#   - engine/source/elements/shell/coquez/czcorc.F
#   - engine/source/elements/shell/coquez/czdef.F
#   - engine/source/elements/shell/coquez/czfintce.F
#   - engine/source/elements/shell/coquez/czfintn.F
#   - engine/source/elements/shell/coquez/czproj.F
#   - engine/source/elements/shell/coquez/czcorp5.F
#   - starter/source/elements/shell/coque/cinmas.F
#   - starter/source/elements/shell/coque/set_elgroup_param.F
#   - engine/source/materials/mat_share/mulawc.F90
#   - engine/source/elements/sh3n/coquedk/cncoef3.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""QEPH shell. Physical stabilization contributes to IE, only viscosity to HG."""

import functools
from typing import Any, Dict, Optional

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.elements._kernel_common import make_material_dispatch
from miniexp.materials.failure import get_failure_spec
from miniexp.precision import Precision
from miniexp.elements._shell_common import _get_prop_struct
from miniexp.elements._shell_section import (
    add_deletion_work, courant_damping, make_membrane_viscosity, make_section,
)
from miniexp.elements._shell4_kernels import make_quad_geometry


@wp.kernel(enable_backward=False)
def _gather_corners(
    conn: wp.array2d(dtype=wp.int32), order: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32), corner_f: wp.array(dtype=wp.vec3f),
    corner_m: wp.array(dtype=wp.vec3f), f: wp.array(dtype=wp.vec3f), m: wp.array(dtype=wp.vec3f),
):
    # One writer per node. Traverse its corners in input order, summing
    # before narrowing so balanced loads survive large opposing reactions.
    i = wp.tid()
    first = order[i]
    node = conn[first // 4, first % 4]
    if i > 0:
        prev = order[i - 1]
        if conn[prev // 4, prev % 4] == node:
            return
    force = wp.vec3d(f[node])
    moment = wp.vec3d(m[node])
    for j in range(i, order.shape[0]):
        corner = order[j]
        e = corner // 4
        if conn[e, corner % 4] != node:
            break
        if active[e] != 0:
            force += wp.vec3d(corner_f[corner])
            moment += wp.vec3d(corner_m[corner])
    f[node] = wp.vec3f(force)
    m[node] = wp.vec3f(moment)


@functools.lru_cache(maxsize=32)
def _build_shell4_qeph_kernels(
    law_type: str, failure_type: Optional[str], prec: Precision, section_viscosity: bool = False,
    *, type1_integration: bool = False,
) -> Dict[str, Any]:
    gather = prec.wp_float == wp.float32
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3
    mat33_t = prec.wp_mat33

    mat_spec, call_mat_update, call_sound_speed = make_material_dispatch(law_type, prec)
    oriented = mat_spec.is_plane_stress
    poisson = mat_spec.qeph_poisson
    if oriented and poisson is None:
        # CNCOEFORT in cncoef3.F:600-652 routes isotropic elasticity to
        # CZFINTN1. Orthotropic elasticity requires a separate matrix path.
        raise ValueError(f"Ishell=24 QEPH lacks anisotropic stabilization for {law_type!r}")
    if mat_spec.needs_kinematics:
        raise ValueError(
            f"shell4 currently requires isotropic laws with needs_kinematics=False; "
            f"{law_type!r} is not yet supported on shell4"
        )
    MatParams = mat_spec.param_struct
    mat_g = mat_spec.tangent_shear
    has_flow = mat_spec.yield_stress is not None

    fail_spec = get_failure_spec(failure_type, prec)
    FailParams = fail_spec.param_struct
    PropParams = _get_prop_struct(prec, oriented)
    Result = wp.types.vector(length=8, dtype=f_t)
    integrate = make_section(
        mat_spec, call_mat_update, fail_spec, prec, 12, type1_integration=type1_integration,
    )
    add_viscosity = make_membrane_viscosity(prec, mat_spec) if section_viscosity else None
    local_frame, _shape, init_shell4_geom, shell4_reassemble_active_mass = (
        make_quad_geometry(prec, 12.0, oriented)
    )

    Nodes = wp.types.matrix(shape=(4, 3), dtype=f_t)
    DoubleNodes = wp.types.matrix(shape=(4, 3), dtype=wp.float64)
    Modes = wp.types.vector(length=6, dtype=f_t)
    Glass = wp.types.vector(length=12, dtype=f_t)
    Coeff = wp.types.vector(length=14, dtype=f_t)

    @wp.func
    def geometry(pos: Nodes) -> tuple[mat33_t, Nodes, f_t]:
        ex, ey, ez, valid = local_frame(pos[0], pos[1], pos[2], pos[3])
        frame = wp.matrix_from_rows(ex, ey, ez)
        center = f_t(0.25) * (pos[0] + pos[1] + pos[2] + pos[3])
        r = Nodes()
        for a in range(4):
            r[a] = frame * (pos[a] - center)
        area = f_t(0.5) * wp.cross(r[2] - r[0], r[3] - r[1])[2]
        return frame, r, area * f_t(valid)

    @wp.func
    def project(p: Nodes, u: Nodes, w: Nodes, weight: f_t) -> tuple[Nodes, Nodes]:
        # CZCORC / CZPROJ with p=r/s, s=sqrt(area). Inverting the dimensionless
        # matrix avoids a determinant proportional to area^3. CZCORP5:217-251
        # adds an unscaled normal projector to squared lengths. Here C/A + P
        # is unit invariant. Reciprocal rate/force weights preserve virtual work.
        # Accumulate the normal equations and remove the rigid component
        # in double. In nearly rigid motion both differences below cancel.
        eye = wp.identity(n=3, dtype=wp.float64)
        d = wp.mat33d()
        rhs = wp.vec3d()
        normals = DoubleNodes()
        scale = wp.float64(weight)
        for a in range(4):
            r = wp.vec3d(p[a])
            edge = wp.vec3d(p[(a + 1) % 4]) - r
            other = wp.vec3d(p[(a + 3) % 4]) - r
            n = wp.normalize(wp.cross(edge, other))
            normals[a] = n
            tangent = eye - wp.outer(n, n)
            d += wp.dot(r, r) * eye - wp.outer(r, r) + tangent
            rhs += wp.cross(r, wp.vec3d(u[a])) + scale * (tangent * wp.vec3d(w[a]))
        spin = wp.inverse(d) * rhs
        up, wp_t = Nodes(), Nodes()
        for a in range(4):
            up[a] = vec3_t(wp.vec3d(u[a]) - wp.cross(spin, wp.vec3d(p[a])))
            rot = wp.vec3d(w[a]) - spin / scale
            wp_t[a] = vec3_t(rot - wp.dot(rot, normals[a]) * normals[a])
        return up, wp_t

    @wp.func
    def coefficients(r: Nodes, area: f_t, a: wp.int32) -> Coeff:
        # CZCOORK3: half diagonals and edge midpoints in the centroid frame.
        d13 = f_t(0.5) * (r[0] - r[2])
        d24 = f_t(0.5) * (r[1] - r[3])
        m13 = f_t(0.5) * (r[0] + r[2])
        m23 = f_t(0.5) * (r[1] + r[2])
        m34 = f_t(0.5) * (r[2] + r[3])
        z = m13[2]
        inv = f_t(1.0) / area
        # Antisymmetric diagonal differences and symmetric alternating mode.
        i = f_t(1.0) if a == 0 else (f_t(-1.0) if a == 2 else f_t(0.0))
        j = f_t(1.0) if a == 1 else (f_t(-1.0) if a == 3 else f_t(0.0))
        p = wp.abs(i) - wp.abs(j)
        bx = inv * (i * d24[1] - j * d13[1])
        by = inv * (j * d13[0] - i * d24[0])
        # Warping modifies the constant curvature *after* forming the HG rates.
        warp = f_t(4.0) * z * inv * inv * (i * d13 - j * d24)
        h = f_t(0.25) * p - m13[0] * bx - m13[1] * by
        s5 = f_t(4.0) * ((i + j) * m23 - m13)
        s6 = f_t(4.0) * ((i - j) * m34 - m13)
        return Coeff(bx, by, warp[0], warp[1],
                     -p * m13[1] * bx, f_t(0.25) + p * m13[0] * bx,
                     -f_t(0.25) - p * m13[1] * by, p * m13[0] * by,
                     h, f_t(4.0) * p, s5[1], -s5[0], s6[1], -s6[0])

    @wp.func
    def rates(r: Nodes, area: f_t, u: Nodes, w: Nodes) -> tuple[Result, Modes]:
        strain, hg = Result(), Modes()
        z = f_t(0.5) * (r[0, 2] + r[2, 2])
        for a in range(4):
            b = coefficients(r, area, a)
            x, y, t = u[a, 0], u[a, 1], u[a, 2]
            rx, ry = w[a, 0], w[a, 1]
            strain += Result(
                b[0]*x, b[1]*y, b[1]*x + b[0]*y,
                b[0]*ry + b[2]*x, -b[1]*rx + b[3]*y,
                b[1]*ry - b[0]*rx + b[3]*x + b[2]*y,
                b[0]*t + b[4]*rx + b[5]*ry, b[1]*t + b[6]*rx + b[7]*ry,
            )
            hg += Modes(b[8]*x + z*b[0]*t, b[8]*y + z*b[1]*t, b[8]*ry, -b[8]*rx,
                        b[9]*t + b[10]*rx + b[11]*ry, b[9]*t + b[12]*rx + b[13]*ry)
        return strain, hg

    @wp.func
    def dual(r: Nodes, area: f_t, res: Result, q: Modes) -> tuple[Nodes, Nodes]:
        # B^T times section resultants (per length) and generalized forces
        # (already integrated over area). The solver subtracts both below.
        f_local, m_local = Nodes(), Nodes()
        z = f_t(0.5) * (r[0, 2] + r[2, 2])
        n = area * res
        for a in range(4):
            b = coefficients(r, area, a)
            f_local[a] = vec3_t(
                b[0]*n[0] + b[1]*n[2] + b[2]*n[3] + b[3]*n[5] + b[8]*q[0],
                b[1]*n[1] + b[0]*n[2] + b[3]*n[4] + b[2]*n[5] + b[8]*q[1],
                b[0]*n[6] + b[1]*n[7] + z*(b[0]*q[0] + b[1]*q[1]) + b[9]*(q[4] + q[5]),
            )
            m_local[a] = vec3_t(
                -b[1]*n[4] - b[0]*n[5] + b[4]*n[6] + b[6]*n[7]
                - b[8]*q[3] + b[10]*q[4] + b[12]*q[5],
                b[0]*n[3] + b[1]*n[5] + b[5]*n[6] + b[7]*n[7]
                + b[8]*q[2] + b[11]*q[4] + b[13]*q[5], f_t(0.0),
            )
        return f_local, m_local

    @wp.func
    def generalized(r: Nodes, prop: PropParams, s: Glass) -> Modes:
        # CZFINTN: C7=4/3, C6=t^2/12. VHG5,6 include a factor of four.
        a = f_t(0.5) * (r[2] + r[3])
        b = f_t(0.5) * (r[1] + r[2])
        t = prop.thickness
        bend = t * t / f_t(12.0) if prop.n_ipts > 1 else f_t(0.0)
        scale = f_t(4.0) * t / f_t(3.0)
        return scale * Modes(
            a[1]*s[0] + b[1]*s[6], a[0]*s[1] + b[0]*s[7],
            bend*(a[1]*s[2] + b[1]*s[8]), bend*(a[0]*s[3] + b[0]*s[9]),
            f_t(0.25)*(a[1]*s[4] + a[0]*s[5]), f_t(0.25)*(b[1]*s[10] + b[0]*s[11]),
        )

    @wp.func
    def equivalent2(x: f_t, y: f_t) -> f_t:
        return x*x + y*y - x*y

    @wp.func
    def hg_equivalent2(x: f_t, y: f_t, xk: f_t, yk: f_t) -> f_t:
        # Larger of the two equivalent stresses squared for eta +/- xi.
        return equivalent2(x, y) + equivalent2(xk, yk) + wp.abs(
            x*(f_t(2.0)*xk - yk) + y*(f_t(2.0)*yk - xk)
        )

    @wp.func
    def loading_factors(
        res: Result, fac: vec3_t, trial: Glass, t: f_t, modulus: f_t, q0: Modes, hg: Modes,
    ) -> tuple[f_t, f_t]:
        # CZFINTN1: when a fiber yields, use the live section tangents directly.
        # Otherwise test the combined section and *elastic trial* HG stresses.
        one, zero = f_t(1.0), f_t(0.0)
        ratio = zero
        if wp.abs(wp.min(fac[0], fac[1]) - one) < f_t(1.e-6):
            if wp.static(not has_flow):
                return one, one
            # CZFINTCE stores N/t and M/t². Normalize all stresses before
            # squaring, so the comparison needs no unit-dependent floor.
            scale = wp.max(modulus, fac[2])
            n = vec3_t(res[0], res[1], res[2]) / t / scale
            m = vec3_t(res[3], res[4], res[5]) / t / t / scale
            cn = f_t(0.85) / scale
            cm = cn * t / f_t(16.0)
            sxy = equivalent2(n[0], n[1]) + f_t(3.0)*n[2]*n[2] + hg_equivalent2(
                cn*trial[0], cn*trial[1], cn*trial[6], cn*trial[7])
            mxy = equivalent2(m[0], m[1]) + f_t(3.0)*m[2]*m[2] + hg_equivalent2(
                cm*trial[2], cm*trial[3], cm*trial[8], cm*trial[9])
            sy = fac[2] / scale
            if sxy + f_t(25.0)*mxy <= sy*sy:
                return one, one
            if sxy > zero:
                ratio = one if sxy >= sy*sy else sxy / (sy*sy)
        # ESX and EMX have the signs of the corresponding old modal powers.
        # Reduce only loading increments, independently for the two modes.
        # 1 - COEFH = 0.001. Avoid subtracting nearly equal float32
        # values in 1 - 0.999*ratio at full membrane saturation.
        residual = f_t(0.001)
        fm, fb = one, one
        if q0[0]*hg[0] + q0[1]*hg[1] >= zero:
            fm = wp.min((one - ratio) + residual*ratio, fac[0])
        if q0[2]*hg[2] + q0[3]*hg[3] >= zero:
            fb = wp.min(residual, fac[1])
        return fm, fb

    @wp.func
    def stabilize(
        r: Nodes, area: f_t, prop: PropParams, mat: MatParams, c: f_t, g: f_t, fac: vec3_t,
        res: Result, hg: Modes, dt: f_t, state: wp.array2d(dtype=f_t), e: wp.int32,
    ) -> tuple[Glass, Modes, wp.float64, wp.float64]:
        rho = mat.rho
        if wp.static(poisson is not None):
            nu = poisson(mat)
        else:
            lam2g = rho * c * c
            nu = wp.clamp((lam2g - f_t(2.0)*g) / (f_t(2.0)*(lam2g - g)), f_t(-0.999), f_t(0.499))
        a11 = f_t(2.0)*g / (f_t(1.0) - nu)
        a12 = nu * a11
        gs = g * prop.ashear if prop.n_ipts > 1 else f_t(0.0)
        old = Glass()
        for j in range(12):
            old[j] = state[e, j]
        q0 = generalized(r, prop, old)
        ds, visc = Glass(), Modes()
        t = prop.thickness
        # CZFINTN viscosity generalized to separate Hm, Hr, Hf weights.
        impedance = wp.sqrt(rho * area) / area
        cm = prop.hm * t
        cr = prop.hr * t*t*t / wp.sqrt(f_t(12.0)) if prop.n_ipts > 1 else f_t(0.0)
        cv = f_t(16.0) / f_t(3.0) * impedance
        # Signed elasticity, clipped viscous roots per OpenCourant
        # starter/source/materials/mat/mat001/hm_read_mat01.F and
        # starter/source/materials/mat/hm_read_mat.F90.
        cv11 = cv * wp.sqrt(wp.max(a11, f_t(0.0)))
        cv12 = cv * wp.sqrt(wp.max(a12, f_t(0.0)))
        cvs = prop.hf*t*impedance*wp.sqrt(wp.max(gs, f_t(0.0))) / (f_t(4.0)*wp.sqrt(f_t(12.0)))
        for i in range(2):
            m = f_t(0.5) * (r[2] + r[3 - 2*i])
            x, y = m[0], m[1]
            h, k = f_t(4.0)*y/area, f_t(4.0)*x/area
            base = 6*i
            ds[base] = a11*h*hg[0] - a12*k*hg[1]
            ds[base+1] = a11*k*hg[1] - a12*h*hg[0]
            if prop.n_ipts > 1:
                ds[base+2] = a11*h*hg[2] - a12*k*hg[3]
                ds[base+3] = a11*k*hg[3] - a12*h*hg[2]
            ds[base+4] = gs*h*hg[4+i] / f_t(64.0)
            ds[base+5] = gs*k*hg[4+i] / f_t(64.0)

            xx, yy, xy = cv11*y*y, cv11*x*x, -cv12*x*y
            visc[0] += cm * (xx*hg[0] + xy*hg[1])
            visc[1] += cm * (xy*hg[0] + yy*hg[1])
            visc[2] += cr * (xx*hg[2] + xy*hg[3])
            visc[3] += cr * (xy*hg[2] + yy*hg[3])
            visc[4+i] = cvs*(x*x+y*y)*hg[4+i]

        delta = dt * ds
        if wp.static(mat_spec.n_plastic_state > 0 and not mat_spec.qeph_elastic_stabilization):
            fm, fb = loading_factors(res, fac, old + delta, t, a11, q0, hg)
            for j in range(2):
                delta[6*j] *= fm
                delta[6*j+1] *= fm
                delta[6*j+2] *= fb
                delta[6*j+3] *= fb
        new = old + delta
        for j in range(12):
            state[e, j] = new[j]
        q1 = generalized(r, prop, new)
        ie, loss = wp.float64(0.0), wp.float64(0.0)
        for j in range(6):
            inc = wp.float64(hg[j]) * wp.float64(dt)
            ie += wp.float64(0.5) * (wp.float64(q0[j]) + wp.float64(q1[j])) * inc
            loss += wp.float64(visc[j]) * inc
        return new, visc, ie, loss

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def qeph_internal_forces(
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

        if wp.static(gather):
            # A rejected update must not gather stale forces from the prior step.
            for a in range(4):
                f[4 * e + a] = vec3_t()
                moment[4 * e + a] = vec3_t()
        prop = prop_params_arr[elem_prop_idx[e]]
        mat = mat_params_arr[elem_mat_idx[e]]
        fail = fail_params_arr[elem_mat_idx[e]]
        pos, vel, rot = Nodes(), Nodes(), Nodes()
        # Relative coordinates and velocities avoid cancellation under translation.
        origin = conn[e, 0]
        for a in range(4):
            node = conn[e, a]
            pos[a] = x[node] - x[origin]
            vel[a] = vec3_t(v[node] - v[origin])
            rot[a] = omega[node]
        frame, r, area = geometry(pos)
        mid, rm, am = geometry(pos - (f_t(0.5) * dt_old) * vel)
        limit = prop.vol_min_ratio * f_t(area0[e])
        if not (wp.isfinite(area) and wp.isfinite(am) and area > limit and am > limit):
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        sm = wp.sqrt(am)
        u, w = project(rm / sm, vel * wp.transpose(mid), rot * wp.transpose(mid), sm)
        rate, hg = rates(rm, am, u, w)
        axis = vec3_t()
        if wp.static(oriented):
            # Convect the original projected axis with the bisector frame.
            axis = orientation[e]
        res, work, fac, ok = integrate(
            e, elem_ids, rate, am, dt_old, max_ipts, prop, mat, fail,
            aux_f, aux_i, active, stress, state, fail_state, hg_state, status_buf,
            wp.identity(n=3, dtype=f_t), wp.identity(n=3, dtype=f_t), axis,
        )
        if ok == 2:
            add_deletion_work(work, energy_buf, status_buf, elem_ids[e])
            if wp.static(section_viscosity):
                viscous[e] = vec3_t()
        if ok != 1:
            return
        if wp.static(section_viscosity):
            res, visc_work = add_viscosity(
                e, viscous, rate, res, area, dt_old, mat, prop,
                wp.identity(n=3, dtype=f_t), wp.identity(n=3, dtype=f_t),
            )
            work += visc_work
        c = call_sound_speed(mat, state, e * max_ipts)
        g = mat_g(mat, state, e * max_ipts)
        glass, visc, physical, loss = stabilize(
            rm, am, prop, mat, c, g, fac, res, hg, dt_old, hg_state, e,
        )
        q = generalized(r, prop, glass) + visc
        fl, ml = dual(r, area, res, q)
        s = wp.sqrt(area)
        fp, mp = project(r / s, fl, ml, f_t(1.0) / s)
        diagonal = wp.max(wp.length(pos[2]), wp.length(pos[3] - pos[1]))
        length = area / diagonal
        for a in range(4):
            length = wp.min(length, wp.length(pos[a] - pos[(a+1) % 4]))
        dt_e = cfl * length / c
        # CNDT3 applies max(Dm,Dn) once, even without membrane history.
        # Imported Dn supplies all three stabilization coefficients.
        dn = wp.max(prop.hm, wp.max(prop.hf, prop.hr))
        dt_e *= courant_damping(wp.max(prop.dm, dn))
        if not (wp.isfinite(dt_e) and dt_e > f_t(0.0) and wp.isfinite(fp) and wp.isfinite(mp)
                and wp.isfinite(work + physical) and wp.isfinite(loss)):
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        for a in range(4):
            force = wp.transpose(frame) * (-fp[a])
            torque = wp.transpose(frame) * (-mp[a])
            if wp.static(gather):
                f[4 * e + a] = force
                moment[4 * e + a] = torque
            else:
                wp.atomic_add(f, conn[e, a], force)
                wp.atomic_add(moment, conn[e, a], torque)
        wp.atomic_add(energy_buf, 0, work + physical)
        wp.atomic_add(energy_buf, 1, loss)
        wp.atomic_min(dt_min_buf, 0, dt_e)

    return {
        "gather": _gather_corners if gather else None,
        "init_geom": init_shell4_geom,
        "reassemble_active_mass": shell4_reassemble_active_mass,
        "internal_forces": qeph_internal_forces,
        "mat_spec": mat_spec,
        "fail_spec": fail_spec,
        "prop_struct": PropParams,
    }
