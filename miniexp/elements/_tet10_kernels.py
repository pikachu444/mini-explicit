# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
# starter/source/elements/solid/solide10/s10mass3.F
# engine/source/elements/solid/solide10/s10forc3.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Straight reference tetrahedra, four moving isoparametric quadrature points."""

import functools
from typing import Any, Optional

import numpy as np
import warp as wp

from miniexp.elements._kernel_common import make_material_dispatch, stress_norm
from miniexp.elements._tet_kernel_common import _det_scale, _get_prop_struct
from miniexp.materials.failure import get_failure_spec
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=2)
def make_tet10_geometry(prec: Precision):
    # Keep the stored nodal precision, but form the parent Jacobian and
    # velocity gradient in double. Their terms cancel on slender cells.
    real, vec, mat = wp.float64, wp.vec3d, wp.mat33d
    stored = prec.wp_vec3
    Rows = wp.types.matrix(shape=(10, 3), dtype=real)
    Columns = wp.types.matrix(shape=(4, 3), dtype=real)
    det_tol = float(4 * np.finfo(prec.np_float).eps)
    ref_tol = float(4 * np.finfo(np.float64).eps)

    @wp.func
    def straight(x: wp.vec3d, y: wp.vec3d, middle: wp.vec3d):
        # Direct handler callers can bypass Model.validate(). Reject both
        # curved reference edges and loss of a midpoint on precision cast.
        dx = y - x
        delta = wp.abs((middle - x) - wp.float64(0.5) * dx)
        for k in range(3):
            tol = wp.float64(8.0) * wp.float64(ref_tol) * wp.max(wp.abs(x[k]), wp.abs(y[k]))
            if delta[k] > tol:
                return False
        edge = vec(stored(y)) - vec(stored(x))
        error = vec(stored(middle)) - vec(stored(x)) - real(0.5) * edge
        return (wp.max(wp.abs(edge)) > real(0.0)
                and wp.max(wp.abs(error)) <= wp.sqrt(real(det_tol)) * wp.max(wp.abs(edge)))

    @wp.func
    def natural_gradients(q: wp.int32):
        # N_i = L_i(2 L_i - 1), N_ij = 4 L_i L_j. Midpoints follow
        # S10MASS3 IPERM1/2 and VTK quadratic tetrahedron edge order.
        lo = real(1.0) - wp.sqrt(real(5.0)) / real(5.0)
        a, b, c, d = lo, lo, lo, lo
        hi = real(4.0) - real(3.0) * lo
        if q == 0:
            a = hi
        elif q == 1:
            b = hi
        elif q == 2:
            c = hi
        else:
            d = hi
        z = real(0.0)
        one = real(1.0)
        g = Rows()
        g[0] = vec(one - a, one - a, one - a)
        g[1] = vec(b - one, z, z)
        g[2] = vec(z, c - one, z)
        g[3] = vec(z, z, d - one)
        g[4] = vec(a - b, -b, -b)
        g[5] = vec(c, b, z)
        g[6] = vec(-c, a - c, -c)
        g[7] = vec(-d, -d, a - d)
        g[8] = vec(d, z, b)
        g[9] = vec(z, d, c)
        return g

    @wp.func
    def positive_domain(x: Rows):
        # J is affine in barycentric coordinates. At vertex i, column j
        # equals the straight edge x_j plus 4*(delta_ij - delta_i0), where
        # delta is the mid-edge offset. Row 0 of x is zero by construction.
        ab = real(4.0) * x[4] - real(2.0) * x[1]
        bc = real(4.0) * x[5] - real(2.0) * (x[1] + x[2])
        ca = real(4.0) * x[6] - real(2.0) * x[2]
        ad = real(4.0) * x[7] - real(2.0) * x[3]
        bd = real(4.0) * x[8] - real(2.0) * (x[1] + x[3])
        cd = real(4.0) * x[9] - real(2.0) * (x[2] + x[3])
        u, v, w = Columns(), Columns(), Columns()
        u[0] = x[1] + ab
        v[0] = x[2] + ca
        w[0] = x[3] + ad
        u[1] = x[1] - ab
        v[1] = x[2] + bc - ab
        w[1] = x[3] + bd - ab
        u[2] = x[1] + bc - ca
        v[2] = x[2] - ca
        w[2] = x[3] + cd - ca
        u[3] = x[1] + bd - ad
        v[3] = x[2] + cd - ad
        w[3] = x[3] - ad

        # By trilinearity each cubic Bernstein coefficient of det J is
        # the mean of six mixed determinants (including multiplicities).
        # Positivity of all 20 coefficients is sufficient, not necessary.
        # Reject uncertain signs too, using a scale before cancellation.
        for i in range(4):
            for j in range(i, 4):
                for k in range(j, 4):
                    value = (wp.dot(u[i], wp.cross(v[j], w[k]) + wp.cross(v[k], w[j]))
                             + wp.dot(u[j], wp.cross(v[k], w[i]) + wp.cross(v[i], w[k]))
                             + wp.dot(u[k], wp.cross(v[i], w[j]) + wp.cross(v[j], w[i])))
                    scale = (_det_scale(u[i], v[j], w[k]) + _det_scale(u[i], v[k], w[j])
                             + _det_scale(u[j], v[k], w[i]) + _det_scale(u[j], v[i], w[k])
                             + _det_scale(u[k], v[i], w[j]) + _det_scale(u[k], v[j], w[i]))
                    if not (wp.isfinite(value) and value > real(4.0) * real(det_tol) * scale):
                        return False
        return True

    @wp.func
    def jacobian(coords: Rows, g: Rows):
        jac = mat()
        for i in range(1, 10):
            jac += wp.outer(coords[i], g[i])
        t = wp.transpose(jac)
        det = wp.dot(t[0], wp.cross(t[1], t[2]))
        if not (wp.isfinite(det) and det > real(det_tol) * _det_scale(t[0], t[1], t[2])):
            return real(-1.0), mat()
        inv_t = wp.inverse(t)
        if not wp.isfinite(inv_t):
            return real(-1.0), mat()
        return det / real(24.0), inv_t

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def init_tet10_geom(
        conn: wp.array2d(dtype=wp.int32), elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=wp.vec3d), vol0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32), status: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        x0 = x[conn[e, 0]]
        x1, x2, x3 = x[conn[e, 1]], x[conn[e, 2]], x[conn[e, 3]]
        a, b, c = x1 - x0, x2 - x0, x3 - x0
        det = wp.dot(a, wp.cross(b, c))
        volume = det / wp.float64(6.0)
        valid = (wp.isfinite(volume) and volume > wp.float64(0.0)
                 and det > wp.float64(ref_tol) * _det_scale(a, b, c)
                 and straight(x0, x1, x[conn[e, 4]]) and straight(x1, x2, x[conn[e, 5]])
                 and straight(x2, x0, x[conn[e, 6]]) and straight(x0, x3, x[conn[e, 7]])
                 and straight(x1, x3, x[conn[e, 8]]) and straight(x2, x3, x[conn[e, 9]]))
        coords = Rows()
        for i in range(1, 10):
            coords[i] = vec(stored(x[conn[e, i]])) - vec(stored(x0))
        for q in range(4):
            w, inv = jacobian(coords, natural_gradients(q))
            if not (w > real(0.0)):
                valid = False
        if not valid or not positive_domain(coords):
            active[e] = 0
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, elem_ids[e])
            return
        active[e] = 1
        vol0[e] = volume

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def tet10_reassemble_active_mass(
        conn: wp.array2d(dtype=wp.int32), mat_idx: wp.array(dtype=wp.int32),
        density: wp.array(dtype=wp.float64), vol0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32), mass: wp.array(dtype=wp.float64),
        count: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        total = density[mat_idx[e]] * vol0[e]
        # S10MASS3 uses vertex:edge = 3:14 with default IMAS_DS=0.
        for i in range(10):
            fraction = wp.float64(0.03125) if i < 4 else wp.float64(7.0) / wp.float64(48.0)
            wp.atomic_add(mass, conn[e, i], total * fraction)
            wp.atomic_add(count, conn[e, i], 1)

    return natural_gradients, jacobian, positive_domain, init_tet10_geom, tet10_reassemble_active_mass


@functools.lru_cache(maxsize=32)
def build_tet10_kernels(law_type: str, failure_type: Optional[str], prec: Precision) -> dict[str, Any]:
    spec, update, sound_speed = make_material_dispatch(law_type, prec)
    if not spec.supports_tet10 or failure_type is not None or spec.n_state:
        raise ValueError("tet10 requires compatible history-free elasticity without failure")
    fail_spec = get_failure_spec(failure_type, prec)
    MatParams, FailParams = spec.param_struct, fail_spec.param_struct
    PropParams = _get_prop_struct(prec.name)
    shear_modulus = spec.tangent_shear
    natural_gradients, jacobian, positive_domain, init, mass = make_tet10_geometry(prec)
    real, vec, mat = prec.wp_float, prec.wp_vec3, prec.wp_mat33
    Rows = wp.types.matrix(shape=(10, 3), dtype=real)
    Geometry = wp.types.matrix(shape=(10, 3), dtype=wp.float64)
    History = wp.types.matrix(shape=(12, 3), dtype=real)

    @wp.func
    def reject(status: wp.array(dtype=wp.int32), eid: wp.int32):
        wp.atomic_max(status, 0, 1)
        wp.atomic_min(status, 1, eid)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def tet10_internal_forces(
        conn: wp.array2d(dtype=wp.int32), elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=vec), v: wp.array(dtype=wp.vec3d),
        f: wp.array(dtype=wp.vec3d), force_conn: wp.array2d(dtype=wp.int32),
        mat_idx: wp.array(dtype=wp.int32), prop_idx: wp.array(dtype=wp.int32),
        mats: wp.array(dtype=MatParams), aux_f: wp.array(dtype=real), aux_i: wp.array(dtype=wp.int32),
        fail_params: wp.array(dtype=FailParams), props: wp.array(dtype=PropParams),
        vol0: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
        stress: wp.array(dtype=mat), state: wp.array2d(dtype=real), fail_state: wp.array2d(dtype=real),
        dt: real, cfl: real, dt_min: wp.array(dtype=real),
        energy: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        eid = elem_ids[e]
        material = mats[mat_idx[e]]
        prop = props[prop_idx[e]]
        ref = real(vol0[e]) / real(4.0)
        half = real(0.5) * dt
        eye = wp.identity(n=3, dtype=real)
        coords = Geometry()
        midpoint = Geometry()
        rates = Geometry()
        v0 = v[conn[e, 0]]
        for i in range(1, 10):
            coords[i] = wp.vec3d(x[conn[e, i]]) - wp.vec3d(x[conn[e, 0]])
            rates[i] = v[conn[e, i]] - v0
            midpoint[i] = coords[i] - wp.float64(half) * rates[i]
        if not positive_domain(coords) or not positive_domain(midpoint):
            reject(status, eid)
            return

        # Keep all four stresses provisional until every Jacobian, force,
        # energy increment and timestep has passed its validity checks.
        history = History()
        forces = Rows()
        work = wp.float64(0.0)
        omega2 = real(0.0)
        damping = real(0.0)
        for q in range(4):
            g = natural_gradients(q)
            w_mid, mid_inv_t = jacobian(midpoint, g)
            weight, inv_t = jacobian(coords, g)
            w = real(weight)
            if not (ref > real(0.0) and w_mid > wp.float64(0.0) and w > prop.vol_min_ratio * ref):
                reject(status, eid)
                return
            grad64 = wp.mat33d()
            for i in range(1, 10):
                grad64 += wp.outer(rates[i], mid_inv_t * g[i])
            grad = mat(grad64)
            strain = real(0.5) * (grad + wp.transpose(grad))
            spin = real(0.5) * half * (grad - wp.transpose(grad))
            rotation = wp.inverse(eye - spin) * (eye + spin)
            ip = 4 * e + q
            rotated = rotation * stress[ip] * wp.transpose(rotation)
            old = real(0.5) * (rotated + wp.transpose(rotated))
            sigma, d_ie, ok = update(old, strain, grad, rotation, dt, material, state, ip, aux_f, aux_i)
            if ok == 0:
                wp.atomic_max(status, 0, 4)
                wp.atomic_min(status, 3, eid)
                return
            for j in range(3):
                history[3*q+j] = sigma[j]

            # The trace of the mass-scaled gradient Gram matrix bounds its
            # largest eigenvalue. Sum positive bounds over quadrature points
            # before applying the damped central-difference limit.
            b = Rows()
            weighted = real(0.0)
            for i in range(10):
                b[i] = vec(inv_t * g[i])
                sq = wp.dot(b[i], b[i])
                inv_mass = real(32.0) if i < 4 else real(48.0) / real(7.0)
                weighted += inv_mass * sq
            # S10DEFO3 passes the weighted point volume to MMAIN.
            # engine/source/materials/mat_share/mqviscb.F:178-216 and
            # engine/source/materials/mat/mat001/m1law.F:125 use reference
            # longitudinal speed for viscosity, distinct from the CFL bound.
            length = wp.pow(w, real(1.0) / real(3.0))
            rho = material.rho * (ref / w)
            speed = sound_speed(material, state, ip)
            shear = shear_modulus(material, state, ip)
            modulus = wp.max(material.rho * speed * speed, real(2.0) * shear)
            modulus += stress_norm(sigma)
            c = wp.sqrt(modulus / rho)
            rate = wp.min(wp.trace(strain), real(0.0))
            compression = -length * rate
            quadratic = prop.q1_quad * prop.q1_quad * compression
            viscosity = quadratic + prop.q2_lin * speed
            pressure = rho * compression * viscosity
            omega2 += real(0.25) * weighted * c * c
            damping += real(0.125) * weighted * length * (viscosity + quadratic)
            effective = sigma - pressure * eye
            for i in range(10):
                forces[i] = forces[i] - w * (effective * b[i])
            work += wp.float64(w_mid) * (wp.float64(d_ie)
                    - wp.float64(pressure) * wp.float64(rate) * wp.float64(dt))
            if not (wp.isfinite(sigma) and wp.isfinite(pressure) and rho > real(0.0)
                    and wp.isfinite(rho) and c > real(0.0) and wp.isfinite(length)):
                reject(status, eid)
                return
        step = real(2.0) * cfl / (wp.sqrt(omega2 + damping*damping) + damping)
        if not (wp.isfinite(work) and wp.isfinite(step) and step > real(0.0) and wp.isfinite(forces)):
            reject(status, eid)
            return
        for q in range(4):
            stress[4*e+q] = wp.matrix_from_rows(history[3*q], history[3*q+1], history[3*q+2])
        for i in range(10):
            wp.atomic_add(f, force_conn[e, i], wp.vec3d(forces[i]))
        wp.atomic_add(energy, 0, work)
        wp.atomic_min(dt_min, 0, step)

    return {"init_geom": init, "reassemble_active_mass": mass,
            "internal_forces": tet10_internal_forces, "mat_spec": spec,
            "fail_spec": fail_spec, "prop_struct": PropParams}
