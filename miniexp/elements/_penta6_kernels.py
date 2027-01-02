# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant starter/source/elements/thickshell/solide6c/s6mass3.F
# engine/source/elements/solid/solide6z/{s6zderi3,s6zrcoor3,s6zhourg3,s6zforc3}.F90
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""One-point wedge with physical stabilization in a convected frame."""

import functools
from typing import Any, Optional

import numpy as np
import warp as wp

from miniexp.elements._heph import _get_prop_struct, make_heph, make_modal_signs
from miniexp.elements._kernel_common import make_material_dispatch, stress_norm
from miniexp.materials.failure import get_failure_spec
from miniexp.precision import Precision, get_precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def _positive_wedge(a: Any, b: Any, c: Any, d: Any, u: Any, v: Any, w: Any, tol: Any):
    # J is affine across the triangle and quadratic along its height. Check
    # each vertex line including any interior minimum (twisted top face).
    lower = wp.cross(a, b)
    upper = wp.cross(c, d)
    linear = wp.cross(c - a, b) + wp.cross(a, d - b)
    quadratic = wp.cross(c - a, d - b)
    edges = wp.matrix_from_rows(u, v, w)
    for k in range(3):
        lo = wp.dot(lower, edges[k])
        hi = wp.dot(upper, edges[k])
        p = wp.dot(linear, edges[k])
        q = wp.dot(quadratic, edges[k])
        zero = lo - lo
        scale = wp.max(wp.max(lo, hi), wp.max(wp.abs(p), wp.abs(q)))
        if not (wp.isfinite(scale) and lo > tol*scale and hi > tol*scale):
            return False
        if p < zero and p + q + q > zero:
            # For an interior minimum insist on 4*lo*q > p^2. Scaling
            # prevents overflow and the error margin rejects double roots
            # whose rounded discriminant happens to have the safe sign.
            twice = (lo + lo) / scale
            linear_term = p / scale
            if not (twice * ((q + q) / scale) > linear_term*linear_term + tol):
                return False
    return True


@wp.func
def _measure(x: Any, tol: Any):
    a, b = x[1] - x[0], x[2] - x[0]
    c, d = x[4] - x[3], x[5] - x[3]
    u, v, w = x[3] - x[0], x[4] - x[1], x[5] - x[2]
    valid = _positive_wedge(a, b, c, d, u, v, w, tol)
    # S6ZDERI3 uses twice each in-plane vector and the mean axial edge.
    r, s, t = a + c, b + d, u + v + w
    # Unlike S6ZDERI3, integrate the quadratic in height exactly. Its
    # midpoint-rule remainder is (da x db).t / 72. Return 72 times V.
    da, db = c - a, d - b
    det = wp.dot(r, wp.cross(s, t))
    correction = wp.cross(da, db)
    return valid, r, s, t, da, db, correction, det + det + det + wp.dot(correction, t)


@wp.kernel(enable_backward=False)
def penta6_reassemble_active_mass(
    conn: wp.array2d(dtype=wp.int32), mat_idx: wp.array(dtype=wp.int32),
    density: wp.array(dtype=wp.float64), vol0: wp.array(dtype=wp.float64),
    active: wp.array(dtype=wp.int32), mass: wp.array(dtype=wp.float64),
    count: wp.array(dtype=wp.int32),
):
    e = wp.tid()
    if active[e] == 0:
        return
    share = density[mat_idx[e]] * vol0[e] / wp.float64(6.0)
    for i in range(6):
        wp.atomic_add(mass, conn[e, i], share)
        wp.atomic_add(count, conn[e, i], 1)


@functools.lru_cache(maxsize=2)
def make_penta6_geometry(prec: Precision):
    real, vec = prec.wp_float, prec.wp_vec3
    Rows = wp.types.matrix(shape=(6, 3), dtype=real)
    Reference = wp.types.matrix(shape=(6, 3), dtype=wp.float64)
    # Roundoff allowance for edge differences, cross products, triple
    # products and the normalized discriminant, in the evaluated precision.
    tol = wp.constant(real(32. * np.finfo(prec.np_float).eps))
    ref_tol = wp.constant(wp.float64(32. * np.finfo(np.float64).eps))

    @wp.func
    def geometry(x: Rows):
        ok, r, s, t, da, db, correction, det = _measure(x, tol)
        if not (ok and det > real(0.0) and wp.isfinite(det)):
            return real(0.0), Rows()
        # The volume derivative w.r.t. each nodal coordinate is the
        # integrated gradient. Use the same mean B for work and forces.
        u = real(3.0) * wp.cross(s, t)
        v = real(3.0) * wp.cross(t, r)
        w = real(3.0) * wp.cross(r, s)
        a = wp.cross(db, t)
        b = wp.cross(t, da)
        flux = wp.matrix_from_rows(-u-v-w+a+b-correction, u-w-a-correction, v-w-b-correction,
                                   -u-v+w-a-b+correction, u+w+a+correction, v+w+b+correction)
        return det / real(72.0), flux / det

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def init_penta6_geom(
        conn: wp.array2d(dtype=wp.int32), elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=wp.vec3d), vol0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32), status: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        coords = Rows()
        ref = Reference()
        for i in range(6):
            ref[i] = x[conn[e, i]]
            coords[i] = vec(x[conn[e, i]]) - vec(x[conn[e, 0]])
        valid, r, s, t, da, db, correction, det = _measure(ref, ref_tol)
        vol, b = geometry(coords)
        volume = det / wp.float64(72.0)
        if not (valid and wp.isfinite(volume) and volume > wp.float64(0.0)
                and vol > real(0.0) and wp.isfinite(b)):
            active[e] = 0
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, elem_ids[e])
            return
        vol0[e] = volume
        active[e] = 1

    return geometry, init_penta6_geom


@functools.lru_cache(maxsize=32)
def build_penta6_kernels(law_type: str, failure_type: Optional[str], prec: Precision) -> dict[str, Any]:
    spec, update, sound_speed = make_material_dispatch(law_type, prec)
    if not spec.supports_penta6 or failure_type is not None or spec.n_state:
        raise ValueError("penta6 requires compatible history-free elasticity without failure")
    fail_spec = get_failure_spec(failure_type, prec)
    MatParams, FailParams = spec.param_struct, fail_spec.param_struct
    PropParams = _get_prop_struct(prec)
    shear_modulus = spec.tangent_shear
    _, init = make_penta6_geometry(prec)
    geometry, _ = make_penta6_geometry(get_precision("float64"))
    center, stabilize, _ = make_heph(prec, make_modal_signs(prec), True)
    real, vec, mat = prec.wp_float, prec.wp_vec3, prec.wp_mat33
    Rows = wp.types.matrix(shape=(6, 3), dtype=wp.float64)

    @wp.func
    def reject(status: wp.array(dtype=wp.int32), eid: wp.int32):
        wp.atomic_max(status, 0, 1)
        wp.atomic_min(status, 1, eid)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def penta6_internal_forces(
        conn: wp.array2d(dtype=wp.int32), elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=vec), v: wp.array(dtype=vec), f: wp.array(dtype=vec),
        mat_idx: wp.array(dtype=wp.int32), prop_idx: wp.array(dtype=wp.int32),
        mats: wp.array(dtype=MatParams), aux_f: wp.array(dtype=real), aux_i: wp.array(dtype=wp.int32),
        fail_params: wp.array(dtype=FailParams), props: wp.array(dtype=PropParams),
        vol0: wp.array(dtype=wp.float64), active: wp.array(dtype=wp.int32),
        stress: wp.array(dtype=mat), state: wp.array2d(dtype=real), fail_state: wp.array2d(dtype=real),
        hg_state: wp.array2d(dtype=real), dt: real, cfl: real, dt_min: wp.array(dtype=real),
        energy: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        eid = elem_ids[e]
        material = mats[mat_idx[e]]
        prop = props[prop_idx[e]]
        ref = real(vol0[e])
        half = real(0.5) * dt
        eye = wp.identity(n=3, dtype=real)
        coords = Rows()
        midpoint = Rows()
        rates = Rows()
        # On slender wedges, opposite gradients nearly cancel. Promote
        # before differencing and before contraction to avoid activating
        # bulk viscosity in an isochoric affine shear.
        x0 = wp.vec3d(x[conn[e, 0]])
        v0 = wp.vec3d(v[conn[e, 0]])
        for i in range(1, 6):
            coords[i] = wp.vec3d(x[conn[e, i]]) - x0
            rates[i] = wp.vec3d(v[conn[e, i]]) - v0
            midpoint[i] = coords[i] - wp.float64(half) * rates[i]
        vol_mid, bm = geometry(midpoint)
        volume, b = geometry(coords)
        vol = real(volume)
        virt, g0, g1, g2, g3, g4, g5, g6, g7 = center(
            vec(coords[0]), vec(coords[1]), vec(coords[2]), vec(coords[2]),
            vec(coords[3]), vec(coords[4]), vec(coords[5]), vec(coords[5]))
        if not (ref > real(0.0) and vol_mid > wp.float64(0.0) and vol > prop.vol_min_ratio * ref
                and virt > real(0.0) and wp.isfinite(virt)):
            reject(status, eid)
            return
        gradient = wp.mat33d()
        for i in range(1, 6):
            gradient += wp.outer(rates[i], bm[i])
        grad = mat(gradient)
        strain = real(0.5) * (grad + wp.transpose(grad))
        spin = real(0.5) * half * (grad - wp.transpose(grad))
        rotation = wp.inverse(eye - spin) * (eye + spin)
        rotated = rotation * stress[e] * wp.transpose(rotation)
        old = real(0.5) * (rotated + wp.transpose(rotated))
        sigma, d_ie, ok = update(old, strain, grad, rotation, dt, material, state, e, aux_f, aux_i)
        if ok == 0:
            wp.atomic_max(status, 0, 4)
            wp.atomic_min(status, 3, eid)
            return
        norm2 = real(wp.ddot(b, b))
        # OpenCourant engine/source/materials/mat_share/mqviscb.F:181-216.
        # Bulk pressure uses the cube root of the integration volume and
        # the material sound speed, independently of the Courant bound.
        length = wp.pow(vol, real(1.0) / real(3.0))
        mass = material.rho * ref
        rho = mass / vol
        speed = sound_speed(material, state, e)
        shear = shear_modulus(material, state, e)
        modulus = wp.max(material.rho * speed * speed, real(2.0) * shear) + stress_norm(sigma)
        c = wp.sqrt(modulus / rho)
        rate = wp.min(real(wp.trace(gradient)), real(0.0))
        compression = -length * rate
        quadratic = prop.q1_quad * prop.q1_quad * compression
        viscosity = quadratic + prop.q2_lin * speed
        pressure = rho * compression * viscosity
        hg, work, bound, damping, distortion2, candidate = stabilize(
            e, conn, x, v, hg_state, dt, shear, material.nu, rho, speed,
            length, g0, g1, g2, g3)
        # The virtual brick's duplicated rows have squared norm gain 2.
        # Bound the projection by its undeformed norm plus the Frobenius
        # norm of the correction. Add affine and mode spectral bounds.
        gain = wp.sqrt(real(0.125)) + wp.sqrt(distortion2)
        modal = real(12.0)*gain*gain*bound/mass
        omega2 = real(6.0)*norm2*c*c + modal*shear/real(3.0)
        visc = real(3.0)*norm2*length*(viscosity + quadratic)
        visc += real(0.5)*modal*damping
        step = real(2.0)*cfl / (wp.sqrt(omega2 + visc*visc) + visc)
        effective = sigma - pressure * eye
        forces = wp.matrix_from_rows(hg[0], hg[1], hg[2]+hg[3], hg[4], hg[5], hg[6]+hg[7])
        for i in range(6):
            forces[i] = forces[i] - vec(volume * (wp.mat33d(effective) * b[i]))
        work += wp.float64(vol_mid) * (wp.float64(d_ie)
                - wp.float64(pressure) * wp.float64(rate) * wp.float64(dt))
        if not (bound > real(0.0) and wp.isfinite(work) and wp.isfinite(step) and step > real(0.0)
                and wp.isfinite(candidate) and wp.isfinite(forces) and wp.isfinite(sigma)
                and wp.isfinite(rho) and rho > real(0.0)):
            reject(status, eid)
            return
        for slot in range(12):
            hg_state[e, slot] = candidate[slot]
        stress[e] = sigma
        for i in range(6):
            wp.atomic_add(f, conn[e, i], forces[i])
        wp.atomic_add(energy, 0, work)
        wp.atomic_min(dt_min, 0, step)

    return {"init_geom": init, "reassemble_active_mass": penta6_reassemble_active_mass,
            "internal_forces": penta6_internal_forces, "mat_spec": spec,
            "fail_spec": fail_spec, "prop_struct": PropParams}
