# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - starter/source/elements/solid/solid8p/basis8.F
#   - starter/source/elements/solid/solid8p/smass3b.F
#   - engine/source/elements/solid/solide/sforc3.F
#   - engine/source/elements/solid/solide/sderi3.F
#   - engine/source/elements/solid/solide/sdefo3.F
#   - engine/source/elements/solid/solide/srota3.F
#   - engine/source/elements/solid/solide/sfint3.F
#   - engine/source/elements/solid/solide/shvis3.F
#   - engine/source/elements/solid/solide/s_hg5.F
#   - engine/source/elements/solid/solidez/szhour3.F (mode order and directional metric)
#   - engine/source/elements/solid/solide/sdlen3.F
#   - engine/source/elements/solid/solide/schkjab3.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure Warp kernels for 8-node uniform-strain hexahedra (ZERO host handler code)."""

import functools
from typing import Any, Dict, Optional

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.elements._heph import make_heph, make_modal_signs, _get_prop_struct
from miniexp.elements._kernel_common import make_material_dispatch
from miniexp.materials.failure import get_failure_spec
from miniexp.precision import Precision



@functools.lru_cache(maxsize=4)
def make_hex8_geometry(prec: Precision, heph: bool = False):
    f_t, vec3_t = (wp.float64, wp.vec3d) if heph else (prec.wp_float, prec.wp_vec3)
    Coefficients = wp.types.vector(length=27, dtype=wp.float64)

    @wp.func
    def positive_jacobian(x0: wp.vec3d, x1: wp.vec3d, x2: wp.vec3d, x3: wp.vec3d,
                          x4: wp.vec3d, x5: wp.vec3d, x6: wp.vec3d, x7: wp.vec3d):
        # On [0,1]^3 each Jacobian column is bilinear in the other two
        # coordinates. Its Bernstein controls are the four oriented edges.
        u = wp.matrix_from_rows(x1-x0, x2-x3, x5-x4, x6-x7)
        v = wp.matrix_from_rows(x3-x0, x2-x1, x7-x4, x6-x5)
        w = wp.matrix_from_rows(x4-x0, x5-x1, x7-x3, x6-x2)
        values = Coefficients()
        scales = Coefficients()
        # Multiplying the three bases adds the two indices per coordinate.
        # Binomial divisors are positive, so each of the 27 signs follows
        # from an unnormalized sum of at most eight mixed determinants.
        for q in range(64):
            i, j, k = q & 3, (q >> 2) & 3, q >> 4
            r, s, t = (j & 1)+(k & 1), (i & 1)+(k >> 1), (i >> 1)+(j >> 1)
            idx = r + 3*s + 9*t
            a, b, c = u[i], v[j], w[k]
            values[idx] += wp.dot(a, wp.cross(b, c))
            scales[idx] += wp.length(a)*wp.length(b)*wp.length(c)
        # Reject uncertain signs. 64 binary64 eps covers edge differences,
        # determinant products, summation and the Euclidean scale estimate.
        for i in range(27):
            if not (wp.isfinite(values[i]) and values[i] > wp.float64(1.4210854715202004e-14)*scales[i]):
                return False
        return True

    @wp.func
    def node_sign(a: wp.int32) -> vec3_t:
        s_xi = f_t(-1.0)
        if a == 1 or a == 2 or a == 5 or a == 6:
            s_xi = f_t(1.0)
        s_eta = f_t(-1.0)
        if a == 2 or a == 3 or a == 6 or a == 7:
            s_eta = f_t(1.0)
        s_zeta = f_t(-1.0)
        if a >= 4:
            s_zeta = f_t(1.0)
        return vec3_t(s_xi, s_eta, s_zeta)

    @wp.func
    def shape_deriv_at(a: wp.int32, xi: f_t, eta: f_t, zeta: f_t) -> vec3_t:
        s = node_sign(a)
        c = f_t(0.125)
        return vec3_t(
            c * s[0] * (f_t(1.0) + s[1] * eta) * (f_t(1.0) + s[2] * zeta),
            c * (f_t(1.0) + s[0] * xi) * s[1] * (f_t(1.0) + s[2] * zeta),
            c * (f_t(1.0) + s[0] * xi) * (f_t(1.0) + s[1] * eta) * s[2],
        )

    gamma_base = make_modal_signs(prec)

    @wp.func
    def compute_vol_and_b(
        x0: vec3_t, x1: vec3_t, x2: vec3_t, x3: vec3_t,
        x4: vec3_t, x5: vec3_t, x6: vec3_t, x7: vec3_t,
    ) -> tuple[f_t, f_t, vec3_t, vec3_t, vec3_t, vec3_t, vec3_t, vec3_t, vec3_t, vec3_t]:
        """Exact 2x2x2 Gauss volume-averaged uniform-strain gradients & min detJ.

        Uses element-centered coordinates to preserve float32 accuracy at large offsets.
        Returns (vol, min_detJ, B0..B7). Non-finite detJ sets min_detJ = -1.0.
        """
        xc = f_t(0.125) * (x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7)
        y0 = x0 - xc
        y1 = x1 - xc
        y2 = x2 - xc
        y3 = x3 - xc
        y4 = x4 - xc
        y5 = x5 - xc
        y6 = x6 - xc
        y7 = x7 - xc

        gp = f_t(0.5773502691896258)  # 1 / sqrt(3)
        vol = f_t(0.0)
        min_det = f_t(1.0e30)
        invalid = wp.int32(0)

        b0 = vec3_t(f_t(0.0))
        b1 = vec3_t(f_t(0.0))
        b2 = vec3_t(f_t(0.0))
        b3 = vec3_t(f_t(0.0))
        b4 = vec3_t(f_t(0.0))
        b5 = vec3_t(f_t(0.0))
        b6 = vec3_t(f_t(0.0))
        b7 = vec3_t(f_t(0.0))

        for g in range(8):
            xi = -gp if (g & 1) == 0 else gp
            eta = -gp if (g & 2) == 0 else gp
            zeta = -gp if (g & 4) == 0 else gp

            d0 = shape_deriv_at(0, xi, eta, zeta)
            d1 = shape_deriv_at(1, xi, eta, zeta)
            d2 = shape_deriv_at(2, xi, eta, zeta)
            d3 = shape_deriv_at(3, xi, eta, zeta)
            d4 = shape_deriv_at(4, xi, eta, zeta)
            d5 = shape_deriv_at(5, xi, eta, zeta)
            d6 = shape_deriv_at(6, xi, eta, zeta)
            d7 = shape_deriv_at(7, xi, eta, zeta)

            J = wp.outer(y0, d0) + wp.outer(y1, d1) + wp.outer(y2, d2) + wp.outer(y3, d3)
            J = J + wp.outer(y4, d4) + wp.outer(y5, d5) + wp.outer(y6, d6) + wp.outer(y7, d7)

            # Cofactor matrix cof(J) = det(J) * J^{-T} via cross products of J columns
            # (eliminates 3x3 matrix inversion and slashes CUDA compile/run time).
            c0 = vec3_t(J[0, 0], J[1, 0], J[2, 0])
            c1 = vec3_t(J[0, 1], J[1, 1], J[2, 1])
            c2 = vec3_t(J[0, 2], J[1, 2], J[2, 2])
            cof0 = wp.cross(c1, c2)
            cof1 = wp.cross(c2, c0)
            cof2 = wp.cross(c0, c1)
            detJ = wp.dot(c0, cof0)

            if detJ > f_t(0.0):
                if detJ < min_det:
                    min_det = detJ
                vol = vol + detJ

                b0 = b0 + d0[0] * cof0 + d0[1] * cof1 + d0[2] * cof2
                b1 = b1 + d1[0] * cof0 + d1[1] * cof1 + d1[2] * cof2
                b2 = b2 + d2[0] * cof0 + d2[1] * cof1 + d2[2] * cof2
                b3 = b3 + d3[0] * cof0 + d3[1] * cof1 + d3[2] * cof2
                b4 = b4 + d4[0] * cof0 + d4[1] * cof1 + d4[2] * cof2
                b5 = b5 + d5[0] * cof0 + d5[1] * cof1 + d5[2] * cof2
                b6 = b6 + d6[0] * cof0 + d6[1] * cof1 + d6[2] * cof2
                b7 = b7 + d7[0] * cof0 + d7[1] * cof1 + d7[2] * cof2
            else:
                # Catches zero, negative, and NaN determinants explicitly
                invalid = wp.int32(1)

        if wp.static(heph):
            if not positive_jacobian(x0, x1, x2, x3, x4, x5, x6, x7):
                invalid = wp.int32(1)
        if invalid != 0 or not (vol > f_t(0.0)):
            return f_t(0.0), f_t(-1.0), b0, b1, b2, b3, b4, b5, b6, b7

        inv_v = f_t(1.0) / vol
        return (
            vol, min_det,
            inv_v * b0, inv_v * b1, inv_v * b2, inv_v * b3,
            inv_v * b4, inv_v * b5, inv_v * b6, inv_v * b7,
        )

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def init_hex8_geom(
        conn: wp.array2d(dtype=wp.int32),
        elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=wp.vec3d),
        vol0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32),
        status_buf: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        x0, x1, x2, x3 = x[conn[e, 0]], x[conn[e, 1]], x[conn[e, 2]], x[conn[e, 3]]
        x4, x5, x6, x7 = x[conn[e, 4]], x[conn[e, 5]], x[conn[e, 6]], x[conn[e, 7]]
        v0, min_det, _b0, _b1, _b2, _b3, _b4, _b5, _b6, _b7 = compute_vol_and_b(
            vec3_t(x0), vec3_t(x1), vec3_t(x2), vec3_t(x3),
            vec3_t(x4), vec3_t(x5), vec3_t(x6), vec3_t(x7),
        )
        # Integrate the trilinear reference map in double before any
        # simulation-precision rounding. These coefficients are scaled by 8.
        # Only constant and pure quadratic terms of det(J) survive integration.
        u0, u1, u2, u3 = x1 - x0, x2 - x3, x5 - x4, x6 - x7
        w0, w1, w2, w3 = x4 - x0, x5 - x1, x6 - x2, x7 - x3
        u = u0 + u1 + u2 + u3
        v = (x3 - x0) + (x2 - x1) + (x7 - x4) + (x6 - x5)
        w = w0 + w1 + w2 + w3
        uv, uw, vw = u1 - u0 + u3 - u2, u2 - u0 + u3 - u1, w3 - w0 + w2 - w1
        quad = wp.dot(uw, wp.cross(vw, w)) + wp.dot(uv, wp.cross(v, vw)) + wp.dot(u, wp.cross(uv, uw))
        ref = (wp.dot(u, wp.cross(v, w)) + quad / wp.float64(3.0)) / wp.float64(64.0)
        vol0[e] = ref
        if not (ref > wp.float64(0.0) and v0 > f_t(0.0) and min_det > f_t(0.0)):
            active[e] = 0
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        active[e] = 1

    return compute_vol_and_b, gamma_base, init_hex8_geom, _hex8_mass_kernel()


@functools.lru_cache(maxsize=1)
def _hex8_mass_kernel():
    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def hex8_reassemble_active_mass(
        conn: wp.array2d(dtype=wp.int32),
        elem_mat_idx: wp.array(dtype=wp.int32),
        density: wp.array(dtype=wp.float64),
        vol0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32),
        mass: wp.array(dtype=wp.float64),
        node_elem_count: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        m_node = wp.float64(0.125) * density[elem_mat_idx[e]] * vol0[e]
        for a in range(8):
            wp.atomic_add(mass, conn[e, a], m_node)
            wp.atomic_add(node_elem_count, conn[e, a], 1)

    return hex8_reassemble_active_mass


@functools.lru_cache(maxsize=32)
def _build_hex8_kernels(
    law_type: str, failure_type: Optional[str], prec: Precision, heph: bool = False
) -> Dict[str, Any]:
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3
    mat33_t = prec.wp_mat33
    geo, geom_vec = (wp.float64, wp.vec3d) if heph else (f_t, vec3_t)

    mat_spec, call_mat_update, call_sound_speed = make_material_dispatch(law_type, prec)
    rot, rot_mat = (wp.float64, wp.mat33d) if mat_spec.double_hex8_rotation else (f_t, mat33_t)
    MatParams = mat_spec.param_struct
    mat_g = mat_spec.tangent_shear
    directional_hg = mat_spec.directional_hourglass
    if heph and (not mat_spec.supports_heph or failure_type is not None):
        raise ValueError('HEPH requires compatible elastic material without failure')
    fail_spec = get_failure_spec(failure_type, prec)
    FailParams = fail_spec.param_struct
    fail_check = fail_spec.check_failure
    n_state, n_fail = mat_spec.n_state, fail_spec.n_fail_state
    State = wp.types.vector(length=max(1, n_state), dtype=f_t)
    Damage = wp.types.vector(length=max(1, n_fail), dtype=f_t)
    ModeLengths = wp.types.vector(length=4, dtype=f_t)

    PropParams = _get_prop_struct(prec)
    compute_vol_and_b, gamma_base, init_hex8_geom, hex8_reassemble_active_mass = make_hex8_geometry(prec, heph)
    center, stabilize, stable_dt = make_heph(prec, gamma_base)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def hex8_internal_forces(
        conn: wp.array2d(dtype=wp.int32),
        elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=vec3_t),
        v: wp.array(dtype=vec3_t),
        f: wp.array(dtype=vec3_t),
        elem_mat_idx: wp.array(dtype=wp.int32),
        elem_prop_idx: wp.array(dtype=wp.int32),
        mat_params_arr: wp.array(dtype=MatParams),
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
        fail_params_arr: wp.array(dtype=FailParams),
        prop_params_arr: wp.array(dtype=PropParams),
        vol0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32),
        stress: wp.array(dtype=mat33_t),
        state: wp.array2d(dtype=f_t),
        fail_state: wp.array2d(dtype=f_t),
        hg_state: wp.array2d(dtype=f_t),
        dt_old: f_t,
        cfl: f_t,
        dt_min_buf: wp.array(dtype=f_t),
        energy_buf: wp.array(dtype=wp.float64),
        status_buf: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return

        n0 = conn[e, 0]
        n1 = conn[e, 1]
        n2 = conn[e, 2]
        n3 = conn[e, 3]
        n4 = conn[e, 4]
        n5 = conn[e, 5]
        n6 = conn[e, 6]
        n7 = conn[e, 7]

        x0 = x[n0]
        x1 = x[n1]
        x2 = x[n2]
        x3 = x[n3]
        x4 = x[n4]
        x5 = x[n5]
        x6 = x[n6]
        x7 = x[n7]

        v0_e = v[n0]
        v1_e = v[n1]
        v2_e = v[n2]
        v3_e = v[n3]
        v4_e = v[n4]
        v5_e = v[n5]
        v6_e = v[n6]
        v7_e = v[n7]

        mat_p = mat_params_arr[elem_mat_idx[e]]
        prop_p = prop_params_arr[elem_prop_idx[e]]
        V_ref = f_t(vol0[e])

        # 1. The initial midpoint coincides with the current configuration.
        # Later increments need only a valid midpoint until failure is resolved.
        half_dt = f_t(0.5) * dt_old
        # Relative motion makes a uniform translation an exact zero. HEPH
        # forms both the midpoint and L in double before rounding to the
        # material precision, avoiding false volumetric strain on slivers.
        origin = geom_vec(geo(0.0))
        if wp.static(heph):
            origin = geom_vec(v0_e)
        u0, u1, u2, u3 = geom_vec(v0_e)-origin, geom_vec(v1_e)-origin, geom_vec(v2_e)-origin, geom_vec(v3_e)-origin
        u4, u5, u6, u7 = geom_vec(v4_e)-origin, geom_vec(v5_e)-origin, geom_vec(v6_e)-origin, geom_vec(v7_e)-origin
        h = geo(half_dt)
        Vg, min_det, G0, G1, G2, G3, G4, G5, G6, G7 = compute_vol_and_b(
            geom_vec(x0)-h*u0, geom_vec(x1)-h*u1, geom_vec(x2)-h*u2, geom_vec(x3)-h*u3,
            geom_vec(x4)-h*u4, geom_vec(x5)-h*u5, geom_vec(x6)-h*u6, geom_vec(x7)-h*u7,
        )
        min_volume = f_t(0.0) if dt_old > f_t(0.0) else prop_p.vol_min_ratio * V_ref
        if not (min_det > geo(0.0) and Vg > geo(min_volume)):
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return

        # 2. Midpoint velocity gradient and objective Hughes-Winget rotation
        grad = wp.outer(u0, G0) + wp.outer(u1, G1)
        grad = grad + wp.outer(u2, G2) + wp.outer(u3, G3)
        grad = grad + wp.outer(u4, G4) + wp.outer(u5, G5)
        grad = grad + wp.outer(u6, G6) + wp.outer(u7, G7)
        L = mat33_t(grad)
        D = f_t(0.5) * (L + wp.transpose(L))
        Q = wp.identity(n=3, dtype=f_t)
        sig_rot = stress[e]
        if dt_old > f_t(0.0):
            velocity_gradient = rot_mat(L)
            W = rot(0.5) * (velocity_gradient - wp.transpose(velocity_gradient))
            eye = wp.identity(n=3, dtype=rot)
            half_Wdt = rot(half_dt) * W
            rotation = wp.inverse(eye - half_Wdt) * (eye + half_Wdt)
            # Rounding the transform before the tensor product can spuriously
            # scale prestress on every increment of a long rigid rotation.
            transported = rotation * rot_mat(sig_rot) * wp.transpose(rotation)
            sig_rot = mat33_t(rot(0.5) * (transported + wp.transpose(transported)))
            Q = mat33_t(rotation)
        trD = wp.trace(D)

        # 3. Constitutive stress update (specialized, branch-free)
        midx = elem_mat_idx[e]
        # Roll back local history if a surviving element fails the volume check.
        old_state = State()
        old_damage = Damage()
        for c in range(wp.static(n_state)):
            old_state[c] = state[e, c]
        for c in range(wp.static(n_fail)):
            old_damage[c] = fail_state[e, c]
        sig_new, d_ie_mat, mat_ok = call_mat_update(sig_rot, D, L, Q, dt_old, mat_p, state, e, aux_f, aux_i)
        if mat_ok == 0:
            if dt_old > f_t(0.0):
                for c in range(wp.static(n_state)):
                    state[e, c] = old_state[c]
                for c in range(wp.static(n_fail)):
                    fail_state[e, c] = old_damage[c]
            wp.atomic_max(status_buf, 0, 4)  # STATUS_MATERIAL_NONCONVERGENCE
            wp.atomic_min(status_buf, 3, elem_ids[e])
            return

        if not (wp.isfinite(sig_new) and wp.isfinite(d_ie_mat)):
            if dt_old > f_t(0.0):
                for c in range(wp.static(n_state)):
                    state[e, c] = old_state[c]
                for c in range(wp.static(n_fail)):
                    fail_state[e, c] = old_damage[c]
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return

        # 3b. Composable failure check & element deletion (specialized, branch-free)
        if dt_old > f_t(0.0):
            fail_p = fail_params_arr[midx]
            if fail_check(sig_new, state, fail_state, e, dt_old, fail_p) != 0:
                active[e] = 0
                stress[e] = mat33_t(f_t(0.0))
                for hc in range(12):
                    hg_state[e, hc] = f_t(0.0)
                wp.atomic_max(status_buf, 2, 1)
                return

            # Only surviving elements require current gradients for forces and dt.
            Vg, min_det, G0, G1, G2, G3, G4, G5, G6, G7 = compute_vol_and_b(
                geom_vec(x0), geom_vec(x1), geom_vec(x2), geom_vec(x3), geom_vec(x4), geom_vec(x5), geom_vec(x6), geom_vec(x7)
            )
            if not (min_det > geo(0.0) and Vg > geo(prop_p.vol_min_ratio * V_ref)):
                for c in range(wp.static(n_state)):
                    state[e, c] = old_state[c]
                for c in range(wp.static(n_fail)):
                    fail_state[e, c] = old_damage[c]
                wp.atomic_max(status_buf, 0, 1)
                wp.atomic_min(status_buf, 1, elem_ids[e])
                return

        # Integrated V and mean B are the work-conjugate material pair.
        # Use the SZDERI3 center projection only for SZHOUR3 stabilization.
        V = f_t(Vg)
        B0, B1, B2, B3 = vec3_t(G0), vec3_t(G1), vec3_t(G2), vec3_t(G3)
        B4, B5, B6, B7 = vec3_t(G4), vec3_t(G5), vec3_t(G6), vec3_t(G7)
        if wp.static(heph):
            Vc, C0, C1, C2, C3, C4, C5, C6, C7 = center(x0, x1, x2, x3, x4, x5, x6, x7)
            if not (Vc > prop_p.vol_min_ratio * V_ref):
                wp.atomic_max(status_buf, 0, 1)
                wp.atomic_min(status_buf, 1, elem_ids[e])
                return

        # stress[e] committed after finiteness checks below

        # 4. Bulk viscosity in compression only (trD < 0)
        #    FB uses the inverse gradient norm. HEPH uses the current cubic
        #    length and a separate gradient-based stability cap on thin cells.
        sum_b2 = (
            wp.dot(B0, B0) + wp.dot(B1, B1) + wp.dot(B2, B2) + wp.dot(B3, B3)
            + wp.dot(B4, B4) + wp.dot(B5, B5) + wp.dot(B6, B6) + wp.dot(B7, B7)
        )
        inv_l = wp.sqrt(f_t(2.0) * sum_b2)
        h_bv = f_t(1.0) / inv_l
        rho_cur = mat_p.rho * (V_ref / V)
        c_sound = call_sound_speed(mat_p, state, e)
        h_char = wp.pow(V, f_t(1.0) / f_t(3.0))

        q_bv = f_t(0.0)
        if wp.static(heph):
            # OpenCourant engine/source/materials/mat_share/mqviscb.F:181-216
            # AD >= 0, pressure positive in compression. QX is a speed.
            shortening = h_char * wp.max(f_t(0.0), -trD)
            quadratic = prop_p.q1_quad * prop_p.q1_quad * shortening
            qx = prop_p.q2_lin * c_sound + quadratic
            q_bv = rho_cur * shortening * qx
            tangent = h_char * (qx + quadratic)
        elif trD < f_t(0.0):
            q_bv = rho_cur * h_bv * (
                prop_p.q1_quad * h_bv * trD * trD - prop_p.q2_lin * c_sound * trD
            )

        eye3 = wp.identity(n=3, dtype=f_t)
        sig_eff = sig_new - q_bv * eye3

        # 5. Internal nodal forces f_a = -V * (sig_eff @ B_a)
        neg_V = -V
        f0 = neg_V * (sig_eff * B0)
        f1 = neg_V * (sig_eff * B1)
        f2 = neg_V * (sig_eff * B2)
        f3 = neg_V * (sig_eff * B3)
        f4 = neg_V * (sig_eff * B4)
        f5 = neg_V * (sig_eff * B5)
        f6 = neg_V * (sig_eff * B6)
        f7 = neg_V * (sig_eff * B7)

        dE_int = wp.float64(V) * wp.float64(d_ie_mat)
        if dt_old > f_t(0.0) and q_bv > f_t(0.0):
            dE_int = dE_int - wp.float64(V) * wp.float64(q_bv) * wp.float64(trD) * wp.float64(dt_old)

        # 6. Flanagan-Belytschko combined viscous + corotated stiffness hourglass control
        dE_hg = wp.float64(0.0)
        sum_g2 = f_t(0.0)
        g_eff = mat_g(mat_p, state, e)
        c_visc = prop_p.hg_visc * rho_cur * c_sound * (h_char * h_char) * f_t(0.25)
        k_hg_trace = f_t(0.0)
        has_hg = prop_p.hg_visc > f_t(0.0) or prop_p.hg_stiff > f_t(0.0)
        if wp.static(heph):
            hg, work, bound, damping, distortion2, candidate = stabilize(
                e, conn, x, v, hg_state, dt_old, g_eff, mat_p.nu, rho_cur, c_sound, h_char,
                C0, C1, C2, C3,
            )
            if not (bound > f_t(0.0) and wp.isfinite(candidate)):
                wp.atomic_max(status_buf, 0, 1)
                wp.atomic_min(status_buf, 1, elem_ids[e])
                return
            dE_int = dE_int + work
            f0, f1, f2, f3 = f0 + hg[0], f1 + hg[1], f2 + hg[2], f3 + hg[3]
            f4, f5, f6, f7 = f4 + hg[4], f5 + hg[5], f6 + hg[6], f7 + hg[7]
        else:
            if has_hg:
                # D_i = grad(natural coordinate i)/2. For an affine brick the
                # reciprocal-basis identity V |D_j x D_k| = |edge_i| makes work
                # in the jk mode additive across subdivisions along i. This is
                # a scalar FB approximation to the directional metric in SZHOUR3,
                # not its coupled constitutive update. The xyz mode has no
                # complementary axis. Promote before squaring inverse areas.
                # Other responses retain the isotropic scale. Plastic HG control
                # in SZHOUR3 requires an additional yield-limiting formulation.
                if wp.static(directional_hg):
                    dx = wp.vec3d(f_t(0.5) * ((B1 - B0) + (B2 - B3) + (B5 - B4) + (B6 - B7)))
                    dy = wp.vec3d(f_t(0.5) * ((B2 - B1) + (B3 - B0) + (B6 - B5) + (B7 - B4)))
                    dz = wp.vec3d(f_t(0.5) * ((B4 - B0) + (B5 - B1) + (B6 - B2) + (B7 - B3)))
                    lengths = ModeLengths(
                        f_t(wp.float64(V) * wp.length(wp.cross(dy, dz))),
                        f_t(wp.float64(V) * wp.length(wp.cross(dz, dx))),
                        f_t(wp.float64(V) * wp.length(wp.cross(dx, dy))),
                        h_char,
                    )
                else:
                    k_stiff_dt = prop_p.hg_stiff * (g_eff * h_char / f_t(12.0)) * dt_old

                for alpha in range(4):
                    g0 = gamma_base(alpha, 0)
                    g1 = gamma_base(alpha, 1)
                    g2 = gamma_base(alpha, 2)
                    g3 = gamma_base(alpha, 3)
                    g4 = gamma_base(alpha, 4)
                    g5 = gamma_base(alpha, 5)
                    g6 = gamma_base(alpha, 6)
                    g7 = gamma_base(alpha, 7)

                    xg = (
                        g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3
                        + g4 * x4 + g5 * x5 + g6 * x6 + g7 * x7
                    )

                    gam0 = g0 - wp.dot(B0, xg)
                    gam1 = g1 - wp.dot(B1, xg)
                    gam2 = g2 - wp.dot(B2, xg)
                    gam3 = g3 - wp.dot(B3, xg)
                    gam4 = g4 - wp.dot(B4, xg)
                    gam5 = g5 - wp.dot(B5, xg)
                    gam6 = g6 - wp.dot(B6, xg)
                    gam7 = g7 - wp.dot(B7, xg)

                    g2_alpha = (
                        gam0 * gam0 + gam1 * gam1 + gam2 * gam2 + gam3 * gam3
                        + gam4 * gam4 + gam5 * gam5 + gam6 * gam6 + gam7 * gam7
                    )
                    sum_g2 = sum_g2 + g2_alpha
                    if wp.static(directional_hg):
                        k_hg_rate = prop_p.hg_stiff * (g_eff * lengths[alpha] / f_t(12.0))
                        k_stiff_dt = k_hg_rate * dt_old
                        k_hg_trace = k_hg_trace + k_hg_rate * g2_alpha

                    qd = (
                        gam0 * v0_e + gam1 * v1_e + gam2 * v2_e + gam3 * v3_e
                        + gam4 * v4_e + gam5 * v5_e + gam6 * v6_e + gam7 * v7_e
                    )

                    base = alpha * 3
                    qs_raw = vec3_t(hg_state[e, base], hg_state[e, base + 1], hg_state[e, base + 2])
                    # Corotate stored stiffness HG force for rigid-body covariance (H3 fix)
                    qs_rot = Q * qs_raw
                    qs_new = qs_rot + k_stiff_dt * qd
                    hg_state[e, base] = qs_new[0]
                    hg_state[e, base + 1] = qs_new[1]
                    hg_state[e, base + 2] = qs_new[2]

                    qv = c_visc * qd
                    q_tot = qs_new + qv

                    f0 = f0 - gam0 * q_tot
                    f1 = f1 - gam1 * q_tot
                    f2 = f2 - gam2 * q_tot
                    f3 = f3 - gam3 * q_tot
                    f4 = f4 - gam4 * q_tot
                    f5 = f5 - gam5 * q_tot
                    f6 = f6 - gam6 * q_tot
                    f7 = f7 - gam7 * q_tot

                    if dt_old > f_t(0.0):
                        qs_mid = wp.float64(0.5) * (wp.vec3d(qs_rot) + wp.vec3d(qs_new))
                        dE_hg = dE_hg + wp.dot(qs_mid + wp.vec3d(qv), wp.vec3d(qd)) * wp.float64(dt_old)

        # 7. Courant stable time step with bulk-viscosity & coupled damped HG bound (H1/H2 fix)
        if wp.static(heph):
            delta2 = (
                wp.dot(B0-C0, B0-C0) + wp.dot(B1-C1, B1-C1)
                + wp.dot(B2-C2, B2-C2) + wp.dot(B3-C3, B3-C3)
                + wp.dot(B4-C4, B4-C4) + wp.dot(B5-C5, B5-C5)
                + wp.dot(B6-C6, B6-C6) + wp.dot(B7-C7, B7-C7)
            )
            dt_e = stable_dt(C0, C1, C3, c_sound, g_eff, mat_p.rho, mat_p.rho * V_ref,
                             V, delta2, qx, tangent, bound, damping, distortion2, cfl)
        else:
            b_eff = prop_p.q2_lin
            if trD < f_t(0.0):
                b_eff = b_eff + f_t(2.0) * prop_p.q1_quad * h_bv * (-trD) / c_sound
            c_eff = c_sound * (wp.sqrt(f_t(1.0) + b_eff * b_eff) + b_eff)
            dt_e = cfl / (c_eff * inv_l)
            # Coupled damped central-difference HG stability using weighted Gram traces:
            #   omega^2 <= k_hg / m_node,  2*zeta*omega <= c_hg / m_node
            #   dt <= 2 / (sqrt(omega^2 + (c_hg/(2m))^2) + c_hg/(2m))
            if has_hg and sum_g2 > f_t(0.0):
                m_node = f_t(0.125) * mat_p.rho * V_ref
                # Trace bounds the largest eigenvalue even for nonorthogonal modes.
                c_hg_max = c_visc * sum_g2
                if wp.static(directional_hg):
                    # Acoustic and directional HG forces share nodal inertia.
                    # Add their spectral bounds before solving the damped root.
                    # Use the undamped speed here since b_eff enters only once.
                    two = wp.float64(2.0)
                    acoustic = two * wp.float64(c_sound) * wp.float64(inv_l)
                    omega2 = acoustic * acoustic + wp.float64(k_hg_trace) / wp.float64(m_node)
                    damp_half = (wp.float64(b_eff) * acoustic
                                 + wp.float64(c_hg_max) / (two * wp.float64(m_node)))
                    denom = wp.sqrt(omega2 + damp_half * damp_half) + damp_half
                    dt_e = f_t(wp.float64(cfl) * two / denom)
                else:
                    k_hg_max = prop_p.hg_stiff * (g_eff * h_char / f_t(12.0)) * sum_g2
                    damp_half = c_hg_max / (f_t(2.0) * m_node)
                    omega2 = k_hg_max / m_node
                    denom = wp.sqrt(omega2 + damp_half * damp_half) + damp_half
                    if denom > f_t(0.0):
                        dt_hg = cfl * f_t(2.0) / denom
                        if dt_hg < dt_e:
                            dt_e = dt_hg

        if not (
            wp.isfinite(dt_e) and dt_e > f_t(0.0) and wp.isfinite(q_bv) and wp.isfinite(dE_int)
            and wp.isfinite(f0) and wp.isfinite(f1) and wp.isfinite(f2) and wp.isfinite(f3)
            and wp.isfinite(f4) and wp.isfinite(f5) and wp.isfinite(f6) and wp.isfinite(f7)
        ):
            if dt_old > f_t(0.0):
                for c in range(wp.static(n_state)):
                    state[e, c] = old_state[c]
                for c in range(wp.static(n_fail)):
                    fail_state[e, c] = old_damage[c]
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return

        # 8. Assemble nodal forces, energy increments, and dt_min
        if wp.static(heph):
            for slot in range(12):
                hg_state[e, slot] = candidate[slot]
        stress[e] = sig_new
        wp.atomic_add(f, n0, f0)
        wp.atomic_add(f, n1, f1)
        wp.atomic_add(f, n2, f2)
        wp.atomic_add(f, n3, f3)
        wp.atomic_add(f, n4, f4)
        wp.atomic_add(f, n5, f5)
        wp.atomic_add(f, n6, f6)
        wp.atomic_add(f, n7, f7)

        if dt_old > f_t(0.0):
            wp.atomic_add(energy_buf, 0, dE_int)
            if wp.static(not heph):
                wp.atomic_add(energy_buf, 1, dE_hg)

        wp.atomic_min(dt_min_buf, 0, dt_e)

    return {
        "init_geom": init_hex8_geom,
        "reassemble_active_mass": hex8_reassemble_active_mass,
        "internal_forces": hex8_internal_forces,
        "mat_spec": mat_spec,
        "fail_spec": fail_spec,
        "prop_struct": PropParams,
    }

