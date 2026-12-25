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
#   - engine/source/elements/solid/solide/sdlen3.F
#   - engine/source/elements/solid/solide/schkjab3.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""8-node hexahedral solid element (uniform-strain 1-point integration).

Formulation:
  - Standard Radioss /BRICK & VTK_HEXAHEDRON node ordering.
  - Element-centered relative coordinates (float32 translation robustness).
  - Exact 2x2x2 Gauss volume-averaged uniform-strain gradients B_a = (1/V) int dN_a/dx dV
    (guarantees exact distorted patch test equilibrium for arbitrary hex geometry)
    plus positivity/finiteness Jacobian checks across all 8 Gauss points.
  - Midpoint configuration x_mid = x - 0.5*dt_old*v for objective Hughes-Winget
    Jaumann rotation Q = (I - 0.5*dt_old*W)^{-1} (I + 0.5*dt_old*W).
  - Specialized material law @wp.func captured by kernel factory (zero branching).
  - Linear + quadratic bulk viscosity in compression only (tr(D) < 0), using
    consistent characteristic length h_bv = 1 / sqrt(2 * sum |B_a|^2).
  - Flanagan-Belytschko combined viscous + corotated stiffness hourglass control
    with coupled damped central-difference stability time-step bound.
"""

from dataclasses import dataclass
import functools
import math
from typing import Any, Dict, List, Optional

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False})

from miniexp.materials import get_material_spec
from miniexp.materials.failure import get_failure_spec
from miniexp.model import ElementBlock, SolidProperty, _validate_failure_state_cols
from miniexp.precision import Precision


def _make_prop_struct(prec: Precision) -> Any:
    f_t = prec.wp_float

    @wp.struct
    class Hex8PropParams:
        hg_visc: f_t
        hg_stiff: f_t
        q1_quad: f_t
        q2_lin: f_t
        vol_min_ratio: f_t

    return Hex8PropParams


_PROP_STRUCT_CACHE: Dict[str, Any] = {}


def _get_prop_struct(prec: Precision) -> Any:
    if prec.name not in _PROP_STRUCT_CACHE:
        _PROP_STRUCT_CACHE[prec.name] = _make_prop_struct(prec)
    return _PROP_STRUCT_CACHE[prec.name]


@functools.lru_cache(maxsize=32)
def _build_hex8_kernels(
    law_type: str, failure_type: Optional[str], prec: Precision
) -> Dict[str, Any]:
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3
    mat33_t = prec.wp_mat33

    mat_spec = get_material_spec(law_type, prec)
    MatParams = mat_spec.param_struct
    mat_update = mat_spec.update_stress
    mat_cs = mat_spec.sound_speed
    mat_g = mat_spec.tangent_shear
    needs_kin = mat_spec.needs_kinematics

    if needs_kin:
        @wp.func
        def call_mat_update(
            sig: mat33_t,
            D_in: mat33_t,
            L_in: mat33_t,
            Q_in: mat33_t,
            dt_in: f_t,
            mp: MatParams,
            st: wp.array2d(dtype=f_t),
            ip: wp.int32,
            af: wp.array(dtype=f_t),
            ai: wp.array(dtype=wp.int32),
        ) -> tuple[mat33_t, f_t, wp.int32]:
            return mat_update(sig, D_in, L_in, Q_in, dt_in, mp, st, ip, af, ai)
    else:
        @wp.func
        def call_mat_update(
            sig: mat33_t,
            D_in: mat33_t,
            L_in: mat33_t,
            Q_in: mat33_t,
            dt_in: f_t,
            mp: MatParams,
            st: wp.array2d(dtype=f_t),
            ip: wp.int32,
            af: wp.array(dtype=f_t),
            ai: wp.array(dtype=wp.int32),
        ) -> tuple[mat33_t, f_t, wp.int32]:
            return mat_update(sig, D_in, dt_in, mp, st, ip, af, ai)

    if mat_spec.needs_state_sound_speed:
        @wp.func
        def call_sound_speed(
            mp: MatParams,
            st: wp.array2d(dtype=f_t),
            ip: wp.int32,
        ) -> f_t:
            return mat_cs(mp, st, ip)
    else:
        @wp.func
        def call_sound_speed(
            mp: MatParams,
            st: wp.array2d(dtype=f_t),
            ip: wp.int32,
        ) -> f_t:
            return mat_cs(mp)

    fail_spec = get_failure_spec(failure_type, prec)
    FailParams = fail_spec.param_struct
    fail_check = fail_spec.check_failure
    n_state, n_fail = mat_spec.n_state, fail_spec.n_fail_state
    State = wp.types.vector(length=max(1, n_state), dtype=f_t)
    Damage = wp.types.vector(length=max(1, n_fail), dtype=f_t)

    PropParams = _get_prop_struct(prec)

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

    @wp.func
    def gamma_base(alpha: wp.int32, a: wp.int32) -> f_t:
        if alpha == 0:
            if a == 0 or a == 1 or a == 6 or a == 7:
                return f_t(1.0)
            return f_t(-1.0)
        elif alpha == 1:
            if a == 0 or a == 3 or a == 5 or a == 6:
                return f_t(1.0)
            return f_t(-1.0)
        elif alpha == 2:
            if (a % 2) == 0:
                return f_t(1.0)
            return f_t(-1.0)
        else:
            if a == 1 or a == 3 or a == 4 or a == 6:
                return f_t(1.0)
            return f_t(-1.0)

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

        if invalid != 0 or not (vol > f_t(0.0)):
            return f_t(0.0), f_t(-1.0), b0, b1, b2, b3, b4, b5, b6, b7

        inv_v = f_t(1.0) / vol
        return (
            vol, min_det,
            inv_v * b0, inv_v * b1, inv_v * b2, inv_v * b3,
            inv_v * b4, inv_v * b5, inv_v * b6, inv_v * b7,
        )

    @wp.kernel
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

    @wp.kernel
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

    @wp.kernel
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
        V, min_det, B0, B1, B2, B3, B4, B5, B6, B7 = compute_vol_and_b(
            x0 - half_dt * v0_e, x1 - half_dt * v1_e,
            x2 - half_dt * v2_e, x3 - half_dt * v3_e,
            x4 - half_dt * v4_e, x5 - half_dt * v5_e,
            x6 - half_dt * v6_e, x7 - half_dt * v7_e,
        )
        min_volume = f_t(0.0) if dt_old > f_t(0.0) else prop_p.vol_min_ratio * V_ref
        if not (min_det > f_t(0.0) and V > min_volume):
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return

        # 2. Midpoint velocity gradient and objective Hughes-Winget rotation
        L = wp.outer(v0_e, B0) + wp.outer(v1_e, B1)
        L = L + wp.outer(v2_e, B2) + wp.outer(v3_e, B3)
        L = L + wp.outer(v4_e, B4) + wp.outer(v5_e, B5)
        L = L + wp.outer(v6_e, B6) + wp.outer(v7_e, B7)
        D = f_t(0.5) * (L + wp.transpose(L))
        Q = wp.identity(n=3, dtype=f_t)
        sig_rot = stress[e]
        if dt_old > f_t(0.0):
            W = f_t(0.5) * (L - wp.transpose(L))
            eye = wp.identity(n=3, dtype=f_t)
            half_Wdt = half_dt * W
            Q = wp.inverse(eye - half_Wdt) * (eye + half_Wdt)
            sig_rot = Q * sig_rot * wp.transpose(Q)
            sig_rot = f_t(0.5) * (sig_rot + wp.transpose(sig_rot))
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
            wp.atomic_max(status_buf, 0, 4)  # STATUS_MATERIAL_NONCONVERGENCE
            wp.atomic_min(status_buf, 3, elem_ids[e])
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
            V, min_det, B0, B1, B2, B3, B4, B5, B6, B7 = compute_vol_and_b(
                x0, x1, x2, x3, x4, x5, x6, x7
            )
            if not (min_det > f_t(0.0) and V > prop_p.vol_min_ratio * V_ref):
                for c in range(wp.static(n_state)):
                    state[e, c] = old_state[c]
                for c in range(wp.static(n_fail)):
                    fail_state[e, c] = old_damage[c]
                wp.atomic_max(status_buf, 0, 1)
                wp.atomic_min(status_buf, 1, elem_ids[e])
                return

        stress[e] = sig_new

        # 4. Bulk viscosity in compression only (trD < 0)
        #    Uses consistent gradient-based length h_bv = 1 / sqrt(2 * sum |B_a|^2)
        #    so thin/pancaked elements remain strictly stable.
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
        if trD < f_t(0.0):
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
        k_hg_rate = prop_p.hg_stiff * (g_eff * h_char / f_t(12.0))
        has_hg = prop_p.hg_visc > f_t(0.0) or prop_p.hg_stiff > f_t(0.0)
        if has_hg:
            k_stiff_dt = k_hg_rate * dt_old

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

        # 7. Assemble nodal forces and energy increments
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
            if has_hg:
                wp.atomic_add(energy_buf, 1, dE_hg)

        # 8. Courant stable time step with bulk-viscosity & coupled damped HG bound (H1/H2 fix)
        b_eff = prop_p.q2_lin
        if trD < f_t(0.0):
            b_eff = b_eff + f_t(2.0) * prop_p.q1_quad * h_bv * (-trD) / c_sound
        c_eff = c_sound * (wp.sqrt(f_t(1.0) + b_eff * b_eff) + b_eff)
        dt_e = cfl / (c_eff * inv_l)

        # Coupled damped central-difference HG stability using Gram-trace upper bound sum_g2:
        #   omega^2 <= k_hg / m_node,  2*zeta*omega <= c_hg / m_node
        #   dt <= (sqrt(1 + zeta^2) - zeta) * (2 / omega) = 2 / (sqrt(omega^2 + (c_hg/(2m))^2) + c_hg/(2m))
        if has_hg and sum_g2 > f_t(0.0):
            m_node = f_t(0.125) * mat_p.rho * V_ref
            # Divide by 4 only when orthogonal? No: trace upper bound covers non-orthogonal modes too!
            k_hg_max = k_hg_rate * sum_g2
            c_hg_max = c_visc * sum_g2
            damp_half = c_hg_max / (f_t(2.0) * m_node)
            omega2 = k_hg_max / m_node
            denom = wp.sqrt(omega2 + damp_half * damp_half) + damp_half
            if denom > f_t(0.0):
                dt_hg = cfl * f_t(2.0) / denom
                if dt_hg < dt_e:
                    dt_e = dt_hg

        wp.atomic_min(dt_min_buf, 0, dt_e)

    return {
        "init_geom": init_hex8_geom,
        "reassemble_active_mass": hex8_reassemble_active_mass,
        "internal_forces": hex8_internal_forces,
        "mat_spec": mat_spec,
        "fail_spec": fail_spec,
        "prop_struct": PropParams,
    }


@dataclass
class Hex8BlockState:
    """Device-resident state arrays for a homogeneous (hex8, law_type, failure_type) block."""

    block: ElementBlock
    device: str
    prec: Precision
    kernels: Dict[str, Any]
    n_elem: int
    conn: Any
    elem_ids: Any
    elem_mat_idx: Any
    elem_prop_idx: Any
    mat_params_arr: Any
    aux_f: Any
    aux_i: Any
    fail_params_arr: Any
    prop_params_arr: Any
    density: Any
    vol0: Any
    active: Any
    stress: Any
    state: Any
    fail_state: Any
    hg_state: Any
    n_state: int
    n_fail_state: int
    _x0_init: Any = None


class Hex8Handler:
    """ElementHandler implementation for 8-node uniform-strain hexahedra."""

    elem_type = "hex8"
    nodes_per_elem = 8
    has_rotational_dofs = False

    def estimate_block_bytes(self, block: ElementBlock, prec: Precision) -> int:
        """Estimate device buffer bytes for a Hex8 element block before allocation."""
        n_elem = int(block.conn.shape[0])
        fsize = 8 if prec.name == "float64" else 4
        from miniexp.model.materials import FAILURE_STATE_COLS, LAW_STATE_COLS

        if block.law_type not in LAW_STATE_COLS:
            raise KeyError(
                f"Unsupported material law {block.law_type!r}. "
                f"Available: {sorted(LAW_STATE_COLS)}"
            )
        n_state = LAW_STATE_COLS[block.law_type]
        if block.failure_type is None:
            n_fail = 0
        elif block.failure_type not in FAILURE_STATE_COLS:
            raise KeyError(
                f"Unsupported failure model {block.failure_type!r}. "
                f"Available: {sorted(FAILURE_STATE_COLS)}"
            )
        else:
            n_fail = FAILURE_STATE_COLS[block.failure_type]
        per_elem = (
            8 * 4  # conn (int32)
            + 4  # elem_ids (int32)
            + 4  # elem_mat_idx (int32)
            + 4  # elem_prop_idx (int32)
            + 8  # vol0 (float64)
            + 4  # active (int32)
            + 9 * fsize  # stress (mat33)
            + max(1, n_state) * fsize  # state
            + max(1, n_fail) * fsize  # fail_state
            + 12 * fsize  # hg_state
        )
        total = n_elem * per_elem
        total += len(block.materials) * (24 * fsize + 8)
        total += len(block.properties) * (5 * fsize)
        total += len(block.materials) * (8 * fsize)
        # Tabulated LAW36 curves / CSR metadata overhead
        for mat in block.materials.values():
            curves = getattr(mat, "curves", None)
            if curves:
                n_pts = sum(len(c[1]) for c in curves)
                total += (2 * n_pts + len(curves) * 4) * fsize + len(curves) * 16
            load_curve = getattr(mat, "load_curve", None)
            if load_curve is not None:
                n_pts = len(load_curve[0])
                unload_curve = getattr(mat, "unload_curve", None)
                if unload_curve is not None:
                    n_pts += len(unload_curve[0])
                total += 2 * n_pts * fsize + 4
            ogden_terms = getattr(mat, "ogden_terms", None)
            if ogden_terms:
                total += 2 * len(ogden_terms) * fsize + 4
        return int(total)

    def init_block(
        self, block: ElementBlock, nodes: Any, device: str, prec: Precision
    ) -> Hex8BlockState:
        kernels = _build_hex8_kernels(block.law_type, block.failure_type, prec)
        mat_spec = kernels["mat_spec"]
        fail_spec = kernels["fail_spec"]
        from miniexp.model.materials import LAW_PLASTIC_STATE_COLS

        _validate_failure_state_cols(
            block.law_type, LAW_PLASTIC_STATE_COLS[block.law_type], fail_spec.fail_type
        )
        PropParams = kernels["prop_struct"]

        n_elem = int(block.conn.shape[0])
        f_t = prec.wp_float
        m_t = prec.wp_mat33

        if block.elem_ids.size > 0 and (
            int(block.elem_ids.min()) < 0 or int(block.elem_ids.max()) > 2147483647
        ):
            raise ValueError("Element IDs must fit in non-negative int32 [0, 2147483647]")

        unique_mids = sorted(block.materials.keys())
        mid_to_idx = {mid: i for i, mid in enumerate(unique_mids)}
        unique_mat_objs = [block.materials[mid] for mid in unique_mids]
        if mat_spec.pack_block_params is not None:
            mat_params_arr, aux_f, aux_i = mat_spec.pack_block_params(
                unique_mat_objs, device, prec
            )
        else:
            packed_mats = [mat_spec.pack_params(m) for m in unique_mat_objs]
            mat_params_arr = wp.array(packed_mats, dtype=mat_spec.param_struct, device=device)
            aux_f = wp.zeros(1, dtype=f_t, device=device)
            aux_i = wp.zeros(1, dtype=wp.int32, device=device)

        packed_fails = [
            fail_spec.pack_params(block.failures.get(mid)) for mid in unique_mids
        ]
        fail_params_arr = wp.array(packed_fails, dtype=fail_spec.param_struct, device=device)

        elem_mat_idx_np = np.array(
            [mid_to_idx[int(mid)] for mid in block.mat_ids], dtype=np.int32
        )

        unique_pids = sorted(block.properties.keys())
        pid_to_idx = {pid: i for i, pid in enumerate(unique_pids)}
        packed_props: List[Any] = []
        for pid in unique_pids:
            pr: SolidProperty = block.properties[pid]
            if not isinstance(pr, SolidProperty) or pr.isolid not in (1, 24):
                raise ValueError("hex8 requires SolidProperty with Isolid=1 or 24")
            for pname, pval in (
                ("hg_visc", pr.hg_visc),
                ("hg_stiff", pr.hg_stiff),
                ("q1_quad", pr.q1_quad),
                ("q2_lin", pr.q2_lin),
                ("vol_min_ratio", pr.vol_min_ratio),
            ):
                if not math.isfinite(pval) or pval < 0.0:
                    raise ValueError(f"SolidProperty {pname} must be finite and >= 0, got {pval}")
            if pr.vol_min_ratio >= 1.0:
                raise ValueError(f"SolidProperty vol_min_ratio must be < 1.0, got {pr.vol_min_ratio}")
            ps = PropParams()
            ps.hg_visc = float(pr.hg_visc)
            ps.hg_stiff = float(pr.hg_stiff)
            ps.q1_quad = float(pr.q1_quad)
            ps.q2_lin = float(pr.q2_lin)
            ps.vol_min_ratio = float(pr.vol_min_ratio)
            packed_props.append(ps)
        prop_params_arr = wp.array(packed_props, dtype=PropParams, device=device)
        elem_prop_idx_np = np.array(
            [pid_to_idx[int(pid)] for pid in block.prop_ids], dtype=np.int32
        )

        n_state = int(mat_spec.n_state)
        state_cols = max(1, n_state)
        n_fail_state = int(fail_spec.n_fail_state)
        fail_cols = max(1, n_fail_state)

        bstate = Hex8BlockState(
            block=block,
            device=device,
            prec=prec,
            kernels=kernels,
            n_elem=n_elem,
            conn=wp.array(np.ascontiguousarray(block.conn, dtype=np.int32), dtype=wp.int32, device=device),
            elem_ids=wp.array(np.ascontiguousarray(block.elem_ids, dtype=np.int32), dtype=wp.int32, device=device),
            elem_mat_idx=wp.array(elem_mat_idx_np, dtype=wp.int32, device=device),
            elem_prop_idx=wp.array(elem_prop_idx_np, dtype=wp.int32, device=device),
            mat_params_arr=mat_params_arr,
            aux_f=aux_f,
            aux_i=aux_i,
            fail_params_arr=fail_params_arr,
            prop_params_arr=prop_params_arr,
            density=wp.array([m.rho for m in unique_mat_objs], dtype=wp.float64, device=device),
            vol0=wp.zeros(n_elem, dtype=wp.float64, device=device),
            active=wp.ones(n_elem, dtype=wp.int32, device=device),
            stress=wp.zeros(n_elem, dtype=m_t, device=device),
            state=wp.zeros((n_elem, state_cols), dtype=f_t, device=device),
            fail_state=wp.zeros((n_elem, fail_cols), dtype=f_t, device=device),
            hg_state=wp.zeros((n_elem, 12), dtype=f_t, device=device),
            n_state=n_state,
            n_fail_state=n_fail_state,
            _x0_init=(
                nodes
                if isinstance(nodes, wp.array)
                else wp.array(nodes, dtype=wp.vec3d, device=device)
            ),
        )
        return bstate

    def assemble_mass(
        self, block_state: Hex8BlockState, mass_dev: Any, node_elem_count_dev: Any
    ) -> None:
        if block_state._x0_init is None:
            raise RuntimeError("Hex8BlockState._x0_init already released before assemble_mass")
        status_tmp = wp.array(
            np.array([0, 2147483647, 0, 2147483647], dtype=np.int32), dtype=wp.int32, device=block_state.device
        )
        wp.launch(
            block_state.kernels["init_geom"], dim=block_state.n_elem,
            inputs=[block_state.conn, block_state.elem_ids, block_state._x0_init,
                    block_state.vol0, block_state.active, status_tmp],
            device=block_state.device,
        )
        block_state._x0_init = None
        st = status_tmp.numpy()
        if int(st[0]) != 0:
            raise ValueError(
                f"Hex8 block contains non-positive or locally inverted initial volume "
                f"at element ID {int(st[1])}"
            )

        self.reassemble_active_mass(block_state, mass_dev, node_elem_count_dev)

    def reassemble_active_mass(
        self, block_state: Hex8BlockState, mass_dev: Any, node_elem_count_dev: Any
    ) -> None:
        b = block_state
        wp.launch(
            b.kernels["reassemble_active_mass"], dim=b.n_elem, device=b.device,
            inputs=[b.conn, b.elem_mat_idx, b.density, b.vol0, b.active, mass_dev, node_elem_count_dev],
        )

    def launch_internal_forces(
        self,
        block_state: Hex8BlockState,
        x: Any,
        v: Any,
        f: Any,
        dt_old: float,
        dt_min_buf: Any,
        energy_buf: Any,
        status_buf: Any,
        cfl: float,
    ) -> None:
        b = block_state
        f_t = b.prec.wp_float
        wp.launch(
            b.kernels["internal_forces"], dim=b.n_elem, device=b.device,
            inputs=[
                b.conn, b.elem_ids, x, v, f, b.elem_mat_idx, b.elem_prop_idx,
                b.mat_params_arr, b.aux_f, b.aux_i, b.fail_params_arr, b.prop_params_arr,
                b.vol0, b.active, b.stress, b.state, b.fail_state, b.hg_state,
                f_t(dt_old), f_t(cfl), dt_min_buf, energy_buf, status_buf,
            ],
        )

    def extract_cell_fields(self, block_state: Hex8BlockState) -> Dict[str, np.ndarray]:
        sig = np.asarray(block_state.stress.numpy(), dtype=np.float64)
        tr = sig[:, 0, 0] + sig[:, 1, 1] + sig[:, 2, 2]
        pressure = -tr / 3.0
        s_dev = sig.copy()
        s_dev[:, 0, 0] += pressure
        s_dev[:, 1, 1] += pressure
        s_dev[:, 2, 2] += pressure
        scale = np.max(np.abs(s_dev), axis=(1, 2))
        safe = np.where(scale > 0.0, scale, 1.0)
        s_scaled = s_dev / safe[:, None, None]
        vm = np.where(scale > 0.0, scale * np.sqrt(1.5 * np.sum(s_scaled * s_scaled, axis=(1, 2))), 0.0)
        fields: Dict[str, np.ndarray] = {
            "von_mises": vm,
            "pressure": pressure,
            "active": np.asarray(block_state.active.numpy(), dtype=np.int32),
        }
        from miniexp.model.materials import LAW_PLASTIC_STATE_COLS

        if LAW_PLASTIC_STATE_COLS.get(block_state.block.law_type, 0) >= 1:
            st = np.asarray(block_state.state.numpy(), dtype=np.float64)
            fields["eff_plastic_strain"] = st[:, 0]
        if block_state.n_fail_state >= 1:
            fs = np.asarray(block_state.fail_state.numpy(), dtype=np.float64)
            fields["damage"] = fs[:, 0]
        return fields
