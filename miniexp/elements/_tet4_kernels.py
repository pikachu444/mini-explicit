# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - starter/source/elements/solid/solide4/s4deri3.F
#   - starter/source/elements/solid/solide4/s4mass3.F
#   - engine/source/elements/solid/solide4/s4forc3.F
#   - engine/source/elements/solid/solide4/s4deri3.F
#   - engine/source/elements/solid/solide4/s4defo3.F
#   - engine/source/elements/solid/solide4/s4fint3.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure Warp kernels for 4-node constant-strain tetrahedra (ZERO host handler code)."""

import functools
from typing import Any, Dict, Optional

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.elements._kernel_common import STATUS_LOAD_NUMERICS, make_material_dispatch
from miniexp.materials.failure import get_failure_spec
from miniexp.precision import Precision, get_precision


@wp.kernel(enable_backward=False)
def merge_tet4_forces(
    nodes: wp.array(dtype=wp.int32),
    sums: wp.array(dtype=wp.vec3d),
    f: wp.array(dtype=wp.vec3f),
    status: wp.array(dtype=wp.int32),
):
    """One writer per touched node. Preserve contributions from earlier blocks."""
    i = wp.tid()
    node = nodes[i]
    total = wp.vec3f(wp.vec3d(f[node]) + sums[i])
    if not wp.isfinite(total):
        wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)
        return
    f[node] = total


@functools.lru_cache(maxsize=2)
def _get_prop_struct(name: str) -> Any:
    f_t = get_precision(name).wp_float

    @wp.struct
    class Tet4PropParams:
        q1_quad: f_t
        q2_lin: f_t
        vol_min_ratio: f_t

    return Tet4PropParams


@wp.func
def _det_scale(a: Any, b: Any, c: Any):
    # Sum absolute triple products before cancellation. Eight unit roundoffs
    # bound the first orient3d filter (Shewchuk, 1997) in either precision.
    return (wp.abs(a[0]) * (wp.abs(b[1]*c[2]) + wp.abs(b[2]*c[1]))
            + wp.abs(a[1]) * (wp.abs(b[2]*c[0]) + wp.abs(b[0]*c[2]))
            + wp.abs(a[2]) * (wp.abs(b[0]*c[1]) + wp.abs(b[1]*c[0])))


@functools.lru_cache(maxsize=2)
def make_tet4_geometry(prec: Precision):
    f_t, vec3_t = prec.wp_float, prec.wp_vec3
    det_tol = float(4 * np.finfo(prec.np_float).eps)
    ref_tol = float(4 * np.finfo(np.float64).eps)

    @wp.func
    def compute_vol_and_b(
        x0: vec3_t, x1: vec3_t, x2: vec3_t, x3: vec3_t,
    ) -> tuple[f_t, vec3_t, vec3_t, vec3_t, vec3_t]:
        # Subtract before taking cross products to avoid origin-dependent cancellation.
        e1, e2, e3 = x1 - x0, x2 - x0, x3 - x0
        c1, c2, c3 = wp.cross(e2, e3), wp.cross(e3, e1), wp.cross(e1, e2)
        six_v = wp.dot(e1, c1)
        if not (six_v > f_t(det_tol) * _det_scale(e1, e2, e3) and wp.isfinite(six_v)):
            zero = vec3_t(f_t(0.0))
            return f_t(-1.0), zero, zero, zero, zero
        inv_6v = f_t(1.0) / six_v
        if not wp.isfinite(inv_6v):
            zero = vec3_t(f_t(0.0))
            return f_t(-1.0), zero, zero, zero, zero
        b1, b2, b3 = inv_6v * c1, inv_6v * c2, inv_6v * c3
        b0 = -(b1 + b2 + b3)
        # An underflowed face cofactor can erase one node's contribution
        # even when the determinant and the other gradients are finite.
        if not (wp.isfinite(b0) and wp.isfinite(b1) and wp.isfinite(b2) and wp.isfinite(b3)
                and wp.max(wp.abs(b0)) > f_t(0.0) and wp.max(wp.abs(b1)) > f_t(0.0)
                and wp.max(wp.abs(b2)) > f_t(0.0) and wp.max(wp.abs(b3)) > f_t(0.0)):
            zero = vec3_t(f_t(0.0))
            return f_t(-1.0), zero, zero, zero, zero
        return six_v / f_t(6.0), b0, b1, b2, b3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def init_tet4_geom(
        conn: wp.array2d(dtype=wp.int32),
        elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=wp.vec3d),
        vol0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32),
        status_buf: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        x0, x1, x2, x3 = x[conn[e, 0]], x[conn[e, 1]], x[conn[e, 2]], x[conn[e, 3]]
        # Preserve reference mass even when the simulation rounds coordinates.
        a, b, c = x1 - x0, x2 - x0, x3 - x0
        det = wp.dot(a, wp.cross(b, c))
        ref = det / wp.float64(6.0)
        resolved = det > wp.float64(ref_tol) * _det_scale(a, b, c)
        v0, _b0, _b1, _b2, _b3 = compute_vol_and_b(vec3_t(x0), vec3_t(x1), vec3_t(x2), vec3_t(x3))
        vol0[e] = ref
        if not (resolved and ref > wp.float64(0.0) and wp.isfinite(ref) and v0 > f_t(0.0)):
            active[e] = 0
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return
        active[e] = 1

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def tet4_reassemble_active_mass(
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
        m_node = wp.float64(0.25) * density[elem_mat_idx[e]] * vol0[e]
        for a in range(4):
            wp.atomic_add(mass, conn[e, a], m_node)
            wp.atomic_add(node_elem_count, conn[e, a], 1)

    return compute_vol_and_b, init_tet4_geom, tet4_reassemble_active_mass


@functools.lru_cache(maxsize=32)
def _build_tet4_kernels(
    law_type: str, failure_type: Optional[str], prec: Precision
) -> Dict[str, Any]:
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3
    mat33_t = prec.wp_mat33

    mat_spec, call_mat_update, call_sound_speed = make_material_dispatch(law_type, prec)
    MatParams = mat_spec.param_struct
    mat_g = mat_spec.tangent_shear
    fail_spec = get_failure_spec(failure_type, prec)
    FailParams = fail_spec.param_struct
    fail_check = fail_spec.check_failure
    n_state, n_fail = mat_spec.n_state, fail_spec.n_fail_state
    State = wp.types.vector(length=max(1, n_state), dtype=f_t)
    Damage = wp.types.vector(length=max(1, n_fail), dtype=f_t)

    PropParams = _get_prop_struct(prec.name)
    compute_vol_and_b, init_tet4_geom, tet4_reassemble_active_mass = make_tet4_geometry(prec)

    @wp.func
    def reject_step(
        e: wp.int32, eid: wp.int32, dt_old: f_t, status: wp.array(dtype=wp.int32),
        state: wp.array2d(dtype=f_t), fail_state: wp.array2d(dtype=f_t),
        old_state: State, old_damage: Damage,
    ):
        if dt_old > f_t(0.0):
            for c in range(wp.static(n_state)):
                state[e, c] = old_state[c]
            for c in range(wp.static(n_fail)):
                fail_state[e, c] = old_damage[c]
        wp.atomic_max(status, 0, 1)
        wp.atomic_min(status, 1, eid)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def tet4_internal_forces(
        conn: wp.array2d(dtype=wp.int32),
        elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=vec3_t),
        v: wp.array(dtype=vec3_t),
        f: wp.array(dtype=wp.vec3d),
        force_conn: wp.array2d(dtype=wp.int32),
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
        dt_old: f_t,
        cfl: f_t,
        dt_min_buf: wp.array(dtype=f_t),
        energy_buf: wp.array(dtype=wp.float64),
        status_buf: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return

        n0, n1, n2, n3 = conn[e, 0], conn[e, 1], conn[e, 2], conn[e, 3]
        x0, x1, x2, x3 = x[n0], x[n1], x[n2], x[n3]
        v0_e, v1_e, v2_e, v3_e = v[n0], v[n1], v[n2], v[n3]
        mat_p = mat_params_arr[elem_mat_idx[e]]
        prop_p = prop_params_arr[elem_prop_idx[e]]
        V_ref = f_t(vol0[e])

        # The initial midpoint coincides with the current configuration.
        # Later increments need only a valid midpoint until failure is resolved.
        half_dt = f_t(0.5) * dt_old
        V, B0, B1, B2, B3 = compute_vol_and_b(
            x0 - half_dt * v0_e, x1 - half_dt * v1_e,
            x2 - half_dt * v2_e, x3 - half_dt * v3_e,
        )
        min_volume = f_t(0.0) if dt_old > f_t(0.0) else prop_p.vol_min_ratio * V_ref
        if not (V > min_volume):
            wp.atomic_max(status_buf, 0, 1)
            wp.atomic_min(status_buf, 1, elem_ids[e])
            return

        # Midpoint velocity gradient and objective Hughes-Winget rotation
        # Subtract the rigid velocity before multiplying by rounded gradients.
        L = wp.outer(v1_e - v0_e, B1) + wp.outer(v2_e - v0_e, B2) + wp.outer(v3_e - v0_e, B3)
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

        midx = elem_mat_idx[e]
        # History stays provisional until all force, energy and step checks pass.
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
            reject_step(e, elem_ids[e], dt_old, status_buf, state, fail_state, old_state, old_damage)
            return
        if dt_old > f_t(0.0):
            fail_p = fail_params_arr[midx]
            if fail_check(sig_new, state, fail_state, e, dt_old, fail_p) != 0:
                active[e] = 0
                stress[e] = mat33_t(f_t(0.0))
                wp.atomic_max(status_buf, 2, 1)
                return

            # Only surviving elements require current gradients for forces and dt.
            V, B0, B1, B2, B3 = compute_vol_and_b(x0, x1, x2, x3)

        # s4deri3.F:248-255 (IFORMDT=0) uses inv_l = sqrt(sum ||B_a||^2).
        # Native IDT1SOL=0 instead uses length 1 / max ||B_a||.
        # Scale before squaring so very slender but resolved tets retain a finite step.
        b_max = wp.max(wp.max(wp.max(wp.abs(B0)), wp.max(wp.abs(B1))),
                       wp.max(wp.max(wp.abs(B2)), wp.max(wp.abs(B3))))
        if not (V > prop_p.vol_min_ratio * V_ref and wp.isfinite(b_max) and b_max > f_t(0.0)):
            reject_step(e, elem_ids[e], dt_old, status_buf, state, fail_state, old_state, old_damage)
            return
        s0, s1, s2, s3 = B0 / b_max, B1 / b_max, B2 / b_max, B3 / b_max
        inv_l = b_max * wp.sqrt(wp.dot(s0, s0) + wp.dot(s1, s1) + wp.dot(s2, s2) + wp.dot(s3, s3))
        h_bv = f_t(1.0) / inv_l

        # Reference lumped mass gives rho_cur = rho_ref / J. For auxetic
        # materials the shear bound 2G can exceed the longitudinal modulus.
        # Add scaled Cauchy-stress Frobenius norm to bound geometric stiffness.
        g_eff = mat_g(mat_p, state, e)
        c_base = wp.max(call_sound_speed(mat_p, state, e), wp.sqrt(f_t(2.0) * g_eff / mat_p.rho))
        s_max = wp.max(
            wp.max(wp.max(wp.abs(sig_new[0, 0]), wp.abs(sig_new[0, 1])), wp.max(wp.abs(sig_new[0, 2]), wp.abs(sig_new[1, 0]))),
            wp.max(wp.max(wp.max(wp.abs(sig_new[1, 1]), wp.abs(sig_new[1, 2])), wp.max(wp.abs(sig_new[2, 0]), wp.abs(sig_new[2, 1]))), wp.abs(sig_new[2, 2])),
        )
        sig_norm = f_t(0.0)
        if wp.isfinite(s_max) and s_max > f_t(0.0):
            s_scaled = sig_new / s_max
            sig_norm = s_max * wp.sqrt(wp.ddot(s_scaled, s_scaled))
        c_cur = wp.sqrt(c_base * c_base + sig_norm / mat_p.rho) * wp.sqrt(V / V_ref)
        if not (wp.isfinite(inv_l) and inv_l > f_t(0.0) and wp.isfinite(h_bv) and h_bv > f_t(0.0)
                and wp.isfinite(sig_norm) and wp.isfinite(c_cur) and c_cur > f_t(0.0)):
            reject_step(e, elem_ids[e], dt_old, status_buf, state, fail_state, old_state, old_damage)
            return

        # Like hex8.py, use h_bv = 1/inv_l and q1_quad linearly. OpenCourant
        # engine/source/materials/mat_share/mqviscb.F uses V^(1/3) and qa^2.
        q_bv = f_t(0.0)
        b_eff = prop_p.q2_lin
        if trD < f_t(0.0):
            rho_cur = mat_p.rho * (V_ref / V)
            if ((prop_p.q1_quad > f_t(0.0) or prop_p.q2_lin > f_t(0.0))
                    and not (wp.isfinite(rho_cur) and rho_cur > f_t(0.0))):
                reject_step(e, elem_ids[e], dt_old, status_buf, state, fail_state, old_state, old_damage)
                return
            q_bv = rho_cur * h_bv * (
                prop_p.q1_quad * h_bv * trD * trD - prop_p.q2_lin * c_cur * trD
            )
            b_eff = b_eff + f_t(2.0) * prop_p.q1_quad * h_bv * (-trD) / c_cur
        c_eff = c_cur * (wp.sqrt(f_t(1.0) + b_eff * b_eff) + b_eff)
        dt_e = cfl / (c_eff * inv_l)
        sig_eff = sig_new - q_bv * wp.identity(n=3, dtype=f_t)
        f0, f1 = (-V) * (sig_eff * B0), (-V) * (sig_eff * B1)
        f2, f3 = (-V) * (sig_eff * B2), (-V) * (sig_eff * B3)
        dE_int = wp.float64(V) * wp.float64(d_ie_mat)
        if q_bv > f_t(0.0):
            dE_int = dE_int - wp.float64(V) * wp.float64(q_bv) * wp.float64(trD) * wp.float64(dt_old)
        if not (wp.isfinite(dt_e) and dt_e > f_t(0.0) and wp.isfinite(q_bv) and wp.isfinite(dE_int)
                and wp.isfinite(f0) and wp.isfinite(f1) and wp.isfinite(f2) and wp.isfinite(f3)):
            reject_step(e, elem_ids[e], dt_old, status_buf, state, fail_state, old_state, old_damage)
            return

        stress[e] = sig_new
        # A large number of tetrahedra can share a node. Summing their
        # cancelling forces at working precision amplifies scatter-order
        # differences before the first kick. Reduce in double on both devices.
        wp.atomic_add(f, force_conn[e, 0], wp.vec3d(f0))
        wp.atomic_add(f, force_conn[e, 1], wp.vec3d(f1))
        wp.atomic_add(f, force_conn[e, 2], wp.vec3d(f2))
        wp.atomic_add(f, force_conn[e, 3], wp.vec3d(f3))
        if dt_old > f_t(0.0):
            wp.atomic_add(energy_buf, 0, dE_int)
        wp.atomic_min(dt_min_buf, 0, dt_e)

    return {
        "init_geom": init_tet4_geom, "reassemble_active_mass": tet4_reassemble_active_mass,
        "internal_forces": tet4_internal_forces, "mat_spec": mat_spec,
        "fail_spec": fail_spec, "prop_struct": PropParams,
    }

