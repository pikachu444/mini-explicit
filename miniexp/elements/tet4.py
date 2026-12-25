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

"""Constant-strain linear tetrahedron in right-handed VTK_TETRA order.

Four nodes give six rigid modes and six independent strains, so there
are no hourglass modes. Stress is rotated at the increment midpoint.
Forces and the Courant bound use the surviving element's current geometry.
"""

from dataclasses import dataclass
import functools
import math
from typing import Any, Dict, Optional

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False})

from miniexp.materials import get_material_spec
from miniexp.materials.failure import get_failure_spec
from miniexp.model import ElementBlock, SolidProperty, _validate_failure_state_cols
from miniexp.model.materials import FAILURE_STATE_COLS, LAW_PLASTIC_STATE_COLS, LAW_STATE_COLS
from miniexp.precision import Precision, get_precision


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


@functools.lru_cache(maxsize=32)
def _build_tet4_kernels(
    law_type: str, failure_type: Optional[str], prec: Precision
) -> Dict[str, Any]:
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3
    mat33_t = prec.wp_mat33
    det_tol = float(4 * np.finfo(prec.np_float).eps)
    ref_tol = float(4 * np.finfo(np.float64).eps)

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

    PropParams = _get_prop_struct(prec.name)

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

    @wp.kernel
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

    @wp.kernel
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

    @wp.kernel
    def tet4_internal_forces(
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
        wp.atomic_add(f, n0, f0)
        wp.atomic_add(f, n1, f1)
        wp.atomic_add(f, n2, f2)
        wp.atomic_add(f, n3, f3)
        if dt_old > f_t(0.0):
            wp.atomic_add(energy_buf, 0, dE_int)
        wp.atomic_min(dt_min_buf, 0, dt_e)

    return {
        "init_geom": init_tet4_geom, "reassemble_active_mass": tet4_reassemble_active_mass,
        "internal_forces": tet4_internal_forces, "mat_spec": mat_spec,
        "fail_spec": fail_spec, "prop_struct": PropParams,
    }


@dataclass
class Tet4BlockState:
    """Device-resident state arrays for a homogeneous (tet4, law_type, failure_type) block."""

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
    n_state: int
    n_fail_state: int
    _x0_init: Any = None


class Tet4Handler:
    """ElementHandler implementation for 4-node constant-strain tetrahedra."""

    elem_type = "tet4"
    nodes_per_elem = 4
    has_rotational_dofs = False

    def estimate_block_bytes(self, block: ElementBlock, prec: Precision) -> int:
        fsize = np.dtype(prec.np_float).itemsize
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
        # Four node indices, three IDs/indices, active flag and float64 volume.
        per_elem = 8 * 4 + 8 + (9 + max(1, n_state) + max(1, n_fail)) * fsize
        total = len(block.conn) * per_elem + len(block.properties) * 3 * fsize
        total += len(block.materials) * (32 * fsize + 8)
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
    ) -> Tet4BlockState:
        kernels = _build_tet4_kernels(block.law_type, block.failure_type, prec)
        mat_spec, fail_spec = kernels["mat_spec"], kernels["fail_spec"]
        _validate_failure_state_cols(
            block.law_type, LAW_PLASTIC_STATE_COLS[block.law_type], fail_spec.fail_type
        )
        PropParams = kernels["prop_struct"]

        n_elem = len(block.conn)
        f_t, m_t = prec.wp_float, prec.wp_mat33

        if block.elem_ids.size > 0 and (
            int(block.elem_ids.min()) < 0 or int(block.elem_ids.max()) > 2147483647
        ):
            raise ValueError("Element IDs must fit in non-negative int32 [0, 2147483647]")

        mids, pids = sorted(block.materials), sorted(block.properties)
        materials = [block.materials[mid] for mid in mids]
        packed_props = []
        for pid in pids:
            pr = block.properties[pid]
            if not isinstance(pr, SolidProperty) or pr.itetra4 not in (0, 1000):
                raise ValueError("tet4 requires SolidProperty with Itetra4=0 or 1000")
            ps = PropParams()
            for name in ("q1_quad", "q2_lin", "vol_min_ratio"):
                raw = getattr(pr, name)
                with np.errstate(over="ignore", under="ignore"):
                    value = prec.np_float(raw)
                if not math.isfinite(value) or value < 0 or (raw != 0.0 and value == 0.0):
                    raise ValueError(f"Invalid SolidProperty {name}={raw} in {prec.name}")
                if name == "vol_min_ratio" and value >= 1:
                    raise ValueError(f"SolidProperty vol_min_ratio must be < 1.0 in {prec.name}")
                setattr(ps, name, float(value))
            packed_props.append(ps)

        if mat_spec.pack_block_params is not None:
            mat_params_arr, aux_f, aux_i = mat_spec.pack_block_params(materials, device, prec)
        else:
            packed_mats = [mat_spec.pack_params(m) for m in materials]
            mat_params_arr = wp.array(packed_mats, dtype=mat_spec.param_struct, device=device)
            aux_f = wp.zeros(1, dtype=f_t, device=device)
            aux_i = wp.zeros(1, dtype=wp.int32, device=device)

        fails = [fail_spec.pack_params(block.failures.get(mid)) for mid in mids]

        def indices(values: Any) -> wp.array:
            return wp.array(np.ascontiguousarray(values, dtype=np.int32), dtype=wp.int32, device=device)

        n_state, n_fail = mat_spec.n_state, fail_spec.n_fail_state
        return Tet4BlockState(
            block=block, device=device, prec=prec, kernels=kernels, n_elem=n_elem,
            conn=indices(block.conn), elem_ids=indices(block.elem_ids),
            elem_mat_idx=indices(np.searchsorted(mids, block.mat_ids)),
            elem_prop_idx=indices(np.searchsorted(pids, block.prop_ids)),
            mat_params_arr=mat_params_arr, aux_f=aux_f, aux_i=aux_i,
            fail_params_arr=wp.array(fails, dtype=fail_spec.param_struct, device=device),
            prop_params_arr=wp.array(packed_props, dtype=PropParams, device=device),
            density=wp.array([m.rho for m in materials], dtype=wp.float64, device=device),
            vol0=wp.zeros(n_elem, dtype=wp.float64, device=device),
            active=wp.ones(n_elem, dtype=wp.int32, device=device),
            stress=wp.zeros(n_elem, dtype=m_t, device=device),
            state=wp.zeros((n_elem, max(1, n_state)), dtype=f_t, device=device),
            fail_state=wp.zeros((n_elem, max(1, n_fail)), dtype=f_t, device=device),
            n_state=n_state, n_fail_state=n_fail,
            _x0_init=nodes if isinstance(nodes, wp.array) else wp.array(nodes, dtype=wp.vec3d, device=device),
        )

    def assemble_mass(
        self, block_state: Tet4BlockState, mass_dev: Any, node_elem_count_dev: Any
    ) -> None:
        b = block_state
        if b._x0_init is None:
            raise RuntimeError("Tet4BlockState._x0_init already released before assemble_mass")
        status = wp.array([0, 2147483647, 0, 2147483647], dtype=wp.int32, device=b.device)
        wp.launch(
            b.kernels["init_geom"], dim=b.n_elem, device=b.device,
            inputs=[b.conn, b.elem_ids, b._x0_init, b.vol0, b.active, status],
        )
        b._x0_init = None
        st = status.numpy()
        if st[0] != 0:
            raise ValueError(f"Tet4 block contains non-positive or inverted initial volume at element ID {int(st[1])}")
        self.reassemble_active_mass(b, mass_dev, node_elem_count_dev)

    def reassemble_active_mass(
        self, block_state: Tet4BlockState, mass_dev: Any, node_elem_count_dev: Any
    ) -> None:
        b = block_state
        wp.launch(
            b.kernels["reassemble_active_mass"], dim=b.n_elem, device=b.device,
            inputs=[b.conn, b.elem_mat_idx, b.density, b.vol0, b.active, mass_dev, node_elem_count_dev],
        )

    def launch_internal_forces(
        self, block_state: Tet4BlockState, x: Any, v: Any, f: Any, dt_old: float,
        dt_min_buf: Any, energy_buf: Any, status_buf: Any, cfl: float,
    ) -> None:
        b = block_state
        f_t = b.prec.wp_float
        wp.launch(
            b.kernels["internal_forces"], dim=b.n_elem, device=b.device,
            inputs=[
                b.conn, b.elem_ids, x, v, f, b.elem_mat_idx, b.elem_prop_idx,
                b.mat_params_arr, b.aux_f, b.aux_i, b.fail_params_arr, b.prop_params_arr,
                b.vol0, b.active, b.stress, b.state, b.fail_state,
                f_t(dt_old), f_t(cfl), dt_min_buf, energy_buf, status_buf,
            ],
        )

    def extract_cell_fields(self, block_state: Tet4BlockState) -> Dict[str, np.ndarray]:
        sig = np.asarray(block_state.stress.numpy(), dtype=np.float64)
        pressure = -np.trace(sig, axis1=1, axis2=2) / 3.0
        s_dev = sig + pressure[:, None, None] * np.eye(3)
        scale = np.max(np.abs(s_dev), axis=(1, 2))
        safe = np.where(scale > 0.0, scale, 1.0)
        s_scaled = s_dev / safe[:, None, None]
        vm = np.where(scale > 0.0, scale * np.sqrt(1.5 * np.sum(s_scaled * s_scaled, axis=(1, 2))), 0.0)
        fields = {"von_mises": vm, "pressure": pressure, "active": block_state.active.numpy()}
        if LAW_PLASTIC_STATE_COLS.get(block_state.block.law_type, 0) >= 1:
            fields["eff_plastic_strain"] = block_state.state.numpy()[:, 0].astype(np.float64)
        if block_state.n_fail_state >= 1:
            fields["damage"] = block_state.fail_state.numpy()[:, 0].astype(np.float64)
        return fields
