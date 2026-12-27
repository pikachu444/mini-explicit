# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant references (Altair Engineering Inc., Siemens and contributors):
#   starter/source/elements/truss/tmass.F
#   starter/source/elements/truss/tinit3.F
#   starter/source/elements/truss/tibuf3.F
#   engine/source/elements/truss/tforc3.F
#   engine/source/elements/truss/tdefo3.F
#   engine/source/elements/truss/tfcum3.F
#   engine/source/elements/truss/tdlen3.F
#   engine/source/materials/mat/mat001/m1lawt.F

"""Two-node trusses with a uniaxial reduction of the block material."""

import functools
from typing import Any, Optional

import warp as wp

from miniexp.elements._bar1d_common import make_uniaxial_stress_evaluator
from miniexp.materials import get_material_spec
from miniexp.materials.failure import get_failure_spec
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=2)
def make_truss_geometry(prec: Precision):
    f_t, vec3_t = prec.wp_float, prec.wp_vec3

    @wp.struct
    class TrussParams:
        area: f_t
        gap_ini: f_t
        vol_min_ratio: f_t

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def init_truss_geom(
        conn: wp.array2d(dtype=wp.int32),
        elem_ids: wp.array(dtype=wp.int32),
        x0: wp.array(dtype=wp.vec3d),
        prop_idx: wp.array(dtype=wp.int32),
        props: wp.array(dtype=TrussParams),
        len0: wp.array(dtype=wp.float64),
        area: wp.array(dtype=f_t),
        status: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        a, b = x0[conn[e, 0]], x0[conn[e, 1]]
        length = wp.length(b - a)
        # Check that the integration precision also resolves the endpoints.
        represented = f_t(wp.length(wp.vec3d(vec3_t(b) - vec3_t(a))))
        if not (length > wp.float64(0.0) and wp.isfinite(length)
                and represented > f_t(0.0) and wp.isfinite(represented)
                and wp.isfinite(f_t(1.0) / represented) and wp.isfinite(f_t(1.0) / f_t(length))):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, elem_ids[e])
            return
        len0[e] = length
        area[e] = props[prop_idx[e]].area

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def truss_reassemble_active_mass(
        conn: wp.array2d(dtype=wp.int32),
        mat_idx: wp.array(dtype=wp.int32),
        density: wp.array(dtype=wp.float64),
        prop_idx: wp.array(dtype=wp.int32),
        props: wp.array(dtype=TrussParams),
        len0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32),
        mass: wp.array(dtype=wp.float64),
        node_elem_count: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        # The original section, even after lateral contraction or gap opening.
        m = wp.float64(0.5) * density[mat_idx[e]] * wp.float64(props[prop_idx[e]].area) * len0[e]
        for i in range(2):
            wp.atomic_add(mass, conn[e, i], m)
            wp.atomic_add(node_elem_count, conn[e, i], 1)

    return TrussParams, init_truss_geom, truss_reassemble_active_mass


@functools.lru_cache(maxsize=32)
def _build_truss_kernels(
    law_type: str, failure_type: Optional[str], prec: Precision
) -> dict[str, Any]:
    f_t, vec3_t, mat33_t = prec.wp_float, prec.wp_vec3, prec.wp_mat33
    Props, init_geom, reassemble = make_truss_geometry(prec)
    mat_spec = get_material_spec(law_type, prec)
    young_modulus = mat_spec.young_modulus
    if young_modulus is None:
        raise ValueError("Truss materials must supply a young_modulus hook")
    fail_spec = get_failure_spec(failure_type, prec)
    Mat, Fail = mat_spec.param_struct, fail_spec.param_struct
    fail_check = fail_spec.check_failure
    uniaxial = make_uniaxial_stress_evaluator(mat_spec, prec)
    n_state, n_fail = mat_spec.n_state, fail_spec.n_fail_state
    History = wp.types.vector(length=max(1, n_state), dtype=f_t)
    Damage = wp.types.vector(length=max(1, n_fail), dtype=f_t)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def truss_internal_forces(
        conn: wp.array2d(dtype=wp.int32),
        elem_ids: wp.array(dtype=wp.int32),
        x: wp.array(dtype=vec3_t),
        v: wp.array(dtype=vec3_t),
        f: wp.array(dtype=vec3_t),
        mat_idx: wp.array(dtype=wp.int32),
        prop_idx: wp.array(dtype=wp.int32),
        materials: wp.array(dtype=Mat),
        aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32),
        failures: wp.array(dtype=Fail),
        props: wp.array(dtype=Props),
        len0: wp.array(dtype=wp.float64),
        active: wp.array(dtype=wp.int32),
        area: wp.array(dtype=f_t),
        stress: wp.array(dtype=f_t),
        state: wp.array2d(dtype=f_t),
        fail_state: wp.array2d(dtype=f_t),
        dt: f_t,
        cfl: f_t,
        dt_min_buf: wp.array(dtype=f_t),
        energy_buf: wp.array(dtype=wp.float64),
        status: wp.array(dtype=wp.int32),
    ):
        e = wp.tid()
        if active[e] == 0:
            return
        a, b = conn[e, 0], conn[e, 1]
        prop, mat = props[prop_idx[e]], materials[mat_idx[e]]
        dx = x[b] - x[a]
        length = f_t(wp.length(wp.vec3d(dx)))
        if not (wp.isfinite(length) and length > prop.vol_min_ratio * f_t(len0[e])
                and wp.isfinite(f_t(1.0) / length)):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, elem_ids[e])
            return

        n = dx / length
        # tdefo3.F removes the transverse contribution of finite chord rotation.
        # This rate also enters energy, so promote before the scalar products.
        grad = (wp.vec3d(v[b]) - wp.vec3d(v[a])) / wp.float64(length)
        r = wp.dot(wp.vec3d(n), grad)
        rate = r + wp.float64(0.5) * wp.float64(dt) * (r * r - wp.dot(grad, grad))
        young = young_modulus(mat)
        c_bar = f_t(wp.sqrt(wp.float64(young) / wp.float64(mat.rho)))
        dt_e = f_t(0.0)
        if c_bar > f_t(0.0):
            dt_e = cfl * length / c_bar
        if not (wp.isfinite(dt_e) and dt_e > f_t(0.0) and wp.isfinite(rate)):
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, elem_ids[e])
            return

        old_force = wp.float64(stress[e]) * wp.float64(area[e])
        half_dx = wp.float64(0.5) * wp.float64(length) * rate * wp.float64(dt)
        if prop.gap_ini > f_t(0.0) and length > f_t(len0[e]) - prop.gap_ini:
            # tforc3.F and m1lawt.F re-test closure every cycle. Reopening
            # clears force, retains the section and is reversible unlike deletion.
            stress[e] = f_t(0.0)
            if dt > f_t(0.0):
                wp.atomic_add(energy_buf, 0, old_force * half_dx)
            # Retain a conservative CFL even when every truss is open.
            wp.atomic_min(dt_min_buf, 0, dt_e)
            return

        old_state, old_damage = History(), Damage()
        for i in range(wp.static(n_state)):
            old_state[i] = state[e, i]
        for i in range(wp.static(n_fail)):
            old_damage[i] = fail_state[e, i]
        sig_old = mat33_t()
        sig_old[0, 0] = stress[e]
        sig_new, d_lat, _work_density, ok = uniaxial(
            sig_old, f_t(rate), dt, young, mat, state, e, aux_f, aux_i,
        )
        if ok == 0:
            for i in range(wp.static(n_state)):
                state[e, i] = old_state[i]
            wp.atomic_max(status, 0, 4)
            wp.atomic_min(status, 3, elem_ids[e])
            return
        if dt > f_t(0.0):
            if fail_check(sig_new, state, fail_state, e, dt, failures[mat_idx[e]]) != 0:
                active[e] = 0
                stress[e] = f_t(0.0)
                area[e] = f_t(0.0)
                for i in range(wp.static(n_state)):
                    state[e, i] = f_t(0.0)
                wp.atomic_max(status, 2, 1)
                return

        new_area = area[e] * (f_t(1.0) + f_t(2.0) * d_lat * dt)
        new_force = wp.float64(sig_new[0, 0]) * wp.float64(new_area)
        traction = f_t(new_force) * n
        work = (old_force + new_force) * half_dx
        if not (new_area > f_t(0.0) and wp.isfinite(new_area)
                and wp.isfinite(traction) and wp.isfinite(work)):
            for i in range(wp.static(n_state)):
                state[e, i] = old_state[i]
            for i in range(wp.static(n_fail)):
                fail_state[e, i] = old_damage[i]
            wp.atomic_max(status, 0, 1)
            wp.atomic_min(status, 1, elem_ids[e])
            return
        stress[e] = sig_new[0, 0]
        area[e] = new_area
        wp.atomic_add(f, a, traction)
        wp.atomic_add(f, b, -traction)
        if dt > f_t(0.0):
            wp.atomic_add(energy_buf, 0, work)
        wp.atomic_min(dt_min_buf, 0, dt_e)

    return {
        "init_geom": init_geom, "reassemble_active_mass": reassemble,
        "internal_forces": truss_internal_forces, "prop_struct": Props,
        "mat_spec": mat_spec, "fail_spec": fail_spec,
    }
