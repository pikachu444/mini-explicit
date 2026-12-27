# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant starter/source/elements/beam/peveci.F, starter/source/elements/beam/pmass.F
# and engine/source/materials/mat/mat002/m2lawp.F

"""Host-side storage and launches for two-node, six-resultant beams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from miniexp.elements._beam_kernels import _build_beam_kernels
from miniexp.elements._common import (
    _lookup_sorted_indices, pack_block_materials_and_failures, to_int32_device, upload_block_indices,
)
from miniexp.model import ElementBlock
from miniexp.precision import Precision


@dataclass
class BeamBlockState:
    block: ElementBlock
    device: str
    prec: Precision
    kernels: dict[str, Any]
    n_elem: int
    conn: wp.array
    elem_ids: wp.array
    elem_mat_idx: wp.array
    elem_prop_idx: wp.array
    mat_params_arr: wp.array
    aux_f: wp.array
    aux_i: wp.array
    fail_params_arr: wp.array
    prop_params_arr: wp.array
    density: wp.array
    elastic_ratio: wp.array
    len0: wp.array
    e_y: wp.array
    active: wp.array
    resultants: wp.array
    state: wp.array
    fail_state: wp.array
    _x0_init: wp.array | None


def _pack_sections(block: ElementBlock, prop_struct: Any, device: str, prec: Precision):
    pids = sorted(block.properties)
    indices = _lookup_sorted_indices(pids, block.prop_ids, "property")
    packed = []
    for pid in pids:
        p = block.properties[pid]
        p.validate()
        if p.formulation_for("beam") != block.formulation:
            raise ValueError(f"Inconsistent beam formulation for property {pid}")
        params = prop_struct()
        for field in ("area", "ixx", "iyy", "izz", "dm", "df", "vol_min_ratio"):
            raw = getattr(p, field)
            with np.errstate(over="ignore", under="ignore"):
                value = prec.np_float(raw)
            if (not np.isfinite(value) or (raw and not value)
                    or (field == "vol_min_ratio" and value >= 1.0)):
                raise ValueError(f"Beam {pid} {field} not representable in {prec.name}")
            setattr(params, field, float(value))
        params.reference = prec.wp_vec3(*p.unit_reference())
        params.ismstr, params.ishear = int(p.ismstr), int(p.ishear)
        packed.append(params)
    return to_int32_device(indices, device), wp.array(packed, dtype=prop_struct, device=device)


class BeamHandler:
    elem_type = "beam"
    nodes_per_elem = 2

    def estimate_block_bytes(self, block: ElementBlock, prec: Precision) -> int:
        return block.estimate_block_bytes(np.dtype(prec.np_float).itemsize)

    def init_block(self, block: ElementBlock, nodes: Any, device: str, prec: Precision) -> BeamBlockState:
        conn, elem_ids = upload_block_indices(block, self.elem_type, len(nodes), device)
        if not block.properties or not block.materials:
            raise ValueError("A beam block requires properties and materials")
        for material in block.materials.values():
            material.validate_section("beam", next(iter(block.properties.values())))
        kernels = _build_beam_kernels(block.law_type, block.failure_type, prec)
        mat, fail = kernels["mat_spec"], kernels["fail_spec"]
        mid, params, aux_f, aux_i, failures, density = pack_block_materials_and_failures(
            block, mat, fail, device, prec)
        pid, sections = _pack_sections(block, kernels["prop_struct"], device, prec)
        n = len(conn)
        # Reuse the director storage for the initial orientation. Normalizing
        # before narrowing prevents a nonzero vector becoming a default sentinel.
        if block.orientations is None:
            director = wp.zeros(n, dtype=prec.wp_vec3, device=device)
        else:
            axes = np.asarray(block.orientations, dtype=np.float64)
            scale = np.max(np.abs(axes), axis=1, keepdims=True)
            director = wp.array(axes / np.where(scale > 0, scale, 1), dtype=prec.wp_vec3, device=device)
        # E/G is independent of the material law for an isotropic section.
        ratios = [2.0 * (1.0 + block.materials[k].nu) for k in sorted(block.materials)]
        return BeamBlockState(
            block=block, device=device, prec=prec, kernels=kernels, n_elem=n, conn=conn,
            elem_ids=elem_ids, elem_mat_idx=mid, elem_prop_idx=pid,
            mat_params_arr=params, aux_f=aux_f, aux_i=aux_i, fail_params_arr=failures,
            prop_params_arr=sections, density=density,
            elastic_ratio=wp.array(ratios, dtype=wp.float64, device=device),
            len0=wp.zeros(n, dtype=wp.float64, device=device), e_y=director,
            active=wp.ones(n, dtype=wp.int32, device=device),
            resultants=wp.zeros((n, 6), dtype=prec.wp_float, device=device),
            state=wp.zeros((n, max(1, mat.n_state)), dtype=prec.wp_float, device=device),
            fail_state=wp.zeros((n, max(1, fail.n_fail_state)), dtype=prec.wp_float, device=device),
            _x0_init=nodes if isinstance(nodes, wp.array) else wp.array(nodes, dtype=wp.vec3d, device=device),
        )

    def assemble_mass(self, block_state: BeamBlockState, mass_dev: Any,
                      node_elem_count_dev: Any, rot_mass_dev: Any = None) -> None:
        b = block_state
        if b._x0_init is None:
            raise RuntimeError("Beam reference geometry already initialized")
        status = wp.array([0, 2147483647, 0, 2147483647], dtype=wp.int32, device=b.device)
        wp.launch(b.kernels["init_geom"], dim=b.n_elem, device=b.device, inputs=[
            b.conn, b.elem_ids, b._x0_init, b.elem_prop_idx, b.prop_params_arr, b.len0, b.e_y, status,
        ])
        b._x0_init = None
        code, eid, _, orient_eid = status.numpy()
        if code == 2:
            raise ValueError(f"Beam collinear orientation at element ID {orient_eid}")
        if code:
            raise ValueError(f"Beam degenerate or zero initial length at element ID {eid}")
        self.reassemble_active_mass(b, mass_dev, node_elem_count_dev, rot_mass_dev)

    def reassemble_active_mass(self, block_state: BeamBlockState, mass_dev: Any,
                               node_elem_count_dev: Any, rot_mass_dev: Any = None) -> None:
        b = block_state
        if rot_mass_dev is None:
            raise ValueError("Beam requires rotational mass")
        wp.launch(b.kernels["reassemble_active_mass"], dim=b.n_elem, device=b.device, inputs=[
            b.conn, b.elem_mat_idx, b.elem_prop_idx, b.prop_params_arr, b.density, b.elastic_ratio,
            b.len0, b.active, mass_dev, rot_mass_dev, node_elem_count_dev,
        ])

    def launch_internal_forces(
        self, block_state: BeamBlockState, x: Any, v: Any, f: Any, dt_old: float, dt_min_buf: Any,
        energy_buf: Any, status_buf: Any, cfl: float, omega: Any = None, moment: Any = None,
    ) -> None:
        b = block_state
        if omega is None or moment is None:
            raise ValueError("Beam requires angular velocities and moments")
        wp.launch(b.kernels["internal_forces"], dim=b.n_elem, device=b.device, inputs=[
            b.conn, b.elem_ids, x, v, omega, f, moment, b.elem_mat_idx, b.elem_prop_idx,
            b.mat_params_arr, b.aux_f, b.aux_i, b.fail_params_arr, b.prop_params_arr,
            b.density, b.elastic_ratio, b.len0, b.e_y, b.active, b.resultants, b.state, b.fail_state,
            b.prec.wp_float(dt_old), b.prec.wp_float(cfl), dt_min_buf, energy_buf, status_buf,
        ])

    def extract_cell_fields(self, block_state: BeamBlockState) -> dict[str, np.ndarray]:
        b = block_state
        r = b.resultants.numpy().astype(np.float64)
        keys = ("axial_force", "shear_y", "shear_z", "torque", "moment_y", "moment_z")
        fields = dict(zip(keys, r.T))
        sections = b.prop_params_arr.numpy()[b.elem_prop_idx.numpy()]
        a = sections["area"].astype(np.float64)
        moment2 = sum(r[:, i] ** 2 / sections[k] for i, k in enumerate(("ixx", "iyy", "izz"), 3))
        fields["von_mises"] = np.sqrt(r[:, 0] ** 2 + 3.0 * a * moment2) / a
        fields["active"] = b.active.numpy()
        if b.kernels["mat_spec"].n_plastic_state:
            fields["eff_plastic_strain"] = b.state.numpy()[:, 0].astype(np.float64)
        if b.kernels["fail_spec"].n_fail_state:
            fields["damage"] = b.fail_state.numpy()[:, 0].astype(np.float64)
        return fields
