# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# References: OpenCourant starter/source/elements/truss/tinit3.F,
# starter/source/elements/truss/tmass.F and engine/source/elements/truss/tforc3.F.

"""Host packing, launches and axial diagnostics for two-node trusses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from miniexp.elements._common import (
    pack_block_materials_and_failures,
    pack_scalar_properties,
    to_int32_device,
    upload_block_indices,
)
from miniexp.elements._truss_kernels import _build_truss_kernels
from miniexp.model import ElementBlock
from miniexp.precision import Precision


@dataclass
class TrussBlockState:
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
    len0: wp.array
    active: wp.array
    area: wp.array
    stress: wp.array
    state: wp.array
    fail_state: wp.array
    _x0_init: wp.array | None


class TrussHandler:
    elem_type = "truss"
    nodes_per_elem = 2

    def estimate_block_bytes(self, block: ElementBlock, prec: Precision) -> int:
        return block.estimate_block_bytes(np.dtype(prec.np_float).itemsize)

    def init_block(
        self, block: ElementBlock, nodes: Any, device: str, prec: Precision
    ) -> TrussBlockState:
        conn, elem_ids = upload_block_indices(block, self.elem_type, len(nodes), device)
        if block.orientations is not None:
            raise ValueError("truss does not support per-element orientations")
        if not block.properties or not block.materials:
            raise ValueError("A truss block requires properties and materials")
        section = next(iter(block.properties.values()))
        for prop in block.properties.values():
            prop.validate()
        for mat in block.materials.values():
            mat.validate_section(self.elem_type, section)
        kernels = _build_truss_kernels(block.law_type, block.failure_type, prec)
        mat_spec, fail_spec = kernels["mat_spec"], kernels["fail_spec"]
        mat_idx, mats, aux_f, aux_i, failures, density = pack_block_materials_and_failures(
            block, mat_spec, fail_spec, device, prec,
        )
        prop_idx, props = pack_scalar_properties(
            block, kernels["prop_struct"], device, prec,
            elem_type=self.elem_type, field_names=("area", "gap_ini", "vol_min_ratio"),
        )
        n, f_t = len(conn), prec.wp_float
        return TrussBlockState(
            block=block, device=device, prec=prec, kernels=kernels, n_elem=n, conn=conn,
            elem_ids=elem_ids,
            elem_mat_idx=mat_idx, elem_prop_idx=prop_idx, mat_params_arr=mats,
            aux_f=aux_f, aux_i=aux_i, fail_params_arr=failures,
            prop_params_arr=props, density=density,
            len0=wp.zeros(n, dtype=wp.float64, device=device),
            active=wp.ones(n, dtype=wp.int32, device=device),
            area=wp.zeros(n, dtype=f_t, device=device),
            stress=wp.zeros(n, dtype=f_t, device=device),
            state=wp.zeros((n, max(1, mat_spec.n_state)), dtype=f_t, device=device),
            fail_state=wp.zeros((n, max(1, fail_spec.n_fail_state)), dtype=f_t, device=device),
            _x0_init=nodes if isinstance(nodes, wp.array) else wp.array(nodes, dtype=wp.vec3d, device=device),
        )

    def assemble_mass(
        self, block_state: TrussBlockState, mass_dev: wp.array,
        node_elem_count_dev: wp.array, rot_mass_dev: wp.array | None = None,
    ) -> None:
        b = block_state
        if b._x0_init is None:
            raise RuntimeError("Truss reference geometry was already initialized")
        status = to_int32_device([0, 2147483647, 0, 2147483647], b.device)
        wp.launch(
            b.kernels["init_geom"], dim=b.n_elem, device=b.device,
            inputs=[b.conn, b.elem_ids, b._x0_init, b.elem_prop_idx, b.prop_params_arr,
                    b.len0, b.area, status],
        )
        b._x0_init = None
        code, eid, _, _ = status.numpy()
        if code:
            raise ValueError(f"Truss has zero or invalid initial length at element ID {eid}")
        self.reassemble_active_mass(b, mass_dev, node_elem_count_dev)

    def reassemble_active_mass(
        self, block_state: TrussBlockState, mass_dev: wp.array,
        node_elem_count_dev: wp.array, rot_mass_dev: wp.array | None = None,
    ) -> None:
        b = block_state
        wp.launch(
            b.kernels["reassemble_active_mass"], dim=b.n_elem, device=b.device,
            inputs=[b.conn, b.elem_mat_idx, b.density, b.elem_prop_idx, b.prop_params_arr,
                    b.len0, b.active, mass_dev, node_elem_count_dev],
        )

    def launch_internal_forces(
        self, block_state: TrussBlockState, x: wp.array, v: wp.array, f: wp.array,
        dt_old: float, dt_min_buf: wp.array, energy_buf: wp.array, status_buf: wp.array,
        cfl: float, omega: wp.array | None = None, moment: wp.array | None = None,
    ) -> None:
        b = block_state
        f_t = b.prec.wp_float
        wp.launch(
            b.kernels["internal_forces"], dim=b.n_elem, device=b.device,
            inputs=[
                b.conn, b.elem_ids, x, v, f, b.elem_mat_idx, b.elem_prop_idx,
                b.mat_params_arr, b.aux_f, b.aux_i, b.fail_params_arr, b.prop_params_arr,
                b.len0, b.active, b.area, b.stress, b.state, b.fail_state,
                f_t(dt_old), f_t(cfl), dt_min_buf, energy_buf, status_buf,
            ],
        )

    def extract_cell_fields(self, block_state: TrussBlockState) -> dict[str, np.ndarray]:
        b = block_state
        stress = np.asarray(b.stress.numpy(), dtype=np.float64)
        area = np.asarray(b.area.numpy(), dtype=np.float64)
        fields = {
            "axial_force": stress * area, "axial_stress": stress,
            "von_mises": np.abs(stress), "area": area, "active": b.active.numpy(),
        }
        if b.kernels["mat_spec"].n_plastic_state:
            fields["eff_plastic_strain"] = np.asarray(b.state.numpy()[:, 0], dtype=np.float64)
        if b.kernels["fail_spec"].n_fail_state:
            fields["damage"] = np.asarray(b.fail_state.numpy()[:, 0], dtype=np.float64)
        return fields
