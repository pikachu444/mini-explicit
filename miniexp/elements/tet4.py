# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Host handler for 4-node constant-strain tetrahedra (ZERO Warp decorators).

Warp kernels live in `miniexp.elements._tet4_kernels` so host edits never
invalidate the compiled CUDA PTX cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import warp as wp

from miniexp.elements._common import (
    extract_solid_cell_fields,
    pack_block_materials_and_failures,
    pack_scalar_properties,
    run_block_init_geom,
    upload_block_indices,
)
from miniexp.elements._tet4_kernels import _build_tet4_kernels, merge_tet4_forces
from miniexp.model import ElementBlock
from miniexp.precision import Precision

_TET4_PROP_FIELDS = ("q1_quad", "q2_lin", "vol_min_ratio")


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
    force_conn: Any = None
    force_nodes: Any = None
    force_sums: Any = None
    _x0_init: Any = None


class Tet4Handler:
    """ElementHandler implementation for 4-node constant-strain tetrahedra."""

    elem_type = "tet4"
    nodes_per_elem = 4

    def estimate_block_bytes(self, block: ElementBlock, prec: Precision) -> int:
        return block.estimate_block_bytes(np.dtype(prec.np_float).itemsize)

    def init_block(
        self, block: ElementBlock, nodes: Any, device: str, prec: Precision
    ) -> Tet4BlockState:
        conn, elem_ids = upload_block_indices(block, self.elem_type, len(nodes), device)
        if block.orientations is not None:
            raise ValueError("tet4 does not support per-element orientations")
        kernels = _build_tet4_kernels(block.law_type, block.failure_type, prec)
        mat_spec, fail_spec = kernels["mat_spec"], kernels["fail_spec"]
        elem_mat_idx, mat_params_arr, aux_f, aux_i, fail_params_arr, density = (
            pack_block_materials_and_failures(block, mat_spec, fail_spec, device, prec)
        )
        elem_prop_idx, prop_params_arr = pack_scalar_properties(
            block, kernels["prop_struct"], device, prec,
            elem_type="tet4", field_names=_TET4_PROP_FIELDS,
        )
        n_elem = int(conn.shape[0])
        n_state, n_fail = int(mat_spec.n_state), int(fail_spec.n_fail_state)
        f_t, m_t = prec.wp_float, prec.wp_mat33
        force_conn = force_nodes = force_sums = None
        if prec.name == "float32":
            # Avoid a mesh-sized accumulator per material block.
            touched, inverse = np.unique(block.conn, return_inverse=True)
            force_nodes = wp.array(touched, dtype=wp.int32, device=device)
            force_conn = wp.array(inverse.reshape(block.conn.shape), dtype=wp.int32, device=device)
            force_sums = wp.zeros(len(touched), dtype=wp.vec3d, device=device)
        return Tet4BlockState(
            block=block, device=device, prec=prec, kernels=kernels, n_elem=n_elem,
            conn=conn,
            elem_ids=elem_ids,
            elem_mat_idx=elem_mat_idx, elem_prop_idx=elem_prop_idx,
            mat_params_arr=mat_params_arr, aux_f=aux_f, aux_i=aux_i,
            fail_params_arr=fail_params_arr, prop_params_arr=prop_params_arr,
            density=density,
            vol0=wp.zeros(n_elem, dtype=wp.float64, device=device),
            active=wp.ones(n_elem, dtype=wp.int32, device=device),
            stress=wp.zeros(n_elem, dtype=m_t, device=device),
            state=wp.zeros((n_elem, max(1, n_state)), dtype=f_t, device=device),
            fail_state=wp.zeros((n_elem, max(1, n_fail)), dtype=f_t, device=device),
            n_state=n_state, n_fail_state=n_fail,
            force_conn=force_conn, force_nodes=force_nodes, force_sums=force_sums,
            _x0_init=(
                nodes if isinstance(nodes, wp.array)
                else wp.array(nodes, dtype=wp.vec3d, device=device)
            ),
        )

    def assemble_mass(
        self,
        block_state: Tet4BlockState,
        mass_dev: Any,
        node_elem_count_dev: Any,
        rot_mass_dev: Any = None,
    ) -> None:
        run_block_init_geom(block_state, "Tet4")
        self.reassemble_active_mass(block_state, mass_dev, node_elem_count_dev, rot_mass_dev)

    def reassemble_active_mass(
        self,
        block_state: Tet4BlockState,
        mass_dev: Any,
        node_elem_count_dev: Any,
        rot_mass_dev: Any = None,
    ) -> None:
        b = block_state
        wp.launch(
            b.kernels["reassemble_active_mass"], dim=b.n_elem, device=b.device,
            inputs=[b.conn, b.elem_mat_idx, b.density, b.vol0, b.active, mass_dev, node_elem_count_dev],
        )

    def launch_internal_forces(
        self,
        block_state: Tet4BlockState,
        x: Any,
        v: Any,
        f: Any,
        dt_old: float,
        dt_min_buf: Any,
        energy_buf: Any,
        status_buf: Any,
        cfl: float,
        omega: Any = None,
        moment: Any = None,
    ) -> None:
        b = block_state
        f_t = b.prec.wp_float
        target, indices = f, b.conn
        if b.force_sums is not None:
            target, indices = b.force_sums, b.force_conn
            target.zero_()
        wp.launch(
            b.kernels["internal_forces"], dim=b.n_elem, device=b.device,
            inputs=[
                b.conn, b.elem_ids, x, v, target, indices, b.elem_mat_idx, b.elem_prop_idx,
                b.mat_params_arr, b.aux_f, b.aux_i, b.fail_params_arr, b.prop_params_arr,
                b.vol0, b.active, b.stress, b.state, b.fail_state,
                f_t(dt_old), f_t(cfl), dt_min_buf, energy_buf, status_buf,
            ],
        )

        if b.force_sums is not None:
            wp.launch(merge_tet4_forces, dim=len(b.force_nodes), device=b.device,
                      inputs=[b.force_nodes, b.force_sums, f, status_buf])

    def extract_cell_fields(self, block_state: Tet4BlockState) -> Dict[str, np.ndarray]:
        return extract_solid_cell_fields(block_state)
