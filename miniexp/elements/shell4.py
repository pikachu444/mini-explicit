# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Host handler for BT and QEPH shells (ZERO Warp decorators).

BT and QEPH share the flattened integration-point layout with C0 triangles.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict

import numpy as np
import warp as wp

from miniexp.elements._common import (
    _lookup_sorted_indices,
    pack_block_materials_and_failures,
    to_int32_device,
    upload_block_indices,
)
from miniexp.elements._shell4_kernels import _build_shell4_kernels
from miniexp.model import ElementBlock
from miniexp.model.entities import shell_hourglass_columns
from miniexp.model.materials import LAW_PLASTIC_STATE_COLS
from miniexp.precision import Precision

_SHELL_PROP_FLOAT_FIELDS = ("thickness", "ashear", "hm", "hf", "hr", "vol_min_ratio", "dm")


@dataclass
class Shell4BlockState:
    """Device-resident state arrays for a homogeneous shell block."""

    block: ElementBlock
    device: str
    prec: Precision
    kernels: Dict[str, Any]
    n_elem: int
    max_ipts: int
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
    area0: Any
    active: Any
    stress: Any
    state: Any
    fail_state: Any
    hg_state: Any
    n_state: int
    n_fail_state: int
    _x0_init: Any = None
    orientation: Any = None
    viscous: Any = None
    corner_order: Any = None
    corner_force: Any = None
    corner_moment: Any = None


class _ShellHandler:
    """Shared device storage and launch protocol for layered shell elements."""

    elem_type: str
    nodes_per_elem: int
    state_type = Shell4BlockState

    @classmethod
    def _hg_cols(cls, block: ElementBlock) -> int:
        return shell_hourglass_columns(cls.elem_type, block.formulation)

    def estimate_block_bytes(self, block: ElementBlock, prec: Precision) -> int:
        return block.estimate_block_bytes(np.dtype(prec.np_float).itemsize)

    def init_block(
        self, block: ElementBlock, nodes: Any, device: str, prec: Precision
    ) -> Shell4BlockState:
        conn, elem_ids = upload_block_indices(block, self.elem_type, len(nodes), device)
        if block.orientations is not None:
            raise ValueError(f"{self.elem_type} does not support per-element orientations")
        for mid, pid in set(zip(block.mat_ids, block.prop_ids, strict=True)):
            block.materials[mid].validate_section(block.elem_type, block.properties[pid])
        kernels = self._kernels(block, prec)
        mat_spec, fail_spec = kernels["mat_spec"], kernels["fail_spec"]
        elem_mat_idx, mat_params_arr, aux_f, aux_i, fail_params_arr, density = (
            pack_block_materials_and_failures(block, mat_spec, fail_spec, device, prec)
        )

        pids = sorted(block.properties.keys())
        PropParams = kernels["prop_struct"]
        packed_props = []
        max_ipts = 1
        for pid in pids:
            pr = block.properties[pid]
            if pr.formulation_for(self.elem_type) != block.formulation:
                raise ValueError(f"Inconsistent {self.elem_type} formulation for property {pid}")
            if pr.iplas != 1:
                raise ValueError(f"Unsupported Iplas={pr.iplas}")
            ps = PropParams()
            ps.n_ipts = pr.integration_points()
            max_ipts = max(max_ipts, ps.n_ipts)
            for name in _SHELL_PROP_FLOAT_FIELDS:
                raw = getattr(pr, name)
                if name == "dm" and not raw:
                    raw = mat_spec.bt_default_dm
                with np.errstate(over="ignore", under="ignore"):
                    val = prec.np_float(raw)
                if not math.isfinite(val) or val < 0.0 or (raw != 0.0 and val == 0.0):
                    raise ValueError(f"Invalid ShellProperty {name}={raw} in {prec.name}")
                if name in ("thickness", "ashear") and val <= 0.0:
                    raise ValueError(f"ShellProperty {name} must be > 0, got {raw}")
                if name == "vol_min_ratio" and val >= 1.0:
                    raise ValueError(f"ShellProperty vol_min_ratio must be < 1.0 in {prec.name}")
                setattr(ps, name, float(val))
            if mat_spec.is_plane_stress:
                ps.reference = prec.wp_vec3(*pr.unit_reference())
                # TYPE11 builds a global material even with identical plies.
                ps.layered_ssp = int(bool(pr.plies) and pr.plies[0].material_id is not None)
                points = pr.section_points()
                with np.errstate(over="ignore", under="ignore"):
                    cast = points.astype(prec.np_float)
                if (not np.isfinite(cast).all() or np.any(cast[:, 1] <= 0)
                        or np.any(np.diff(cast[:, 0]) <= 0)):
                    raise ValueError(f"Shell section points collapse in {prec.name}")
                for k, row in enumerate(cast):
                    for col, value in enumerate(row):
                        ps.points[k, col] = float(value)
            packed_props.append(ps)
        prop_params_arr = wp.array(packed_props, dtype=PropParams, device=device)
        elem_prop_idx = to_int32_device(
            _lookup_sorted_indices(pids, block.prop_ids, "property"), device
        )

        n_elem = int(conn.shape[0])
        n_ip_total = n_elem * max_ipts
        n_state, n_fail = int(mat_spec.n_state), int(fail_spec.n_fail_state)
        f_t, m_t = prec.wp_float, prec.wp_mat33
        order = corner_f = corner_m = None
        if kernels.get("gather") is not None:
            if block.conn.size > np.iinfo(np.int32).max:
                raise ValueError("Shell corner count exceeds device int32 indexing")
            order = to_int32_device(np.argsort(block.conn, axis=None, kind="stable"), device)
            corner_f = wp.empty(block.conn.size, dtype=prec.wp_vec3, device=device)
            corner_m = wp.empty(block.conn.size, dtype=prec.wp_vec3, device=device)
        return self.state_type(
            corner_order=order, corner_force=corner_f, corner_moment=corner_m,
            block=block, device=device, prec=prec, kernels=kernels,
            n_elem=n_elem, max_ipts=max_ipts,
            conn=conn,
            elem_ids=elem_ids,
            elem_mat_idx=elem_mat_idx, elem_prop_idx=elem_prop_idx,
            mat_params_arr=mat_params_arr, aux_f=aux_f, aux_i=aux_i,
            fail_params_arr=fail_params_arr, prop_params_arr=prop_params_arr,
            density=density,
            area0=wp.zeros(n_elem, dtype=wp.float64, device=device),
            active=wp.ones(n_elem, dtype=wp.int32, device=device),
            stress=wp.zeros(n_ip_total, dtype=m_t, device=device),
            state=wp.zeros((n_ip_total, max(1, n_state)), dtype=f_t, device=device),
            fail_state=wp.zeros((n_ip_total, max(1, n_fail)), dtype=f_t, device=device),
            hg_state=wp.zeros((n_elem, self._hg_cols(block)), dtype=f_t, device=device),
            n_state=n_state, n_fail_state=n_fail,
            orientation=(wp.zeros(n_elem, dtype=prec.wp_vec3, device=device)
                         if mat_spec.is_plane_stress else None),
            viscous=(wp.zeros(n_elem, dtype=prec.wp_vec3, device=device)
                     if block.has_section_viscosity else None),
            _x0_init=(
                nodes if isinstance(nodes, wp.array)
                else wp.array(nodes, dtype=wp.vec3d, device=device)
            ),
        )

    def assemble_mass(
        self,
        block_state: Shell4BlockState,
        mass_dev: Any,
        node_elem_count_dev: Any,
        rot_mass_dev: Any = None,
    ) -> None:
        b = block_state
        if rot_mass_dev is None:
            raise RuntimeError(f"{self.elem_type}.assemble_mass requires rot_mass_dev")
        if b._x0_init is None:
            raise RuntimeError(f"{self.elem_type}._x0_init already released before assemble_mass")
        status = wp.array(
            np.array([0, 2147483647, 0, 2147483647], dtype=np.int32),
            dtype=wp.int32, device=b.device,
        )
        wp.launch(
            b.kernels["init_geom"], dim=b.n_elem, device=b.device,
            inputs=[b.conn, b.elem_ids, b.elem_prop_idx, b.prop_params_arr,
                    b._x0_init, b.area0, b.active, status, b.orientation],
        )
        b._x0_init = None
        st = status.numpy()
        if int(st[0]) == 2:
            raise ValueError(f"Shell reference vector is parallel to the normal or its projection "
                             f"is too small at element ID {int(st[1])}")
        if int(st[0]) != 0:
            raise ValueError(
                f"{self.elem_type} block contains degenerate initial area/frame at element ID {int(st[1])}"
            )
        self.reassemble_active_mass(b, mass_dev, node_elem_count_dev, rot_mass_dev=rot_mass_dev)

    def reassemble_active_mass(
        self,
        block_state: Shell4BlockState,
        mass_dev: Any,
        node_elem_count_dev: Any,
        rot_mass_dev: Any = None,
    ) -> None:
        b = block_state
        if rot_mass_dev is None:
            raise RuntimeError(f"{self.elem_type}.reassemble_active_mass requires rot_mass_dev")
        wp.launch(
            b.kernels["reassemble_active_mass"], dim=b.n_elem, device=b.device,
            inputs=[
                b.conn, b.elem_mat_idx, b.elem_prop_idx, b.density, b.prop_params_arr,
                b.area0, b.active, mass_dev, rot_mass_dev, node_elem_count_dev,
            ],
        )

    def launch_internal_forces(
        self,
        block_state: Shell4BlockState,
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
        if omega is None or moment is None:
            raise RuntimeError(f"{self.elem_type}.launch_internal_forces requires omega and moment")
        f_t = b.prec.wp_float
        gather = b.kernels.get("gather")
        out_f, out_m = (b.corner_force, b.corner_moment) if gather is not None else (f, moment)
        wp.launch(
            b.kernels["internal_forces"], dim=b.n_elem, device=b.device,
            inputs=[
                b.conn, b.elem_ids, x, v, omega, out_f, out_m,
                b.elem_mat_idx, b.elem_prop_idx,
                b.mat_params_arr, b.aux_f, b.aux_i, b.fail_params_arr, b.prop_params_arr,
                b.area0, b.active, b.stress, b.state, b.fail_state, b.hg_state,
                b.max_ipts, f_t(dt_old), f_t(cfl), dt_min_buf, energy_buf, status_buf,
                b.orientation, b.viscous,
            ],
        )
        if gather is not None:
            wp.launch(gather, dim=len(b.corner_order), device=b.device,
                      inputs=[b.conn, b.corner_order, b.active, out_f, out_m, f, moment])

    def extract_cell_fields(self, block_state: Shell4BlockState) -> Dict[str, np.ndarray]:
        b = block_state
        sig = np.asarray(b.stress.numpy(), dtype=np.float64).reshape(b.n_elem, b.max_ipts, 3, 3)
        pressure = -np.trace(sig, axis1=2, axis2=3) / 3.0
        s_dev = sig + pressure[:, :, None, None] * np.eye(3)
        scale = np.max(np.abs(s_dev), axis=(2, 3))
        safe = np.where(scale > 0.0, scale, 1.0)
        s_scaled = s_dev / safe[:, :, None, None]
        vm_ip = np.where(
            scale > 0.0,
            scale * np.sqrt(1.5 * np.sum(s_scaled * s_scaled, axis=(2, 3))),
            0.0,
        )
        elem_n_ipts = np.array(
            [b.block.properties[int(pid)].n_ipts for pid in b.block.prop_ids],
            dtype=np.float64,
        )
        fields: Dict[str, np.ndarray] = {
            "von_mises": np.max(vm_ip, axis=1),
            "pressure": np.sum(pressure, axis=1) / elem_n_ipts,
            "active": np.asarray(b.active.numpy(), dtype=np.int32),
        }
        if b.orientation is not None or b.block.type1_integration:
            # Unequal ply thicknesses and TYPE1 endpoint weights preclude a simple mean.
            for pid, prop in b.block.properties.items():
                rows = b.block.prop_ids == pid
                weights = prop.section_points()[:, 1] / prop.thickness
                fields["pressure"][rows] = pressure[rows, :len(weights)] @ weights
        if LAW_PLASTIC_STATE_COLS.get(b.block.law_type, 0) >= 1:
            st = np.asarray(b.state.numpy(), dtype=np.float64).reshape(b.n_elem, b.max_ipts, -1)
            fields["eff_plastic_strain"] = np.max(st[:, :, 0], axis=1)
        if b.n_fail_state >= 1:
            fs = np.asarray(b.fail_state.numpy(), dtype=np.float64).reshape(b.n_elem, b.max_ipts, -1)
            fields["damage"] = np.max(fs[:, :, 0], axis=1)
        mat_spec = b.kernels["mat_spec"]
        # Field merging zero-fills absent arrays. Every shell, including
        # triangles and fixed sections, must therefore supply its thickness.
        thickness = np.array([b.block.properties[int(pid)].thickness for pid in b.block.prop_ids],
                             dtype=np.float64)
        if next(iter(b.block.properties.values())).variable_thickness:
            thickness *= 1.0 + b.state.numpy()[:, mat_spec.bt_thickness_index].astype(np.float64)
        fields["thickness"] = thickness
        if mat_spec.extract_shell_cell_fields is not None:
            st = np.asarray(b.state.numpy(), dtype=np.float64).reshape(b.n_elem, b.max_ipts, -1)
            mat_spec.extract_shell_cell_fields(st, b, fields)
        return fields


class Shell4Handler(_ShellHandler):
    """Dispatch once per homogeneous block, before entering the solver loop."""

    elem_type = "shell4"
    nodes_per_elem = 4

    @staticmethod
    def _kernels(block: ElementBlock, prec: Precision) -> Dict[str, Any]:
        if block.formulation == 1:
            flags = {p.variable_thickness for p in block.properties.values()}
            if len(flags) != 1:
                raise ValueError("Mixed shell thickness rules in one block")
            return _build_shell4_kernels(
                block.law_type, block.failure_type, prec, type1_integration=block.type1_integration,
                variable_thickness=flags.pop(),
            )
        if block.formulation == 24:
            from ._shell4_qeph_kernels import _build_shell4_qeph_kernels

            return _build_shell4_qeph_kernels(
                block.law_type, block.failure_type, prec, block.has_section_viscosity,
                type1_integration=block.type1_integration,
            )
        raise ValueError(f"Unsupported Ishell={block.formulation}")
