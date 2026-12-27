# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant references (Altair Engineering Inc., Siemens and contributors)
#   starter/source/elements/spring/rinit3.F
#   starter/source/elements/spring/rmass.F
#   starter/source/elements/spring/r4buf3.F
#   engine/source/elements/spring/rforc3.F
#   engine/source/elements/spring/redef3.F90

"""Host packing and launch interface for material-free TYPE4 and TYPE13 springs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import warp as wp

from miniexp.elements._common import _lookup_sorted_indices, to_int32_device, upload_block_indices
from miniexp.elements._spring_kernels import _build_spring4_kernels, _build_spring13_kernels
from miniexp.model import ElementBlock
from miniexp.precision import Precision


@dataclass
class SpringBlockState:
    """One or six columns of physical deflections and their conjugate resultants."""

    block: ElementBlock
    device: str
    prec: Precision
    kernels: dict[str, Any]
    n_elem: int
    conn: wp.array
    elem_ids: wp.array
    elem_prop_idx: wp.array
    prop_params_arr: wp.array
    len0: wp.array
    working_len0: wp.array
    active: wp.array
    state: wp.array
    resultants: wp.array
    e_y: wp.array | None
    aux_f: wp.array | None
    aux_i: wp.array | None
    _x0_init: wp.array | None
    nodal_mass: wp.array | None = None
    bc_mask: wp.array | None = None


def _checked(values: Any, prec: Precision) -> np.ndarray:
    raw = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore"):
        packed = raw.astype(prec.np_float)
    if not np.isfinite(packed).all() or np.any((raw != 0) & (packed == 0)):
        raise ValueError(f"Spring parameters are outside the range of {prec.name}")
    return packed


def _pack_sections(block: ElementBlock, struct: Any, prec: Precision, device: str):
    pids = sorted(block.properties)
    params, curves, offsets = [], [], [0]
    for pid in pids:
        prop = block.properties[pid]
        prop.validate()
        item = struct()
        item.ileng = int(prop.ileng)
        if block.formulation == 13:
            item.mass, item.inertia = _checked([prop.mass, prop.inertia], prec).tolist()
            k, c = _checked([prop.k, prop.c], prec)
            item.kt, item.kr = prec.wp_vec3(*k[:3]), prec.wp_vec3(*k[3:])
            item.ct, item.cr = prec.wp_vec3(*c[:3]), prec.wp_vec3(*c[3:])
            item.reference = prec.wp_vec3(*prop.unit_reference())
        else:
            k_max = prop.k
            point_count = 0
            if prop.force_curve is not None:
                x, y = prop.force_curve
                # Converted decks scale both the curve and AScale. Apply the
                # common abscissa unit only once when evaluating q / AScale.
                table = _checked(np.column_stack((np.asarray(x) / prop.curve_x_unit, y)), prec)
                dx, dy = np.diff(table.astype(np.float64), axis=0).T
                if np.any(dx <= 0):
                    raise ValueError(f"Spring curve abscissae must increase in {prec.name}")
                # With a curve, the k slot serves only the time-step bound.
                k_max = max(k_max, float(np.max(np.abs(dy / dx))) / prop.a_scale)
                curves.append(table)
                point_count = len(table)
            offsets.append(offsets[-1] + point_count)
            (item.mass, item.k, item.c, item.a_scale, item.delta_min, item.delta_max) = _checked(
                [prop.mass, k_max, prop.c, prop.a_scale, prop.delta_min, prop.delta_max], prec
            ).tolist()
            if item.delta_min >= item.delta_max:
                raise ValueError(f"Spring rupture interval collapses in {prec.name}")
        params.append(item)
    idx = _lookup_sorted_indices(pids, block.prop_ids, "property")
    aux_f = wp.array(np.vstack(curves), dtype=prec.wp_float, device=device) if curves else None
    aux_i = to_int32_device(offsets, device) if curves else None
    return to_int32_device(idx, device), wp.array(params, dtype=struct, device=device), aux_f, aux_i


class SpringHandler:
    """The block property controls rotational storage and specialization."""

    elem_type = "spring"
    nodes_per_elem = 2

    def estimate_block_bytes(self, block: ElementBlock, prec: Precision) -> int:
        return block.estimate_block_bytes(np.dtype(prec.np_float).itemsize)

    def init_block(
        self, block: ElementBlock, nodes: Any, device: str, prec: Precision,
    ) -> SpringBlockState:
        conn, elem_ids = upload_block_indices(block, self.elem_type, len(nodes), device)
        self.estimate_block_bytes(block, prec)  # Check resolved formulation and material-free contract.
        n = len(conn)
        e_y = None
        if block.formulation == 13:
            kernels = _build_spring13_kernels(prec)
            width = 6
            if block.orientations is None:
                e_y = wp.zeros(n, dtype=prec.wp_vec3, device=device)
            else:
                dirs = np.asarray(block.orientations, dtype=np.float64)
                peak = np.max(np.abs(dirs), axis=1, keepdims=True)
                scaled = dirs / np.where(peak == 0, 1.0, peak)
                e_y = wp.array(scaled, dtype=prec.wp_vec3, device=device)
        elif block.formulation == 4:
            if block.orientations is not None:
                raise ValueError("TYPE4 spring does not support orientations")
            tabulated_flags = {p.force_curve is not None for p in block.properties.values()}
            if len(tabulated_flags) != 1:
                raise ValueError("Cannot mix linear and tabulated TYPE4 SpringProperty in one ElementBlock")
            kernels = _build_spring4_kernels(prec, tabulated=next(iter(tabulated_flags)))
            width = 1
        else:
            raise ValueError(f"Unsupported spring formulation {block.formulation}")
        idx, params, aux_f, aux_i = _pack_sections(block, kernels["prop_struct"], prec, device)
        return SpringBlockState(
            block=block, device=device, prec=prec, kernels=kernels, n_elem=n,
            conn=conn,
            elem_ids=elem_ids,
            elem_prop_idx=idx, prop_params_arr=params,
            len0=wp.zeros(n, dtype=wp.float64, device=device),
            working_len0=wp.zeros(n, dtype=wp.float64, device=device),
            active=wp.ones(n, dtype=wp.int32, device=device),
            state=wp.zeros((n, width), dtype=prec.wp_float, device=device),
            resultants=wp.zeros((n, width), dtype=prec.wp_float, device=device),
            e_y=e_y, aux_f=aux_f, aux_i=aux_i,
            _x0_init=nodes if isinstance(nodes, wp.array) else wp.array(nodes, dtype=wp.vec3d, device=device),
        )

    def bind_nodal_dynamics(self, block_state: SpringBlockState, mass: wp.array, bc_mask: wp.array) -> None:
        block_state.nodal_mass = mass
        block_state.bc_mask = bc_mask

    def assemble_mass(
        self, block_state: SpringBlockState, mass_dev: wp.array, node_elem_count_dev: wp.array,
        rot_mass_dev: wp.array | None = None,
    ) -> None:
        b = block_state
        if b._x0_init is None:
            raise RuntimeError("Spring block geometry already initialized")
        status = wp.array([0, 2147483647, 0, 2147483647], dtype=wp.int32, device=b.device)
        wp.launch(b.kernels["init_geom"], dim=b.n_elem, device=b.device, inputs=[
            b.conn, b.elem_ids, b._x0_init, b.len0, b.working_len0, b.elem_prop_idx,
            b.prop_params_arr, b.e_y, status,
        ])
        b._x0_init = None
        code, eid, _, orientation_eid = status.numpy()
        if code == 2:
            raise ValueError(f"Spring element ID {orientation_eid} has collinear orientation")
        if code:
            raise ValueError(f"Spring element ID {eid} has degenerate initial length")
        self.reassemble_active_mass(b, mass_dev, node_elem_count_dev, rot_mass_dev)

    def reassemble_active_mass(
        self, block_state: SpringBlockState, mass_dev: wp.array, node_elem_count_dev: wp.array,
        rot_mass_dev: wp.array | None = None,
    ) -> None:
        b = block_state
        if b.e_y is not None and rot_mass_dev is None:
            raise ValueError("TYPE13 springs require nodal rotational inertia")
        wp.launch(b.kernels["reassemble_active_mass"], dim=b.n_elem, device=b.device, inputs=[
            b.conn, b.elem_prop_idx, b.prop_params_arr, b.len0, b.active,
            mass_dev, node_elem_count_dev, rot_mass_dev,
        ])

    def launch_internal_forces(
        self, block_state: SpringBlockState, x: wp.array, v: wp.array, f: wp.array,
        dt_old: float, dt_min_buf: wp.array, energy_buf: wp.array, status_buf: wp.array,
        cfl: float, omega: wp.array | None = None, moment: wp.array | None = None,
    ) -> None:
        b = block_state
        f_t = b.prec.wp_float
        if b.e_y is not None and (omega is None or moment is None):
            raise ValueError("TYPE13 springs require nodal angular velocities and moments")
        extra = ([b.aux_f, b.aux_i, v, b.nodal_mass, b.bc_mask] if b.e_y is None
                 else [b.e_y, v, omega, moment])
        wp.launch(b.kernels["internal_forces"], dim=b.n_elem, device=b.device, inputs=[
            b.conn, b.elem_ids, b.elem_prop_idx, b.prop_params_arr, b.len0, b.working_len0, b.active,
            b.state, b.resultants, x, f, f_t(dt_old), f_t(cfl), dt_min_buf, energy_buf, status_buf,
            *extra,
        ])

    def extract_cell_fields(self, block_state: SpringBlockState) -> dict[str, np.ndarray]:
        b = block_state
        resultants = np.asarray(b.resultants.numpy(), dtype=np.float64)
        fields = {
            "axial_force": resultants[:, 0],
            "elongation": np.asarray(b.state.numpy()[:, 0], dtype=np.float64),
            "active": b.active.numpy(),
        }
        if b.e_y is not None:
            fields["moment_mag"] = np.linalg.norm(resultants[:, 3:], axis=1)
        return fields
