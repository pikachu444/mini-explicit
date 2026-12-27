# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Host-only shared helpers for solid element block handlers (ZERO Warp decorators).

Keeping host estimation, packing, launch, and cell-field extraction here avoids
touching pure-Warp kernel modules (`_*_kernels.py`), preserving CUDA PTX caches.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import warp as wp

from miniexp.model import ELEM_NODE_COUNTS, ElementBlock, SolidProperty
from miniexp.model.core import _as_checked_int32
from miniexp.model.materials import (
    LAW_PLASTIC_STATE_COLS,
    _validate_failure_state_cols,
    estimate_material_table_bytes,
    resolve_state_cols,
)
from miniexp.precision import Precision


def estimate_solid_block_bytes(
    block: ElementBlock,
    prec: Precision,
    *,
    nodes_per_elem: int,
    hg_cols: int,
    prop_floats: int,
) -> int:
    """Estimate device buffer bytes for a homogeneous solid element block."""
    fsize = np.dtype(prec.np_float).itemsize
    n_state, n_fail = resolve_state_cols(block.law_type, block.failure_type)
    per_elem = (
        nodes_per_elem * 4  # conn (int32)
        + 4 * 4  # elem_ids, elem_mat_idx, elem_prop_idx, active (int32)
        + 8  # vol0 (float64)
        + 9 * fsize  # stress (mat33)
        + max(1, n_state) * fsize  # state
        + max(1, n_fail) * fsize  # fail_state
        + hg_cols * fsize  # hg_state (hex8 only)
    )
    total = int(block.conn.shape[0]) * per_elem
    total += block.fixed_material_bytes(fsize)
    total += len(block.properties) * (prop_floats * fsize)
    total += estimate_material_table_bytes(block.materials, fsize)
    return int(total)


def to_int32_device(values: Any, device: str) -> wp.array:
    """Upload a contiguous int32 NumPy/array-like vector or 2D array to `device`."""
    data = _as_checked_int32(values, "ElementBlock indices", copy=False)
    return wp.array(data, dtype=wp.int32, device=device)


def upload_conn_int32(conn: Any, n_nodes: int, device: str, label: str = "ElementBlock.conn") -> wp.array:
    """Check indices before narrowing and before a kernel can dereference them."""
    data = _as_checked_int32(conn, label, copy=False)
    if data.ndim != 2:
        raise ValueError(f"{label} must be 2D, got shape {data.shape}")
    if data.size and (data.min() < 0 or data.max() >= n_nodes):
        raise ValueError(f"{label} node index out of bounds [0, {n_nodes})")
    return wp.array(data, dtype=wp.int32, device=device)


def _lookup_sorted_indices(keys: Sequence[int], values: np.ndarray, label: str) -> np.ndarray:
    """Map IDs to dense indices in sorted `keys`, failing fast on unknown IDs."""
    arr_keys = np.asarray(keys, dtype=np.int64)
    vals = _as_checked_int32(values, f"ElementBlock {label} IDs", copy=False)
    idx = np.searchsorted(arr_keys, vals)
    if arr_keys.size == 0 or np.any(idx >= arr_keys.size) or np.any(arr_keys[np.minimum(idx, arr_keys.size - 1)] != vals):
        bad = vals[(idx >= arr_keys.size) | (arr_keys[np.minimum(idx, max(arr_keys.size - 1, 0))] != vals)]
        raise KeyError(f"Unknown {label} ID(s) in ElementBlock: {bad[:5].tolist()}")
    return idx.astype(np.int32, copy=False)


def pack_block_materials_and_failures(
    block: ElementBlock,
    mat_spec: Any,
    fail_spec: Any,
    device: str,
    prec: Precision,
) -> Tuple[wp.array, wp.array, wp.array, wp.array, wp.array, wp.array]:
    """Validate element IDs/failure compatibility and pack material + failure arrays.

    Returns (elem_mat_idx, mat_params_arr, aux_f, aux_i, fail_params_arr, density).
    """
    if mat_spec.is_plane_stress and block.elem_type not in ("shell4", "tri3"):
        raise ValueError(f"{mat_spec.law_type} is a shell-only plane-stress law")
    _validate_failure_state_cols(
        block.law_type, LAW_PLASTIC_STATE_COLS[block.law_type], fail_spec.fail_type
    )
    shape = (block.elem_ids.size, ELEM_NODE_COUNTS[block.elem_type])
    if np.shape(block.conn) != shape:
        raise ValueError(f"ElementBlock.conn must have shape {shape}, got {np.shape(block.conn)}")
    if block.elem_ids.size > 0 and (
        int(block.elem_ids.min()) < 0 or int(block.elem_ids.max()) > 2147483647
    ):
        raise ValueError("Element IDs must fit in non-negative int32 [0, 2147483647]")

    mids = sorted(block.materials.keys())
    materials = [block.materials[mid] for mid in mids]
    # Require a complete resolved block even when Model.validate was bypassed.
    packed_fails = []
    if block.failures.keys() - block.materials.keys():
        raise ValueError("Unknown material in block.failures")
    for mid, mat in zip(mids, materials):
        failure = block.failures.get(mid)
        if mid != mat.mat_id or mat.law_type != mat_spec.law_type:
            raise ValueError(f"Inconsistent block material {mid} for {mat_spec.law_type}")
        if fail_spec.validate_material_pair is not None:
            fail_spec.validate_material_pair(mat, failure, prec)
        if failure is None:
            if fail_spec.n_fail_state or mat.resolve_failure(None) is not None:
                raise ValueError(f"Material {mid} requires an entry in block.failures")
        elif failure.mat_id != mid or failure.fail_type != fail_spec.fail_type:
            raise ValueError(f"Inconsistent block.failures entry for material {mid}")
        mat.validate_block_failure(failure)
        packed_fails.append(fail_spec.pack_params(failure))

    if mat_spec.pack_block_params is not None:
        mat_params_arr, aux_f, aux_i = mat_spec.pack_block_params(materials, device, prec)
    else:
        packed_mats = [mat_spec.pack_params(m) for m in materials]
        mat_params_arr = wp.array(packed_mats, dtype=mat_spec.param_struct, device=device)
        aux_f = wp.zeros(1, dtype=prec.wp_float, device=device)
        aux_i = wp.zeros(1, dtype=wp.int32, device=device)

    fail_params_arr = wp.array(packed_fails, dtype=fail_spec.param_struct, device=device)
    elem_mat_idx = to_int32_device(_lookup_sorted_indices(mids, block.mat_ids, "material"), device)
    density = wp.array([m.rho for m in materials], dtype=wp.float64, device=device)
    return elem_mat_idx, mat_params_arr, aux_f, aux_i, fail_params_arr, density


def pack_solid_properties(
    block: ElementBlock,
    prop_struct: Any,
    device: str,
    prec: Precision,
    *,
    elem_type: str,
    field_names: Sequence[str],
) -> Tuple[wp.array, wp.array]:
    """Validate and pack `SolidProperty` structs with float32 underflow checks."""
    pids = sorted(block.properties.keys())
    packed_props = []
    for pid in pids:
        pr = block.properties[pid]
        if elem_type == "hex8":
            if not isinstance(pr, SolidProperty) or pr.isolid not in (1, 24):
                raise ValueError("hex8 requires SolidProperty with Isolid=1 or 24")
        elif elem_type == "tet4":
            if not isinstance(pr, SolidProperty) or pr.itetra4 not in (0, 1000):
                raise ValueError("tet4 requires SolidProperty with Itetra4=0 or 1000")
        else:
            raise ValueError(f"Unsupported solid elem_type={elem_type!r}")
        ps = prop_struct()
        for name in field_names:
            raw = getattr(pr, name)
            with np.errstate(over="ignore", under="ignore"):
                val = prec.np_float(raw)
            if not math.isfinite(val) or val < 0.0 or (raw != 0.0 and val == 0.0):
                raise ValueError(f"Invalid SolidProperty {name}={raw} in {prec.name}")
            if name == "vol_min_ratio" and val >= 1.0:
                raise ValueError(f"SolidProperty vol_min_ratio must be < 1.0 in {prec.name}")
            setattr(ps, name, float(val))
        packed_props.append(ps)
    prop_params_arr = wp.array(packed_props, dtype=prop_struct, device=device)
    elem_prop_idx = to_int32_device(_lookup_sorted_indices(pids, block.prop_ids, "property"), device)
    return elem_prop_idx, prop_params_arr


def run_block_init_geom(block_state: Any, elem_label: str) -> None:
    """Launch `init_geom`, release `_x0_init`, and fail fast on inverted initial elements."""
    b = block_state
    if b._x0_init is None:
        raise RuntimeError(f"{elem_label}BlockState._x0_init already released before assemble_mass")
    status = wp.array(
        np.array([0, 2147483647, 0, 2147483647], dtype=np.int32),
        dtype=wp.int32,
        device=b.device,
    )
    wp.launch(
        b.kernels["init_geom"],
        dim=b.n_elem,
        device=b.device,
        inputs=[b.conn, b.elem_ids, b._x0_init, b.vol0, b.active, status],
    )
    b._x0_init = None
    st = status.numpy()
    if int(st[0]) != 0:
        raise ValueError(
            f"{elem_label} block contains non-positive or locally inverted initial volume "
            f"at element ID {int(st[1])}"
        )


def extract_solid_cell_fields(block_state: Any) -> Dict[str, np.ndarray]:
    """Extract common Cauchy-stress cell diagnostics for 3D solid element blocks."""
    sig = np.asarray(block_state.stress.numpy(), dtype=np.float64)
    pressure = -np.trace(sig, axis1=1, axis2=2) / 3.0
    s_dev = sig + pressure[:, None, None] * np.eye(3)
    scale = np.max(np.abs(s_dev), axis=(1, 2))
    safe = np.where(scale > 0.0, scale, 1.0)
    s_scaled = s_dev / safe[:, None, None]
    vm = np.where(
        scale > 0.0,
        scale * np.sqrt(1.5 * np.sum(s_scaled * s_scaled, axis=(1, 2))),
        0.0,
    )
    fields: Dict[str, np.ndarray] = {
        "von_mises": vm,
        "pressure": pressure,
        "active": np.asarray(block_state.active.numpy(), dtype=np.int32),
    }
    if LAW_PLASTIC_STATE_COLS.get(block_state.block.law_type, 0) >= 1:
        fields["eff_plastic_strain"] = np.asarray(
            block_state.state.numpy()[:, 0], dtype=np.float64
        )
    if block_state.n_fail_state >= 1:
        fields["damage"] = np.asarray(
            block_state.fail_state.numpy()[:, 0], dtype=np.float64
        )
    return fields
