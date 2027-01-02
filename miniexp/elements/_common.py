# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Host-only shared helpers for element block handlers (ZERO Warp decorators).

Keeping host packing, launch, and cell-field extraction here avoids
touching pure-Warp kernel modules (`_*_kernels.py`), preserving CUDA PTX caches.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import warp as wp

from miniexp.model import ELEM_NODE_COUNTS, ElementBlock, _check_int32_id
from miniexp.model.core import _as_checked_int32
from miniexp.model.materials import (
    LAW_PLASTIC_STATE_COLS,
    _validate_failure_state_cols,
)
from miniexp.precision import Precision


def to_int32_device(values: Any, device: str) -> wp.array:
    """Upload a contiguous int32 NumPy/array-like vector or 2D array to `device`."""
    data = _as_checked_int32(values, "ElementBlock indices", copy=False)
    return wp.array(data, dtype=wp.int32, device=device)


def upload_block_indices(
    block: ElementBlock, elem_type: str, n_nodes: int, device: str,
) -> tuple[wp.array, wp.array]:
    """Check all per-element layouts before the first device upload, even for direct callers."""
    if block.elem_type != elem_type:
        raise ValueError(f"{elem_type} handler received a {block.elem_type} block")
    conn = _as_checked_int32(block.conn, "ElementBlock.conn", copy=False)
    npe = ELEM_NODE_COUNTS[elem_type]
    if conn.ndim != 2 or conn.shape[1] != npe:
        raise ValueError(f"ElementBlock.conn must have shape (n_elem, {npe}), got {conn.shape}")
    if conn.size and (conn.min() < 0 or conn.max() >= n_nodes):
        raise ValueError(f"ElementBlock.conn node index out of bounds [0, {n_nodes})")
    n = len(conn)

    def checked_ids(name: str) -> np.ndarray:
        ids = _as_checked_int32(getattr(block, name), f"ElementBlock.{name}", copy=False)
        if ids.shape != (n,):
            raise ValueError(f"ElementBlock.{name} must have shape {(n,)}, got {ids.shape}")
        return ids

    elem_ids = checked_ids("elem_ids")
    for name in ("part_ids", "mat_ids", "prop_ids"):
        checked_ids(name)
    if n and elem_ids.min() < 0:
        raise ValueError("ElementBlock.elem_ids must be non-negative int32 values")
    axes = block.orientations
    if axes is not None and (np.shape(axes) != (n, 3) or not np.isfinite(axes).all()):
        raise ValueError(f"ElementBlock.orientations must be finite with shape {(n, 3)}")
    for mapping, field in ((block.properties, "prop_id"), (block.materials, "mat_id"),
                           (block.failures, "mat_id")):
        for key, obj in mapping.items():
            if _check_int32_id(key, field) != _check_int32_id(getattr(obj, field), field):
                raise ValueError(f"Inconsistent ElementBlock {field} for key {key}")
    for failure in block.failures.values():
        _check_int32_id(failure.fail_id, "fail_id")
    return wp.array(conn, dtype=wp.int32, device=device), wp.array(elem_ids, dtype=wp.int32, device=device)


def validate_solid_sections(block: ElementBlock, nodes: Any) -> None:
    """Direct block callers can bypass Model.validate and its orientation checks."""
    if not (any(m.requires_aligned_orthotropic for m in block.materials.values())
            or any(getattr(p, "aligned_orthotropic", False) for p in block.properties.values())):
        return
    if not block.properties or not block.materials:
        raise ValueError("Oriented solid block requires materials and properties")
    prop = next(iter(block.properties.values()))
    for material in block.materials.values():
        material.validate_section(block.elem_type, prop)
    representative = next(iter(block.materials.values()))
    for section in block.properties.values():
        representative.validate_section(block.elem_type, section)
    # Every element of a homogeneous oriented block has the same initial basis.
    # Only direct callers without host coordinates need a device readback.
    prop.validate_for_element(
        block.elem_type, block,
        lambda: nodes.numpy() if isinstance(nodes, wp.array) else np.asarray(nodes),
    )


def _lookup_sorted_indices(keys: Sequence[int], values: np.ndarray, label: str) -> np.ndarray:
    """Map IDs to dense indices in sorted `keys`, failing fast on unknown IDs."""
    arr_keys = _as_checked_int32(keys, f"ElementBlock {label} keys", copy=False)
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
    if np.any(np.asarray(block.mat_ids) <= 0):
        raise ValueError("ElementBlock.mat_ids must be positive for material-bearing elements")
    expected = LAW_PLASTIC_STATE_COLS[block.law_type]
    if mat_spec.n_plastic_state != expected:
        raise ValueError(
            f"{block.law_type} requires {expected} plastic state columns, "
            f"material spec declares {mat_spec.n_plastic_state}"
        )
    _validate_failure_state_cols(block.law_type, mat_spec.n_plastic_state, fail_spec.fail_type)

    mids = sorted(block.materials.keys())
    materials = [block.materials[mid] for mid in mids]
    # Require a complete resolved block even when Model.validate was bypassed.
    packed_fails = []
    if block.failures.keys() - block.materials.keys():
        raise ValueError("Unknown material in block.failures")
    for mid, mat in zip(mids, materials):
        failure = block.failures.get(mid)
        if mat.law_type != mat_spec.law_type:
            raise ValueError(f"Inconsistent block material {mid} for {mat_spec.law_type}")
        if fail_spec.validate_material_pair is not None:
            fail_spec.validate_material_pair(mat, failure, prec)
        if failure is None:
            if fail_spec.n_fail_state or mat.resolve_failure(None) is not None:
                raise ValueError(f"Material {mid} requires an entry in block.failures")
        elif failure.fail_type != fail_spec.fail_type:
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


def pack_scalar_properties(
    block: ElementBlock,
    prop_struct: Any,
    device: str,
    prec: Precision,
    *,
    elem_type: str,
    field_names: Sequence[str],
) -> Tuple[wp.array, wp.array]:
    """Validate and pack nonnegative scalar section fields with float32 underflow checks."""
    pids = sorted(block.properties.keys())
    packed_props = []
    for pid in pids:
        pr = block.properties[pid]
        if pr.formulation_for(elem_type) != block.formulation:
            raise ValueError(f"Inconsistent {elem_type} formulation for property {pid}")
        ps = prop_struct()
        for name in field_names:
            raw = getattr(pr, name)
            with np.errstate(over="ignore", under="ignore"):
                val = prec.np_float(raw)
            if not math.isfinite(val) or val < 0.0 or (raw != 0.0 and val == 0.0):
                raise ValueError(f"Invalid {type(pr).__name__} {name}={raw} in {prec.name}")
            if name == "vol_min_ratio" and val >= 1.0:
                raise ValueError(f"{type(pr).__name__} vol_min_ratio must be < 1.0 in {prec.name}")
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


def solid_stress_invariants(stress: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equivalent stress and pressure for one batch of Cauchy stress tensors."""
    sig = np.asarray(stress, dtype=np.float64)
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
    return vm, pressure


def extract_solid_cell_fields(block_state: Any) -> Dict[str, np.ndarray]:
    """Extract common Cauchy-stress cell diagnostics for 3D solid element blocks."""
    vm, pressure = solid_stress_invariants(block_state.stress.numpy())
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
