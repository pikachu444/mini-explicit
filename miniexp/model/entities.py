# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure-Python mesh block, boundary condition, and output IR (Warp-free)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from miniexp.model import properties as _properties
from miniexp.model.material_base import FailureModel, Material
from miniexp.model.materials import LAW_PLASTIC_STATE_COLS, _validate_failure_state_cols
from miniexp.model.properties import ELEM_NODE_COUNTS, Property, shell_hourglass_columns


__all__ = [
    *_properties.__all__, "Part", "ElementMesh", "ElementBlock", "PointMass", "BoundaryCondition",
    "InitialVelocity", "ConcentratedLoad", "RigidWall", "OutputRequest", "Material", "FailureModel",
]


def __getattr__(name: str) -> Any:
    """Keep legacy property imports working without coupling entities to subclasses."""
    if name in _properties.__all__:
        return getattr(_properties, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _check_int32_id(val: int, label: str, ctx: str = "") -> int:
    if isinstance(val, bool) or not isinstance(val, Integral):
        raise ValueError(f"{label} must be an integer, got {val!r}")
    val = int(val)
    if not -2147483648 <= val <= 2147483647:
        raise ValueError(f"{label}={val} outside signed int32 range{f' in {ctx}' if ctx else ''}")
    return val


def _integer_array(values: Sequence | np.ndarray, label: str) -> np.ndarray:
    if not isinstance(values, np.ndarray):  # Mixed bool/int sequences promote to integers.
        for x in np.asarray(values, dtype=object).flat:
            if isinstance(x, (bool, np.bool_)) or (isinstance(x, np.ndarray) and x.dtype.kind == "b"):
                raise ValueError(f"{label} must contain integers, got a boolean")
    arr = np.asarray(values)
    if arr.dtype.kind not in "iu":
        raise ValueError(f"{label} must have integer dtype, got {arr.dtype}")
    return arr


def _as_checked_int32(values: Sequence | np.ndarray, label: str, *, copy: bool = True) -> np.ndarray:
    arr = _integer_array(values, label)
    if arr.size:
        _check_int32_id(int(arr.min()), label)
        _check_int32_id(int(arr.max()), label)
    return arr.astype(np.int32, order="C", copy=copy)


def _explicit_ids(values: Sequence[int] | np.ndarray, count: int, label: str) -> np.ndarray:
    """Preserve original deck IDs as signed int64 without truncation or wraparound."""
    arr = _integer_array(values, label)
    if arr.shape != (count,):
        raise ValueError(f"{label} must have shape ({count},), got {arr.shape}")
    if arr.dtype.kind == "u" and arr.size and int(arr.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{label} outside signed int64 range")
    return arr.astype(np.int64, copy=False)


def _validate_node_indices(arr: np.ndarray, n_nodes: int, label: str) -> None:
    if arr.ndim != 1:
        raise ValueError(f"{label} node_indices must be 1D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{label} node_indices must have integer dtype, got {arr.dtype}")
    if arr.size > 0:
        mn = int(arr.min())
        mx = int(arr.max())
        if mn < 0 or mx >= n_nodes:
            raise ValueError(
                f"{label} node index out of bounds [0, {n_nodes - 1}] (min={mn}, max={mx})"
            )


@dataclass
class Part:
    """Links a group of elements to a property and its optional material."""

    part_id: int
    name: str
    material_id: Optional[int]
    property_id: int


@dataclass
class ElementMesh:
    """Elements of one topological type belonging to one part."""

    elem_type: str
    part_id: int
    conn: np.ndarray  # shape (n_elem, nodes_per_elem), int32, 0-based node indices
    elem_ids: Optional[np.ndarray] = None  # optional 1-based original deck IDs
    orientations: Optional[np.ndarray] = None

    def validate_orientations(self) -> None:
        if self.orientations is not None:
            shape = (len(self.conn), 3)
            if self.orientations.shape != shape or not np.isfinite(self.orientations).all():
                raise ValueError(f"orientations must be finite with shape {shape} in part {self.part_id}")

    def validate_projection(self, nodes: np.ndarray, reference: np.ndarray) -> None:
        """OpenCourant starter/source/elements/shell/coque/corthdir.F, lines 134-151."""
        for start in range(0, len(self.conn), 65536):
            xyz = nodes[self.conn[start:start + 65536]]
            # Quad diagonal cross product has the same normal as the BT bisector frame.
            a = xyz[:, 2] - xyz[:, 0]
            b = xyz[:, 3] - xyz[:, 1] if self.elem_type == "shell4" else xyz[:, 0] - xyz[:, 1]
            for edge in (a, b):
                scale = np.max(np.abs(edge), axis=1, keepdims=True)
                edge /= np.where(scale > 0, scale, 1)
            normal = np.cross(a, b)
            length = np.linalg.norm(normal, axis=1)
            if np.any((length == 0) | (np.linalg.norm(np.cross(normal, reference), axis=1)
                                       < 1e-3 * length)):
                raise ValueError(f"Shell reference has insufficient in-plane projection "
                                 f"in part {self.part_id}")


@dataclass
class ElementBlock:
    """Elements grouped by (elem_type, material_law_type, failure_type, formulation) for zero-branch kernels."""

    elem_type: str
    law_type: Optional[str]
    failure_type: Optional[str]
    conn: np.ndarray  # (N_block, npe), int32
    part_ids: np.ndarray  # (N_block,), int32
    mat_ids: np.ndarray  # (N_block,), int32
    prop_ids: np.ndarray  # (N_block,), int32
    materials: Dict[int, Material]
    properties: Dict[int, Property]
    elem_ids: np.ndarray  # (N_block,), int64
    failures: Dict[int, FailureModel] = field(default_factory=dict)
    formulation: int = 0
    orientations: Optional[np.ndarray] = None

    @property
    def has_rotational_dofs(self) -> bool:
        return any(p.has_rotational_dofs for p in self.properties.values())

    def estimate_block_bytes(self, fsize: int) -> int:
        """Validate the shared layout once before sizing the whole block."""
        if not self.properties:
            raise ValueError(f"ElementBlock {self.elem_type!r} has no properties")
        first = next(iter(self.properties.values()))
        for prop in self.properties.values():
            if type(prop) is not type(first):
                raise ValueError(f"Mixed property types in {self.elem_type} block")
            if prop.formulation_for(self.elem_type) != self.formulation:
                raise ValueError(f"Inconsistent {self.elem_type} formulation for property {prop.prop_id}")
        if not first.requires_material and (
            self.law_type is not None or self.failure_type is not None
            or self.materials or self.failures or np.any(self.mat_ids)
        ):
            raise ValueError(f"{self.elem_type} formulation {self.formulation} cannot use materials or failures")
        # Layout-only queries can size hypothetical combinations. Once actual
        # criteria are attached, enforce the same state contract as packing.
        if self.failures:
            if self.failures.keys() != self.materials.keys():
                raise ValueError("ElementBlock failure keys must match its materials")
            for key, failure in self.failures.items():
                mid = _check_int32_id(key, "failure key")
                material = self.materials[key]
                if (mid != _check_int32_id(failure.mat_id, "failure mat_id")
                        or mid != _check_int32_id(material.mat_id, "material mat_id")):
                    raise ValueError(f"Inconsistent ElementBlock mat_id for failure key {mid}")
                if failure.fail_type != self.failure_type or material.law_type != self.law_type:
                    raise ValueError(f"Inconsistent ElementBlock material or failure type for mat_id={mid}")
                _validate_failure_state_cols(
                    self.law_type, LAW_PLASTIC_STATE_COLS[self.law_type], failure.fail_type,
                )
        return first.estimate_block_bytes(self, fsize)

    def fixed_material_bytes(self, fsize: int) -> int:
        # Largest padded structs: 31 scalar slots for material, six for failure.
        # Density is float64. Non-tabulated blocks keep two one-entry auxiliary arrays.
        return len(self.materials) * ((31 + 6) * fsize + 8) + fsize + 4

    @property
    def type1_integration(self) -> bool:
        """The integration rule is specialized once per homogeneous shell block."""
        rule = next(iter(self.properties.values())).type1_integration
        if any(p.type1_integration != rule for p in self.properties.values()):
            raise ValueError("Mixed shell integration rules in one block")
        return rule

    @property
    def has_section_viscosity(self) -> bool:
        return any(p.dm for p in self.properties.values()) or any(
            mat.has_membrane_viscosity for mat in self.materials.values()
        )

    def shell_property_bytes(self, fsize: int) -> int:
        """Include struct alignment and any per-element orientation and viscosity."""
        if not any(mat.is_plane_stress for mat in self.materials.values()):
            history = 3 * len(self.conn) if self.has_section_viscosity else 0
            return (8 * len(self.properties) + history) * fsize  # seven scalars and padded int32
        vectors = 2 if self.has_section_viscosity else 1
        # Oriented properties store 7 scalars, a vector, 18x4 quadrature and two int32.
        return vectors * 3 * len(self.conn) * fsize + (82 * fsize + 8) * len(self.properties)


@dataclass
class PointMass:
    """Concentrated nodal translational masses."""

    node_indices: np.ndarray  # int32
    masses: np.ndarray  # float64


@dataclass
class BoundaryCondition:
    """Translational/rotational SPC constraints on a node set."""

    node_indices: np.ndarray  # int32
    fix_x: bool = False
    fix_y: bool = False
    fix_z: bool = False
    fix_rx: bool = False
    fix_ry: bool = False
    fix_rz: bool = False


@dataclass
class InitialVelocity:
    """Initial translational and optional rotational velocity on a node set."""

    node_indices: np.ndarray  # int32
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    wx: float = 0.0
    wy: float = 0.0
    wz: float = 0.0
    set_trans: bool = True
    set_rot: bool = False


@dataclass
class ConcentratedLoad:
    """External force per node, optionally scaled by a time curve."""

    node_indices: np.ndarray  # int32
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0
    curve_id: Optional[int] = None


@dataclass
class RigidWall:
    """Infinite or circular planar rigid wall (OpenCourant /RWALL/PLANE).

    Feasible region is `(x - origin) . normal >= 0`, with unit `normal`.
    """

    origin: Tuple[float, float, float]
    normal: Tuple[float, float, float]
    friction: float = 0.0
    node_indices: Optional[np.ndarray] = None  # None -> applies to all nodes
    radius: Optional[float] = None
    wall_id: int = 1


@dataclass
class OutputRequest:
    """Simulation runtime control and output trigger settings."""

    t_end: float
    cfl: float = 0.9
    dt_init: Optional[float] = None
    dt_max: Optional[float] = None
    dt_min_abort: float = 1e-18
    dt_vtk: Optional[float] = None
    dt_history: Optional[float] = None
    output_dir: Optional[str] = None
    max_cycles: Optional[int] = None

    def validate(self) -> None:
        if not math.isfinite(self.t_end) or self.t_end < 0.0:
            raise ValueError(f"OutputRequest.t_end must be finite and >= 0, got {self.t_end}")
        if not math.isfinite(self.cfl) or self.cfl <= 0.0:
            raise ValueError(f"OutputRequest.cfl must be finite and > 0, got {self.cfl}")
        for name in ("dt_init", "dt_max", "dt_min_abort"):
            value = getattr(self, name)
            if value is None and name != "dt_min_abort":
                continue
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"OutputRequest.{name} must be finite and > 0, got {value}")
        if self.max_cycles is not None and self.max_cycles < 0:
            raise ValueError(f"OutputRequest.max_cycles must be >= 0, got {self.max_cycles}")
