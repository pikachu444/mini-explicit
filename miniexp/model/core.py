# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Model container holding nodes, materials, properties, BCs, and validation."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from miniexp.model.entities import (
    BoundaryCondition, ConcentratedLoad, ELEM_NODE_COUNTS, ElementBlock, ElementMesh,
    InitialVelocity, OutputRequest, Part, PointMass, Property, RigidWall,
    ROTATIONAL_ELEM_TYPES, ShellProperty, _check_int32_id, _validate_node_indices,
)
from miniexp.model.material_base import Curve
from miniexp.model.materials import FailureModel, LAW_PLASTIC_STATE_COLS, Material, _validate_failure_state_cols


def _as_checked_int32(values: Sequence | np.ndarray, label: str, *, copy: bool = True) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind not in "iu":
        raise ValueError(f"{label} must have integer dtype, got {arr.dtype}")
    if not isinstance(values, np.ndarray):  # NumPy promotes mixed bool/int sequences to integers.
        if any(isinstance(x, (bool, np.bool_)) for x in np.asarray(values, dtype=object).flat):
            raise ValueError(f"{label} must contain integers, got a boolean")
    if arr.size:
        _check_int32_id(int(arr.min()), label)
        _check_int32_id(int(arr.max()), label)
    return arr.astype(np.int32, order="C", copy=copy)


def _node_indices(values: Sequence[int] | np.ndarray, label: str) -> np.ndarray:
    indices = _as_checked_int32(values, f"{label} node_indices")
    if indices.ndim != 1:
        raise ValueError(f"{label} node_indices must be a 1D integer array")
    return indices


class Model:
    """General-purpose explicit FEM model independent of input format or benchmark."""

    def __init__(self, title: str = "miniexp_model") -> None:
        self.title = title
        self.units: Tuple[str, str, str] = ("kg", "m", "s")
        self.source_units: Optional[Tuple[str, str, str]] = None
        self._nodes: List[np.ndarray] = []
        self._node_ids: Optional[np.ndarray] = None
        self.materials: Dict[int, Material] = {}
        self.properties: Dict[int, Property] = {}
        self.parts: Dict[int, Part] = {}
        self.curves: Dict[int, Curve] = {}
        self.failures: Dict[int, FailureModel] = {}
        self.element_meshes: List[ElementMesh] = []
        self.point_masses: List[PointMass] = []
        self.bcs: List[BoundaryCondition] = []
        self.initial_velocities: List[InitialVelocity] = []
        self.loads: List[ConcentratedLoad] = []
        self.rigid_walls: List[RigidWall] = []
        self.output: Optional[OutputRequest] = None

    @property
    def nodes(self) -> np.ndarray:
        if not self._nodes:
            return np.zeros((0, 3), dtype=np.float64)
        return np.vstack(self._nodes)

    @property
    def node_ids(self) -> np.ndarray:
        if self._node_ids is not None:
            return self._node_ids
        return np.arange(1, self.num_nodes + 1, dtype=np.int64)

    @property
    def num_nodes(self) -> int:
        return sum(chunk.shape[0] for chunk in self._nodes)

    def add_nodes(
        self,
        coords: Sequence[Sequence[float]] | np.ndarray,
        node_ids: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected node coordinates of shape (N, 3), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Node coordinates must be finite")
        start = self.num_nodes
        self._nodes.append(arr)
        if node_ids is not None:
            ids = np.asarray(node_ids, dtype=np.int64)
            if ids.ndim != 1 or ids.shape[0] != arr.shape[0]:
                raise ValueError(
                    f"node_ids length {ids.shape} does not match coords count {arr.shape[0]}"
                )
            previous = self._node_ids
            if previous is None:
                previous = np.arange(1, start + 1, dtype=np.int64)
            self._node_ids = np.concatenate([previous, ids]) if start else ids
        elif self._node_ids is not None:
            next_id = int(self._node_ids.max()) + 1 if self._node_ids.size > 0 else 1
            extra = np.arange(next_id, next_id + arr.shape[0], dtype=np.int64)
            self._node_ids = np.concatenate([self._node_ids, extra])
        return np.arange(start, start + arr.shape[0], dtype=np.int32)

    def add_node(self, x: float, y: float, z: float, node_id: Optional[int] = None) -> int:
        ids = [node_id] if node_id is not None else None
        return int(self.add_nodes([[x, y, z]], node_ids=ids)[0])

    def add_material(self, mat: Material) -> int:
        if mat.mat_id in self.materials:
            raise ValueError(f"Duplicate material_id={mat.mat_id}")
        self.materials[mat.mat_id] = mat
        return mat.mat_id

    def add_curve(self, curve_id: int, x: Sequence[float] | np.ndarray,
                  y: Sequence[float] | np.ndarray, name: str = "") -> int:
        if curve_id in self.curves:
            raise ValueError(f"Duplicate curve_id={curve_id}")
        self.curves[curve_id] = Curve.from_arrays(curve_id, name, x, y)
        return curve_id

    def add_failure(self, fail: FailureModel) -> int:
        if fail.mat_id in self.failures:
            raise ValueError(f"Duplicate failure model for material_id={fail.mat_id}")
        self.failures[fail.mat_id] = fail
        return fail.fail_id

    def add_property(self, prop: Property) -> int:
        if prop.prop_id in self.properties:
            raise ValueError(f"Duplicate property_id={prop.prop_id}")
        self.properties[prop.prop_id] = prop
        return prop.prop_id

    def add_part(self, part: Part) -> int:
        if part.part_id in self.parts:
            raise ValueError(f"Duplicate part_id={part.part_id}")
        self.parts[part.part_id] = part
        return part.part_id

    def add_elements(self, elem_type: str, part_id: int, conn: Sequence[Sequence[int]] | np.ndarray,
                     elem_ids: Optional[Sequence[int]] = None) -> None:
        c = _as_checked_int32(conn, "Connectivity")
        if c.ndim != 2:
            raise ValueError(f"Connectivity must be 2D, got shape {c.shape}")
        eids = np.asarray(elem_ids, dtype=np.int64) if elem_ids is not None else None
        if eids is not None and (eids.ndim != 1 or eids.shape[0] != c.shape[0]):
            raise ValueError(
                f"elem_ids shape {eids.shape} does not match element count {c.shape[0]}"
            )
        self.element_meshes.append(ElementMesh(elem_type, part_id, c, eids))

    def add_point_mass(self, node_indices: Sequence[int] | np.ndarray,
                       masses: float | Sequence[float] | np.ndarray) -> None:
        indices = _node_indices(node_indices, "PointMass")
        if np.ndim(masses) == 0:
            m = np.full(len(indices), float(masses), dtype=np.float64)
        else:
            m = np.asarray(masses, dtype=np.float64).copy()
        self.point_masses.append(PointMass(indices, m))

    def add_bc(
        self, node_indices: Sequence[int] | np.ndarray,
        fix_x: bool = False, fix_y: bool = False, fix_z: bool = False,
        fix_rx: bool = False, fix_ry: bool = False, fix_rz: bool = False,
    ) -> None:
        indices = _node_indices(node_indices, "BoundaryCondition")
        self.bcs.append(BoundaryCondition(indices, fix_x, fix_y, fix_z, fix_rx, fix_ry, fix_rz))

    def add_inivel(
        self, node_indices: Sequence[int] | np.ndarray,
        vx: Optional[float] = None, vy: Optional[float] = None, vz: Optional[float] = None,
        wx: Optional[float] = None, wy: Optional[float] = None, wz: Optional[float] = None,
    ) -> None:
        indices = _node_indices(node_indices, "InitialVelocity")
        has_t = any(c is not None for c in (vx, vy, vz))
        has_r = any(c is not None for c in (wx, wy, wz))
        values = (0.0 if c is None else float(c) for c in (vx, vy, vz, wx, wy, wz))
        self.initial_velocities.append(
            InitialVelocity(indices, *values, set_trans=has_t or not has_r, set_rot=has_r)
        )

    def add_load(self, node_indices: Sequence[int] | np.ndarray,
                 fx: float = 0.0, fy: float = 0.0, fz: float = 0.0) -> None:
        indices = _node_indices(node_indices, "ConcentratedLoad")
        self.loads.append(ConcentratedLoad(indices, float(fx), float(fy), float(fz)))

    def add_rwall(
        self, origin: Tuple[float, float, float], normal: Tuple[float, float, float],
        friction: float = 0.0, node_indices: Optional[Sequence[int] | np.ndarray] = None,
        radius: Optional[float] = None, wall_id: Optional[int] = None,
    ) -> None:
        p0 = np.asarray(origin, dtype=np.float64)
        n_vec = np.asarray(normal, dtype=np.float64)
        if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(n_vec))):
            raise ValueError("RigidWall origin and normal must be finite")
        norm = float(np.linalg.norm(n_vec))
        if norm <= 0.0:
            raise ValueError("RigidWall normal must be non-zero")
        if not math.isfinite(friction) or friction < 0.0:
            raise ValueError(f"RigidWall friction must be finite and >= 0, got {friction}")
        n_unit = tuple((n_vec / norm).tolist())
        nidx = _node_indices(node_indices, "RigidWall") if node_indices is not None else None
        if wall_id is None:
            assigned_id = (max((rw.wall_id for rw in self.rigid_walls), default=0) + 1)
        else:
            assigned_id = int(wall_id)
            if any(rw.wall_id == assigned_id for rw in self.rigid_walls):
                raise ValueError(f"Duplicate RigidWall wall_id={assigned_id}")
        self.rigid_walls.append(RigidWall(
            origin=(float(p0[0]), float(p0[1]), float(p0[2])), normal=n_unit,
            friction=float(friction), node_indices=nidx, radius=radius, wall_id=assigned_id,
        ))

    def build_element_blocks(self) -> List[ElementBlock]:
        """Group element meshes by (elem_type, material_law_type, failure_type, formulation)."""
        groups: Dict[Tuple[str, str, Optional[str], int], List[ElementMesh]] = {}
        resolved: Dict[int, Optional[FailureModel]] = {}
        max_explicit_id = 0
        for mesh in self.element_meshes:
            if mesh.elem_ids is not None and mesh.elem_ids.size > 0:
                max_explicit_id = max(max_explicit_id, int(mesh.elem_ids.max()))
            if mesh.conn.shape[0] == 0:
                continue
            part = self.parts[mesh.part_id]
            mat = self.materials[part.material_id]
            mat.validate_section(mesh.elem_type, self.properties[part.property_id])
            if mat.mat_id not in resolved:
                resolved[mat.mat_id] = self._resolve_material_failure(mat)
            fail_obj = resolved[mat.mat_id]
            formulation = 0
            if mesh.elem_type in ROTATIONAL_ELEM_TYPES:
                prop = self.properties[part.property_id]
                if not isinstance(prop, ShellProperty):
                    raise ValueError(f"{mesh.elem_type} requires a ShellProperty")
                formulation = int(prop.ishell if mesh.elem_type == "shell4" else prop.ish3n)
            key = (mesh.elem_type, mat.law_type, fail_obj.fail_type if fail_obj else None, formulation)
            groups.setdefault(key, []).append(mesh)

        blocks: List[ElementBlock] = []
        next_eid = max_explicit_id + 1
        for (elem_type, law_type, fail_type, formulation), meshes in groups.items():
            conns, pids, mids, prids, eids = [], [], [], [], []
            block_mats: Dict[int, Material] = {}
            block_props: Dict[int, Property] = {}
            block_fails: Dict[int, FailureModel] = {}
            for mesh in meshes:
                n = mesh.conn.shape[0]
                part = self.parts[mesh.part_id]
                mat = self.materials[part.material_id]
                prop = self.properties[part.property_id]
                fail_obj = resolved[mat.mat_id]
                conns.append(mesh.conn)
                pids.append(np.full(n, _check_int32_id(part.part_id, "part_id"), dtype=np.int32))
                mids.append(np.full(n, _check_int32_id(mat.mat_id, "mat_id"), dtype=np.int32))
                prids.append(np.full(n, _check_int32_id(prop.prop_id, "prop_id"), dtype=np.int32))
                if mesh.elem_ids is not None:
                    eids.append(mesh.elem_ids.astype(np.int64, copy=True))
                else:
                    eids.append(np.arange(next_eid, next_eid + n, dtype=np.int64))
                    next_eid += n
                block_mats[mat.mat_id] = mat
                block_props[prop.prop_id] = prop
                if fail_obj is not None:
                    block_fails[mat.mat_id] = fail_obj
            blocks.append(ElementBlock(
                elem_type=elem_type, law_type=law_type, failure_type=fail_type, formulation=formulation,
                conn=np.ascontiguousarray(np.vstack(conns), dtype=np.int32),
                part_ids=np.concatenate(pids), mat_ids=np.concatenate(mids),
                prop_ids=np.concatenate(prids), elem_ids=np.concatenate(eids),
                materials=block_mats, properties=block_props, failures=block_fails,
            ))
        return blocks

    def _resolve_material_failure(self, mat: Material) -> Optional[FailureModel]:
        return mat.resolve_failure(self.failures.get(mat.mat_id))

    def validate(self) -> None:
        if len(self.units) != 3 or not all(isinstance(u, str) and u.strip() for u in self.units):
            raise ValueError(f"Model.units must be a 3-tuple of non-empty strings, got {self.units!r}")
        n_nodes = self.num_nodes
        if n_nodes <= 0:
            raise ValueError("Model has no nodes")

        if self._node_ids is not None and np.unique(self._node_ids).size != self._node_ids.size:
            raise ValueError("Duplicate node IDs detected")

        seen_eids: set[int] = set()
        coordinates = None
        for mesh in self.element_meshes:
            if mesh.part_id not in self.parts:
                raise ValueError(f"ElementMesh references unknown part_id={mesh.part_id}")
            part = self.parts[mesh.part_id]
            if part.material_id not in self.materials:
                raise ValueError(f"Part {part.part_id} references unknown material_id={part.material_id}")
            if part.property_id not in self.properties:
                raise ValueError(f"Part {part.part_id} references unknown property_id={part.property_id}")
            prop = self.properties[part.property_id]
            self.materials[part.material_id].validate_section(mesh.elem_type, prop)
            if mesh.elem_type in ROTATIONAL_ELEM_TYPES and not isinstance(prop, ShellProperty):
                raise ValueError(f"{mesh.elem_type} requires a ShellProperty")
            if mesh.elem_type in ("hex8", "tet4") and isinstance(prop, ShellProperty):
                raise ValueError(f"{mesh.elem_type} requires a solid property")
            expected_npe = ELEM_NODE_COUNTS.get(mesh.elem_type)
            if expected_npe is not None and mesh.conn.shape[1] != expected_npe:
                raise ValueError(f"Element type {mesh.elem_type!r} requires {expected_npe} nodes per "
                                 f"element, got {mesh.conn.shape[1]} in part {mesh.part_id}")
            if mesh.conn.size > 0:
                if int(mesh.conn.min()) < 0 or int(mesh.conn.max()) >= n_nodes:
                    raise ValueError(
                        f"Element connectivity out of bounds [0, {n_nodes - 1}] "
                        f"in part {mesh.part_id}"
                    )
                if isinstance(prop, ShellProperty) and prop.reference is not None:
                    if coordinates is None:
                        coordinates = self.nodes
                    mesh.validate_projection(coordinates, prop.unit_reference())
            if mesh.elem_ids is not None:
                if mesh.elem_ids.ndim != 1 or mesh.elem_ids.shape[0] != mesh.conn.shape[0]:
                    raise ValueError(f"Invalid elem_ids length in part {mesh.part_id}")
                for eid in mesh.elem_ids:
                    ei = int(eid)
                    if ei in seen_eids:
                        raise ValueError(f"Duplicate element ID {ei}")
                    seen_eids.add(ei)

        for pm in self.point_masses:
            _validate_node_indices(pm.node_indices, n_nodes, "PointMass")
            if pm.masses.ndim != 1 or pm.masses.shape[0] != pm.node_indices.shape[0]:
                raise ValueError(
                    f"PointMass masses shape {pm.masses.shape} does not match "
                    f"node_indices shape {pm.node_indices.shape}"
                )
            if pm.masses.size > 0:
                if not np.all(np.isfinite(pm.masses)):
                    raise ValueError("PointMass masses must be finite")
                if np.any(pm.masses <= 0.0):
                    raise ValueError("PointMass masses must be strictly positive")

        for bc in self.bcs:
            _validate_node_indices(bc.node_indices, n_nodes, "BoundaryCondition")

        for prop in self.properties.values():
            if isinstance(prop, ShellProperty):
                prop.validate()

        for iv in self.initial_velocities:
            _validate_node_indices(iv.node_indices, n_nodes, "InitialVelocity")
            if not all(math.isfinite(c) for c in (iv.vx, iv.vy, iv.vz, iv.wx, iv.wy, iv.wz)):
                raise ValueError("InitialVelocity components must be finite")

        for ld in self.loads:
            _validate_node_indices(ld.node_indices, n_nodes, "ConcentratedLoad")
            if not (math.isfinite(ld.fx) and math.isfinite(ld.fy) and math.isfinite(ld.fz)):
                raise ValueError("ConcentratedLoad components must be finite")

        for mid, mat in self.materials.items():
            mat.validate()
            mat.validate_with_failure(self.failures.get(mid))

        for mid, fm in self.failures.items():
            if mid not in self.materials:
                raise ValueError(f"FailureModel {fm.fail_id} references unknown mat_id={mid}")
            mat = self.materials[mid]
            n_state = LAW_PLASTIC_STATE_COLS.get(mat.law_type)
            if n_state is not None:
                _validate_failure_state_cols(mat.law_type, n_state, fm.fail_type)
            fm.validate()

        seen_wids: set[int] = set()
        for rw in self.rigid_walls:
            if rw.wall_id in seen_wids:
                raise ValueError(f"Duplicate RigidWall wall_id={rw.wall_id}")
            seen_wids.add(rw.wall_id)
            if rw.node_indices is not None:
                _validate_node_indices(rw.node_indices, n_nodes, f"RigidWall({rw.wall_id})")
            if rw.radius is not None and (not math.isfinite(rw.radius) or rw.radius <= 0.0):
                raise ValueError(f"RigidWall radius must be positive and finite, got {rw.radius}")

        if self.output is not None:
            out = self.output
            if not math.isfinite(out.t_end) or out.t_end < 0.0:
                raise ValueError(f"OutputRequest.t_end must be finite and >= 0, got {out.t_end}")
            if not math.isfinite(out.cfl) or out.cfl <= 0.0:
                raise ValueError(f"OutputRequest.cfl must be finite and > 0, got {out.cfl}")
            for name in ("dt_init", "dt_max", "dt_min_abort"):
                value = getattr(out, name)
                if value is None and name != "dt_min_abort":
                    continue
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError(f"OutputRequest.{name} must be finite and > 0, got {value}")
            if out.max_cycles is not None and out.max_cycles < 0:
                raise ValueError(f"OutputRequest.max_cycles must be >= 0, got {out.max_cycles}")
