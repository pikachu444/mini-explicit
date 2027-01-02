# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Model container holding nodes, materials, properties, BCs, and validation."""

from __future__ import annotations

from functools import cache
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from miniexp.model.contact import PenaltyContact
from miniexp.model.edge_contact import EdgeContact
from miniexp.model.tied import TiedContact, TiedMapping, build_tied_mapping
from miniexp.model.entities import (
    BoundaryCondition, ConcentratedLoad, ELEM_NODE_COUNTS, ElementBlock, ElementMesh,
    InitialVelocity, OutputRequest, Part, PointMass, Property, RigidWall,
    _as_checked_int32, _check_int32_id, _explicit_ids, _validate_node_indices,
)
from miniexp.model.material_base import Curve
from miniexp.model.loads import GravityLoad, PressureLoad
from miniexp.model.rigid import RigidBody, validate_rigid_bodies
from miniexp.model.motion import NodeHistoryRequest, PrescribedMotion, validate_motion_requests
from miniexp.model.materials import FailureModel, LAW_PLASTIC_STATE_COLS, Material, _validate_failure_state_cols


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
        self.gravity_loads: List[GravityLoad] = []
        self.pressure_loads: List[PressureLoad] = []
        self.motions: List[PrescribedMotion] = []
        self.node_histories: List[NodeHistoryRequest] = []
        self.rigid_bodies: List[RigidBody] = []
        self.rigid_walls: List[RigidWall] = []
        self.contacts: List[PenaltyContact | EdgeContact] = []
        self.ties: List[TiedContact] = []
        self.output: Optional[OutputRequest] = None

    @property
    def nodes(self) -> np.ndarray:
        if not self._nodes:
            return np.zeros((0, 3), dtype=np.float64)
        return np.vstack(self._nodes)

    def _gather_nodes(self, indices: np.ndarray) -> np.ndarray:
        """Gather checked indices without materializing every coordinate before planning."""
        if len(self._nodes) == 1:
            return self._nodes[0][indices]
        # Group by chunk in one sort. A mask per chunk would rescan every
        # requested corner for every call to add_node().
        flat = indices.ravel()
        order = np.argsort(flat)
        sorted_ids = flat[order].astype(np.intp, copy=False)
        coords = np.empty((flat.size, 3), dtype=np.float64)
        start = first = 0
        for chunk in self._nodes:
            if first == flat.size:
                break
            stop = start + len(chunk)
            if sorted_ids[first] < stop:
                last = int(np.searchsorted(sorted_ids, stop))
                coords[order[first:last]] = chunk[sorted_ids[first:last] - start]
                first = last
            start = stop
        return coords.reshape((*indices.shape, 3))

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
        if node_ids is not None:
            ids = _explicit_ids(node_ids, len(arr), "node_ids")
            self._node_ids = np.concatenate([self.node_ids, ids]) if start else ids
        elif self._node_ids is not None:
            next_id = int(self._node_ids.max()) + 1 if self._node_ids.size > 0 else 1
            extra = np.arange(next_id, next_id + arr.shape[0], dtype=np.int64)
            self._node_ids = np.concatenate([self._node_ids, extra])
        self._nodes.append(arr)
        return np.arange(start, start + arr.shape[0], dtype=np.int32)

    def add_node(self, x: float, y: float, z: float, node_id: Optional[int] = None) -> int:
        ids = [node_id] if node_id is not None else None
        return int(self.add_nodes([[x, y, z]], node_ids=ids)[0])

    def add_material(self, mat: Material) -> int:
        mat.mat_id = _check_int32_id(mat.mat_id, "material_id")
        if mat.mat_id in self.materials:
            raise ValueError(f"Duplicate material_id={mat.mat_id}")
        self.materials[mat.mat_id] = mat
        return mat.mat_id

    def add_curve(self, curve_id: int, x: Sequence[float] | np.ndarray,
                  y: Sequence[float] | np.ndarray, name: str = "") -> int:
        curve_id = _check_int32_id(curve_id, "curve_id")
        if curve_id in self.curves:
            raise ValueError(f"Duplicate curve_id={curve_id}")
        self.curves[curve_id] = Curve.from_arrays(curve_id, name, x, y)
        return curve_id

    def add_failure(self, fail: FailureModel) -> int:
        fail.fail_id = _check_int32_id(fail.fail_id, "fail_id")
        fail.mat_id = _check_int32_id(fail.mat_id, "material_id")
        if fail.mat_id in self.failures:
            raise ValueError(f"Duplicate failure model for material_id={fail.mat_id}")
        self.failures[fail.mat_id] = fail
        return fail.fail_id

    def add_property(self, prop: Property) -> int:
        prop.prop_id = _check_int32_id(prop.prop_id, "property_id")
        if prop.prop_id in self.properties:
            raise ValueError(f"Duplicate property_id={prop.prop_id}")
        self.properties[prop.prop_id] = prop
        return prop.prop_id

    def add_part(self, part: Part) -> int:
        part.part_id = _check_int32_id(part.part_id, "part_id")
        part.property_id = _check_int32_id(part.property_id, "property_id")
        if part.material_id is not None:
            part.material_id = _check_int32_id(part.material_id, "material_id")
        if part.part_id in self.parts:
            raise ValueError(f"Duplicate part_id={part.part_id}")
        self.parts[part.part_id] = part
        return part.part_id

    def add_elements(self, elem_type: str, part_id: int, conn: Sequence[Sequence[int]] | np.ndarray,
                     elem_ids: Optional[Sequence[int]] = None,
                     orientations: Optional[Sequence[Sequence[float]] | np.ndarray] = None) -> None:
        part_id = _check_int32_id(part_id, "part_id")
        c = _as_checked_int32(conn, "Connectivity")
        if c.ndim != 2:
            raise ValueError(f"Connectivity must be 2D, got shape {c.shape}")
        eids = _explicit_ids(elem_ids, len(c), "elem_ids") if elem_ids is not None else None
        mesh = ElementMesh(elem_type, part_id, c, eids)
        if orientations is not None:
            mesh.orientations = np.ascontiguousarray(orientations, dtype=np.float64)
            mesh.validate_orientations()
        self.element_meshes.append(mesh)

    def add_rigid_body(self, body_id: int, reference: int, node_indices: Sequence[int] | np.ndarray) -> None:
        """Bind mass-carrying nodes to a separate, massless center reference."""
        self.rigid_bodies.append(RigidBody(body_id, reference, _node_indices(node_indices, "RigidBody")))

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
                 fx: float = 0.0, fy: float = 0.0, fz: float = 0.0,
                 *, curve_id: Optional[int] = None) -> None:
        """Apply a force per node, optionally multiplied by a dimensionless curve.

        Curve abscissae are simulation times. Interpolate linearly between
        knots and hold the endpoint values outside the tabulated interval.
        Loads are sampled at the start of each step. Set dt_max to resolve
        the fastest load variation, especially for free point masses.
        """
        indices = _node_indices(node_indices, "ConcentratedLoad")
        self.loads.append(ConcentratedLoad(indices, float(fx), float(fy), float(fz), curve_id))

    def add_gravity(
        self, node_indices: Sequence[int] | np.ndarray,
        ax: float = 0., ay: float = 0., az: float = 0.,
        *, curve_id: int | None = None, time_scale: float = 1.,
    ) -> None:
        """Apply fixed global acceleration. time_scale multiplies curve times."""
        self.gravity_loads.append(GravityLoad(node_indices, ax, ay, az, curve_id, time_scale))

    def add_pressure(
        self, faces: Sequence[Sequence[int]] | np.ndarray, pressure: float,
        *, curve_id: int | None = None, time_scale: float = 1.,
    ) -> None:
        """Apply pressure along the current right-hand normal of ordered faces.

        Use four zero-based indices per face, repeating the last index for a
        triangle. time_scale multiplies curve times.
        """
        self.pressure_loads.append(PressureLoad(faces, pressure, curve_id, time_scale))

    def add_motion(
        self, node_indices: Sequence[int] | np.ndarray, axis: int, curve_id: int, *,
        kind: str, time_scale: float = 1., scale: float = 1.,
    ) -> None:
        """Prescribe global velocity or displacement on axis 0, 1 or 2.

        time_scale multiplies curve times and scale multiplies ordinates.
        Velocity is sampled at mid-step, displacement at the end of the drift.
        """
        nodes = _node_indices(node_indices, "PrescribedMotion")
        self.motions.append(PrescribedMotion(nodes, axis, curve_id, kind, time_scale, scale))

    def add_node_history(self, node_indices: Sequence[int] | np.ndarray, fields: Sequence[str]) -> None:
        """Sample displacement_x, velocity_x, reaction_x or their y/z equivalents."""
        nodes = _node_indices(node_indices, "NodeHistoryRequest")
        if isinstance(fields, str) or not isinstance(fields, Sequence):
            raise ValueError("Expected a sequence of node history field names")
        self.node_histories.append(NodeHistoryRequest(nodes, tuple(fields)))

    def add_tie(self, tie: TiedContact) -> None:
        if not isinstance(tie, TiedContact):
            raise ValueError("Model.add_tie requires a TiedContact")
        self.ties.append(tie)

    def build_tied_mapping(self) -> TiedMapping:
        """Resolve the current constraints from the undeformed geometry."""
        return build_tied_mapping(self)

    def add_contact(self, contact: PenaltyContact | EdgeContact) -> None:
        if not isinstance(contact, (PenaltyContact, EdgeContact)):
            raise ValueError("Model.add_contact requires a PenaltyContact or EdgeContact")
        self.contacts.append(contact)

    def contact_interface_ids(self) -> tuple[int, ...]:
        """Resolve diagnostic IDs in model order without modifying shared inputs."""
        explicit: set[int] = set()
        for contact in (*self.contacts, *self.ties):
            if contact.interface_id is not None:
                iid = _check_int32_id(contact.interface_id, "interface_id")
                if iid in explicit:
                    raise ValueError(f"Duplicate contact interface_id={iid}")
                explicit.add(iid)

        # Preserve unnamed interfaces' ordinals wherever possible. Reserve
        # all explicit IDs first, including those later in the input.
        fallback = len(self.contacts) + 1
        ids = []
        for ordinal, contact in enumerate(self.contacts, 1):
            if contact.interface_id is not None:
                ids.append(int(contact.interface_id))
            elif ordinal not in explicit:
                ids.append(ordinal)
            else:
                while fallback in explicit:
                    fallback += 1
                ids.append(_check_int32_id(fallback, "interface_id"))
                fallback += 1
        return tuple(ids)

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
            assigned_id = _check_int32_id(max((rw.wall_id for rw in self.rigid_walls), default=0) + 1, "wall_id")
        else:
            assigned_id = _check_int32_id(wall_id, "wall_id")
            if any(rw.wall_id == assigned_id for rw in self.rigid_walls):
                raise ValueError(f"Duplicate RigidWall wall_id={assigned_id}")
        self.rigid_walls.append(RigidWall(
            origin=(float(p0[0]), float(p0[1]), float(p0[2])), normal=n_unit,
            friction=float(friction), node_indices=nidx, radius=radius, wall_id=assigned_id,
        ))

    def _mesh_section(self, mesh: ElementMesh) -> tuple[Part, Property]:
        # Mutable IDs can alias dictionary keys (True == 1 == 1.0).
        pid = _check_int32_id(mesh.part_id, "part_id")
        if pid not in self.parts:
            raise ValueError(f"ElementMesh references unknown part_id={pid}")
        part = self.parts[pid]
        if _check_int32_id(part.part_id, "part_id") != pid:
            raise ValueError(f"Part {pid} has inconsistent part_id={part.part_id}")
        prop_id = _check_int32_id(part.property_id, "property_id")
        if prop_id not in self.properties:
            raise ValueError(f"Part {pid} references unknown property_id={prop_id}")
        prop = self.properties[prop_id]
        if _check_int32_id(prop.prop_id, "property_id") != prop_id:
            raise ValueError(f"Property {prop_id} has inconsistent property_id={prop.prop_id}")
        return part, prop

    def _section_material(self, part: Part, prop: Property, elem_type: str) -> Optional[Material]:
        mid = None if part.material_id is None else _check_int32_id(part.material_id, "material_id")
        if not prop.requires_material:
            if mid not in (None, 0):
                raise ValueError(f"Part {part.part_id} with {prop.prop_type} property cannot use material_id={mid}")
            return None
        if mid is not None and mid <= 0:
            raise ValueError(f"Part {part.part_id} requires a positive material_id, got material_id={mid}")
        if mid is None or mid not in self.materials:
            raise ValueError(f"Part {part.part_id} references unknown material_id={mid}")
        mat = self.materials[mid]
        if _check_int32_id(mat.mat_id, "material_id") != mid:
            raise ValueError(f"Material {mid} has inconsistent material_id={mat.mat_id}")
        if elem_type in ("tet10", "penta6"):
            if self.contacts or self.ties or self.rigid_bodies or self.rigid_walls or self.pressure_loads:
                raise ValueError(f"{elem_type} does not support contact, ties, rigid bodies or face pressure")
            if self._resolve_material_failure(mat) is not None:
                raise ValueError(f"{elem_type} requires a compatible elastic material without failure")
        mat.validate_section(elem_type, prop)
        return mat

    def build_element_blocks(self) -> List[ElementBlock]:
        """Group element meshes by (elem_type, material_law_type, failure_type, block_group_key)."""
        groups: dict[tuple[str, str | None, str | None, Any], tuple[int, list[tuple[ElementMesh, Material | None]]]] = {}
        rigid_nodes = {int(i) for body in self.rigid_bodies for i in body.node_indices}
        resolved: Dict[int, Optional[FailureModel]] = {}
        max_explicit_id = 0
        for mesh in self.element_meshes:
            if mesh.elem_ids is not None and mesh.elem_ids.size > 0:
                ids = _explicit_ids(mesh.elem_ids, len(mesh.conn), "elem_ids")
                max_explicit_id = max(max_explicit_id, int(ids.max()))
            part, prop = self._mesh_section(mesh)
            mat = self._section_material(part, prop, mesh.elem_type)
            if mesh.conn.shape[0] == 0:
                continue
            formulation = prop.formulation_for(mesh.elem_type)
            group_key = prop.block_group_key(mesh.elem_type)
            if rigid_nodes:
                # Maintain the same element ownership and order for contact and output.
                rigid = np.isin(mesh.conn[:, 0], list(rigid_nodes))
                if rigid.any() and not rigid.all():
                    raise ValueError("RigidBody requires separate rigid and deformable meshes")
                group_key = (group_key, bool(rigid[0]))
            if mat is not None and mat.mat_id not in resolved:
                resolved[mat.mat_id] = self._resolve_material_failure(mat)
            fail_obj = resolved[mat.mat_id] if mat is not None else None
            law_key = mat.law_type if mat is not None else None
            key = (mesh.elem_type, law_key, fail_obj.fail_type if fail_obj else None, group_key)
            if key not in groups:
                groups[key] = (formulation, [])
            groups[key][1].append((mesh, mat))

        blocks: List[ElementBlock] = []
        next_eid = max_explicit_id + 1
        for (elem_type, law_type, fail_type, _group_key), (formulation, meshes) in groups.items():
            conns, pids, mids, prids, eids = [], [], [], [], []
            orientations = [] if any(m.orientations is not None for m, _ in meshes) else None
            block_mats: Dict[int, Material] = {}
            block_props: Dict[int, Property] = {}
            block_fails: Dict[int, FailureModel] = {}
            for mesh, mat in meshes:
                n = mesh.conn.shape[0]
                part = self.parts[mesh.part_id]
                prop = self.properties[part.property_id]
                mid = mat.mat_id if mat is not None else 0
                if orientations is not None:
                    orientations.append(mesh.orientations if mesh.orientations is not None else np.zeros((n, 3)))
                conns.append(_as_checked_int32(mesh.conn, "Connectivity", copy=False))
                pids.append(np.full(n, part.part_id, dtype=np.int32))
                mids.append(np.full(n, mid, dtype=np.int32))
                prids.append(np.full(n, prop.prop_id, dtype=np.int32))
                if mesh.elem_ids is not None:
                    eids.append(mesh.elem_ids.astype(np.int64, copy=False))
                else:
                    eids.append(np.arange(next_eid, next_eid + n, dtype=np.int64))
                    next_eid += n
                block_props[prop.prop_id] = prop
                if mat is not None:
                    block_mats[mid] = mat
                    if (failure := resolved[mid]) is not None:
                        block_fails[mid] = failure
            blocks.append(ElementBlock(
                elem_type=elem_type, law_type=law_type, failure_type=fail_type, formulation=formulation,
                conn=np.ascontiguousarray(np.vstack(conns), dtype=np.int32),
                part_ids=np.concatenate(pids), mat_ids=np.concatenate(mids),
                prop_ids=np.concatenate(prids), elem_ids=np.concatenate(eids),
                materials=block_mats, properties=block_props, failures=block_fails,
                orientations=np.vstack(orientations) if orientations is not None else None,
            ))
        return blocks

    def _resolve_material_failure(self, mat: Material) -> Optional[FailureModel]:
        failure = mat.resolve_failure(self.failures.get(mat.mat_id))
        if failure is not None and mat.law_type in LAW_PLASTIC_STATE_COLS:
            _validate_failure_state_cols(mat.law_type, LAW_PLASTIC_STATE_COLS[mat.law_type], failure.fail_type)
        return failure

    def validate(self) -> None:
        if len(self.units) != 3 or not all(isinstance(u, str) and u.strip() for u in self.units):
            raise ValueError(f"Model.units must be a 3-tuple of non-empty strings, got {self.units!r}")
        n_nodes = self.num_nodes
        if n_nodes <= 0:
            raise ValueError("Model has no nodes")

        if self._node_ids is not None and np.unique(self._node_ids).size != self._node_ids.size:
            raise ValueError("Duplicate node IDs detected")

        for prop in self.properties.values():
            prop.validate()
            # Contact gaps and tied offsets currently use immutable reference
            # thickness. Do not mix them with a changing section.
            if getattr(prop, "variable_thickness", False) and (
                self.contacts or self.ties or self.rigid_bodies or self.rigid_walls
            ):
                raise ValueError("Ithick=1 is unsupported with contact, ties or rigid bodies")

        @cache
        def get_nodes() -> np.ndarray:
            return self.nodes

        seen_eids: set[int] = set()
        for mesh in self.element_meshes:
            part, prop = self._mesh_section(mesh)
            self._section_material(part, prop, mesh.elem_type)
            expected_npe = ELEM_NODE_COUNTS.get(mesh.elem_type)
            if expected_npe is not None and mesh.conn.shape[1:] != (expected_npe,):
                raise ValueError(f"Element type {mesh.elem_type!r} requires {expected_npe} nodes per "
                                 f"element, got shape {mesh.conn.shape} in part {mesh.part_id}")
            conn = _as_checked_int32(mesh.conn, "Connectivity", copy=False)
            if conn.size > 0:
                if conn.min() < 0 or conn.max() >= n_nodes:
                    raise ValueError(
                        f"Element connectivity out of bounds [0, {n_nodes - 1}] "
                        f"in part {mesh.part_id}"
                    )
            prop.validate_for_element(mesh.elem_type, mesh, get_nodes)
            mesh.validate_orientations()
            if mesh.elem_ids is not None:
                for eid in _explicit_ids(mesh.elem_ids, len(mesh.conn), "elem_ids"):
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

        for iv in self.initial_velocities:
            _validate_node_indices(iv.node_indices, n_nodes, "InitialVelocity")
            if not all(math.isfinite(c) for c in (iv.vx, iv.vy, iv.vz, iv.wx, iv.wy, iv.wz)):
                raise ValueError("InitialVelocity components must be finite")

        for ld in self.loads:
            _validate_node_indices(ld.node_indices, n_nodes, "ConcentratedLoad")
            if not (math.isfinite(ld.fx) and math.isfinite(ld.fy) and math.isfinite(ld.fz)):
                raise ValueError("ConcentratedLoad components must be finite")
            if ld.curve_id is not None:
                cid = _check_int32_id(ld.curve_id, "ConcentratedLoad curve_id")
                if cid not in self.curves:
                    raise ValueError(f"ConcentratedLoad references unknown curve_id={cid}")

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

        if self.gravity_loads or self.pressure_loads:
            if self.rigid_bodies or self.ties:
                raise ValueError("Gravity and pressure do not support rigid bodies or ties")
            if (self.failures or any(self._resolve_material_failure(m) is not None
                                     for m in self.materials.values())
                    or any(p.has_deletion_limits for p in self.properties.values())):
                raise ValueError("Gravity and pressure do not support element deletion")
            for gravity in self.gravity_loads:
                gravity.validate(self)
            for pressure in self.pressure_loads:
                pressure.validate(self)

        validate_motion_requests(self)
        self.contact_interface_ids()
        for contact in self.contacts:
            contact.validate(self)

        validate_rigid_bodies(self)
        seen_wids: set[int] = set()
        for rw in self.rigid_walls:
            if rw.wall_id in seen_wids:
                raise ValueError(f"Duplicate RigidWall wall_id={rw.wall_id}")
            seen_wids.add(rw.wall_id)
            if rw.node_indices is not None:
                _validate_node_indices(rw.node_indices, n_nodes, f"RigidWall({rw.wall_id})")
            if rw.radius is not None and (not math.isfinite(rw.radius) or rw.radius <= 0.0):
                raise ValueError(f"RigidWall radius must be positive and finite, got {rw.radius}")

        if self.ties:
            self.build_tied_mapping()

        if self.output is not None:
            self.output.validate()
