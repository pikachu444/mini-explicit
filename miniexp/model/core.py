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
    BoundaryCondition,
    ConcentratedLoad,
    ELEM_NODE_COUNTS,
    ElementBlock,
    ElementMesh,
    InitialVelocity,
    OutputRequest,
    Part,
    PointMass,
    Property,
    RigidWall,
    ROTATIONAL_ELEM_TYPES,
    ShellProperty,
    _check_int32_id,
    _validate_node_indices,
)
from miniexp.model.materials import (
    CompositeShellMaterial,
    CowperSymondsMaterial,
    Curve,
    ElasticMaterial,
    FailureModel,
    HillMaterial,
    HillTabMaterial,
    HyperelasticMaterial,
    JohnsonCookFailure,
    JohnsonCookMaterial,
    LAW_PLASTIC_STATE_COLS,
    MAX_OGDEN_TERMS,
    MAX_PRONY_TERMS,
    Material,
    PLANE_STRESS_LAWS,
    PlasticStrainFailure,
    TabulatedFoamMaterial,
    TabulatedPlasticMaterial,
    ViscoelasticMaterial,
    ZerilliArmstrongMaterial,
    _law36_zero_crossing,
    _rate_mode_code,
    _validate_failure_state_cols,
)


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
            if self._node_ids is None:
                if start == 0:
                    self._node_ids = ids
                else:
                    self._node_ids = np.concatenate(
                        [np.arange(1, start + 1, dtype=np.int64), ids]
                    )
            else:
                self._node_ids = np.concatenate([self._node_ids, ids])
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

    def add_curve(
        self,
        curve_id: int,
        x: Sequence[float] | np.ndarray,
        y: Sequence[float] | np.ndarray,
        name: str = "",
    ) -> int:
        if curve_id in self.curves:
            raise ValueError(f"Duplicate curve_id={curve_id}")
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        if xa.ndim != 1 or ya.ndim != 1 or xa.shape != ya.shape or xa.size < 2:
            raise ValueError(f"Curve {curve_id} requires matching 1D arrays with >= 2 points")
        if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
            raise ValueError(f"Curve {curve_id} values must be finite")
        if not np.all(np.diff(xa) > 0.0):
            raise ValueError(f"/FUNCT curve {curve_id} abscissae must be strictly increasing")
        self.curves[curve_id] = Curve(curve_id=curve_id, name=name or f"curve_{curve_id}", x=xa.copy(), y=ya.copy())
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

    def add_elements(
        self,
        elem_type: str,
        part_id: int,
        conn: Sequence[Sequence[int]] | np.ndarray,
        elem_ids: Optional[Sequence[int]] = None,
    ) -> None:
        c = np.asarray(conn)
        if c.ndim != 2:
            raise ValueError(f"Connectivity must be 2D, got shape {c.shape}")
        if not np.issubdtype(c.dtype, np.integer):
            raise ValueError(f"Connectivity must have integer dtype, got {c.dtype}")
        c = c.astype(np.int32, copy=True)
        eids = np.asarray(elem_ids, dtype=np.int64) if elem_ids is not None else None
        if eids is not None and (eids.ndim != 1 or eids.shape[0] != c.shape[0]):
            raise ValueError(
                f"elem_ids shape {eids.shape} does not match element count {c.shape[0]}"
            )
        self.element_meshes.append(
            ElementMesh(elem_type=elem_type, part_id=part_id, conn=c, elem_ids=eids)
        )

    def add_point_mass(
        self,
        node_indices: Sequence[int] | np.ndarray,
        masses: float | Sequence[float] | np.ndarray,
    ) -> None:
        nidx = np.asarray(node_indices)
        if nidx.ndim != 1 or not np.issubdtype(nidx.dtype, np.integer):
            raise ValueError("PointMass node_indices must be a 1D integer array")
        nidx_i32 = nidx.astype(np.int32, copy=True)
        if np.ndim(masses) == 0:
            m = np.full(nidx_i32.shape[0], float(masses), dtype=np.float64)
        else:
            m = np.asarray(masses, dtype=np.float64).copy()
        self.point_masses.append(PointMass(node_indices=nidx_i32, masses=m))

    def add_bc(
        self,
        node_indices: Sequence[int] | np.ndarray,
        fix_x: bool = False,
        fix_y: bool = False,
        fix_z: bool = False,
        fix_rx: bool = False,
        fix_ry: bool = False,
        fix_rz: bool = False,
    ) -> None:
        nidx = np.asarray(node_indices)
        if nidx.ndim != 1 or not np.issubdtype(nidx.dtype, np.integer):
            raise ValueError("BoundaryCondition node_indices must be a 1D integer array")
        self.bcs.append(
            BoundaryCondition(
                node_indices=nidx.astype(np.int32, copy=True),
                fix_x=fix_x,
                fix_y=fix_y,
                fix_z=fix_z,
                fix_rx=fix_rx,
                fix_ry=fix_ry,
                fix_rz=fix_rz,
            )
        )

    def add_inivel(
        self,
        node_indices: Sequence[int] | np.ndarray,
        vx: Optional[float] = None,
        vy: Optional[float] = None,
        vz: Optional[float] = None,
        wx: Optional[float] = None,
        wy: Optional[float] = None,
        wz: Optional[float] = None,
    ) -> None:
        nidx = np.asarray(node_indices)
        if nidx.ndim != 1 or not np.issubdtype(nidx.dtype, np.integer):
            raise ValueError("InitialVelocity node_indices must be a 1D integer array")
        has_t = any(c is not None for c in (vx, vy, vz))
        has_r = any(c is not None for c in (wx, wy, wz))
        self.initial_velocities.append(
            InitialVelocity(
                node_indices=nidx.astype(np.int32, copy=True),
                vx=0.0 if vx is None else float(vx),
                vy=0.0 if vy is None else float(vy),
                vz=0.0 if vz is None else float(vz),
                wx=0.0 if wx is None else float(wx),
                wy=0.0 if wy is None else float(wy),
                wz=0.0 if wz is None else float(wz),
                set_trans=has_t or not has_r,
                set_rot=has_r,
            )
        )

    def add_load(
        self,
        node_indices: Sequence[int] | np.ndarray,
        fx: float = 0.0,
        fy: float = 0.0,
        fz: float = 0.0,
    ) -> None:
        nidx = np.asarray(node_indices)
        if nidx.ndim != 1 or not np.issubdtype(nidx.dtype, np.integer):
            raise ValueError("ConcentratedLoad node_indices must be a 1D integer array")
        self.loads.append(
            ConcentratedLoad(
                node_indices=nidx.astype(np.int32, copy=True),
                fx=float(fx),
                fy=float(fy),
                fz=float(fz),
            )
        )

    def add_rwall(
        self,
        origin: Tuple[float, float, float],
        normal: Tuple[float, float, float],
        friction: float = 0.0,
        node_indices: Optional[Sequence[int] | np.ndarray] = None,
        radius: Optional[float] = None,
        wall_id: Optional[int] = None,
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
        if node_indices is not None:
            raw = np.asarray(node_indices)
            if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
                raise ValueError("RigidWall node_indices must be a 1D integer array")
            nidx: Optional[np.ndarray] = raw.astype(np.int32, copy=True)
        else:
            nidx = None
        if wall_id is None:
            assigned_id = (max((rw.wall_id for rw in self.rigid_walls), default=0) + 1)
        else:
            assigned_id = int(wall_id)
            if any(rw.wall_id == assigned_id for rw in self.rigid_walls):
                raise ValueError(f"Duplicate RigidWall wall_id={assigned_id}")
        self.rigid_walls.append(
            RigidWall(
                origin=(float(p0[0]), float(p0[1]), float(p0[2])),
                normal=n_unit,  # type: ignore[arg-type]
                friction=float(friction),
                node_indices=nidx,
                radius=radius,
                wall_id=assigned_id,
            )
        )

    def build_element_blocks(self) -> List[ElementBlock]:
        """Group element meshes by (elem_type, material_law_type, failure_type, formulation)."""
        groups: Dict[Tuple[str, str, Optional[str], int], List[ElementMesh]] = {}
        max_explicit_id = 0
        for mesh in self.element_meshes:
            if mesh.elem_ids is not None and mesh.elem_ids.size > 0:
                max_explicit_id = max(max_explicit_id, int(mesh.elem_ids.max()))
            if mesh.conn.shape[0] == 0:
                continue
            part = self.parts[mesh.part_id]
            mat = self.materials[part.material_id]
            self._validate_section(mesh.elem_type, mat, self.properties[part.property_id])
            fail_obj = self._resolve_material_failure(mat)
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
            conns = []
            pids = []
            mids = []
            prids = []
            eids = []
            block_mats: Dict[int, Material] = {}
            block_props: Dict[int, Property] = {}
            block_fails: Dict[int, FailureModel] = {}
            for mesh in meshes:
                n = mesh.conn.shape[0]
                part = self.parts[mesh.part_id]
                mat = self.materials[part.material_id]
                prop = self.properties[part.property_id]
                fail_obj = self._resolve_material_failure(mat)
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
            blocks.append(
                ElementBlock(
                    elem_type=elem_type,
                    law_type=law_type,
                    failure_type=fail_type,
                    formulation=formulation,
                    conn=np.ascontiguousarray(np.vstack(conns), dtype=np.int32),
                    part_ids=np.concatenate(pids),
                    mat_ids=np.concatenate(mids),
                    prop_ids=np.concatenate(prids),
                    materials=block_mats,
                    properties=block_props,
                    elem_ids=np.concatenate(eids),
                    failures=block_fails,
                )
            )
        return blocks

    def _resolve_material_failure(self, mat: Material) -> Optional[FailureModel]:
        explicit = self.failures.get(mat.mat_id)
        if isinstance(mat, CompositeShellMaterial):
            if explicit is not None and mat.failure is not None:
                raise ValueError(f"Duplicate LAW25 failure for material {mat.mat_id}")
            failure = explicit or mat.failure
            if failure is not None:
                mat.validate_failure(failure)
            return failure
        if LAW_PLASTIC_STATE_COLS.get(mat.law_type, 0) <= 0:
            return explicit
        eps_max = float(getattr(mat, "eps_max", 0.0))
        if isinstance(mat, HillTabMaterial) and eps_max == 0.0:
            # engine/source/materials/mat/mat043/sigeps43c.F:119-126,384-386.
            # No extrapolated zero. Shared deletion uses >=, SIGEPS43C uses >.
            _, strain, strength = mat.curves[0]
            if strength[-1] == 0.0:
                if explicit is not None:
                    raise ValueError(f"LAW43 material {mat.mat_id} has both a terminal zero and explicit failure")
                eps_max = float(strain[-1])
        if explicit is not None:
            return explicit
        if isinstance(mat, TabulatedPlasticMaterial):
            zero = _law36_zero_crossing(mat)
            if zero is not None and zero > 0.0:
                eps_max = min(eps_max, zero) if eps_max > 0.0 else zero
        if eps_max > 0.0:
            return PlasticStrainFailure(fail_id=-mat.mat_id, mat_id=mat.mat_id, eps_p_max=eps_max)
        return None

    @staticmethod
    def _validate_section(elem_type: str, mat: Material, prop: Property) -> None:
        if mat.law_type not in PLANE_STRESS_LAWS:
            if isinstance(prop, ShellProperty) and prop.has_orientation:
                raise ValueError("Oriented shells require LAW25, LAW32 or LAW43")
            return
        if elem_type not in ROTATIONAL_ELEM_TYPES or not isinstance(prop, ShellProperty):
            raise ValueError(f"{mat.law_type} is a shell-only plane-stress law")
        if elem_type == "shell4" and prop.ishell == 24:
            # QEPH limits HG forces with a von Mises surface and scalar E.
            raise ValueError(f"Anisotropic QEPH (Ishell=24) unsupported for {mat.law_type}")
        if isinstance(mat, CompositeShellMaterial):
            if not prop.plies:
                raise ValueError("LAW25 requires a layered shell with at least one ply")
        elif prop.dm:
            raise ValueError("Membrane viscosity Dm is supported only for LAW25")
        if any(ply.material_id not in (None, mat.mat_id) for ply in prop.plies):
            raise ValueError("Each ply material_id must match the part material")

    def validate(self) -> None:
        if len(self.units) != 3 or not all(isinstance(u, str) and u.strip() for u in self.units):
            raise ValueError(f"Model.units must be a 3-tuple of non-empty strings, got {self.units!r}")
        n_nodes = self.num_nodes
        if n_nodes <= 0:
            raise ValueError("Model has no nodes")

        # Node ID uniqueness
        if self._node_ids is not None:
            if np.unique(self._node_ids).shape[0] != self._node_ids.shape[0]:
                raise ValueError("Duplicate node IDs detected")

        seen_eids: set[int] = set()
        coordinates = None
        for mesh in self.element_meshes:
            if mesh.part_id not in self.parts:
                raise ValueError(f"ElementMesh references unknown part_id={mesh.part_id}")
            part = self.parts[mesh.part_id]
            if part.material_id not in self.materials:
                raise ValueError(
                    f"Part {part.part_id} references unknown material_id={part.material_id}"
                )
            if part.property_id not in self.properties:
                raise ValueError(
                    f"Part {part.part_id} references unknown property_id={part.property_id}"
                )
            prop = self.properties[part.property_id]
            self._validate_section(mesh.elem_type, self.materials[part.material_id], prop)
            if mesh.elem_type in ROTATIONAL_ELEM_TYPES and not isinstance(prop, ShellProperty):
                raise ValueError(f"{mesh.elem_type} requires a ShellProperty")
            if mesh.elem_type in ("hex8", "tet4") and isinstance(prop, ShellProperty):
                raise ValueError(f"{mesh.elem_type} requires a solid property")
            if mesh.elem_type in ELEM_NODE_COUNTS:
                expected_npe = ELEM_NODE_COUNTS[mesh.elem_type]
                if mesh.conn.shape[1] != expected_npe:
                    raise ValueError(
                        f"Element type {mesh.elem_type!r} requires {expected_npe} nodes per "
                        f"element, got {mesh.conn.shape[1]} in part {mesh.part_id}"
                    )
            if mesh.conn.size > 0:
                if int(mesh.conn.min()) < 0 or int(mesh.conn.max()) >= n_nodes:
                    raise ValueError(
                        f"Element connectivity out of bounds [0, {n_nodes - 1}] "
                        f"in part {mesh.part_id}"
                    )
                if isinstance(prop, ShellProperty) and prop.reference is not None:
                    if coordinates is None:
                        coordinates = self.nodes
                    self._validate_projection(mesh, coordinates, prop.unit_reference())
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

        for prop_id, prop in self.properties.items():
            if isinstance(prop, ShellProperty):
                if not math.isfinite(prop.thickness) or prop.thickness <= 0.0:
                    raise ValueError(f"ShellProperty {prop_id} thickness must be finite and > 0")
                prop.integration_points()
                if prop.ishell not in (1, 24):
                    raise ValueError(f"ShellProperty {prop_id} unsupported ishell={prop.ishell}")
                if prop.ish3n not in (1, 2):
                    raise ValueError(f"ShellProperty {prop_id} unsupported ish3n={prop.ish3n}")
                if prop.iplas != 1:
                    raise ValueError(f"ShellProperty {prop_id} unsupported iplas={prop.iplas}")
                if not math.isfinite(prop.ashear) or prop.ashear <= 0.0:
                    raise ValueError(f"ShellProperty {prop_id} ashear must be finite and > 0")
                for hname, hval in (("hm", prop.hm), ("hf", prop.hf), ("hr", prop.hr)):
                    if not math.isfinite(hval) or hval < 0.0:
                        raise ValueError(f"ShellProperty {prop_id} {hname} must be finite and >= 0")
                if not math.isfinite(prop.vol_min_ratio) or not (0.0 <= prop.vol_min_ratio < 1.0):
                    raise ValueError(f"ShellProperty {prop_id} vol_min_ratio must be in [0, 1)")

        for iv in self.initial_velocities:
            _validate_node_indices(iv.node_indices, n_nodes, "InitialVelocity")
            if not all(math.isfinite(c) for c in (iv.vx, iv.vy, iv.vz, iv.wx, iv.wy, iv.wz)):
                raise ValueError("InitialVelocity components must be finite")

        for ld in self.loads:
            _validate_node_indices(ld.node_indices, n_nodes, "ConcentratedLoad")
            if not (math.isfinite(ld.fx) and math.isfinite(ld.fy) and math.isfinite(ld.fz)):
                raise ValueError("ConcentratedLoad components must be finite")

        for mid, mat in self.materials.items():
            if not math.isfinite(mat.rho) or mat.rho <= 0.0:
                raise ValueError(f"Material {mid} rho must be finite and > 0, got {mat.rho}")
            if isinstance(mat, (CompositeShellMaterial, HillMaterial, HillTabMaterial)):
                mat.validate()
                self._resolve_material_failure(mat)
            elif isinstance(mat, ElasticMaterial):
                if not math.isfinite(mat.E) or mat.E <= 0.0:
                    raise ValueError(f"ElasticMaterial {mid} E must be finite and > 0, got {mat.E}")
                if not math.isfinite(mat.nu) or not (-1.0 < mat.nu < 0.5):
                    raise ValueError(f"ElasticMaterial {mid} nu must be in (-1, 0.5), got {mat.nu}")
            elif isinstance(mat, ViscoelasticMaterial):
                if not math.isfinite(mat.K_inf) or mat.K_inf <= 0.0:
                    raise ValueError(f"ViscoelasticMaterial {mid} K_inf must be > 0, got {mat.K_inf}")
                if not math.isfinite(mat.G_inf) or mat.G_inf < 0.0:
                    raise ValueError(f"ViscoelasticMaterial {mid} G_inf must be >= 0, got {mat.G_inf}")
                if len(mat.prony_shear) > MAX_PRONY_TERMS or len(mat.prony_bulk) > MAX_PRONY_TERMS:
                    raise ValueError(f"ViscoelasticMaterial {mid} exceeds MAX_PRONY_TERMS={MAX_PRONY_TERMS}")
            elif isinstance(mat, TabulatedFoamMaterial):
                if not math.isfinite(mat.E0) or mat.E0 <= 0.0:
                    raise ValueError(f"TabulatedFoamMaterial {mid} E0 must be > 0, got {mat.E0}")
                if not math.isfinite(mat.nu) or not (0.0 <= mat.nu < 0.5):
                    raise ValueError(f"TabulatedFoamMaterial {mid} nu must be in [0, 0.5), got {mat.nu}")
                if mat.load_curve is None:
                    raise ValueError(f"LAW70 mat {mid} requires load_curve")
                if mat.iflag not in (0, 1, 2, 3, 4):
                    raise ValueError(f"TabulatedFoamMaterial {mid} iflag must be in 0..4, got {mat.iflag}")
                if mat.iflag in (1, 2) and mat.unload_curve is None:
                    raise ValueError(f"LAW70 mat {mid} iflag={mat.iflag} requires unload_curve")
            elif isinstance(mat, HyperelasticMaterial):
                if not math.isfinite(mat.nu) or not (0.0 <= mat.nu < 0.5):
                    raise ValueError(f"HyperelasticMaterial mat {mid} nu must be in [0, 0.5), got {mat.nu}")
                if mat.iform not in (1, 2):
                    raise ValueError(f"HyperelasticMaterial mat {mid} iform must be 1 or 2, got {mat.iform}")
                nz_terms = [(float(mu), float(al)) for mu, al in mat.ogden_terms if float(mu) != 0.0]
                if not (1 <= len(nz_terms) <= MAX_OGDEN_TERMS):
                    raise ValueError(
                        f"HyperelasticMaterial mat {mid} requires 1..{MAX_OGDEN_TERMS} non-zero Ogden terms"
                    )
            if isinstance(mat, (JohnsonCookMaterial, TabulatedPlasticMaterial,
                                CowperSymondsMaterial, ZerilliArmstrongMaterial)):
                _rate_mode_code(mat.rate_mode)
            if isinstance(mat, CowperSymondsMaterial):
                mat.check_virgin_yield()
            if (mid in self.failures and isinstance(mat, TabulatedPlasticMaterial)
                    and _law36_zero_crossing(mat) is not None):
                raise ValueError(f"LAW36 material {mid} has both a curve zero crossing and explicit failure")
            if LAW_PLASTIC_STATE_COLS.get(mat.law_type, 0) > 0:
                eps_max = float(getattr(mat, "eps_max", 0.0))
                if not math.isfinite(eps_max) or eps_max < 0.0:
                    raise ValueError(f"Material {mid} eps_max must be finite and >= 0, got {eps_max}")
                if mid in self.failures and eps_max > 0.0:
                    raise ValueError(
                        f"Material {mid} defines both an explicit failure model and mat.eps_max={eps_max}"
                    )

        for mid, fm in self.failures.items():
            if mid not in self.materials:
                raise ValueError(f"FailureModel {fm.fail_id} references unknown mat_id={mid}")
            mat = self.materials[mid]
            n_state = LAW_PLASTIC_STATE_COLS.get(mat.law_type)
            if n_state is not None:
                _validate_failure_state_cols(mat.law_type, n_state, fm.fail_type)
            if isinstance(fm, PlasticStrainFailure):
                if not math.isfinite(fm.eps_p_max) or fm.eps_p_max <= 0.0:
                    raise ValueError(
                        f"PlasticStrainFailure {fm.fail_id} eps_p_max must be > 0, got {fm.eps_p_max}"
                    )
            elif isinstance(fm, JohnsonCookFailure):
                if isinstance(mat, HillMaterial) and fm.D4:
                    # m32plas.F uses an element-frame component maximum. LAW32
                    # here stores the objective in-plane principal rate.
                    raise ValueError("Rate-dependent Johnson failure is unsupported on LAW32")
                for name, val in (
                    ("D1", fm.D1), ("D2", fm.D2), ("D3", fm.D3),
                    ("D4", fm.D4), ("D5", fm.D5), ("eps0_dot", fm.eps0_dot), ("eps_f_min", fm.eps_f_min),
                ):
                    if not math.isfinite(val):
                        raise ValueError(f"JohnsonCookFailure {fm.fail_id} {name} must be finite")
                if fm.D5 != 0.0:
                    raise ValueError(f"JohnsonCookFailure {fm.fail_id} thermal D5 != 0 unsupported")
                if fm.eps0_dot <= 0.0:
                    raise ValueError(f"JohnsonCookFailure {fm.fail_id} eps0_dot must be > 0")
                if fm.eps_f_min < 0.0:
                    raise ValueError(f"JohnsonCookFailure {fm.fail_id} eps_f_min must be >= 0")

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
            if out.dt_init is not None and (not math.isfinite(out.dt_init) or out.dt_init <= 0.0):
                raise ValueError(f"OutputRequest.dt_init must be finite and > 0, got {out.dt_init}")
            if out.dt_max is not None and (not math.isfinite(out.dt_max) or out.dt_max <= 0.0):
                raise ValueError(f"OutputRequest.dt_max must be finite and > 0, got {out.dt_max}")
            if not math.isfinite(out.dt_min_abort) or out.dt_min_abort <= 0.0:
                raise ValueError(
                    f"OutputRequest.dt_min_abort must be finite and > 0, got {out.dt_min_abort}"
                )
            if out.max_cycles is not None and out.max_cycles < 0:
                raise ValueError(
                    f"OutputRequest.max_cycles must be >= 0, got {out.max_cycles}"
                )

    @staticmethod
    def _validate_projection(mesh: ElementMesh, nodes: np.ndarray, reference: np.ndarray) -> None:
        """OpenCourant starter/source/elements/shell/coque/corthdir.F, lines 134-151."""
        for start in range(0, len(mesh.conn), 65536):
            xyz = nodes[mesh.conn[start:start + 65536]]
            # Quad diagonal cross product has the same normal as the BT bisector frame.
            a = xyz[:, 2] - xyz[:, 0]
            b = xyz[:, 3] - xyz[:, 1] if mesh.elem_type == "shell4" else xyz[:, 0] - xyz[:, 1]
            for edge in (a, b):
                scale = np.max(np.abs(edge), axis=1, keepdims=True)
                edge /= np.where(scale > 0, scale, 1)
            normal = np.cross(a, b)
            length = np.linalg.norm(normal, axis=1)
            if np.any((length == 0) | (np.linalg.norm(np.cross(normal, reference), axis=1)
                                       < 1e-3 * length)):
                raise ValueError(f"Shell reference has insufficient in-plane projection "
                                 f"in part {mesh.part_id}")
