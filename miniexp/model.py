# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""General-purpose explicit FEM model intermediate representation (IR)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Keep the IR independent of Warp. Element handlers recheck the actual law spec.
LAW_PLASTIC_STATE_COLS: Dict[str, int] = {
    "law01_elastic": 0,
    "law02_johnson_cook": 3,
    "law02_zerilli_armstrong": 3,
    "law36_plas_tab": 3,
    "law44_cowper_symonds": 3,
}


def _check_int32_id(val: int, label: str, ctx: str = "") -> int:
    if not -2147483648 <= val <= 2147483647:
        raise ValueError(f"{label}={val} outside signed int32 range{f' in {ctx}' if ctx else ''}")
    return val


def _rate_mode_code(mode: str) -> int:
    """Internal rate selectors. Native VP flags are translated by the reader."""
    modes = ("total", "plastic", "deviatoric")
    if mode not in modes:
        raise ValueError(f"Unsupported rate_mode={mode!r}, expected one of {modes}")
    return modes.index(mode)


def _validate_failure_state_cols(law_type: str, n_state: int, fail_type: str) -> None:
    # State columns store plastic strain, plastic rate and material rate.
    required = {"fail_plastic_strain": 1, "fail_johnson_cook": 3}.get(fail_type, 0)
    if n_state < required:
        raise ValueError(
            f"{fail_type} requires {required} plastic state column(s), "
            f"but {law_type} provides {n_state}"
        )


# Topology-specific required node count per element
ELEM_NODE_COUNTS: Dict[str, int] = {
    "hex8": 8,
    "tet4": 4,
    "shell4": 4,
    "quad4": 4,
    "tri3": 3,
    "line2": 2,
    "truss": 2,
    "beam": 2,
    "spring": 2,
}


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


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------


@dataclass
class Curve:
    """Tabulated (x, y) material curve (OpenCourant /FUNCT)."""

    curve_id: int
    name: str
    x: np.ndarray  # 1D float64
    y: np.ndarray  # 1D float64


@dataclass
class Material:
    """Base material definition."""

    mat_id: int
    name: str
    rho: float
    law_type: str = field(init=False)


@dataclass
class ElasticMaterial(Material):
    """Isotropic linear elastic material (OpenCourant LAW1)."""

    E: float = 0.0
    nu: float = 0.3

    def __post_init__(self) -> None:
        self.law_type = "law01_elastic"


@dataclass
class JohnsonCookMaterial(Material):
    """Elasto-plastic Johnson-Cook material (OpenCourant LAW2)."""

    E: float = 0.0
    nu: float = 0.3
    A: float = 0.0
    B: float = 0.0
    n: float = 1.0
    C: float = 0.0
    eps0_dot: float = 1.0
    eps_max: float = 0.0
    sigma_max: float = 0.0
    rate_mode: str = "plastic"
    icc: int = 1

    def __post_init__(self) -> None:
        self.law_type = "law02_johnson_cook"


@dataclass
class TabulatedPlasticMaterial(Material):
    """Tabulated piecewise-linear elasto-plastic material (OpenCourant LAW36).

    `curves` holds `(strain_rate, eps_p_array, sigma_array)` entries sorted by
    strictly increasing strain rate when multiple rate curves are provided.
    """

    E: float = 0.0
    nu: float = 0.3
    curves: List[Tuple[float, np.ndarray, np.ndarray]] = field(default_factory=list)
    log_rate_interp: bool = False
    eps_max: float = 0.0
    rate_mode: str = "plastic"

    def __post_init__(self) -> None:
        self.law_type = "law36_plas_tab"


def _law36_zero_crossing(mat: TabulatedPlasticMaterial) -> Optional[float]:
    """Static-curve failure per starter/source/materials/mat/mat036/law36_upd.F:99-114."""
    if not mat.curves:
        return None
    _, strains, strengths = mat.curves[0]
    x = np.asarray(strains, dtype=np.float64)
    y = np.asarray(strengths, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or x.size < 2:
        return None  # Full curve validation runs at block packing.
    if x[-1] > 0.0 and y[-1] == 0.0:
        return float(x[-1])
    if y[-2] > y[-1]:
        return float((x[-1] * y[-2] - x[-2] * y[-1]) / (y[-2] - y[-1]))
    return None


@dataclass
class CowperSymondsMaterial(Material):
    """Rate-dependent Cowper-Symonds elasto-plastic material (OpenCourant LAW44)."""

    E: float = 0.0
    nu: float = 0.3
    A: float = 0.0
    B: float = 0.0
    n: float = 1.0
    C: float = 0.0
    P: float = 1.0
    sigma_max: float = 0.0
    icc: int = 1
    eps_max: float = 0.0
    rate_mode: str = "plastic"

    def __post_init__(self) -> None:
        self.law_type = "law44_cowper_symonds"

    def check_virgin_yield(self, ctx: str = "") -> None:
        # sigeps44.F:266-287 jumps from A to A+B immediately after yield.
        if self.n == 0 and self.B > 0:
            raise ValueError(f"LAW44 n=0 with B>0 has unsupported discontinuous yield {ctx}".rstrip())


@dataclass
class ZerilliArmstrongMaterial(Material):
    """Isothermal BCC Zerilli-Armstrong elasto-plastic material (OpenCourant LAW2 option)."""

    E: float = 0.0
    nu: float = 0.3
    C0: float = 0.0
    C1: float = 0.0
    C3: float = 0.0
    C4: float = 0.0
    C5: float = 0.0
    n: float = 1.0
    eps0_dot: float = 1.0
    temp_ref: float = 300.0
    sigma_max: float = 0.0
    icc: int = 1
    eps_max: float = 0.0
    rate_mode: str = "plastic"

    def __post_init__(self) -> None:
        self.law_type = "law02_zerilli_armstrong"


@dataclass
class FailureModel:
    """Base failure model attached to a material ID."""

    fail_id: int
    mat_id: int
    fail_type: str = field(init=False)


@dataclass
class PlasticStrainFailure(FailureModel):
    """Equivalent plastic strain deletion criterion (`eps_p >= eps_p_max`)."""

    eps_p_max: float = 0.0

    def __post_init__(self) -> None:
        self.fail_type = "fail_plastic_strain"


@dataclass
class JohnsonCookFailure(FailureModel):
    """Johnson-Cook cumulative damage failure (OpenCourant /FAIL/JOHNSON).

    OpenCourant uses p_mean = +tr(sigma)/3, positive in tension, so standard
    ductile metals use D3 <= 0 for decreasing fracture strain with triaxiality.
    """

    D1: float = 0.0
    D2: float = 0.0
    D3: float = 0.0
    D4: float = 0.0
    D5: float = 0.0
    eps0_dot: float = 1.0
    eps_f_min: float = 0.0

    def __post_init__(self) -> None:
        self.fail_type = "fail_johnson_cook"


# ---------------------------------------------------------------------------
# Properties & Parts
# ---------------------------------------------------------------------------


@dataclass
class SolidProperty:
    """Solid element property card (OpenCourant /PROP/SOLID).

    Implemented solid formulation is 1-point reduced integration hex8 with
    combined Flanagan-Belytschko viscous + stiffness hourglass control
    (matching Radioss Isolid=1 / Isolid=24 family; NOT full-integration Isolid=14).
    """

    prop_id: int
    name: str = ""
    hg_visc: float = 0.05
    hg_stiff: float = 0.15
    q1_quad: float = 1.5
    q2_lin: float = 0.06
    vol_min_ratio: float = 0.05
    isolid: int = 24


@dataclass
class Part:
    """Links a group of elements to a property and material."""

    part_id: int
    name: str
    material_id: int
    property_id: int


@dataclass
class ElementMesh:
    """Elements of one topological type belonging to one part."""

    elem_type: str
    part_id: int
    conn: np.ndarray  # shape (n_elem, nodes_per_elem), int32, 0-based node indices
    elem_ids: Optional[np.ndarray] = None  # optional 1-based original deck IDs


@dataclass
class ElementBlock:
    """Elements grouped by (elem_type, material_law_type, failure_type) for zero-branch kernels."""

    elem_type: str
    law_type: str
    failure_type: Optional[str]
    conn: np.ndarray  # (N_block, npe), int32
    part_ids: np.ndarray  # (N_block,), int32
    mat_ids: np.ndarray  # (N_block,), int32
    prop_ids: np.ndarray  # (N_block,), int32
    materials: Dict[int, Material]
    properties: Dict[int, SolidProperty]
    elem_ids: np.ndarray  # (N_block,), int64
    failures: Dict[int, FailureModel] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Conditions & Output
# ---------------------------------------------------------------------------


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
    """Initial translational velocity on a node set."""

    node_indices: np.ndarray  # int32
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0


@dataclass
class ConcentratedLoad:
    """Constant external nodal force on a node set."""

    node_indices: np.ndarray  # int32
    fx: float = 0.0
    fy: float = 0.0
    fz: float = 0.0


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


# ---------------------------------------------------------------------------
# Model Container
# ---------------------------------------------------------------------------


class Model:
    """General-purpose explicit FEM model independent of input format or benchmark."""

    def __init__(self, title: str = "miniexp_model") -> None:
        self.title = title
        self.units: Tuple[str, str, str] = ("kg", "m", "s")
        self._nodes: List[np.ndarray] = []
        self._node_ids: Optional[np.ndarray] = None
        self.materials: Dict[int, Material] = {}
        self.properties: Dict[int, SolidProperty] = {}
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

    def add_property(self, prop: SolidProperty) -> int:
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
        vx: float = 0.0,
        vy: float = 0.0,
        vz: float = 0.0,
    ) -> None:
        nidx = np.asarray(node_indices)
        if nidx.ndim != 1 or not np.issubdtype(nidx.dtype, np.integer):
            raise ValueError("InitialVelocity node_indices must be a 1D integer array")
        self.initial_velocities.append(
            InitialVelocity(
                node_indices=nidx.astype(np.int32, copy=True),
                vx=float(vx),
                vy=float(vy),
                vz=float(vz),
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
        """Group element meshes by (elem_type, material_law_type, failure_type)."""
        groups: Dict[Tuple[str, str, Optional[str]], List[ElementMesh]] = {}
        max_explicit_id = 0
        for mesh in self.element_meshes:
            if mesh.elem_ids is not None and mesh.elem_ids.size > 0:
                max_explicit_id = max(max_explicit_id, int(mesh.elem_ids.max()))
            if mesh.conn.shape[0] == 0:
                continue
            part = self.parts[mesh.part_id]
            mat = self.materials[part.material_id]
            fail_obj = self._resolve_material_failure(mat)
            key = (mesh.elem_type, mat.law_type, fail_obj.fail_type if fail_obj is not None else None)
            groups.setdefault(key, []).append(mesh)

        blocks: List[ElementBlock] = []
        next_eid = max_explicit_id + 1
        for (elem_type, law_type, fail_type), meshes in groups.items():
            conns = []
            pids = []
            mids = []
            prids = []
            eids = []
            block_mats: Dict[int, Material] = {}
            block_props: Dict[int, SolidProperty] = {}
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
        eps_max = float(getattr(mat, "eps_max", 0.0))
        if explicit is not None:
            return explicit
        if isinstance(mat, TabulatedPlasticMaterial):
            zero = _law36_zero_crossing(mat)
            if zero is not None and zero > 0.0:
                eps_max = min(eps_max, zero) if eps_max > 0.0 else zero
        if eps_max > 0.0:
            return PlasticStrainFailure(fail_id=-mat.mat_id, mat_id=mat.mat_id, eps_p_max=eps_max)
        return None

    def validate(self) -> None:
        n_nodes = self.num_nodes
        if n_nodes <= 0:
            raise ValueError("Model has no nodes")

        # Node ID uniqueness
        if self._node_ids is not None:
            if np.unique(self._node_ids).shape[0] != self._node_ids.shape[0]:
                raise ValueError("Duplicate node IDs detected")

        seen_eids: set[int] = set()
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

        for iv in self.initial_velocities:
            _validate_node_indices(iv.node_indices, n_nodes, "InitialVelocity")
            if not (math.isfinite(iv.vx) and math.isfinite(iv.vy) and math.isfinite(iv.vz)):
                raise ValueError("InitialVelocity components must be finite")

        for ld in self.loads:
            _validate_node_indices(ld.node_indices, n_nodes, "ConcentratedLoad")
            if not (math.isfinite(ld.fx) and math.isfinite(ld.fy) and math.isfinite(ld.fz)):
                raise ValueError("ConcentratedLoad components must be finite")

        for mid, mat in self.materials.items():
            if isinstance(mat, (JohnsonCookMaterial, TabulatedPlasticMaterial,
                                CowperSymondsMaterial, ZerilliArmstrongMaterial)):
                _rate_mode_code(mat.rate_mode)
            if isinstance(mat, CowperSymondsMaterial):
                mat.check_virgin_yield()
            if (mid in self.failures and isinstance(mat, TabulatedPlasticMaterial)
                    and _law36_zero_crossing(mat) is not None):
                raise ValueError(f"LAW36 material {mid} has both a curve zero crossing and explicit failure")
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
