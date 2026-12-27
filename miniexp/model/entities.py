# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure-Python property, mesh block, boundary condition, and output IR (Warp-free)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral
from typing import Dict, Optional, Tuple

import numpy as np

from miniexp.model.material_base import FailureModel, Material


def _check_int32_id(val: int, label: str, ctx: str = "") -> int:
    if not -2147483648 <= val <= 2147483647:
        raise ValueError(f"{label}={val} outside signed int32 range{f' in {ctx}' if ctx else ''}")
    return val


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

ROTATIONAL_ELEM_TYPES = frozenset({"shell4", "tri3"})


def shell_hourglass_columns(elem_type: str, formulation: int) -> int:
    """Use the same validated history width for planning and allocation."""
    if elem_type == "shell4" and formulation in (1, 24):
        return 12 if formulation == 24 else 5
    if elem_type == "tri3" and formulation in (1, 2):
        return 0
    raise ValueError(f"Unsupported {elem_type} formulation={formulation}")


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
class Property:
    """Base element property definition (extended by SolidProperty, future ShellProperty)."""

    prop_id: int
    name: str = ""
    prop_type: str = field(init=False, default="generic")


@dataclass
class SolidProperty(Property):
    """Solid element property card (OpenCourant /PROP/SOLID).

    Implemented hex8 formulation is 1-point reduced integration with combined
    Flanagan-Belytschko viscous + stiffness hourglass control (matching Radioss
    Isolid=1 / Isolid=24 family; NOT full-integration Isolid=14).
    """

    hg_visc: float = 0.05
    hg_stiff: float = 0.15
    q1_quad: float = 1.5
    q2_lin: float = 0.06
    vol_min_ratio: float = 0.05
    isolid: int = 24
    itetra4: int = 0

    def __post_init__(self) -> None:
        self.prop_type = "solid"


@dataclass(frozen=True)
class ShellPly:
    """One bottom-to-top layer, angle in degrees and optional physical centroid z.

    OpenCourant starter/source/properties/shell/hm_read_prop11.F.
    """

    angle: float
    thickness: float
    z: Optional[float] = None
    material_id: Optional[int] = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.angle) or not 0 < self.thickness < math.inf:
            raise ValueError("Shell ply requires a finite angle and positive finite thickness")
        if self.z is not None and not math.isfinite(self.z):
            raise ValueError("Shell ply z must be finite")
        mid = self.material_id
        if mid is not None and (not isinstance(mid, Integral) or isinstance(mid, bool)
                                or not 0 < mid <= 2147483647):
            raise ValueError("Shell ply material_id must be a positive int32")


@dataclass
class ShellProperty(Property):
    """Shell element property card (OpenCourant /PROP/SHELL, /PROP/TYPE1).

    BT (1), QEPH (24), and C0 triangles (1/2) share 1..9 Gauss points.
    Oriented BT and C0 laminates use one midpoint per ply on native cards,
    or two Gauss points per ply for exact elastic bending in the Python API.
    The initial global reference projects onto the shell. Angles are degrees
    about its positive normal. A missing Python reference uses local axis 1.
    For QEPH, hm, hf and hr weight membrane, transverse and rotational
    viscosity respectively. Zero coefficients leave the physical stiffness
    intact. Imported QEPH cards set all three to Dn (default 0.015).
    Stabilization limits Poisson's ratio to [-0.999, 0.499] and retains
    the sign of the off-diagonal elastic stiffness.
    """

    thickness: float = 0.0
    n_ipts: int = 5
    ishell: int = 1
    ismstr: int = 2
    ashear: float = 5.0 / 6.0
    hm: float = 0.01
    hf: float = 0.01
    hr: float = 0.01
    vol_min_ratio: float = 1.0e-3
    ish3n: int = 2
    iplas: int = 1
    reference: Optional[Tuple[float, float, float]] = None
    phi_ref: float = 0.0
    plies: Tuple[ShellPly, ...] = ()
    oriented: bool = False
    dm: float = 0.0

    def __post_init__(self) -> None:
        self.prop_type = "shell"
        if self.has_orientation:
            self.integration_points()

    @property
    def has_orientation(self) -> bool:
        return bool(self.oriented or self.reference is not None or self.phi_ref or self.plies or self.dm)

    def validate(self) -> None:
        prop_id = self.prop_id
        if not math.isfinite(self.thickness) or self.thickness <= 0.0:
            raise ValueError(f"ShellProperty {prop_id} thickness must be finite and > 0")
        self.integration_points()
        if self.ishell not in (1, 24):
            raise ValueError(f"ShellProperty {prop_id} unsupported ishell={self.ishell}")
        if self.ish3n not in (1, 2):
            raise ValueError(f"ShellProperty {prop_id} unsupported ish3n={self.ish3n}")
        if self.iplas != 1:
            raise ValueError(f"ShellProperty {prop_id} unsupported iplas={self.iplas}")
        if not math.isfinite(self.ashear) or self.ashear <= 0.0:
            raise ValueError(f"ShellProperty {prop_id} ashear must be finite and > 0")
        for hname, hval in (("hm", self.hm), ("hf", self.hf), ("hr", self.hr)):
            if not math.isfinite(hval) or hval < 0.0:
                raise ValueError(f"ShellProperty {prop_id} {hname} must be finite and >= 0")
        if not math.isfinite(self.vol_min_ratio) or not (0.0 <= self.vol_min_ratio < 1.0):
            raise ValueError(f"ShellProperty {prop_id} vol_min_ratio must be in [0, 1)")

    def unit_reference(self) -> np.ndarray:
        """Normalize without squaring coordinates in the supplied length units."""
        if self.reference is None:
            return np.zeros(3)  # Sentinel for the convected local first axis.
        ref = np.asarray(self.reference, dtype=float)
        if ref.shape != (3,) or not np.all(np.isfinite(ref)) or not np.any(ref):
            raise ValueError("Shell reference vector must have three finite components and be nonzero")
        ref = ref / np.max(np.abs(ref))
        return ref / np.linalg.norm(ref)

    def integration_points(self) -> int:
        """Validate before narrowing to the device integer. N=1 disables bending."""
        if self.has_orientation:
            self.unit_reference()
            if not math.isfinite(self.phi_ref) or self.dm not in (0.0, 0.05):
                raise ValueError("Shell phi_ref must be finite and Dm must be 0 or 0.05")
        if isinstance(self.n_ipts, bool) or not isinstance(self.n_ipts, Integral):
            raise ValueError("Shell n_ipts must be an integer")
        if self.plies:
            if len(self.plies) > 9 or self.n_ipts not in (len(self.plies), 2 * len(self.plies)):
                raise ValueError("Laminate requires 1..9 plies and 1 or 2 points per ply")
            if not 0 < self.thickness < math.inf:
                raise ValueError("Laminate thickness must be finite and positive")
            bottom = -0.5 * self.thickness
            for ply in self.plies:
                if not isinstance(ply, ShellPly):
                    raise ValueError("Laminate layers must be ShellPly instances")
                center = bottom + 0.5 * ply.thickness
                if ply.z is not None and not math.isclose(
                        ply.z, center, abs_tol=1e-12*self.thickness, rel_tol=0):
                    raise ValueError("Ply z offsets must describe contiguous, centered layers")
                bottom += ply.thickness
            if not math.isclose(bottom, 0.5 * self.thickness, rel_tol=1e-12):
                raise ValueError("Sum of ply thicknesses must equal shell thickness")
        elif self.n_ipts not in range(1, 10):
            raise ValueError(f"ShellProperty {self.prop_id} n_ipts must be an integer in 1..9, got {self.n_ipts}")
        return int(self.n_ipts)

    def section_points(self) -> np.ndarray:
        """Return physical z, weight and material-axis cos/sin for each fiber.

        One point reproduces the default midpoint of OpenCourant TYPE10/11.
        Two Gauss points per ply integrate z^2 exactly for elastic CLT.
        Positive angles follow starter/source/elements/shell/coque/corthini.F.
        """
        count = self.integration_points()
        points = np.empty((count, 4))
        if self.plies:
            per_ply = count // len(self.plies)
            bottom = -0.5 * self.thickness
            for i, ply in enumerate(self.plies):
                half = 0.5 * ply.thickness
                center = bottom + half
                angle = math.radians(self.phi_ref % 360 + ply.angle % 360)
                for j, sign in enumerate((0,) if per_ply == 1 else (-1, 1)):
                    points[per_ply*i+j] = (center + sign*half/math.sqrt(3),
                                           ply.thickness / per_ply,
                                           math.cos(angle), math.sin(angle))
                bottom += ply.thickness
        else:
            z, w = np.polynomial.legendre.leggauss(count)
            angle = math.radians(self.phi_ref % 360)
            points[:, 0] = z * (0.5 * self.thickness)
            points[:, 1] = w * (0.5 * self.thickness)
            points[:, 2:] = math.cos(angle), math.sin(angle)
        return points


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
    law_type: str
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

    def fixed_material_bytes(self, fsize: int) -> int:
        # Largest padded structs: 31 scalar slots for material, six for failure.
        # Density is float64. Non-tabulated blocks keep two one-entry auxiliary arrays.
        return len(self.materials) * ((31 + 6) * fsize + 8) + fsize + 4

    def shell_property_bytes(self, fsize: int) -> int:
        """Include struct alignment and any per-element orientation and viscosity."""
        if not any(mat.is_plane_stress for mat in self.materials.values()):
            return 7 * fsize * len(self.properties)  # six scalars and a padded int32
        vectors = 2 if any(mat.has_membrane_viscosity for mat in self.materials.values()) else 1
        # Oriented properties store 7 scalars, a vector, 18x4 quadrature and two int32.
        return vectors * 3 * len(self.conn) * fsize + (82 * fsize + 8) * len(self.properties)

    def max_shell_ipts(self) -> int:
        """The per-element history stride must agree in both memory estimators."""
        count = 0
        for prop in self.properties.values():
            if not isinstance(prop, ShellProperty):
                raise ValueError(f"{self.elem_type} requires a ShellProperty")
            count = max(count, prop.integration_points())
        return count or 5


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
