# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Warp-free section compatibility, DOFs and persistent device layouts.

OpenCourant starter/source/elements/initia/initia.F (CHECKMP) checks compatibility.
Here properties also drive rotational storage (IRODDL in starter/source/starter/contrl.F).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral
from typing import Any, Callable, ClassVar, Optional, Tuple

import numpy as np

from miniexp.model import _shell_quadrature
from miniexp.model.material_base import Curve, Material
from miniexp.model.materials import estimate_material_table_bytes, line_parameter_bytes, resolve_state_cols

__all__ = [
    "ELEM_NODE_COUNTS", "Property", "SolidProperty", "ShellPly", "ShellProperty",
    "shell_hourglass_columns", "TrussProperty", "BeamProperty", "SpringProperty", "SpringBeamProperty",
]

ELEM_NODE_COUNTS = {
    "hex8": 8, "penta6": 6, "tet4": 4, "tet10": 10, "shell4": 4, "quad4": 4, "tri3": 3,
    "line2": 2, "truss": 2, "beam": 2, "spring": 2,
}

# Bound the four-point stress readback and NumPy invariant workspace.
TET10_OUTPUT_BATCH = 4096


def shell_hourglass_columns(elem_type: str, formulation: int) -> int:
    """Use the same validated history width for planning and allocation."""
    if elem_type == "shell4" and formulation in (1, 24):
        return 12 if formulation == 24 else 5
    if elem_type == "tri3" and formulation in (1, 2):
        return 0
    raise ValueError(f"Unsupported {elem_type} formulation={formulation}")


def _check_flag(name: str, value: int, maximum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= maximum:
        raise ValueError(f"{name} must be an integer in 0..{maximum}")


def _unit_reference(reference: Optional[Tuple[float, float, float]], label: str) -> np.ndarray:
    """Scale first to avoid overflow or underflow in the vector norm."""
    if reference is None:
        return np.zeros(3)  # Sentinel for the local axis.
    ref = np.asarray(reference, dtype=float)
    if ref.shape != (3,) or not np.all(np.isfinite(ref)) or not np.any(ref):
        raise ValueError(f"{label} reference vector must have three finite components and be nonzero")
    ref = ref / np.max(np.abs(ref))
    return ref / np.linalg.norm(ref)


def _material_bytes(block: Any, fsize: int, stress: int, *, points: int = 1, extra: int = 0) -> int:
    """Connectivity, four int32 IDs/indices/active, float64 initial measure and histories."""
    state, failure = resolve_state_cols(block.law_type, block.failure_type)
    if not block.materials:
        raise ValueError(f"ElementBlock {block.elem_type!r} has no materials")
    history = points * (stress + max(1, state) + max(1, failure)) + extra
    per_elem = 4 * (ELEM_NODE_COUNTS[block.elem_type] + 4) + 8 + history * fsize
    fixed = (line_parameter_bytes(block.law_type, block.failure_type, len(block.materials), fsize)
             if block.elem_type in ("truss", "beam") else block.fixed_material_bytes(fsize))
    return (len(block.conn) * per_elem + fixed
            + estimate_material_table_bytes(block.materials, fsize))


@dataclass
class Property:
    """Element compatibility and storage contract for one section."""

    prop_id: int
    name: str = ""
    prop_type: str = field(init=False, default="generic")
    supported_elem_types: ClassVar[frozenset[str]] = frozenset()
    requires_material: ClassVar[bool] = True

    @property
    def has_rotational_dofs(self) -> bool:
        return False

    @property
    def has_deletion_limits(self) -> bool:
        """Whether the section itself specifies a rupture criterion."""
        return False

    def validate(self) -> None:
        return None

    def validate_for_element(self, elem_type: str, mesh: Optional[Any] = None,
                             get_nodes: Optional[Callable[[], np.ndarray]] = None) -> None:
        if elem_type not in self.supported_elem_types:
            choices = [cls.__name__ for cls in Property.__subclasses__()
                       if elem_type in cls.supported_elem_types]
            raise ValueError(f"{type(self).__name__} {self.prop_id} does not support {elem_type}, "
                             f"expected {choices}")

    def formulation_for(self, elem_type: str) -> int:
        self.validate_for_element(elem_type)
        return 0

    def block_group_key(self, elem_type: str) -> Any:
        return self.formulation_for(elem_type)

    def contact_surface_topology(self, elem_type: str) -> tuple[tuple[int, ...], ...]:
        """Local face vertices in boundary order. Line sections have no faces."""
        return ()

    def contact_half_thickness(self) -> float:
        return 0.0

    def contact_segment_stiffness(
        self, material: Material, area: np.ndarray, volume: np.ndarray,
    ) -> np.ndarray:
        """Unscaled segment stiffness in force per length."""
        raise ValueError(f"Property {self.prop_id} has no contact surface")

    def estimate_block_bytes(self, block: Any, fsize: int) -> int:
        raise NotImplementedError


def validate_tet10_edges(conn: np.ndarray, nodes: np.ndarray) -> None:
    """Straight initial edges in OpenCourant starter/source/elements/solid/solide10/s10mass3.F order."""
    for mid, (a, b) in enumerate(((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)), 4):
        left, right = nodes[conn[:, a]], nodes[conn[:, b]]
        edge = right - left
        error = np.abs((nodes[conn[:, mid]] - left) - .5 * edge)
        # Allow round-off from decimal card coordinates and unit conversion.
        scale = np.maximum(np.abs(left), np.abs(right))
        if not np.all(error <= 32 * np.finfo(float).eps * scale):
            raise ValueError(f"tet10 requires straight edges, node {mid+1} must bisect {a+1}-{b+1}")


def _validate_aligned_bricks(conn: np.ndarray, nodes: np.ndarray) -> None:
    """The local 1–2, 1–4, 1–5 axes must coincide with positive X, Y, Z.

    OpenCourant starter/source/properties/solid/hm_read_prop06.F (Ip=1).
    Check all corners, since skew or twist would require an initial basis.
    """
    upper = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ], dtype=bool)
    for start in range(0, len(conn), 16384):
        xyz = nodes[conn[start:start + 16384]]
        low, high = xyz[:, :1], xyz[:, 6:7]
        if (not np.all(np.isfinite(xyz)) or not np.all(high > low)
                or not np.array_equal(xyz, np.where(upper, high, low))):
            raise ValueError("TYPE6 requires axis-aligned bricks in positive X, Y, Z corner order")


@dataclass
class SolidProperty(Property):
    """Solid element property card (OpenCourant /PROP/SOLID).

    Python models retain the combined Flanagan-Belytschko default. Set heph
    for physical stabilization on elastic bricks. The Radioss reader makes
    this selection for elastic Isolid=24 sections.
    """

    supported_elem_types = frozenset({"hex8", "penta6", "tet4", "tet10"})
    prop_type: str = field(init=False, default="solid")
    hg_visc: float = 0.05
    hg_stiff: float = 0.15
    q1_quad: float = 1.5
    q2_lin: float = 0.06
    vol_min_ratio: float = 0.05
    isolid: int = 24
    itetra4: int = 0
    heph: bool = False
    itetra10: int = 0
    aligned_orthotropic: bool = False

    def formulation_for(self, elem_type: str) -> int:
        self.validate_for_element(elem_type)
        return 24 if elem_type == "penta6" or (elem_type == "hex8" and self.heph) else 0

    def contact_surface_topology(self, elem_type: str) -> tuple[tuple[int, ...], ...]:
        self.validate_for_element(elem_type)
        if elem_type in ("tet10", "penta6"):
            raise ValueError(f"{elem_type} contact surfaces are not supported")
        if elem_type == "tet4":
            return ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
        return ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
                (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))

    def contact_segment_stiffness(
        self, material: Material, area: np.ndarray, volume: np.ndarray,
    ) -> np.ndarray:
        """OpenCourant starter/source/interfaces/inter3d1/i7sti3.F, line 442."""
        return material.contact_bulk_modulus() * area**2 / volume

    def validate(self) -> None:
        if type(self.aligned_orthotropic) is not bool:
            raise ValueError("SolidProperty aligned_orthotropic must be a bool")
        if self.aligned_orthotropic and (self.isolid != 1 or self.itetra4 or self.itetra10):
            raise ValueError("TYPE6 requires Isolid=1 and no tetrahedron options")
        if type(self.heph) is not bool:
            raise ValueError("SolidProperty heph must be a bool")
        if self.heph and (self.isolid != 24 or self.hg_visc != 0.05 or self.hg_stiff != 0.15):
            raise ValueError("HEPH requires Isolid=24 and does not accept FB parameter overrides")
        for name in ("hg_visc", "hg_stiff", "q1_quad", "q2_lin", "vol_min_ratio"):
            if not 0 <= getattr(self, name) < math.inf:
                raise ValueError(f"SolidProperty {name} must be finite and >= 0")
        if self.vol_min_ratio >= 1:
            raise ValueError("SolidProperty vol_min_ratio must be < 1")

    def validate_for_element(self, elem_type: str, mesh=None, get_nodes=None) -> None:
        super().validate_for_element(elem_type)
        self.validate()
        if self.aligned_orthotropic:
            if elem_type != "hex8":
                raise ValueError("TYPE6 requires hex8 elements")
            if mesh is not None:
                if mesh.orientations is not None:
                    raise ValueError("TYPE6 does not accept per-element orientations")
                _validate_aligned_bricks(mesh.conn, get_nodes())
        if elem_type == "hex8" and self.isolid not in (1, 24):
            raise ValueError("hex8 requires SolidProperty with Isolid=1 or 24")
        if elem_type == "penta6":
            if self.isolid != 24 or self.itetra10 != 0 or self.itetra4 not in (0, 1000):
                raise ValueError("penta6 requires Isolid=24 and no Itetra10 option")
            if self.hg_visc != 0.05 or self.hg_stiff != 0.15:
                raise ValueError("penta6 does not accept FB parameter overrides")
        if elem_type == "tet10":
            if self.isolid != 1 or self.itetra10 != 1000 or self.itetra4 not in (0, 1000):
                raise ValueError("tet10 requires Isolid=1 and Itetra10=1000")
            if self.hg_visc != 0.05 or self.hg_stiff not in (0., 0.15):
                raise ValueError("tet10 does not accept hourglass controls")
            if mesh is not None:
                validate_tet10_edges(mesh.conn, get_nodes())
        if elem_type == "tet4" and self.itetra4 not in (0, 1000):
            raise ValueError("tet4 requires SolidProperty with Itetra4=0 or 1000")

    def estimate_block_bytes(self, block: Any, fsize: int) -> int:
        hg, scalars = (12, 5) if block.elem_type in ("hex8", "penta6") else (0, 3)
        points = 4 if block.elem_type == "tet10" else 1
        total = _material_bytes(block, fsize, 9, points=points, extra=hg) + len(block.properties) * scalars * fsize
        if block.elem_type in ("tet4", "tet10") and fsize == 4:
            # Local force indices, global node IDs and float64 vector sums.
            total += 4 * block.conn.size + (4 + 3 * 8) * len(np.unique(block.conn))
        return total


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

    BT (1), QEPH (24), and C0 triangles (1/2) use 1..9 Gauss points by
    default. Imported TYPE1 sections integrate piecewise-linear stresses
    between uniformly spaced fibers, including the two shell surfaces.
    Oriented BT and C0 laminates use one midpoint per ply on native cards,
    or two Gauss points per ply for exact elastic bending in the Python API.
    The initial global reference projects onto the shell. Angles are degrees
    about its positive normal. A missing Python reference uses local axis 1.
    For QEPH, hm, hf and hr weight membrane, transverse and rotational
    viscosity respectively. Zero coefficients leave the physical stiffness
    intact. Imported QEPH cards set all three to Dn (default 0.015)
    and independently set dm=0.015 for membrane resultants. Direct Python
    sections retain explicit control of membrane viscosity (zero by default).
    Stabilization limits Poisson's ratio to [-0.999, 0.499] and retains
    the sign of the off-diagonal elastic stiffness.
    """

    supported_elem_types = frozenset({"shell4", "tri3"})
    has_rotational_dofs = True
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
    type1_integration: bool = False
    variable_thickness: bool = False

    def contact_surface_topology(self, elem_type: str) -> tuple[tuple[int, ...], ...]:
        self.validate_for_element(elem_type)
        return (tuple(range(ELEM_NODE_COUNTS[elem_type])),)

    def contact_half_thickness(self) -> float:
        return 0.5 * self.thickness

    def contact_segment_stiffness(
        self, material: Material, area: np.ndarray, volume: np.ndarray,
    ) -> np.ndarray:
        """OpenCourant starter/source/interfaces/inter3d1/i7sti3.F, lines 578–615."""
        return np.full_like(area, self.thickness * material.contact_young_modulus())

    def __post_init__(self) -> None:
        self.prop_type = "shell"
        if self.has_orientation:
            self.integration_points()

    @property
    def has_orientation(self) -> bool:
        return bool(self.oriented or self.reference is not None or self.phi_ref or self.plies
                    or (self.dm and self.ishell != 24))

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
        return _unit_reference(self.reference, "Shell")

    def validate_for_element(self, elem_type: str, mesh=None, get_nodes=None) -> None:
        super().validate_for_element(elem_type)
        if mesh is not None and mesh.conn.size and self.reference is not None and get_nodes is not None:
            mesh.validate_projection(get_nodes(), self.unit_reference())

    def formulation_for(self, elem_type: str) -> int:
        self.validate_for_element(elem_type)
        self.integration_points()
        formulation = self.ishell if elem_type == "shell4" else self.ish3n
        shell_hourglass_columns(elem_type, formulation)
        return int(formulation)

    def block_group_key(self, elem_type: str) -> tuple[int, bool, bool]:
        return self.formulation_for(elem_type), self.type1_integration, self.variable_thickness

    def estimate_block_bytes(self, block: Any, fsize: int) -> int:
        hg = shell_hourglass_columns(block.elem_type, block.formulation)
        if any(p.type1_integration != self.type1_integration for p in block.properties.values()):
            raise ValueError("Mixed shell integration rules in one block")
        points = max(p.integration_points() for p in block.properties.values())
        # Float32 QEPH gathers a stable permutation and two vec3f per corner.
        gather = block.elem_type == "shell4" and block.formulation == 24 and fsize == 4
        corners = block.conn.size * (4 + 6 * fsize) if gather else 0
        return (_material_bytes(block, fsize, 9, points=points, extra=hg)
                + block.shell_property_bytes(fsize) + corners)

    def integration_points(self) -> int:
        if not isinstance(self.variable_thickness, bool):
            raise ValueError("Shell variable_thickness must be a bool")
        if self.variable_thickness and (not self.type1_integration or self.ishell != 1 or self.n_ipts != 1):
            raise ValueError("Ithick=1 requires a TYPE1 BT membrane with one point")
        if self.ishell == 24 and self.dm not in (0., .015):
            raise ValueError("QEPH membrane viscosity Dm must be 0 or 0.015")
        if not all(isinstance(ply, ShellPly) for ply in self.plies):
            raise ValueError("Laminate layers must be ShellPly instances")
        return _shell_quadrature.integration_points(self)

    def section_points(self) -> np.ndarray:
        return _shell_quadrature.section_points(self)

    def moment_weights(self) -> np.ndarray:
        """Signed section weights for bending moments, in units of length squared."""
        return _shell_quadrature.moment_weights(self)


@dataclass
class TrussProperty(Property):
    supported_elem_types = frozenset({"truss"})
    prop_type: str = field(init=False, default="truss")
    area: float = 0.0
    gap_ini: float = 0.0
    vol_min_ratio: float = 1.0e-3

    def validate(self) -> None:
        if not 0 < self.area < math.inf or not 0 <= self.gap_ini < math.inf:
            raise ValueError("Truss requires finite area > 0 and gap_ini >= 0")
        if not 0 <= self.vol_min_ratio < 1:
            raise ValueError("Truss vol_min_ratio must be in [0, 1)")

    def estimate_block_bytes(self, block: Any, fsize: int) -> int:
        """Axial stress and evolving area per element, three scalars per section."""
        return _material_bytes(block, fsize, 2) + len(block.properties) * 3 * fsize


@dataclass
class BeamProperty(Property):
    supported_elem_types = frozenset({"beam"})
    has_rotational_dofs = True
    prop_type: str = field(init=False, default="beam")
    area: float = 0.0
    iyy: float = 0.0
    izz: float = 0.0
    ixx: float = 0.0
    dm: float = 0.0
    df: float = 0.01
    ishear: int = 0
    ismstr: int = 4
    vol_min_ratio: float = 1.0e-3
    reference: Optional[Tuple[float, float, float]] = None

    def unit_reference(self) -> np.ndarray:
        return _unit_reference(self.reference, "Beam")

    def validate(self) -> None:
        for name in ("area", "iyy", "izz", "ixx"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"Beam {name} must be finite and > 0")
        if not (0 <= self.dm < math.inf and 0 <= self.df < math.inf):
            raise ValueError("Beam dm and df must be finite and >= 0")
        _check_flag("Beam ishear", self.ishear)
        _check_flag("Beam ismstr", self.ismstr, 4)
        if not 0 <= self.vol_min_ratio < 1:
            raise ValueError("Beam vol_min_ratio must be in [0, 1)")
        self.unit_reference()

    def estimate_block_bytes(self, block: Any, fsize: int) -> int:
        """Six resultants and director, section data, and one double E/G per material."""
        return (_material_bytes(block, fsize, 6, extra=3) + len(block.materials) * 8
                + len(block.properties) * (10 * fsize + 8))


@dataclass
class SpringProperty(Property):
    """Axial spring, OpenCourant starter/source/properties/spring/hm_read_prop04.F."""

    supported_elem_types = frozenset({"spring"})
    requires_material = False
    prop_type: str = field(init=False, default="spring")
    mass: float = 0.0
    k: float = 0.0
    c: float = 0.0
    ileng: int = 0
    force_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None
    a_scale: float = 1.0
    delta_min: float = -1.0e30
    delta_max: float = 1.0e30
    curve_x_unit: float = 1.0  # Remove the shared length conversion from x before applying AScale.
    # replace() must retain the converted reference when changing stiffness.
    _default_limit: float = field(default=1.0e30, kw_only=True, repr=False)

    def scale_limits(self, factor: float) -> None:
        """Keep the finite no-rupture defaults in the same units as the limits.

        hm_read_prop04.F:225-230 applies AScale1 before length conversion,
        even for Ileng=1. Apply both factors in the same order to all three
        values so no tolerance is needed when checking for explicit limits.
        """
        self.delta_min *= factor
        self.delta_max *= factor
        self._default_limit *= factor

    @property
    def has_deletion_limits(self) -> bool:
        return self.delta_min != -self._default_limit or self.delta_max != self._default_limit

    @property
    def is_linear_tensile_attachment(self) -> bool:
        """Undamped axial response with rupture enabled only in extension."""
        return (self.force_curve is None and self.ileng == 0 and self.c == 0 and self.k > 0
                and self.delta_min == -self._default_limit and 0 < self.delta_max < self._default_limit)

    def validate(self) -> None:
        if not all(0 < v < math.inf for v in (self.mass, self.a_scale, self.curve_x_unit)):
            raise ValueError("Spring mass, a_scale and curve_x_unit must be finite and > 0")
        if not (0 <= self.k < math.inf and 0 <= self.c < math.inf):
            raise ValueError("Spring k and c must be finite and >= 0")
        _check_flag("Spring ileng", self.ileng)
        if not -math.inf < self.delta_min < self.delta_max < math.inf:
            raise ValueError("Spring requires finite delta_min < delta_max")
        if self.force_curve is not None:
            x, y = self.force_curve
            Curve.from_arrays(self.prop_id, self.name, x, y)

    def formulation_for(self, elem_type: str) -> int:
        self.validate_for_element(elem_type)
        return 4

    def block_group_key(self, elem_type: str) -> Any:
        # Separate linear and tabulated kernels so response selection stays compile-time.
        return (self.formulation_for(elem_type), self.force_curve is not None)

    def estimate_curve_bytes(self, fsize: int) -> int:
        """Packed abscissae and ordinates. CSR offsets are shared by the block."""
        return 0 if self.force_curve is None else 2 * len(self.force_curve[0]) * fsize

    def estimate_block_bytes(self, block: Any, fsize: int) -> int:
        # Five int32, two double reference lengths, extension and force.
        # Six scalars and padded ileng per property. Optional CSR has one terminal offset.
        n = len(block.properties)
        curves = sum(p.estimate_curve_bytes(fsize) for p in block.properties.values())
        return len(block.conn) * (36 + 2 * fsize) + n * 7 * fsize + (curves + 4 * (n + 1) if curves else 0)


@dataclass
class SpringBeamProperty(Property):
    """Six-DOF spring, OpenCourant starter/source/properties/spring/hm_read_prop13.F."""

    supported_elem_types = frozenset({"spring"})
    requires_material = False
    has_rotational_dofs = True
    prop_type: str = field(init=False, default="spr_beam")
    mass: float = 0.0
    inertia: float = 0.0
    k: Tuple[float, ...] = (0.0,) * 6
    c: Tuple[float, ...] = (0.0,) * 6
    ileng: int = 0
    reference: Optional[Tuple[float, float, float]] = None

    def unit_reference(self) -> np.ndarray:
        return _unit_reference(self.reference, "Spring beam")

    def validate(self) -> None:
        if not (0 < self.mass < math.inf and 0 < self.inertia < math.inf):
            raise ValueError("Spring beam mass and inertia must be finite and > 0")
        for name, values in (("k", self.k), ("c", self.c)):
            coefficients = np.asarray(values, dtype=float)
            if coefficients.shape != (6,) or not np.isfinite(coefficients).all() or np.any(coefficients < 0):
                raise ValueError(f"Spring beam {name} requires six finite nonnegative values")
        _check_flag("Spring beam ileng", self.ileng)
        self.unit_reference()

    def formulation_for(self, elem_type: str) -> int:
        self.validate_for_element(elem_type)
        return 13

    def estimate_block_bytes(self, block: Any, fsize: int) -> int:
        # Same IDs and reference lengths as TYPE4, six deflections, six resultants and a director.
        # Mass, inertia, 12 coefficients, reference and padded ileng per property.
        return len(block.conn) * (36 + 15 * fsize) + len(block.properties) * 18 * fsize
