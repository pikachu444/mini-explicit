# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure-Python material, curve, and failure model IR (Warp-free)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Real
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

import numpy as np

from miniexp.model._plastic_table import _law36_zero_crossing, plastic_knots
from miniexp.model.failures import (
    CompositeFailure, HoneycombFailure, JohnsonCookFailure, PlasticStrainFailure,
)
from miniexp.model.material_base import (
    Curve, FailureModel, Material, _checked_eps_max, _IsotropicElasticity, _StrainLimitMaterial,
)
from miniexp.model.shell_materials import (
    CompositeShellMaterial, HillMaterial, HillTabMaterial, PLANE_STRESS_LAWS,
)

MAX_PRONY_TERMS: int = 6
PRONY_STATE_PER_TERM: int = 7
MAX_OGDEN_TERMS: int = 10

# Total state width and the leading plastic columns available to failure laws.
_STATE_WIDTHS = {
    "law01_elastic": (0, 0),
    "law02_johnson_cook": (3, 3),
    "law02_zerilli_armstrong": (3, 3),
    "law25_composite": (6, 0),
    "law28": (12, 0),
    "law32_hill": (3, 3),
    "law34_viscoelastic": (MAX_PRONY_TERMS * PRONY_STATE_PER_TERM, 0),
    "law36_plas_tab": (3, 3),
    "law42_hyperelastic": (12, 0),
    "law43_hill_tab": (3, 3),
    "law44_cowper_symonds": (3, 3),
    "law70_foam": (14, 0),
}
LAW_STATE_COLS = {law: width for law, (width, _) in _STATE_WIDTHS.items()}
LAW_PLASTIC_STATE_COLS = {law: plastic for law, (_, plastic) in _STATE_WIDTHS.items()}

FAILURE_STATE_COLS: Dict[str, int] = {
    "none": 0,
    "fail_composite": 1,
    "fail_honeycomb": 1,
    "fail_plastic_strain": 1,
    "fail_johnson_cook": 1,
}


def resolve_state_cols(law_type: str, failure_type: Optional[str]) -> Tuple[int, int]:
    """Return (n_state, n_fail) from IR tables, failing fast on unknown IDs."""
    if law_type not in LAW_STATE_COLS:
        raise KeyError(
            f"Unsupported material law {law_type!r}. Available: {sorted(LAW_STATE_COLS)}"
        )
    if failure_type is not None and failure_type not in FAILURE_STATE_COLS:
        raise KeyError(f"Unsupported failure model {failure_type!r}. Available: {sorted(FAILURE_STATE_COLS)}")
    return LAW_STATE_COLS[law_type], 0 if failure_type is None else FAILURE_STATE_COLS[failure_type]


def estimate_material_table_bytes(materials: Mapping[int, "Material"], fsize: int) -> int:
    """Auxiliary device bytes shared by resource and block estimators."""
    return int(sum(mat.estimate_table_bytes(fsize) for mat in materials.values()))


def line_parameter_bytes(law: str, failure: Optional[str], count: int, fsize: int) -> int:
    """Aligned parameter structs, double density, and dummy arrays for laws without tables."""
    slots = {
        "law01_elastic": 7, "law02_johnson_cook": 15, "law02_zerilli_armstrong": 18,
        "law34_viscoelastic": 31, "law36_plas_tab": 14 if fsize == 4 else 12,
        "law44_cowper_symonds": 15,
    }
    fail = {"none": 4, "fail_plastic_strain": fsize, "fail_johnson_cook": 6 * fsize}
    aux = 0 if law == "law36_plas_tab" else fsize + 4
    return count * (slots[law] * fsize + fail[failure or "none"] + 8) + aux


def _rate_mode_code(mode: str) -> int:
    """Internal rate selectors. Native VP flags are translated by the reader."""
    modes = ("total", "plastic", "deviatoric")
    if mode not in modes:
        raise ValueError(f"Unsupported rate_mode={mode!r}, expected one of {modes}")
    return modes.index(mode)


FAILURE_ALLOWED_LAWS: Dict[str, frozenset[str]] = {
    "fail_composite": frozenset({"law25_composite"}),
    "fail_honeycomb": frozenset({"law28"}),
}
FAILURE_REQUIRED_PLASTIC_COLS: Dict[str, int] = {
    "fail_composite": 0,
    "fail_honeycomb": 0,
    "fail_plastic_strain": 1,
    "fail_johnson_cook": 3,
}


def _validate_failure_state_cols(law_type: str, n_state: int, fail_type: str) -> None:
    allowed = FAILURE_ALLOWED_LAWS.get(fail_type)
    if allowed is not None and law_type not in allowed:
        raise ValueError(f"{fail_type} is only supported for {sorted(allowed)}, got {law_type}")
    # State columns store plastic strain, plastic rate and material rate.
    required = FAILURE_REQUIRED_PLASTIC_COLS.get(fail_type, 0)
    if n_state < required:
        raise ValueError(
            f"{fail_type} requires {required} plastic state column(s), "
            f"but {law_type} provides {n_state}"
        )


@dataclass
class ElasticMaterial(_IsotropicElasticity):
    """Isotropic linear elastic material (OpenCourant LAW1)."""

    supports_truss: ClassVar[bool] = True
    supports_tet10: ClassVar[bool] = True
    supports_penta6: ClassVar[bool] = True
    supports_heph: ClassVar[bool] = True
    supports_beam: ClassVar[bool] = True

    E: float = 0.0
    nu: float = 0.3

    def __post_init__(self) -> None:
        self.law_type = "law01_elastic"

    def validate(self) -> None:
        super().validate()
        mid = self.mat_id
        if not math.isfinite(self.E) or self.E <= 0.0:
            raise ValueError(f"ElasticMaterial {mid} E must be finite and > 0, got {self.E}")
        if not math.isfinite(self.nu) or not (-1.0 < self.nu < 0.5):
            raise ValueError(f"ElasticMaterial {mid} nu must be in (-1, 0.5), got {self.nu}")


@dataclass
class HoneycombMaterial(Material):
    """Aligned LAW28, equal E and G=E/2 with one common constant stress cap.

    OpenCourant starter/source/materials/mat/mat028/hm_read_mat28.F and
    engine/source/materials/mat/mat028/sigeps28.F. SI density in kg/m³,
    Young's modulus and limiting stress in Pa.
    """

    requires_aligned_orthotropic: ClassVar[bool] = True
    E: float = 0.0
    cap: float = 0.0

    def __post_init__(self) -> None:
        self.law_type = "law28"

    def validate(self) -> None:
        for field_name in ("rho", "E", "cap"):
            value = getattr(self, field_name)
            if not isinstance(value, Real) or isinstance(value, bool) or not 0.0 < value < math.inf:
                raise ValueError(f"LAW28 requires positive finite scalar {field_name}")

    def resolve_failure(self, explicit: Optional[FailureModel]) -> Optional[FailureModel]:
        self.validate_with_failure(explicit)
        return explicit

    def validate_with_failure(self, explicit: Optional[FailureModel]) -> None:
        if explicit is not None:
            if explicit.fail_type != "fail_honeycomb" or explicit.mat_id != self.mat_id:
                raise ValueError("LAW28 accepts only a matching HoneycombFailure")
            explicit.validate()


class _RatePlasticMaterial(_StrainLimitMaterial):
    # Concrete dataclasses retain their original positional field order.
    rate_mode: str

    def validate(self) -> None:
        super().validate()
        _rate_mode_code(self.rate_mode)
        _checked_eps_max(self.mat_id, self.eps_max)

    def resolve_failure(self, explicit: Optional[FailureModel]) -> Optional[FailureModel]:
        eps_max = self._strain_limit(explicit)
        if eps_max == 0.0:
            return explicit
        return PlasticStrainFailure(-int(self.mat_id), self.mat_id, eps_max)


@dataclass
class JohnsonCookMaterial(_RatePlasticMaterial):
    """Elasto-plastic Johnson-Cook material (OpenCourant LAW2)."""

    supports_truss: ClassVar[bool] = True
    supports_beam: ClassVar[bool] = True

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
class TabulatedPlasticMaterial(_RatePlasticMaterial):
    """Tabulated piecewise-linear elasto-plastic material (OpenCourant LAW36).

    `curves` holds `(strain_rate, eps_p_array, sigma_array)` entries sorted by
    strictly increasing strain rate when multiple rate curves are provided.
    """

    supports_truss: ClassVar[bool] = True

    E: float = 0.0
    nu: float = 0.3
    curves: List[Tuple[float, np.ndarray, np.ndarray]] = field(default_factory=list)
    log_rate_interp: bool = False
    eps_max: float = 0.0
    rate_mode: str = "plastic"
    # Frequency in inverse model time. Zero preserves unfiltered Python tables.
    rate_cutoff: float = 0.0

    def __post_init__(self) -> None:
        self.law_type = "law36_plas_tab"

    def validate(self) -> None:
        super().validate()
        if not math.isfinite(self.rate_cutoff) or self.rate_cutoff < 0:
            raise ValueError("LAW36 cutoff must be finite and nonnegative")
        if self.rate_cutoff and (self.rate_mode != "deviatoric" or len(self.curves) < 2 or self.log_rate_interp):
            raise ValueError("Filtered LAW36 requires linear deviatoric multi-rate curves")
        if self.rate_cutoff:
            previous = -1.0
            for rate, _, stress in self.curves:
                if not math.isfinite(rate) or rate < 0 or rate <= previous:
                    raise ValueError("Filtered LAW36 rates must remain finite and strictly increasing")
                if not np.isfinite(stress).all() or np.any(np.asarray(stress) <= 0):
                    raise ValueError("Filtered LAW36 requires positive finite yield stresses")
                previous = rate

    def validate_section(self, elem_type: str, prop: Any) -> None:
        super().validate_section(elem_type, prop)
        if self.rate_cutoff and elem_type not in ("hex8", "tet4"):
            raise ValueError(f"Filtered LAW36 requires solid elements, got {elem_type}")

    def _strain_limit(self, explicit: Optional[FailureModel]) -> float:
        limit = super()._strain_limit(explicit)
        zero = _law36_zero_crossing(self)
        if explicit is not None and zero is not None:
            raise ValueError(f"LAW36 material {self.mat_id} has both a curve zero crossing and explicit failure")
        if zero is not None and zero > 0.0:
            limit = min(limit, zero) if limit else zero
        return limit

    def estimate_table_bytes(self, fsize: int) -> int:
        n_pts, n_curves = sum(len(c[1]) for c in self.curves), len(self.curves)
        knots = plastic_knots(self.curves, np.float32 if fsize == 4 else np.float64)
        return (2 * n_pts + n_curves + len(knots)) * fsize + (1 + 2 * n_curves) * 4


@dataclass
class CowperSymondsMaterial(_RatePlasticMaterial):
    """Rate-dependent Cowper-Symonds elasto-plastic material (OpenCourant LAW44)."""

    supports_truss: ClassVar[bool] = True
    supports_beam: ClassVar[bool] = True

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

    def validate(self) -> None:
        super().validate()
        self.check_virgin_yield()

    def check_virgin_yield(self, ctx: str = "") -> None:
        # sigeps44.F:266-287 jumps from A to A+B immediately after yield.
        if self.n == 0 and self.B > 0:
            raise ValueError(f"LAW44 n=0 with B>0 has unsupported discontinuous yield {ctx}".rstrip())


@dataclass
class ZerilliArmstrongMaterial(_RatePlasticMaterial):
    """Isothermal BCC Zerilli-Armstrong elasto-plastic material (OpenCourant LAW2 option)."""

    supports_truss: ClassVar[bool] = True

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
class ViscoelasticMaterial(Material):
    """Boltzmann / multi-term Prony series viscoelastic material (OpenCourant LAW34 / /VISC/PRONY)."""

    supports_truss: ClassVar[bool] = True
    supports_variable_thickness: ClassVar[bool] = True

    K_inf: float = 0.0
    G_inf: float = 0.0
    prony_shear: List[Tuple[float, float]] = field(default_factory=list)
    prony_bulk: List[Tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.law_type = "law34_viscoelastic"

    def validate_section(self, elem_type: str, prop: Any) -> None:
        super().validate_section(elem_type, prop)
        if elem_type in ("shell4", "tri3"):
            if (elem_type != "shell4" or prop.ishell != 1 or not prop.type1_integration
                    or prop.ismstr != 2 or prop.n_ipts != (1 if prop.variable_thickness else 3)
                    or len(self.prony_shear) != 1 or self.prony_bulk or self.G_inf <= 0
                    or not all(math.isfinite(x) and x > 0 for x in self.prony_shear[0])):
                raise ValueError("LAW34 requires single-branch BT shell4 TYPE1 with Ismstr=2 and N=1 (variable) or 3 (fixed)")

    def contact_bulk_modulus(self) -> float:
        """Instantaneous tangent used for contact and wave propagation."""
        return self.K_inf + sum(k for k, _ in self.prony_bulk)

    def contact_young_modulus(self) -> float:
        """OpenCourant starter/source/materials/mat/mat034/hm_read_mat34.F."""
        k = self.contact_bulk_modulus()
        g = self.G_inf + sum(g for g, _ in self.prony_shear)
        return 9.0 * k * g / (3.0 * k + g)

    def validate(self) -> None:
        super().validate()
        mid = self.mat_id
        if not math.isfinite(self.K_inf) or self.K_inf <= 0.0:
            raise ValueError(f"ViscoelasticMaterial {mid} K_inf must be > 0, got {self.K_inf}")
        if not math.isfinite(self.G_inf) or self.G_inf < 0.0:
            raise ValueError(f"ViscoelasticMaterial {mid} G_inf must be >= 0, got {self.G_inf}")
        if len(self.prony_shear) > MAX_PRONY_TERMS or len(self.prony_bulk) > MAX_PRONY_TERMS:
            raise ValueError(f"ViscoelasticMaterial {mid} exceeds MAX_PRONY_TERMS={MAX_PRONY_TERMS}")

    @classmethod
    def from_boltzmann(
        cls, mat_id: int, name: str, rho: float, K: float, G0: float, G_inf: float, beta: float,
    ) -> "ViscoelasticMaterial":
        """Construct 1-term Boltzmann viscoelasticity matching OpenCourant /MAT/LAW34."""
        if G0 < G_inf or G_inf < 0.0:
            raise ValueError(
                f"LAW34 mat {mat_id} requires G0 >= G_inf >= 0, got G0={G0}, G_inf={G_inf}"
            )
        if beta <= 0.0:
            raise ValueError(f"LAW34 mat {mat_id} requires beta > 0, got beta={beta}")
        gv = G0 - G_inf
        shear = [(gv, beta)] if gv > 0.0 else []
        return cls(mat_id=mat_id, name=name, rho=rho, K_inf=K, G_inf=G_inf, prony_shear=shear)


@dataclass
class TabulatedFoamMaterial(Material):
    """Tabulated compressible foam with unloading/hysteresis (OpenCourant LAW70 / /MAT/FOAM_TAB)."""

    E0: float = 0.0
    nu: float = 0.0
    E_max: float = 0.0
    eps_max: float = 1.0
    load_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None
    unload_curve: Optional[Tuple[np.ndarray, np.ndarray]] = None
    iflag: int = 0
    shape: float = 1.0
    hys: float = 1.0

    def __post_init__(self) -> None:
        self.law_type = "law70_foam"

    def contact_bulk_modulus(self) -> float:
        """OpenCourant starter/source/materials/mat/mat070/law70_upd.F."""
        return self.E0 / (3.0 * (1.0 - 2.0 * self.nu))

    def contact_young_modulus(self) -> float:
        return self.E0

    def validate(self) -> None:
        super().validate()
        mid = self.mat_id
        if not math.isfinite(self.E0) or self.E0 <= 0.0:
            raise ValueError(f"TabulatedFoamMaterial {mid} E0 must be > 0, got {self.E0}")
        if not math.isfinite(self.nu) or not (0.0 <= self.nu < 0.5):
            raise ValueError(f"TabulatedFoamMaterial {mid} nu must be in [0, 0.5), got {self.nu}")
        if self.load_curve is None:
            raise ValueError(f"LAW70 mat {mid} requires load_curve")
        if self.iflag not in (0, 1, 2, 3, 4):
            raise ValueError(f"TabulatedFoamMaterial {mid} iflag must be in 0..4, got {self.iflag}")
        if self.iflag in (1, 2) and self.unload_curve is None:
            raise ValueError(f"LAW70 mat {mid} iflag={self.iflag} requires unload_curve")

    def estimate_table_bytes(self, fsize: int) -> int:
        if self.load_curve is None:
            return 0
        n_pts = len(self.load_curve[0])
        if self.unload_curve is not None:
            n_pts += len(self.unload_curve[0])
        return 2 * n_pts * fsize + 4


@dataclass
class HyperelasticMaterial(Material):
    """Compressible hyperelastic Ogden/Mooney-Rivlin/Neo-Hookean (OpenCourant LAW42 / /MAT/OGDEN)."""

    supports_variable_thickness: ClassVar[bool] = True
    has_membrane_viscosity: ClassVar[bool] = True
    nu: float = 0.495
    ogden_terms: List[Tuple[float, float]] = field(default_factory=list)
    iform: int = 1
    sigma_cut: float = 0.0
    bulk_modulus: Optional[float] = None

    def __post_init__(self) -> None:
        self.law_type = "law42_hyperelastic"

    def validate_section(self, elem_type: str, prop: Any) -> None:
        super().validate_section(elem_type, prop)
        if elem_type in ("shell4", "tri3"):
            if (elem_type != "shell4" or not prop.variable_thickness or prop.ismstr != 2
                    or self.iform != 1 or self.sigma_cut or self.bulk_modulus is not None
                    or len(self.ogden_terms) != 1 or self.ogden_terms[0][1] != 2.0):
                raise ValueError("LAW42 shell4 requires an Ithick=1 BT membrane and a single "
                                 "Neo-Hookean term (alpha=2, Iform=1, no cutoff or bulk override)")

    def contact_young_modulus(self) -> float:
        """OpenCourant starter/source/materials/mat/mat042/law42_upd.F."""
        return sum(mu * alpha for mu, alpha in self.ogden_terms) * (1.0 + self.nu)

    def contact_bulk_modulus(self) -> float:
        if self.bulk_modulus is not None:
            return self.bulk_modulus
        return self.contact_young_modulus() / (3.0 * (1.0 - 2.0 * self.nu))

    def validate(self) -> None:
        super().validate()
        mid = self.mat_id
        if not math.isfinite(self.nu) or not (0.0 <= self.nu < 0.5):
            raise ValueError(f"HyperelasticMaterial mat {mid} nu must be in [0, 0.5), got {self.nu}")
        if self.iform not in (1, 2):
            raise ValueError(f"HyperelasticMaterial mat {mid} iform must be 1 or 2, got {self.iform}")
        nz_terms = [(float(mu), float(al)) for mu, al in self.ogden_terms if float(mu) != 0.0]
        if not (1 <= len(nz_terms) <= MAX_OGDEN_TERMS):
            raise ValueError(
                f"HyperelasticMaterial mat {mid} requires 1..{MAX_OGDEN_TERMS} non-zero Ogden terms"
            )

    def estimate_table_bytes(self, fsize: int) -> int:
        return 2 * len(self.ogden_terms) * fsize + 4 if self.ogden_terms else 0

    @classmethod
    def from_neo_hookean(
        cls, mat_id: int, rho: float, mu: float, nu: float = 0.495, iform: int = 1,
        name: str = "", bulk_modulus: Optional[float] = None,
    ) -> "HyperelasticMaterial":
        """Construct compressible Neo-Hookean rubber: Psi_iso = (mu/2) * (I1_bar - 3)."""
        return cls(mat_id=mat_id, name=name or f"neo_hookean_{mat_id}", rho=rho, nu=nu,
                   ogden_terms=[(float(mu), 2.0)], iform=iform, bulk_modulus=bulk_modulus)

    @classmethod
    def from_mooney_rivlin(
        cls, mat_id: int, rho: float, C10: float, C01: float, nu: float = 0.495,
        iform: int = 1, name: str = "", bulk_modulus: Optional[float] = None,
    ) -> "HyperelasticMaterial":
        """Construct 2-term Mooney-Rivlin rubber: Psi_iso = C10*(I1_bar-3) + C01*(I2_bar-3)."""
        terms: List[Tuple[float, float]] = []
        if C10 != 0.0:
            terms.append((2.0 * float(C10), 2.0))
        if C01 != 0.0:
            terms.append((-2.0 * float(C01), -2.0))
        return cls(mat_id=mat_id, name=name or f"mooney_rivlin_{mat_id}", rho=rho, nu=nu,
                   ogden_terms=terms, iform=iform, bulk_modulus=bulk_modulus)
