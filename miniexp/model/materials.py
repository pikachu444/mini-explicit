# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure-Python material, curve, and failure model IR (Warp-free)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from miniexp.model.material_base import FailureModel, Material
from miniexp.model.shell_materials import (
    CompositeFailure, CompositeShellMaterial, HillMaterial, HillTabMaterial, PLANE_STRESS_LAWS,
)

MAX_PRONY_TERMS: int = 6
PRONY_STATE_PER_TERM: int = 7
MAX_OGDEN_TERMS: int = 10

# Keep the IR independent of Warp. Element handlers recheck the actual law spec.
LAW_STATE_COLS: Dict[str, int] = {
    "law01_elastic": 0,
    "law02_johnson_cook": 3,
    "law02_zerilli_armstrong": 3,
    "law25_composite": 6,
    "law32_hill": 3,
    "law34_viscoelastic": MAX_PRONY_TERMS * PRONY_STATE_PER_TERM,
    "law36_plas_tab": 3,
    "law42_hyperelastic": 12,
    "law43_hill_tab": 3,
    "law44_cowper_symonds": 3,
    "law70_foam": 14,
}

LAW_PLASTIC_STATE_COLS: Dict[str, int] = {
    "law01_elastic": 0,
    "law02_johnson_cook": 3,
    "law02_zerilli_armstrong": 3,
    "law25_composite": 0,
    "law32_hill": 3,
    "law34_viscoelastic": 0,
    "law36_plas_tab": 3,
    "law42_hyperelastic": 0,
    "law43_hill_tab": 3,
    "law44_cowper_symonds": 3,
    "law70_foam": 0,
}

FAILURE_STATE_COLS: Dict[str, int] = {
    "none": 0,
    "fail_composite": 1,
    "fail_plastic_strain": 1,
    "fail_johnson_cook": 1,
}


def resolve_state_cols(law_type: str, failure_type: Optional[str]) -> Tuple[int, int]:
    """Return (n_state, n_fail) from IR tables, failing fast on unknown IDs."""
    if law_type not in LAW_STATE_COLS:
        raise KeyError(
            f"Unsupported material law {law_type!r}. Available: {sorted(LAW_STATE_COLS)}"
        )
    if failure_type is None:
        n_fail = 0
    elif failure_type not in FAILURE_STATE_COLS:
        raise KeyError(
            f"Unsupported failure model {failure_type!r}. "
            f"Available: {sorted(FAILURE_STATE_COLS)}"
        )
    else:
        n_fail = FAILURE_STATE_COLS[failure_type]
    return LAW_STATE_COLS[law_type], n_fail


def estimate_material_table_bytes(materials: Mapping[int, "Material"], fsize: int) -> int:
    """Estimate device auxiliary buffer bytes for tabulated/parameterized laws (Warp-free).

    Single source of truth shared by `miniexp.resources` and element block estimators.
    """
    total = 0
    for mat in materials.values():
        if isinstance(mat, HillTabMaterial):
            n_pts = sum(len(c[1]) for c in mat.curves)
            total += (2 * n_pts + len(mat.curves)) * fsize + 8 * len(mat.curves)
        elif isinstance(mat, TabulatedPlasticMaterial) and mat.curves:
            n_pts = sum(len(c[1]) for c in mat.curves)
            total += (2 * n_pts + len(mat.curves) * 4) * fsize + len(mat.curves) * 16
        elif isinstance(mat, TabulatedFoamMaterial) and mat.load_curve is not None:
            n_pts = len(mat.load_curve[0])
            if mat.unload_curve is not None:
                n_pts += len(mat.unload_curve[0])
            total += 2 * n_pts * fsize + 4
        elif isinstance(mat, HyperelasticMaterial) and mat.ogden_terms:
            total += 2 * len(mat.ogden_terms) * fsize + 4
    return int(total)


def _rate_mode_code(mode: str) -> int:
    """Internal rate selectors. Native VP flags are translated by the reader."""
    modes = ("total", "plastic", "deviatoric")
    if mode not in modes:
        raise ValueError(f"Unsupported rate_mode={mode!r}, expected one of {modes}")
    return modes.index(mode)


def _validate_failure_state_cols(law_type: str, n_state: int, fail_type: str) -> None:
    if fail_type == "fail_composite" and law_type != "law25_composite":
        raise ValueError("CompositeFailure requires LAW25")
    # State columns store plastic strain, plastic rate and material rate.
    required = {"fail_plastic_strain": 1, "fail_johnson_cook": 3}.get(fail_type, 0)
    if n_state < required:
        raise ValueError(
            f"{fail_type} requires {required} plastic state column(s), "
            f"but {law_type} provides {n_state}"
        )


@dataclass
class Curve:
    """Tabulated (x, y) material curve (OpenCourant /FUNCT)."""

    curve_id: int
    name: str
    x: np.ndarray  # 1D float64
    y: np.ndarray  # 1D float64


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
class ViscoelasticMaterial(Material):
    """Boltzmann / multi-term Prony series viscoelastic material (OpenCourant LAW34 / /VISC/PRONY)."""

    K_inf: float = 0.0
    G_inf: float = 0.0
    prony_shear: List[Tuple[float, float]] = field(default_factory=list)
    prony_bulk: List[Tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.law_type = "law34_viscoelastic"

    @classmethod
    def from_boltzmann(
        cls,
        mat_id: int,
        name: str,
        rho: float,
        K: float,
        G0: float,
        G_inf: float,
        beta: float,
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


@dataclass
class HyperelasticMaterial(Material):
    """Compressible hyperelastic Ogden/Mooney-Rivlin/Neo-Hookean (OpenCourant LAW42 / /MAT/OGDEN)."""

    nu: float = 0.495
    ogden_terms: List[Tuple[float, float]] = field(default_factory=list)
    iform: int = 1
    sigma_cut: float = 0.0
    bulk_modulus: Optional[float] = None

    def __post_init__(self) -> None:
        self.law_type = "law42_hyperelastic"

    @classmethod
    def from_neo_hookean(
        cls,
        mat_id: int,
        rho: float,
        mu: float,
        nu: float = 0.495,
        iform: int = 1,
        name: str = "",
        bulk_modulus: Optional[float] = None,
    ) -> "HyperelasticMaterial":
        """Construct compressible Neo-Hookean rubber: Psi_iso = (mu/2) * (I1_bar - 3)."""
        return cls(
            mat_id=mat_id,
            name=name or f"neo_hookean_{mat_id}",
            rho=rho,
            nu=nu,
            ogden_terms=[(float(mu), 2.0)],
            iform=iform,
            bulk_modulus=bulk_modulus,
        )

    @classmethod
    def from_mooney_rivlin(
        cls,
        mat_id: int,
        rho: float,
        C10: float,
        C01: float,
        nu: float = 0.495,
        iform: int = 1,
        name: str = "",
        bulk_modulus: Optional[float] = None,
    ) -> "HyperelasticMaterial":
        """Construct 2-term Mooney-Rivlin rubber: Psi_iso = C10*(I1_bar-3) + C01*(I2_bar-3)."""
        terms: List[Tuple[float, float]] = []
        if C10 != 0.0:
            terms.append((2.0 * float(C10), 2.0))
        if C01 != 0.0:
            terms.append((-2.0 * float(C01), -2.0))
        return cls(
            mat_id=mat_id,
            name=name or f"mooney_rivlin_{mat_id}",
            rho=rho,
            nu=nu,
            ogden_terms=terms,
            iform=iform,
            bulk_modulus=bulk_modulus,
        )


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
