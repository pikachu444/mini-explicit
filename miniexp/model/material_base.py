# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Common identities of constitutive laws and their independent failure criteria."""

from __future__ import annotations

from dataclasses import dataclass, field
import decimal
import math
from typing import Any, ClassVar, Optional, Sequence

import numpy as np


@dataclass
class Material:
    """Base material definition."""

    mat_id: int
    name: str
    rho: float
    law_type: str = field(init=False)

    is_plane_stress: ClassVar[bool] = False
    supports_oriented_qeph: ClassVar[bool] = False
    has_membrane_viscosity: ClassVar[bool] = False
    requires_layered_shell: ClassVar[bool] = False
    supports_truss: ClassVar[bool] = False
    supports_tet10: ClassVar[bool] = False
    supports_penta6: ClassVar[bool] = False
    supports_heph: ClassVar[bool] = False
    requires_aligned_orthotropic: ClassVar[bool] = False
    supports_beam: ClassVar[bool] = False
    supports_rate_dependent_failure: ClassVar[bool] = True
    supports_variable_thickness: ClassVar[bool] = False

    def contact_bulk_modulus(self) -> float:
        """Solid contact modulus in pressure units (OpenCourant PM(32))."""
        raise ValueError(f"Material {self.mat_id} requires explicit solid contact stiffness")

    def contact_young_modulus(self) -> float:
        """Shell contact modulus in pressure units (OpenCourant PM(20))."""
        raise ValueError(f"Material {self.mat_id} requires explicit shell contact stiffness")

    def validate(self) -> None:
        if not math.isfinite(self.rho) or self.rho <= 0.0:
            raise ValueError(f"Material {self.mat_id} rho must be finite and > 0, got {self.rho}")

    def resolve_failure(self, explicit: Optional[FailureModel]) -> Optional[FailureModel]:
        return explicit

    def validate_with_failure(self, explicit: Optional[FailureModel]) -> None:
        self.validate_failure_rate(explicit)

    def validate_block_failure(self, failure: Optional[FailureModel]) -> None:
        """Validate the already resolved criterion supplied to a block handler."""
        self.validate_with_failure(failure)

    def validate_failure_rate(self, failure: Optional[FailureModel]) -> None:
        if (failure is not None and not self.supports_rate_dependent_failure
                and failure.is_rate_dependent()):
            raise ValueError(f"Rate-dependent {failure.fail_type} is unsupported on {self.law_type}")

    def validate_section(self, elem_type: str, prop: Any) -> None:
        if self.requires_aligned_orthotropic != getattr(prop, "aligned_orthotropic", False):
            raise ValueError(f"TYPE6 aligned orthotropic section mismatch for {self.law_type}")
        if self.requires_aligned_orthotropic and (elem_type != "hex8" or prop.isolid != 1):
            raise ValueError(f"{self.law_type} requires TYPE6 HEX8 Isolid=1")
        if elem_type == "tet10" and not self.supports_tet10:
            raise ValueError(f"tet10 is unsupported for {self.law_type}")
        if elem_type == "penta6" and not self.supports_penta6:
            raise ValueError(f"penta6 is unsupported for {self.law_type}")
        if elem_type == "hex8" and getattr(prop, "heph", False) and not self.supports_heph:
            raise ValueError(f"HEPH is unsupported for {self.law_type}")
        if elem_type == "truss" and not self.supports_truss:
            raise ValueError(f"{self.law_type} does not support truss elements")
        if elem_type == "beam" and not self.supports_beam:
            raise ValueError(f"{self.law_type} does not support beam elements")
        shell = getattr(prop, "prop_type", None) == "shell"
        if elem_type in ("shell4", "tri3") and not shell:
            raise ValueError(f"{type(prop).__name__} does not support {elem_type}, expected ShellProperty")
        if shell and prop.variable_thickness and not self.supports_variable_thickness:
            raise ValueError(f"Ithick=1 is unsupported for {self.law_type}")
        if not self.is_plane_stress:
            if shell and prop.has_orientation:
                raise ValueError("Oriented shells require a plane-stress material")
            return
        if elem_type not in ("shell4", "tri3") or not shell:
            raise ValueError(f"{self.law_type} is a shell-only plane-stress law")
        if prop.type1_integration:
            # Even the default ply axis can rotate relative to the element.
            # TYPE1 bending work requires both stresses in the element frame.
            raise ValueError(f"TYPE1 integration is incompatible with plane-stress law {self.law_type}")
        if elem_type == "shell4" and prop.ishell == 24:
            if prop.plies or not self.supports_oriented_qeph:
                raise ValueError(f"Anisotropic QEPH (Ishell=24) unsupported for {self.law_type}")
        if self.requires_layered_shell and not prop.plies:
            raise ValueError(f"{self.law_type} requires a layered shell with at least one ply")
        if prop.dm and not (self.has_membrane_viscosity or
                            (self.supports_oriented_qeph and prop.ishell == 24)):
            raise ValueError(f"Membrane viscosity Dm is unsupported for {self.law_type}")
        if any(ply.material_id not in (None, self.mat_id) for ply in prop.plies):
            raise ValueError("Each ply material_id must match the part material")

    def estimate_table_bytes(self, fsize: int) -> int:
        return 0


class _IsotropicElasticity(Material):
    """Elastic contact moduli for isotropic and isotropically elastic plastic laws.

    OpenCourant starter/source/materials/mat/mat001/hm_read_mat01.F and
    starter/source/materials/mat/mat036/hm_read_mat36.F.
    """

    E: float
    nu: float

    def contact_bulk_modulus(self) -> float:
        if not -1.0 < self.nu < 0.5:
            raise ValueError(f"Invalid Poisson ratio for solid contact on material {self.mat_id}")
        return self.E / (3.0 * (1.0 - 2.0 * self.nu))

    def contact_young_modulus(self) -> float:
        return self.E


class _StrainLimitMaterial(_IsotropicElasticity):
    """A block may carry the resolved strain limit as its single criterion."""

    eps_max: float

    def _strain_limit(self, explicit: Optional[FailureModel]) -> float:
        limit = _checked_eps_max(self.mat_id, self.eps_max)
        if explicit is not None and limit > 0.0:
            raise ValueError(f"Material {self.mat_id} defines both an explicit failure model "
                             f"and mat.eps_max={limit}")
        return limit

    def validate_with_failure(self, explicit: Optional[FailureModel]) -> None:
        super().validate_with_failure(explicit)
        self.resolve_failure(explicit)

    def validate_block_failure(self, failure: Optional[FailureModel]) -> None:
        # Dataclass equality checks the criterion type, both IDs and the exact threshold.
        if failure is not None and failure.fail_id == -int(self.mat_id) and failure == self.resolve_failure(None):
            return
        super().validate_block_failure(failure)


@dataclass
class FailureModel:
    """Base failure model attached to a material ID."""

    fail_id: int
    mat_id: int
    fail_type: str = field(init=False)

    def is_rate_dependent(self) -> bool:
        return False

    def validate(self) -> None:
        return None


def _checked_eps_max(mat_id: int, value: Any) -> float:
    message = f"Material {mat_id} eps_max must be finite and >= 0, got {value!r}"
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == np.bool_:
            raise ValueError(message)
        value = value.item()
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(message)
    try:
        if isinstance(value, str):
            dec = decimal.Decimal(value.strip())
            if not dec.is_finite() or dec < 0 or (dec > 0 and float(dec) == 0.0):
                raise ValueError(message)
            value = dec
        limit = float(value)
    except (decimal.InvalidOperation, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not 0 <= limit < math.inf:
        raise ValueError(message)
    return limit


@dataclass
class Curve:
    """Tabulated (x, y) material curve (OpenCourant /FUNCT)."""

    curve_id: int
    name: str
    x: np.ndarray  # 1D float64
    y: np.ndarray  # 1D float64

    @classmethod
    def from_arrays(cls, curve_id: int, name: str, x: Sequence[float] | np.ndarray,
                    y: Sequence[float] | np.ndarray) -> Curve:
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        if xa.ndim != 1 or ya.ndim != 1 or xa.shape != ya.shape or xa.size < 2:
            raise ValueError(f"Curve {curve_id} requires matching 1D arrays with >= 2 points")
        if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
            raise ValueError(f"Curve {curve_id} values must be finite")
        if not np.all(np.diff(xa) > 0.0):
            raise ValueError(f"/FUNCT curve {curve_id} abscissae must be strictly increasing")
        return cls(curve_id, name or f"curve_{curve_id}", xa.copy(), ya.copy())
