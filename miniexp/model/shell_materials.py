# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Plane-stress inputs, in working units.

OpenCourant starter/source/materials/mat/mat032/hm_read_mat32.F,
starter/source/materials/mat/mat043/hm_read_mat43.F,
starter/source/materials/mat/mat025/read_mat25_tsaiwu.F90 and
engine/source/materials/mat/mat025/mat25_tsaiwu_c.F90.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral
from typing import ClassVar, Optional

import numpy as np

from miniexp.model.failures import CompositeFailure, PlasticStrainFailure
from miniexp.model.material_base import (
    FailureModel, Material, _checked_eps_max, _IsotropicElasticity, _StrainLimitMaterial,
)

PLANE_STRESS_LAWS = frozenset({"law25_composite", "law32_hill", "law43_hill_tab"})


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive, got {value}")


def _validate_hill(m: HillMaterial | HillTabMaterial) -> None:
    _positive(rho=m.rho, E=m.E, r00=m.r00, r45=m.r45, r90=m.r90)
    if not -1 < m.nu < 0.5:
        raise ValueError("Hill nu must be in (-1, 0.5)")
    if (not isinstance(m.iyield, Integral) or isinstance(m.iyield, bool)
            or m.iyield not in (0, 1)):
        raise ValueError("Hill iyield must be 0 (mean) or 1 (rolling direction)")


@dataclass
class HillMaterial(_IsotropicElasticity):
    """LAW32. Y = min(A (eps0 + ep)^n, sigma_max), zero cap disables clipping.

    E, A and sigma_max are stresses. The three r values are plastic width
    to thickness strain ratios in tension along 0, 45 and 90 degrees.
    """

    is_plane_stress: ClassVar[bool] = True
    # m32plas.F uses a component maximum, while our rate is a principal rate.
    supports_rate_dependent_failure: ClassVar[bool] = False

    E: float
    nu: float
    A: float
    eps0: float
    n: float
    sigma_max: float = 0.0
    r00: float = 1.0
    r45: float = 1.0
    r90: float = 1.0
    iyield: int = 0

    def __post_init__(self) -> None:
        self.law_type = "law32_hill"
        self.validate()

    def validate(self) -> None:
        _validate_hill(self)
        _positive(A=self.A, eps0=self.eps0)
        if not 0 < self.n <= 1 or not 0 <= self.sigma_max < math.inf:
            raise ValueError("LAW32 requires 0 < n <= 1 and finite sigma_max >= 0")


@dataclass
class HillTabMaterial(_StrainLimitMaterial):
    """LAW43. Curves hold (rate, equivalent plastic strain, yield stress).

    With eps_max=0, only a terminal zero on the first curve implies failure.
    """

    is_plane_stress: ClassVar[bool] = True

    E: float
    nu: float
    curves: list[tuple[float, np.ndarray, np.ndarray]] = field(default_factory=list)
    r00: float = 1.0
    r45: float = 1.0
    r90: float = 1.0
    iyield: int = 0
    eps_max: float = 0.0

    def __post_init__(self) -> None:
        self.law_type = "law43_hill_tab"
        self.validate()

    def validate(self) -> None:
        _validate_hill(self)
        _checked_eps_max(self.mat_id, self.eps_max)
        if not 1 <= len(self.curves) <= 10:
            raise ValueError("LAW43 requires 1..10 yield curves")
        previous = -1.0
        for rate, strain, strength in self.curves:
            if not 0 <= rate < math.inf or rate <= previous:
                raise ValueError("LAW43 curve rates must be finite, nonnegative and increasing")
            previous = rate
            x, y = np.asarray(strain, dtype=float), np.asarray(strength, dtype=float)
            if (x.ndim != 1 or x.size < 2 or x.shape != y.shape
                    or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                    or x[0] != 0 or not np.all(np.diff(x) > 0)
                    or y[0] <= 0 or np.any(y < 0)):
                raise ValueError("LAW43 requires increasing strain from zero and nonnegative "
                                 "finite yield stresses with positive initial yield")

    def estimate_table_bytes(self, fsize: int) -> int:
        n_pts = sum(len(c[1]) for c in self.curves)
        return (2 * n_pts + len(self.curves)) * fsize + 8 * len(self.curves)

    def resolve_failure(self, explicit: Optional[FailureModel]) -> Optional[FailureModel]:
        eps_max = self._strain_limit(explicit)
        if eps_max == 0.0:
            # engine/source/materials/mat/mat043/sigeps43c.F:119-126,384-386.
            # No extrapolated zero. Shared deletion uses >=, SIGEPS43C uses >.
            _, strain, strength = self.curves[0]
            if strength[-1] == 0.0:
                if explicit is not None:
                    raise ValueError(
                        f"LAW43 material {self.mat_id} has both a terminal zero and explicit failure"
                    )
                eps_max = float(strain[-1])
        if explicit is not None:
            return explicit
        if eps_max > 0.0:
            return PlasticStrainFailure(fail_id=-int(self.mat_id), mat_id=self.mat_id, eps_p_max=eps_max)
        return None


@dataclass
class CompositeShellMaterial(Material):
    """LAW25 Tsai-Wu ply. Strengths are positive magnitudes in stress units.

    The reciprocal Poisson ratio is nu21 = nu12 E22/E11. wp_ref and
    wp_max are work per volume. Paired eps_t/eps_m activate directional
    tensile softening. A separate failure criterion controls ply rupture.
    """

    is_plane_stress: ClassVar[bool] = True
    has_membrane_viscosity: ClassVar[bool] = True
    requires_layered_shell: ClassVar[bool] = True

    E11: float
    E22: float
    nu12: float
    G12: float
    G23: float
    G31: float
    sig_1yt: float
    sig_2yt: float
    sig_1yc: float
    sig_2yc: float
    sig_12yc: float
    sig_12yt: float
    alpha: float = 1.0
    b: float = 0.0
    n: float = 1.0
    fmax: float = 1e20
    wp_ref: float = 1.0
    eps_t1: float = 0.0
    eps_m1: float = 0.0
    eps_t2: float = 0.0
    eps_m2: float = 0.0
    dmax: float = 0.999
    failure: CompositeFailure | None = None

    def contact_young_modulus(self) -> float:
        """Effective PM(20) in starter/source/materials/mat/mat025/read_mat25_tsaiwu.F90."""
        return max(self.E11, self.E22) / (1.0 - self.nu12**2 * self.E22 / self.E11)

    def __post_init__(self) -> None:
        self.law_type = "law25_composite"
        self.validate()

    def validate(self) -> None:
        _positive(rho=self.rho, E11=self.E11, E22=self.E22, G12=self.G12,
                  G23=self.G23, G31=self.G31, wp_ref=self.wp_ref,
                  sig_1yt=self.sig_1yt, sig_2yt=self.sig_2yt,
                  sig_1yc=self.sig_1yc, sig_2yc=self.sig_2yc,
                  sig_12yc=self.sig_12yc, sig_12yt=self.sig_12yt)
        if not self.nu12 * self.nu12 * (self.E22 / self.E11) < 1:
            raise ValueError("LAW25 requires positive definite stiffness, nu12 * nu21 < 1")
        if not 0 < self.alpha < 2 or not 0 < self.dmax < 1:
            raise ValueError("LAW25 requires 0 < alpha < 2 and 0 < dmax < 1")
        if not (0 <= self.b < math.inf and 0 < self.n <= 1 and 1 <= self.fmax < math.inf):
            raise ValueError("LAW25 requires finite b >= 0, 0 < n <= 1 and finite fmax >= 1")
        for t, m in ((self.eps_t1, self.eps_m1), (self.eps_t2, self.eps_m2)):
            if (t or m) and not 0 < t < m < math.inf:
                raise ValueError("LAW25 softening requires 0 < eps_t < eps_m")
        if self.failure is not None:
            self.validate_failure(self.failure)

    def validate_failure(self, failure: FailureModel) -> None:
        if not isinstance(failure, CompositeFailure) or failure.mat_id != self.mat_id:
            raise ValueError("LAW25 requires CompositeFailure on the same material")
        failure.validate()
        # mat25_tsaiwu_c.F90:557-559 counts either direction reaching dmax
        # even if all explicit rupture limits are disabled.
        if not (self.eps_t1 or self.eps_t2 or failure.wp_max):
            raise ValueError("LAW25 Ioff=6 requires directional softening or positive wp_max")
        for onset, limit in ((self.eps_t1, failure.eps_f1), (self.eps_t2, failure.eps_f2)):
            if limit and not 0 < onset < limit:
                raise ValueError("LAW25 directional failure requires 0 < eps_t < eps_f")

    def resolve_failure(self, explicit: Optional[FailureModel]) -> Optional[FailureModel]:
        if explicit is not None and self.failure is not None:
            raise ValueError(f"Duplicate LAW25 failure for material {self.mat_id}")
        failure = explicit or self.failure
        if failure is not None:
            self.validate_failure(failure)
        return failure

    def validate_with_failure(self, explicit: Optional[FailureModel]) -> None:
        self.resolve_failure(explicit)

    def validate_block_failure(self, failure: Optional[FailureModel]) -> None:
        # A resolved embedded criterion is not a second registration.
        super().validate_block_failure(None if failure is self.failure else failure)
