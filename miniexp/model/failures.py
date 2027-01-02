# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Warp-free failure criteria. OpenCourant references:

engine/source/materials/fail/max_strain/fail_maxstrain_s.F
engine/source/materials/fail/johnson_cook/fail_johnson.F
engine/source/materials/mat/mat025/mat25_tsaiwu_c.F90
engine/source/materials/mat/mat028/sigeps28.F
"""

from dataclasses import dataclass
import math
from numbers import Real

from miniexp.model.material_base import FailureModel


@dataclass
class HoneycombFailure(FailureModel):
    """LAW28 dimensionless strain limits in xx, yy, zz, xy, yz, zx order.

    Positive normal strain or half the absolute engineering shear must
    strictly exceed the corresponding nonzero limit to trigger rupture.
    """

    limits: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        self.fail_type = "fail_honeycomb"

    def validate(self) -> None:
        if (not isinstance(self.limits, tuple) or len(self.limits) != 6
                or not all(isinstance(x, Real) and not isinstance(x, bool)
                           and 0 <= x < math.inf for x in self.limits)
                or not any(self.limits)):
            raise ValueError("LAW28 requires six finite nonnegative limits with at least one active")


@dataclass
class PlasticStrainFailure(FailureModel):
    """Equivalent plastic strain deletion criterion (`eps_p >= eps_p_max`)."""

    eps_p_max: float = 0.0

    def __post_init__(self) -> None:
        self.fail_type = "fail_plastic_strain"

    def validate(self) -> None:
        if not math.isfinite(self.eps_p_max) or self.eps_p_max <= 0.0:
            raise ValueError(
                f"PlasticStrainFailure {self.fail_id} eps_p_max must be > 0, got {self.eps_p_max}"
            )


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

    def is_rate_dependent(self) -> bool:
        return bool(self.D4)

    def validate(self) -> None:
        for name in ("D1", "D2", "D3", "D4", "D5", "eps0_dot", "eps_f_min"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"JohnsonCookFailure {self.fail_id} {name} must be finite")
        if self.D5 != 0.0:
            raise ValueError(f"JohnsonCookFailure {self.fail_id} thermal D5 != 0 unsupported")
        if self.eps0_dot <= 0.0:
            raise ValueError(f"JohnsonCookFailure {self.fail_id} eps0_dot must be > 0")
        if self.eps_f_min < 0.0:
            raise ValueError(f"JohnsonCookFailure {self.fail_id} eps_f_min must be >= 0")


@dataclass
class CompositeFailure(FailureModel):
    """LAW25 Ioff=6. Zero disables each rupture limit, leaving directional damage."""

    eps_f1: float = 0.0
    eps_f2: float = 0.0
    wp_max: float = 0.0

    def __post_init__(self) -> None:
        self.fail_type = "fail_composite"
        self.validate()

    def validate(self) -> None:
        limits = (self.eps_f1, self.eps_f2, self.wp_max)
        if not all(0 <= v < math.inf for v in limits):
            raise ValueError("LAW25 requires nonnegative finite rupture limits")
