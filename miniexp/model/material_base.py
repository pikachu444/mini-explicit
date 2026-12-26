# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Common identities of constitutive laws and their independent failure criteria."""

from dataclasses import dataclass, field


@dataclass
class Material:
    """Base material definition."""

    mat_id: int
    name: str
    rho: float
    law_type: str = field(init=False)


@dataclass
class FailureModel:
    """Base failure model attached to a material ID."""

    fail_id: int
    mat_id: int
    fail_type: str = field(init=False)
