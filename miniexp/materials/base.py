# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens, and OpenCourant contributors under GNU AGPL v3.

"""Material law specification container and helpers."""

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class MaterialLawSpec:
    """Precision-specialized material law definition bound into element kernels."""

    law_type: str
    n_state: int
    param_struct: Any
    pack_params: Callable[[Any], Any]
    update_stress: Any  # @wp.func(sigma, D, dt, params, state, ip) -> (sigma_new, d_ie_density)
    sound_speed: Any  # @wp.func(params) -> float
    tangent_shear: Any  # @wp.func(params, state, ip) -> float
