# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens, and OpenCourant contributors under GNU AGPL v3.

"""Material law registry keyed by law_type name."""

from typing import Dict

from miniexp.materials.base import MaterialLawSpec
from miniexp.materials.law01_elastic import make_law01_spec
from miniexp.materials.law02_johnson_cook import make_law02_spec
from miniexp.precision import Precision

MATERIAL_FACTORIES: Dict[str, object] = {
    "law01_elastic": make_law01_spec,
    "law02_johnson_cook": make_law02_spec,
}


def get_material_spec(law_type: str, prec: Precision) -> MaterialLawSpec:
    if law_type not in MATERIAL_FACTORIES:
        raise KeyError(
            f"Unsupported material law {law_type!r}. "
            f"Available: {sorted(MATERIAL_FACTORIES)}"
        )
    return MATERIAL_FACTORIES[law_type](prec)  # type: ignore[operator]
