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
from miniexp.materials.law02_zerilli_armstrong import make_law02_za_spec
from miniexp.materials.law25_composite import make_law25_spec
from miniexp.materials.law28_honeycomb import make_law28_spec
from miniexp.materials.law32_hill import make_law32_spec
from miniexp.materials.law34_viscoelastic import make_law34_spec
from miniexp.materials.law36_plas_tab import make_law36_spec
from miniexp.materials.law42_hyperelastic import make_law42_spec
from miniexp.materials.law43_hill_tab import make_law43_spec
from miniexp.materials.law44_cowper_symonds import make_law44_spec
from miniexp.materials.law70_foam import make_law70_spec
from miniexp.precision import Precision

MATERIAL_FACTORIES: Dict[str, object] = {
    "law01_elastic": make_law01_spec,
    "law02_johnson_cook": make_law02_spec,
    "law02_zerilli_armstrong": make_law02_za_spec,
    "law25_composite": make_law25_spec,
    "law28": make_law28_spec,
    "law32_hill": make_law32_spec,
    "law34_viscoelastic": make_law34_spec,
    "law36_plas_tab": make_law36_spec,
    "law42_hyperelastic": make_law42_spec,
    "law43_hill_tab": make_law43_spec,
    "law44_cowper_symonds": make_law44_spec,
    "law70_foam": make_law70_spec,
}


def get_material_spec(law_type: str, prec: Precision) -> MaterialLawSpec:
    if law_type not in MATERIAL_FACTORIES:
        raise KeyError(
            f"Unsupported material law {law_type!r}. "
            f"Available: {sorted(MATERIAL_FACTORIES)}"
        )
    return MATERIAL_FACTORIES[law_type](prec)  # type: ignore[operator]
