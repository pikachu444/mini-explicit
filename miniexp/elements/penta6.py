# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""One-point triangular prism with physical stabilization."""

from miniexp.elements._penta6_kernels import build_penta6_kernels
from miniexp.elements._stabilized_solid import StabilizedSolidHandler
from miniexp.model import ElementBlock
from miniexp.precision import Precision


class Penta6Handler(StabilizedSolidHandler):
    elem_type = "penta6"
    nodes_per_elem = 6

    @staticmethod
    def build_kernels(block: ElementBlock, prec: Precision) -> dict:
        if block.formulation != 24:
            raise ValueError("penta6 requires Isolid=24")
        return build_penta6_kernels(block.law_type, block.failure_type, prec)
