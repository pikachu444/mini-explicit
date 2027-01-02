# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""One-point brick with selectable FB or physical stabilization."""

from miniexp.elements._hex8_kernels import _build_hex8_kernels
from miniexp.elements._stabilized_solid import StabilizedSolidHandler, StabilizedSolidState as Hex8BlockState
from miniexp.model import ElementBlock
from miniexp.precision import Precision


class Hex8Handler(StabilizedSolidHandler):
    elem_type = "hex8"
    nodes_per_elem = 8

    @staticmethod
    def build_kernels(block: ElementBlock, prec: Precision) -> dict:
        if block.formulation == 24:
            return _build_hex8_kernels(block.law_type, block.failure_type, prec, True)
        return _build_hex8_kernels(block.law_type, block.failure_type, prec)
