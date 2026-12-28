# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Host adapter for OpenCourant engine/source/elements/sh3n/coque3n/c3forc3.F."""

from typing import Any, Dict

from miniexp.elements.shell4 import Shell4BlockState, _ShellHandler
from miniexp.model import ElementBlock
from miniexp.precision import Precision


class Tri3BlockState(Shell4BlockState):
    """Same flattened fiber storage as quads, with zero hourglass columns."""


class Tri3Handler(_ShellHandler):
    elem_type = "tri3"
    nodes_per_elem = 3
    state_type = Tri3BlockState

    @staticmethod
    def _kernels(block: ElementBlock, prec: Precision) -> Dict[str, Any]:
        from ._tri3_kernels import _build_tri3_kernels

        return _build_tri3_kernels(
            block.law_type, block.failure_type, block.formulation, prec,
            block.has_section_viscosity, type1_integration=block.type1_integration,
        )
