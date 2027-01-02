# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Constant-strain tetrahedral element handler."""

from miniexp.elements._tet_common import TetHandler
from miniexp.elements._tet4_kernels import _build_tet4_kernels


class Tet4Handler(TetHandler):
    elem_type = "tet4"
    nodes_per_elem = 4
    points = 1
    build_kernels = staticmethod(_build_tet4_kernels)
