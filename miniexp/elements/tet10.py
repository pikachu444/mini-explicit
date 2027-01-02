# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Four-point isoparametric tetrahedral element handler."""

from __future__ import annotations

import numpy as np

from miniexp.elements._common import solid_stress_invariants
from miniexp.elements._tet_common import TetBlockState, TetHandler
from miniexp.elements._tet10_kernels import build_tet10_kernels
from miniexp.model.properties import TET10_OUTPUT_BATCH


class Tet10Handler(TetHandler):
    elem_type = "tet10"
    nodes_per_elem = 10
    points = 4
    build_kernels = staticmethod(build_tet10_kernels)

    def extract_cell_fields(self, block_state: TetBlockState) -> dict[str, np.ndarray]:
        """Peak pointwise equivalent stress and reference-volume mean pressure."""
        n = block_state.n_elem
        peak = np.empty(n, dtype=np.float64)
        mean = np.empty(n, dtype=np.float64)
        for first in range(0, n, TET10_OUTPUT_BATCH):
            stop = min(first + TET10_OUTPUT_BATCH, n)
            # Slice before the device transfer. Four stresses per cell would
            # otherwise require a complete second stress array on the host.
            batch = block_state.stress[first*self.points:stop*self.points]
            vm, pressure = solid_stress_invariants(batch.numpy())
            vm.reshape(-1, self.points).max(axis=1, out=peak[first:stop])
            pressure.reshape(-1, self.points).mean(axis=1, out=mean[first:stop])
            del vm, pressure
        return {"von_mises": peak, "pressure": mean, "active": block_state.active.numpy()}
