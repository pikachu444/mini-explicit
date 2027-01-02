# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Tetrahedral property packing, robust determinant scale and nodal merge."""

import functools
from typing import Any

import warp as wp

from miniexp.elements._kernel_common import STATUS_LOAD_NUMERICS
from miniexp.precision import get_precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel(enable_backward=False)
def merge_tet_forces(
    nodes: wp.array(dtype=wp.int32),
    sums: wp.array(dtype=wp.vec3d),
    f: wp.array(dtype=wp.vec3f),
    status: wp.array(dtype=wp.int32),
):
    """One writer per touched node. Preserve contributions from earlier blocks."""
    i = wp.tid()
    node = nodes[i]
    total = wp.vec3f(wp.vec3d(f[node]) + sums[i])
    if not wp.isfinite(total):
        wp.atomic_cas(status, 0, 0, STATUS_LOAD_NUMERICS)
        return
    f[node] = total


@functools.lru_cache(maxsize=2)
def _get_prop_struct(name: str) -> Any:
    f_t = get_precision(name).wp_float

    @wp.struct
    class TetPropParams:
        q1_quad: f_t
        q2_lin: f_t
        vol_min_ratio: f_t

    return TetPropParams


@wp.func
def _det_scale(a: Any, b: Any, c: Any):
    # Sum absolute triple products before cancellation. Eight unit roundoffs
    # bound the first orient3d filter (Shewchuk, 1997) in either precision.
    return (wp.abs(a[0]) * (wp.abs(b[1]*c[2]) + wp.abs(b[2]*c[1]))
            + wp.abs(a[1]) * (wp.abs(b[2]*c[0]) + wp.abs(b[0]*c[2]))
            + wp.abs(a[2]) * (wp.abs(b[0]*c[1]) + wp.abs(b[1]*c[0])))
