# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Strict distance cutoff for OpenCourant engine/source/interfaces/int11/i11for3.F:145-154,237-257."""

import warp as wp

from miniexp.contact._edge_geometry import _product, _subtract

wp.set_module_options({"fuse_fp": False, "enable_backward": False})
D = wp.float64
SINGULAR_RATIO_F32 = wp.constant(D(5.e-4))
SINGULAR_RATIO_F64 = wp.constant(D(1.e-10))


@wp.func
def remaining_gap(gap: D, distance: D, threshold: D):
    radius = D(0.9) * gap
    if distance >= gap:
        return radius, radius, True  # No penetration in the swept pass.

    # The two prescribed thresholds have exact integer reciprocals, 2000
    # and 10^10. Clear the denominator of (10*d-g)/(9*g) > 1/n before
    # multiplying. Dekker products retain both words, even at equality.
    n = D(1.0) / threshold
    scale = D(10.0) * n
    g = wp.vec2d(gap, D(0.0))
    lhs = _product(wp.vec2d(distance, D(0.0)), wp.vec2d(scale, D(0.0)))
    rhs = _product(g, wp.vec2d(n + D(9.0), D(0.0)))
    # Distinct rounded products are ordered. On a tie their exact low
    # words decide the sign, so equality always deactivates the edge.
    live = lhs[0] > rhs[0] or (lhs[0] == rhs[0] and lhs[1] > rhs[1])
    boundary = _subtract(lhs, rhs)
    # Recover d-g/10 from that same residual using TwoSum. The finite BVH
    # and nonzero squared normal bound both products away from overflow
    # and underflow in the cutoff region.
    residual = _subtract(boundary, -_product(g, wp.vec2d(D(9.0), D(0.0))))
    remaining = residual[0] / scale
    return radius, remaining, live and wp.isfinite(remaining) and remaining > D(0.0)
