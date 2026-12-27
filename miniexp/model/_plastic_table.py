# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant starter/source/materials/mat/mat036/law36_upd.F
# OpenCourant engine/source/materials/mat/mat036/sigeps36.F
# OpenCourant engine/source/tools/curve/vinter.F

"""Piecewise-linear strain knots shared by device packing and memory planning."""

from typing import Any, Iterable

import numpy as np


def plastic_knots(curves: Iterable[tuple], dtype: type) -> set[float]:
    """Union of tabulated abscissae and extrapolated zeros in device precision."""
    knots = set()
    for _, x, y in curves:
        with np.errstate(over="ignore"):
            xa, ya = np.asarray(x, dtype=dtype), np.asarray(y, dtype=dtype)
        if xa.ndim != 1 or xa.shape != ya.shape or xa.size < 2:
            raise ValueError("Plastic curve requires matching 1D arrays >= 2 pts")
        knots.update(xa.tolist())
        for i, j in ((0, 1), (-1, -2)):
            if ya[j] > ya[i]:
                dx = float(xa[j]) - float(xa[i])
                zero = float(xa[i]) - float(ya[i]) * dx / (float(ya[j]) - float(ya[i]))
                if 0 < zero < np.finfo(dtype).max:
                    knots.add(zero)
    return knots


def _law36_zero_crossing(mat: Any) -> float | None:
    """Static-curve failure per starter/source/materials/mat/mat036/law36_upd.F:99-114."""
    if not mat.curves:
        return None
    _, strains, strengths = mat.curves[0]
    x = np.asarray(strains, dtype=np.float64)
    y = np.asarray(strengths, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or x.size < 2:
        return None  # Full curve validation runs at block packing.
    if x[-1] > 0.0 and y[-1] == 0.0:
        return float(x[-1])
    if y[-2] > y[-1]:
        return float((x[-1] * y[-2] - x[-2] * y[-1]) / (y[-2] - y[-1]))
    return None
