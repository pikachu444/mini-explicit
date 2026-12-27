# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Through-thickness integration and material directions for shell sections."""

from __future__ import annotations

import math
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from miniexp.model.properties import ShellProperty


def integration_points(section: ShellProperty) -> int:
    """Validate before narrowing to the device integer. N=1 disables bending."""
    if section.has_orientation:
        section.unit_reference()
        if not math.isfinite(section.phi_ref) or section.dm not in (0.0, 0.05):
            raise ValueError("Shell phi_ref must be finite and Dm must be 0 or 0.05")
    if isinstance(section.n_ipts, bool) or not isinstance(section.n_ipts, Integral):
        raise ValueError("Shell n_ipts must be an integer")
    if section.plies:
        if len(section.plies) > 9 or section.n_ipts not in (len(section.plies), 2 * len(section.plies)):
            raise ValueError("Laminate requires 1..9 plies and 1 or 2 points per ply")
        if not 0 < section.thickness < math.inf:
            raise ValueError("Laminate thickness must be finite and positive")
        bottom = -0.5 * section.thickness
        for ply in section.plies:
            center = bottom + 0.5 * ply.thickness
            if ply.z is not None and not math.isclose(
                    ply.z, center, abs_tol=1e-12*section.thickness, rel_tol=0):
                raise ValueError("Ply z offsets must describe contiguous, centered layers")
            bottom += ply.thickness
        if not math.isclose(bottom, 0.5 * section.thickness, rel_tol=1e-12):
            raise ValueError("Sum of ply thicknesses must equal shell thickness")
    elif section.n_ipts not in range(1, 10):
        raise ValueError(f"ShellProperty {section.prop_id} n_ipts must be an integer in 1..9, got {section.n_ipts}")
    return int(section.n_ipts)


def section_points(section: ShellProperty) -> np.ndarray:
    """Return physical z, weight and material-axis cos/sin for each fiber.

    One point reproduces the default midpoint of OpenCourant TYPE10/11.
    Two Gauss points per ply integrate z^2 exactly for elastic CLT.
    Positive angles follow starter/source/elements/shell/coque/corthini.F.
    """
    count = section.integration_points()
    points = np.empty((count, 4))
    if section.plies:
        per_ply = count // len(section.plies)
        bottom = -0.5 * section.thickness
        for i, ply in enumerate(section.plies):
            half = 0.5 * ply.thickness
            center = bottom + half
            angle = math.radians(section.phi_ref % 360 + ply.angle % 360)
            for j, sign in enumerate((0,) if per_ply == 1 else (-1, 1)):
                points[per_ply*i+j] = (center + sign*half/math.sqrt(3),
                                       ply.thickness / per_ply,
                                       math.cos(angle), math.sin(angle))
            bottom += ply.thickness
    else:
        z, w = np.polynomial.legendre.leggauss(count)
        angle = math.radians(section.phi_ref % 360)
        points[:, 0] = z * (0.5 * section.thickness)
        points[:, 1] = w * (0.5 * section.thickness)
        points[:, 2:] = math.cos(angle), math.sin(angle)
    return points
