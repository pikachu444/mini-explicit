# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Fixed acceleration and follower pressure in working units.

OpenCourant engine/source/loads/general/grav/gravit.F and
engine/source/loads/general/force.F90 (ordered segment diagonals).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

from .entities import _as_checked_int32, _check_int32_id, _validate_node_indices
from .material_base import Curve

if TYPE_CHECKING:
    from .core import Model


def _finite(value: float) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _scaled_curve(model: Model, curve_id: int | None, time_scale: float) -> Curve | None:
    if not _finite(time_scale) or time_scale <= 0.:
        raise ValueError("Load time_scale must be finite and positive")
    if curve_id is None:
        if time_scale != 1.:
            raise ValueError("Load time_scale requires a curve")
        return None
    cid = _check_int32_id(curve_id, "Load curve_id")
    if cid not in model.curves:
        raise ValueError(f"Load references unknown curve_id={cid}")
    source = model.curves[cid]
    # Keep the registered curve intact when several loads use different clocks.
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        x = np.asarray(source.x, dtype=np.float64) * float(time_scale)
        curve = Curve.from_arrays(cid, source.name, x, source.y)
        dx = np.diff(x)
        slopes = np.diff(curve.y) / dx
    if (not np.isfinite(dx).all() or not np.isfinite(slopes).all()
            or np.any((curve.y[1:] != curve.y[:-1]) & (slopes == 0.))
            or np.any((source.x != 0.) & (x == 0.))):
        raise ValueError(f"Load curve_id={cid} cannot be interpolated after scaling")
    end = model.output.t_end if model.output else 0.
    if x[0] > 0. or (x[-1] < end and not math.isclose(x[-1], end, rel_tol=8 * np.finfo(float).eps)):
        raise ValueError(f"Load curve_id={cid} must cover time zero through t_end={end}")
    return curve


@dataclass(frozen=True)
class GravityLoad:
    """Global acceleration per unit nodal mass, sampled at the start of each step."""

    node_indices: np.ndarray
    ax: float = 0.
    ay: float = 0.
    az: float = 0.
    curve_id: int | None = None
    time_scale: float = 1.

    def __post_init__(self) -> None:
        nodes = _as_checked_int32(self.node_indices, "GravityLoad node_indices")
        nodes.setflags(write=False)
        object.__setattr__(self, "node_indices", nodes)

    def scaled_curve(self, model: Model) -> Curve | None:
        return _scaled_curve(model, self.curve_id, self.time_scale)

    def validate(self, model: Model) -> None:
        nodes = self.node_indices
        _validate_node_indices(nodes, model.num_nodes, "GravityLoad")
        if not nodes.size or np.unique(nodes).size != nodes.size:
            raise ValueError("GravityLoad requires a nonempty selection of distinct nodes")
        if not all(_finite(v) for v in (self.ax, self.ay, self.az)):
            raise ValueError("GravityLoad acceleration must be finite")
        self.scaled_curve(model)


@dataclass(frozen=True)
class PressureLoad:
    """Positive along the oriented area vector, with equal shares per corner."""

    faces: np.ndarray
    pressure: float
    curve_id: int | None = None
    time_scale: float = 1.

    def __post_init__(self) -> None:
        faces = _as_checked_int32(self.faces, "PressureLoad faces")
        if faces.ndim != 2 or faces.shape[1] != 4 or not faces.size:
            raise ValueError("PressureLoad requires nonempty (N, 4) faces")
        faces.setflags(write=False)
        object.__setattr__(self, "faces", faces)

    def scaled_curve(self, model: Model) -> Curve | None:
        return _scaled_curve(model, self.curve_id, self.time_scale)

    def validate(self, model: Model) -> None:
        if not _finite(self.pressure):
            raise ValueError("PressureLoad pressure must be finite")
        self.scaled_curve(model)
        faces = self.faces
        _validate_node_indices(faces.ravel(), model.num_nodes, "PressureLoad")
        triangle = faces[:, 2] == faces[:, 3]
        keys = faces.copy()
        keys[triangle, 3] = -1
        keys.sort(axis=1)
        if np.any(np.diff(keys, axis=1) == 0):
            raise ValueError("PressureLoad requires distinct corners except a repeated final triangle node")
        if len(np.unique(keys, axis=0)) != len(keys):
            raise ValueError("Duplicate PressureLoad face")
        with np.errstate(over="ignore", invalid="ignore"):
            x = model._gather_nodes(faces)
            normal = np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])
            scale = np.max(np.abs(normal), axis=1)
            if not np.all(np.isfinite(scale) & (scale > 0.)):
                raise ValueError("Degenerate PressureLoad reference face")
            # A nonzero diagonal cross alone can hide a folded or concave quad.
            quad = x[~triangle]
            direction = normal[~triangle] / scale[~triangle, None]
            for i in range(4):
                origin = quad[:, i]
                corner = np.cross(quad[:, (i + 1) % 4] - origin, quad[:, i - 1] - origin)
                projection = np.einsum("ij,ij->i", corner, direction)
                if not np.all(np.isfinite(projection) & (projection > 0.)):
                    raise ValueError("Degenerate or folded PressureLoad reference face")
