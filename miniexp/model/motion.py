# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Global translational constraints and nodal output selections, in working units."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import TYPE_CHECKING

import numpy as np

from .entities import _check_int32_id, _validate_node_indices
from .material_base import Curve

if TYPE_CHECKING:
    from .core import Model


@dataclass(frozen=True)
class PrescribedMotion:
    """Drive one global axis (0, 1, 2) from a piecewise linear curve.

    Multiply abscissae by time_scale to obtain time. Multiply ordinates by
    scale to obtain velocity or displacement relative to the starting point.
    """

    node_indices: np.ndarray
    axis: int
    curve_id: int
    kind: str
    time_scale: float = 1.
    scale: float = 1.

    def scaled_curve(self, model: Model) -> Curve:
        """Resolve and check the working-unit curve without changing other users."""
        if _check_int32_id(self.axis, "axis") not in range(3):
            raise ValueError("axis must be 0, 1 or 2")
        if not isinstance(self.kind, str) or self.kind not in ("velocity", "displacement"):
            raise ValueError("kind must be velocity or displacement")
        cid = _check_int32_id(self.curve_id, "curve_id")
        if cid not in model.curves:
            raise ValueError(f"unknown curve_id={cid}")
        for name, value in (("time_scale", self.time_scale), ("scale", self.scale)):
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a real number")
            try:
                factor = float(value)
            except OverflowError as exc:
                raise ValueError(f"{name} outside float64 range") from exc
            if not math.isfinite(factor) or factor == 0.:
                raise ValueError(f"{name} must be finite and nonzero")
        if self.time_scale < 0.:
            raise ValueError("time_scale must be positive")
        # Curve arrays remain mutable after registration. Recheck both shapes
        # before broadcasting can hide a missing or surplus ordinate.
        source = model.curves[cid]
        curve = Curve.from_arrays(cid, source.name, source.x, source.y)
        if curve.x[0] != 0. or (self.kind == "displacement" and curve.y[0] != 0.):
            raise ValueError(f"curve_id={cid} must start at time zero with zero initial displacement")
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            x = curve.x * float(self.time_scale)
            y = curve.y * float(self.scale)
            # A nonconstant segment rounded to slope zero would silently turn
            # into a hold until the next knot in linear interpolation.
            dx = np.diff(x)
            slopes = np.diff(y) / dx
        if (not np.isfinite(x).all() or not np.isfinite(y).all()
                or not (dx > 0.).all() or not np.isfinite(slopes).all()
                or np.any((curve.y[1:] != curve.y[:-1]) & (slopes == 0.))
                or np.any((curve.y != 0.) & (y == 0.))):
            raise ValueError(f"curve_id={cid} cannot be interpolated after scaling")
        # Starter conversion and Engine time may round the same endpoint differently.
        end = model.output.t_end if model.output else 0.
        if x[-1] < end and not math.isclose(x[-1], end, rel_tol=8 * np.finfo(float).eps):
            raise ValueError(f"curve_id={cid} ends at {x[-1]} before t_end={end}")
        return Curve(cid, curve.name, x, y)


@dataclass(frozen=True)
class NodeHistoryRequest:
    """Select translational displacement, velocity or support reaction by axis."""

    node_indices: np.ndarray
    fields: tuple[str, ...]


class RequestError(ValueError):
    """Identify the offending entry so readers can attach their source locations."""

    def __init__(self, request_type: str, index: int, reason: str, *, request_field: str | None = None):
        self.request_type = request_type
        self.index = index
        self.request_field = request_field
        super().__init__(f"{request_type} {index}: {reason}")


def _check_nodes(nodes: np.ndarray, count: int) -> None:
    _validate_node_indices(nodes, count, "selection")
    if not nodes.size or np.unique(nodes).size != nodes.size:
        raise ValueError("expected a nonempty selection without duplicate nodes")


def _check_reaction_path(model: Model) -> None:
    if model.ties or (model.contacts and not model.rigid_bodies) or model.rigid_walls:
        raise ValueError("motion and reaction output do not support ties, contacts or rigid walls")
    # A material can carry its own deletion criterion without a separate failure.
    if model.failures or any(model._resolve_material_failure(m) is not None for m in model.materials.values()):
        raise ValueError("motion and reaction output do not support material failure")
    for prop in model.properties.values():
        if prop.has_deletion_limits:
            raise ValueError(f"motion and reaction output cannot use property {prop.prop_id} with deletion limits")


_FIELDS = {f"{name}_{axis}": i for name in ("displacement", "velocity", "reaction")
           for i, axis in enumerate("xyz")}


def validate_motion_requests(model: Model) -> None:
    """Check ownership of each translation before allocating device arrays."""
    if not model.motions and not model.node_histories:
        return
    count = model.num_nodes
    constrained = np.zeros((count, 3), dtype=bool)
    for i, bc in enumerate(model.bcs):
        fixed = np.array((bc.fix_x, bc.fix_y, bc.fix_z), dtype=bool)
        if not fixed.any():
            continue
        nodes = bc.node_indices
        if np.unique(nodes).size != nodes.size:
            raise RequestError("boundary condition", i, "duplicate fixed translation within one selection")
        overlap = constrained[nodes] & fixed
        if overlap.any():
            row, axis = np.unravel_index(overlap.argmax(), overlap.shape)
            raise RequestError("boundary condition", i,
                               f"duplicate fixed translation on node index {nodes[row]}, axis {axis}")
        constrained[nodes] |= fixed
    # Fixed supports zero the starting velocity before the kick. Reporting
    # only -f there would omit the impulse needed to arrest a moving mass.
    moving_support = None
    if model.initial_velocities and model.bcs and model.node_histories:
        moving_support = np.zeros_like(constrained)
        for iv in model.initial_velocities:
            if iv.set_trans:
                moving_support[iv.node_indices] = (iv.vx, iv.vy, iv.vz)
        moving_support &= constrained
    for i, motion in enumerate(model.motions):
        request_field = None
        try:
            if i == 0:
                _check_reaction_path(model)
            nodes = motion.node_indices
            _check_nodes(nodes, count)
            request_field = "curve"
            motion.scaled_curve(model)
            request_field = None
            if constrained[nodes, motion.axis].any():
                raise ValueError(f"axis {motion.axis} overlaps a fixed or prescribed translation")
            constrained[nodes, motion.axis] = True
        except ValueError as exc:
            raise RequestError("motion", i, str(exc), request_field=request_field) from exc

    seen: dict[str, np.ndarray] = {}
    checked_reactions = bool(model.motions)
    for i, request in enumerate(model.node_histories):
        try:
            nodes = request.node_indices
            _check_nodes(nodes, count)
            if not request.fields:
                raise ValueError("at least one field is required")
            for field in request.fields:
                if not isinstance(field, str) or field not in _FIELDS:
                    raise ValueError(f"unsupported field {field!r}")
                if field not in seen:
                    seen[field] = np.zeros(count, dtype=bool)
                if seen[field][nodes].any():
                    raise ValueError(f"duplicate {field} for the same node")
                seen[field][nodes] = True
                if field.startswith("reaction_"):
                    if not checked_reactions:
                        _check_reaction_path(model)
                        checked_reactions = True
                    axis = _FIELDS[field]
                    if not constrained[nodes, axis].all():
                        raise ValueError(f"{field} requires a fixed or prescribed translation")
                    if moving_support is not None and moving_support[nodes, axis].any():
                        raise ValueError(f"{field} on a fixed support requires zero initial velocity")
        except ValueError as exc:
            raise RequestError("node history", i, str(exc)) from exc
