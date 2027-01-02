# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Time-dependent gravity in a fixed basis and follower segment pressure.

OpenCourant starter/source/loads/general/grav/hm_read_grav.F,
starter/source/loads/general/pload/hm_read_pload.F and
starter/source/tools/skew/hm_read_skw.F (fixed axes).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Callable

import numpy as np

from .cards import _parse_id, _parse_mixed_row, _parse_row_floats, _row_ctx

if TYPE_CHECKING:
    from miniexp.model import ContactSurfaceSpec
    from .starter import _RadState


@dataclass(frozen=True)
class _PendingGravity:
    curve_id: int
    group_id: int
    axis: int
    skew_id: int
    time_scale: float
    magnitude: float
    ctx: str


@dataclass(frozen=True)
class _PendingPressure:
    curve_id: int
    surface_id: int
    time_scale: float
    magnitude: float
    ctx: str


def _parse_fixed_skew(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or len(lines) != 4:
        raise ValueError(f"Expected /SKEW/FIX/id, title, origin, Y and Z rows in {ctx}")
    sid = _parse_id(hdr[2], "skew_id", ctx)
    if sid in st.skews:
        raise ValueError(f"Duplicate skew ID in {ctx}")
    # A uniform acceleration uses directions only. Y and Z are vectors,
    # not points measured from the origin. Z takes precedence over Y.
    _, y, z = (
        np.asarray(_parse_row_floats(lines[i], 3, ctx=_row_ctx(lines, i, ctx)))
        for i in (1, 2, 3)
    )

    def unit(v: np.ndarray) -> np.ndarray:
        largest = np.max(np.abs(v))
        if largest == 0:
            raise ValueError(f"Degenerate skew axes in {ctx}")
        scaled = v / largest
        return scaled / math.hypot(*scaled)

    z = unit(z)
    cross = np.cross(unit(y), z)
    # A collinear pair can acquire a roundoff-sized cross product when
    # normalized independently. Never amplify that error into a direction.
    if math.hypot(*cross) <= np.finfo(float).eps ** 0.5:
        raise ValueError(f"Degenerate skew axes in {ctx}")
    x = unit(cross)
    st.skews[sid] = np.array([x, unit(np.cross(z, x)), z])


def _parse_grav(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2 or len(lines) != 2:
        raise ValueError(f"Expected /GRAV/id, title and one data row in {ctx}")
    lid = _parse_id(hdr[1], "gravity_id", ctx)
    if lid in st.gravities:
        raise ValueError(f"Duplicate gravity ID in {ctx}")
    ctx = _row_ctx(lines, 1, ctx)
    cid, axis, skew, sensor, gid, sx, sy = _parse_mixed_row(
        lines[1], [("i", 10), ("label", 10)] + [("i", 10)] * 3 + [("blank", 10)] + [("f", 20)] * 2,
        ctx=ctx, required=2, labels=("X", "Y", "Z"),
    )
    if cid <= 0 or gid <= 0 or skew < 0 or sensor or sx < 0:
        raise ValueError(f"Invalid gravity IDs, unsupported sensor or negative Ascalex in {ctx}")
    st.gravities[lid] = _PendingGravity(
        int(cid), int(gid), int(axis), int(skew), float(sx or 1), float(sy or 1), ctx,
    )


def _parse_pload(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2 or len(lines) != 2:
        raise ValueError(f"Expected /PLOAD/id, title and one data row in {ctx}")
    lid = _parse_id(hdr[1], "pressure_id", ctx)
    if lid in st.pressures:
        raise ValueError(f"Duplicate pressure ID in {ctx}")
    ctx = _row_ctx(lines, 1, ctx)
    sid, cid, sensor, pinch, deletion, kind, sx, sy = _parse_mixed_row(
        lines[1], [("i", 10)] * 6 + [("f", 20)] * 2, ctx=ctx, required=2,
    )
    if sid <= 0 or cid <= 0 or sensor or pinch or deletion not in (0, 1) or kind not in (0, 1) or sx < 0:
        raise ValueError(f"Invalid IDs or unsupported sensor, Ipinch, Idel, Itypfun or Ascalex in {ctx}")
    st.pressures[lid] = _PendingPressure(int(cid), int(sid), float(sx or 1), float(sy or 1), ctx)


def _resolve_distributed_loads(
    st: _RadState, surfaces: dict[int, ContactSurfaceSpec], required_nodes: Callable[[int, str], np.ndarray],
) -> None:
    units = st.unit_scale

    def scaled(value: float, factor: float, ctx: str) -> float:
        result = value * factor
        if not math.isfinite(result) or result == 0:
            raise ValueError(f"Unrepresentable load scale after unit conversion in {ctx}")
        return result

    for gravity in st.gravities.values():
        basis = np.eye(3) if gravity.skew_id == 0 else st.skews.get(gravity.skew_id)
        if basis is None:
            raise ValueError(f"{gravity.ctx}: undefined /SKEW/FIX/{gravity.skew_id}")
        acceleration = scaled(gravity.magnitude, units.velocity / units.time, gravity.ctx)
        direction = basis[gravity.axis]
        components = direction * acceleration
        if np.any((direction != 0) & (components == 0)):
            raise ValueError(f"Gravity component underflow in {gravity.ctx}")
        st.model.add_gravity(
            required_nodes(gravity.group_id, gravity.ctx), *components,
            curve_id=gravity.curve_id, time_scale=scaled(gravity.time_scale, units.time, gravity.ctx),
        )
    for pressure in st.pressures.values():
        surface = surfaces.get(pressure.surface_id)
        if surface is None or surface.segments is None:
            raise ValueError(f"{pressure.ctx}: expected /SURF/SEG/{pressure.surface_id}")
        # Preserve shared contact connectivity and the user's winding.
        faces = np.array(surface.segments, copy=True)
        triangles = faces[:, 3] == -1
        faces[triangles, 3] = faces[triangles, 2]
        st.model.add_pressure(
            faces, scaled(pressure.magnitude, units.stress, pressure.ctx),
            curve_id=pressure.curve_id, time_scale=scaled(pressure.time_scale, units.time, pressure.ctx),
        )
