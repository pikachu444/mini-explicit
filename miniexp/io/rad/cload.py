# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant starter/source/loads/general/cload/hm_read_cload.F
# hm_cfg_files/config/CFG/radioss2023/LOADS/cload.cfg
# engine/source/loads/general/force.F90 and engine/source/tools/curve/finter.F.

"""Global translational /CLOAD with a time-dependent force per node."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from .cards import _parse_id, _parse_mixed_row

if TYPE_CHECKING:
    from .starter import _RadState


@dataclass(frozen=True)
class _PendingLoad:
    curve_id: int
    group_id: int
    axis: int
    magnitude: float
    ctx: str


def _parse_cload(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2 or len(lines) != 2:
        raise ValueError(f"Expected /CLOAD/id, title and one data row in {ctx}")
    lid = _parse_id(hdr[1], "load_id", ctx)
    if lid in st.cloads:
        raise ValueError(f"Duplicate load ID in {ctx}")
    # Preserve every column, including blank Itypfun, for the shared row parser.
    row = lines[1]
    tokens = row.split()
    if len(tokens) < 2 or tokens[1] not in ("X", "Y", "Z"):
        raise ValueError(f"Expected global /CLOAD direction X, Y or Z in {ctx}")
    axis = "XYZ".index(tokens[1])
    numeric = row.replace(tokens[1], "1", 1)
    cid, direction, skew, sensor, gid, kind, sx, sy = _parse_mixed_row(
        numeric, [("i", 10)] * 6 + [("f", 20)] * 2, ctx=ctx, required=2,
    )
    if direction != 1 or skew or sensor or kind not in (0, 1) or sx not in (0, 1):
        raise ValueError(f"Unsupported direction, skew, sensor, Itypfun or Ascalex in {ctx}")
    if cid <= 0 or gid <= 0:
        raise ValueError(f"Expected positive function and node group IDs in {ctx}")
    st.cloads[lid] = _PendingLoad(int(cid), int(gid), axis, float(sy or 1), ctx)


def _prepare_cloads(st: _RadState) -> None:
    """Resolve source functions before allocating any converted curve IDs."""
    curves = st.model.curves
    for load in st.cloads.values():
        if load.curve_id not in curves:
            raise ValueError(f"{load.ctx}: undefined /FUNCT/{load.curve_id}")
        curve = curves[load.curve_id]
        # The solver holds endpoint values. Require that linear extrapolation
        # gives the same force at all nonnegative simulation times.
        if curve.x[0] > 0 or curve.y[-1] != curve.y[-2]:
            raise ValueError(f"{load.ctx}: expected time starting at or before zero and flat final interval")
    converted: dict[int, int] = {}
    next_id = 1
    for lid, load in st.cloads.items():
        cid = load.curve_id
        if st.unit_scale.time != 1 and cid not in converted:
            # A spring or material may reference the same raw /FUNCT.
            while next_id in curves:
                next_id += 1
            curve = curves[cid]
            converted[cid] = st.model.add_curve(
                next_id, curve.x * st.unit_scale.time, curve.y, name=curve.name,
            )
        magnitude = load.magnitude * st.unit_scale.force
        if not math.isfinite(magnitude) or magnitude == 0:
            raise ValueError(f"{load.ctx}: unrepresentable force after unit conversion")
        st.cloads[lid] = _PendingLoad(
            converted.get(cid, cid), load.group_id, load.axis, magnitude, load.ctx,
        )
