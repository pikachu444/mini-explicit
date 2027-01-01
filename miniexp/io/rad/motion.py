# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant hm_cfg_files/config/CFG/radioss120/LOADS/impvel.cfg,
# radioss2025/LOADS/impdisp.cfg, radioss110/OUTPUTBLOCK/th_node.cfg,
# starter/source/constraints/general/impvel/read_impvel.F and read_impdisp.F,
# engine/source/constraints/general/impvel/fixvel.F.
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Global translational motion and explicit nodal history selections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .cards import _parse_id, _parse_mixed_row, _parse_row_floats, _row_ctx

if TYPE_CHECKING:
    from .starter import _RadState


@dataclass(frozen=True)
class _PendingMotion:
    kind: str
    curve_id: int
    group_id: int
    axis: int
    time_scale: float
    scale: float
    ctx: str
    scale_ctx: str


@dataclass(frozen=True)
class _PendingHistory:
    nodes: list[tuple[int, str]]
    fields: tuple[str, ...]
    ctx: str


def _parse_motion(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2 or len(lines) != 3:
        raise ValueError(f"{ctx}: expected ID, title, direction and scale rows")
    mid = _parse_id(hdr[1], "motion_id", ctx)
    if mid in st.motions:
        raise ValueError(f"{ctx}: duplicate motion ID")
    direction_ctx = _row_ctx(lines, 1, ctx)
    cid, axis, skew, sensor, gid, frame, icoor = _parse_mixed_row(
        lines[1], [("i", 10), ("label", 10)] + [("i", 10)] * 5,
        ctx=f"{direction_ctx} direction", required=2, labels=("X", "Y", "Z"),
    )
    if cid <= 0 or gid <= 0:
        raise ValueError(f"{direction_ctx}: expected positive function and node group IDs")
    for name, value in (("skew", skew), ("sensor", sensor), ("frame", frame), ("Icoor", icoor)):
        if value:
            raise ValueError(f"{direction_ctx}: unsupported {name}={value}")
    scale_ctx = _row_ctx(lines, 2, ctx)
    sx, sy, start, stop = _parse_row_floats(lines[2], 4, ctx=scale_ctx)
    if sx < 0:
        raise ValueError(f"{scale_ctx}: negative Ascale_x={sx}")
    if start or stop:
        raise ValueError(f"{scale_ctx}: unsupported Tstart={start}, Tstop={stop}")
    # The native reader defaults zero to unity before inverting the time
    # factor. The model scales knot times, so it takes the original factor.
    kind = "velocity" if hdr[0].upper() == "IMPVEL" else "displacement"
    st.motions[mid] = _PendingMotion(
        kind, int(cid), int(gid), int(axis), sx or 1., sy or 1., direction_ctx, scale_ctx,
    )


_FIELDS = {
    prefix + axis: f"{quantity}_{axis.lower()}"
    for prefix, quantity in (("D", "displacement"), ("V", "velocity"), ("REAC", "reaction"))
    for axis in "XYZ"
}


def _parse_node_history(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or len(lines) < 3:
        raise ValueError(f"{ctx}: expected ID, title, variables and at least one node")
    hid = _parse_id(hdr[2], "history_id", ctx)
    if hid in st.histories:
        raise ValueError(f"{ctx}: duplicate node history ID")
    fields_ctx = _row_ctx(lines, 1, ctx)
    # The supported labels are all shorter than a cell. Whitespace separates
    # them in both the native ten-column list and free format.
    labels = tuple(_FIELDS)
    indices = _parse_mixed_row(
        lines[1], [("label", 10)] * 10, labels=labels, layout="free", required=1,
        omit_empty=True, ctx=fields_ctx,
    )
    fields = tuple(_FIELDS[labels[int(i)]] for i in indices)
    nodes = []
    seen: set[int] = set()
    for i in range(2, len(lines)):
        row_ctx = _row_ctx(lines, i, ctx)
        nid, skew = _parse_mixed_row(lines[i], [("i", 10)] * 2, required=1, ctx=row_ctx)
        if skew:
            raise ValueError(f"{row_ctx}: unsupported skew={skew}")
        if nid in seen:
            raise ValueError(f"{row_ctx}: duplicate node {nid}")
        seen.add(int(nid))
        nodes.append((int(nid), row_ctx))
    st.histories[hid] = _PendingHistory(nodes, fields, fields_ctx)
