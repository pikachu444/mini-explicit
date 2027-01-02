# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant hm_cfg_files/config/CFG/radioss2021/RBODY/rbody.cfg,
# starter/source/constraints/general/rbody/hm_read_rbody.F and inirby.F.
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Rigid bodies with inertia computed from the secondary nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .cards import (
    _parse_id, _parse_mixed_row, _parse_row_floats, _parse_row_ints, _reject_extra_rows, _row_ctx,
)

if TYPE_CHECKING:
    from .starter import _RadState


@dataclass(frozen=True)
class _PendingRigidBody:
    reference_id: int
    group_id: int
    ctx: str


def _parse_rbody(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2 or len(lines) < 5:
        raise ValueError(f"{ctx}: unsupported /RBODY layout, expected ID, title and four data rows")
    body_id = _parse_id(hdr[1], "rigid body ID", ctx)
    if body_id in st.rigid_bodies:
        raise ValueError(f"{ctx}: duplicate rigid body ID={body_id}")
    row = _row_ctx(lines, 1, ctx)
    node, sensor, skew, sphere, mass, group, remove, cog, surface = _parse_mixed_row(
        lines[1], [("i", 10)] * 4 + [("f", 20)] + [("i", 10)] * 4, required=1, ctx=row,
    )
    if node <= 0 or group <= 0:
        raise ValueError(f"{row}: expected positive node_ID and grnd_ID")
    # The native defaults are Ispher=2 and ICoG=1. The model rejects bodies
    # that would need the automatic small-principal-inertia correction.
    for name, value, accepted in (
        ("sens_ID", sensor, (0,)), ("Skew_ID", skew, (0,)), ("Ispher", sphere, (0, 2)),
        ("Mass", mass, (0,)), ("Ikrem", remove, (0,)), ("ICoG", cog, (0, 1)), ("surf_ID", surface, (0,)),
    ):
        if value not in accepted:
            raise ValueError(f"{row}: unsupported {name}={value}")
    for i, names in ((2, ("Jxx", "Jyy", "Jzz")), (3, ("Jxy", "Jyz", "Jxz"))):
        inertia_ctx = _row_ctx(lines, i, ctx)
        for name, value in zip(names, _parse_row_floats(lines[i], 3, ctx=inertia_ctx)):
            if value:
                raise ValueError(f"{inertia_ctx}: unsupported {name}={value}")
    flags_ctx = _row_ctx(lines, 4, ctx)
    flags = _parse_row_ints(lines[4], 3, ctx=flags_ctx)
    for name, value in zip(("Ioptoff", "Iexpams", "Ifail"), flags):
        if value:
            raise ValueError(f"{flags_ctx}: unsupported {name}={value}")
    _reject_extra_rows(lines, 5, ctx)
    st.rigid_bodies[body_id] = _PendingRigidBody(int(node), int(group), row)
