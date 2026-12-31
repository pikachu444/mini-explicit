# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derived from OpenCourant (OpenRadioss), copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Kinematic and penalty tied contact, OpenCourant
hm_cfg_files/config/CFG/radioss2025/INTER/inter_type2.cfg and
starter/source/interfaces/int02/hm_read_inter_type02.F.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import numpy as np

from miniexp.model import ContactSurfaceSpec, TiePenalty, TiedContact
from .cards import _parse_id, _parse_mixed_row

if TYPE_CHECKING:
    from .starter import _RadState


@dataclass
class _PendingType2:
    ctx: str
    group_id: int
    surface_id: int
    dsearch: float
    penalty: TiePenalty | None

    def resolve(
        self, iid: int, surfaces: dict[int, ContactSurfaceSpec], resolve_grnod: Callable[[int], np.ndarray],
    ) -> TiedContact:
        if self.surface_id not in surfaces:
            raise ValueError(f"{self.ctx}: undefined main surface ID={self.surface_id}")
        try:
            nodes = resolve_grnod(self.group_id)
        except KeyError as exc:
            raise ValueError(f"{self.ctx}: undefined node group ID={self.group_id}") from exc
        return TiedContact(nodes, surfaces[self.surface_id], self.dsearch, iid, self.penalty)


def _parse_type2(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or len(lines) not in (2, 3):
        raise ValueError(f"Expected interface ID, title and one or two data cards in {ctx}")
    iid = _parse_id(hdr[2], "interface_id", ctx)
    if iid in st.interfaces:
        raise ValueError(f"Duplicate interface ID={iid} in {ctx}")
    group, surface, ignore, spot, level, search, delete, secondary, distance = _parse_mixed_row(
        lines[1], [("i", 10)] * 8 + [("f", 20)], ctx=ctx, required=2,
    )
    if min(iid, group, surface) <= 0 or distance < 0:
        raise ValueError(f"Expected positive IDs and nonnegative dsearch in {ctx}")
    # In the absence of /DEFAULT, WFLAG=0 defaults to 5 (internal level 0).
    for name, value, allowed in (
        ("Ignore", ignore, (0,)), ("Spotflag", spot, (0, 5, 25)), ("Level", level, (0,)),
        ("Isearch", search, (0, 2)), ("Idel2", delete, (0,)), ("surf_IDs", secondary, (0,)),
    ):
        if value not in allowed:
            raise ValueError(f"Unsupported {name}={value} in {ctx}")
    penalty = None
    if spot == 25:
        # hm_read_inter_type02.F:306-333. The optional card has a reserved
        # 20-column gap before Istf. Zero and omitted fields select defaults.
        scale, visc, mode = _parse_mixed_row(
            lines[2] if len(lines) == 3 else "", [("f", 20), ("f", 20), ("blank", 20), ("i", 10)],
            ctx=ctx,
        )
        penalty = TiePenalty(scale or 1., visc or .05, mode or 2)
    elif len(lines) != 2:
        raise ValueError(f"Unexpected extra data card in {ctx}")
    st.interfaces[iid] = _PendingType2(ctx, group, surface, distance, penalty)
