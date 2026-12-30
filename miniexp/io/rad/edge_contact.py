# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derived from OpenCourant (OpenRadioss), copyright Altair Engineering Inc.,
# Siemens (2026) and OpenCourant contributors under GNU AGPL v3.

"""Radioss shell free-edge selections and independent line contact.

OpenCourant references
    hm_cfg_files/config/CFG/radioss110/SETS/line.cfg (radioss51)
    hm_cfg_files/config/CFG/radioss2024/INTER/inter_type11.cfg:396-413
    starter/source/model/sets/create_line_from_surface.F:62-71
    starter/source/model/sets/create_line_from_ext_surface_ext_all.F:91-219
    starter/source/interfaces/int11/hm_read_inter_type11.F:231-414
    starter/source/interfaces/interf1/definter.F:157-181,331-338
    starter/source/interfaces/inter3d1/i11sti3.F:641-647
    engine/source/interfaces/int11/i11cor3.F:116-137
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING
import warnings

import numpy as np

from miniexp.model.contact import ContactSurfaceSpec
from miniexp.model.edge_contact import EdgeContact
from .cards import _parse_ibc_row, _parse_id, _parse_mixed_row, _parse_row_floats, _parse_row_ints

if TYPE_CHECKING:
    from .starter import _RadState

_I = ("i", 10)
_F = ("f", 20)


@dataclass
class _PendingType11:
    ctx: str
    secondary_id: int
    main_id: int
    stiffness_scale: float
    stiffness: float | None
    stiffness_min: float
    stiffness_max: float
    dt_min: float
    gap_min: float
    friction_coeff: float
    friction_form: str
    vis_n: float
    vis_t: float
    t_start: float
    t_stop: float
    delete_segments_on_fail: bool

    def resolve(self, interface_id: int, lines: dict[int, ContactSurfaceSpec]) -> EdgeContact:
        for lid in (self.secondary_id, self.main_id):
            if lid not in lines:
                raise ValueError(f"{self.ctx}: undefined line ID={lid}")
        same = self.secondary_id == self.main_id
        return EdgeContact(
            surface=lines[self.main_id], secondary_surface=None if same else lines[self.secondary_id],
            self_contact=same, interface_id=interface_id,
            stiffness_scale=self.stiffness_scale, stiffness=self.stiffness,
            stiffness_min=self.stiffness_min, stiffness_max=self.stiffness_max,
            dt_min=self.dt_min, gap_min=self.gap_min, friction_coeff=self.friction_coeff,
            friction_form=self.friction_form, vis_n=self.vis_n, vis_t=self.vis_t,
            t_start=self.t_start, t_stop=self.t_stop,
            delete_segments_on_fail=self.delete_segments_on_fail,
        )


def _parse_line_edge(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or len(lines) < 2:
        raise ValueError(f"Expected /LINE/EDGE/<id>, title and surface IDs in {ctx}")
    lid = _parse_id(hdr[2], "line_id", ctx)
    if lid in st.edge_lines:
        raise ValueError(f"Duplicate line ID={lid} in {ctx}")
    ids = []
    for row in lines[1:]:
        # FREE_OBJECT_LIST, ten I10 slots. Negative IDs remove set members,
        # which would need an explicit set operation before edge extraction.
        ids.extend(_parse_mixed_row(row, [_I] * 10, ctx=ctx, omit_empty=True))
    if not ids or min(ids) <= 0:
        raise ValueError(f"Expected positive surface IDs in {ctx}")
    st.edge_lines[lid] = ids, ctx


def _resolve_edge_lines(
    st: _RadState, surfaces: dict[int, ContactSurfaceSpec],
) -> dict[int, ContactSurfaceSpec]:
    referenced = {lid for c in st.interfaces.values() if isinstance(c, _PendingType11)
                  for lid in (c.main_id, c.secondary_id)}
    result = {}
    for lid, (ids, ctx) in st.edge_lines.items():
        members = []
        for sid in dict.fromkeys(ids):
            if sid not in surfaces:
                raise ValueError(f"{ctx}: undefined surface ID={sid}")
            spec = surfaces[sid]
            if spec.include_interior:
                raise ValueError(f"{ctx}: unsupported /SURF/PART/ALL")
            members.append(spec)
        # A shared edge on the seam of two selected patches is internal.
        # Form the union before counting its parents.
        if all(s.part_ids is not None for s in members):
            line = ContactSurfaceSpec(part_ids=np.unique(np.concatenate([s.part_ids for s in members])))
        elif all(s.shell_ids is not None for s in members):
            line = ContactSurfaceSpec(shell_ids=np.unique(np.concatenate([s.shell_ids for s in members])))
        elif all(s.segments is not None for s in members):
            # Model validation joins each perimeter to a unique shell parent.
            line = ContactSurfaceSpec(segments=np.vstack([s.segments for s in members]))
        else:
            raise ValueError(f"{ctx}: mixed surface selection methods are unsupported")
        if lid not in referenced:
            # Referenced lines undergo this topology check in Model.validate().
            EdgeContact(surface=line, self_contact=True).validate(st.model)
        result[lid] = line
    return result


def _parse_type11(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or not 2 <= len(lines) <= 6:
        raise ValueError(f"Expected /INTER/TYPE11/<id>, title and up to five data cards in {ctx}")
    iid = _parse_id(hdr[2], "interface_id", ctx)
    if iid in st.interfaces:
        raise ValueError(f"Duplicate interface ID={iid} in {ctx}")
    ids, limits, params, damping, friction = lines[1:] + [""] * (6 - len(lines))
    secondary, main, istf, ithe, igap, irem, idel = _parse_mixed_row(
        ids, [_I] * 5 + [("blank", 10), _I, _I], ctx=ctx,
    )
    stmin, stmax, size, dtmin, iform, sensor = _parse_mixed_row(
        limits, [_F] * 4 + [_I, _I], ctx=ctx,
    )
    stfac, fric, gap, start, stop = _parse_row_floats(params, 5, ctx=ctx)
    ibc, inacti, vis_n, vis_t, bumult = _parse_ibc_row(
        damping, [("blank", 20), _I, _F, _F, _F], ctx=f"{ctx} (IBC, Inacti, VIS_S, VIS_F, Bumult)",
    )
    # The sole field on card 5 is fric_ID in columns 91-100. A free row
    # may put it first. No other numeric input is accepted on this card.
    fric_id, = _parse_row_ints(friction, 1, width=100, ctx=f"{ctx} (fric_ID)")
    if secondary <= 0 or main < 0:
        raise ValueError(f"Expected line_IDs > 0 and line_IDm >= 0 in {ctx}")
    for name, value, allowed in (
        ("Istf", istf, (0, 1, 5)), ("Ithe", ithe, (0,)), ("Igap", igap, (0, 1000)),
        ("Irem_gap", irem, (0, 1)), ("Idel", idel, (0, 2, 1000)),
        ("Percent_mesh_size", size, (0, .4)), ("Iform", iform, (0, 1, 2)),
        ("sens_ID", sensor, (0,)), ("IBC", ibc, (0,)), ("Inacti", inacti, (0, 1000)),
        ("Bumult", bumult, (0, .2)), ("fric_ID", fric_id, (0,)),
    ):
        if value not in allowed:
            raise ValueError(f"Unsupported {name}={value} in {ctx}")
    if min(stmin, stmax, dtmin, stfac, fric, gap, start, stop, vis_n, vis_t) < 0:
        raise ValueError(f"Negative stiffness, dtmin, friction, GAPmin, time or damping in {ctx}")
    if (stop and stop <= start) or (stmax and stmax < stmin):
        raise ValueError(f"Invalid time window or stiffness limits in {ctx}")
    # The reader negates positive Stfac for mode 1. I11STI3 then assigns
    # its magnitude to each side and I11COR3 combines the two in series.
    if istf == 1 and (stmin or stmax):
        warnings.warn(f"{ctx}: Istf=1 resets Stmin and Stmax", UserWarning, stacklevel=2)
        stmin = stmax = 0.0
    stfac = stfac or 1.0
    if fric and not vis_t and iform != 2:
        vis_t = 1.0
    st.interfaces[iid] = _PendingType11(
        ctx, secondary, main or secondary, stiffness_scale=1.0 if istf == 1 else stfac,
        stiffness=stfac if istf == 1 else None, stiffness_min=stmin, stiffness_max=stmax or math.inf,
        dt_min=dtmin, gap_min=gap, friction_coeff=fric, friction_form="incremental" if iform == 2 else "viscous",
        vis_n=vis_n or .05, vis_t=vis_t, t_start=start, t_stop=stop or math.inf,
        delete_segments_on_fail=idel == 2,
    )
