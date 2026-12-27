# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant references:
#   starter/source/properties/truss/hm_read_prop02.F
#   starter/source/properties/beam/hm_read_prop03.F
#   starter/source/properties/spring/hm_read_prop04.F
#   starter/source/properties/spring/hm_read_prop13.F
#   engine/source/elements/spring/r1def3.F
#   hm_cfg_files/config/CFG/radioss110/PROP/prop_p2_trus.cfg
#   hm_cfg_files/config/CFG/radioss110/PROP/prop_p3_beam.cfg
#   hm_cfg_files/config/CFG/radioss140/PROP/prop_p4_spring.cfg
#   hm_cfg_files/config/CFG/radioss2018/PROP/prop_p13_spr_beam.cfg
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Starter section cards for two-node structural elements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from miniexp.model import (
    BeamProperty, Model, SpringBeamProperty, SpringProperty, TrussProperty, _check_int32_id,
)
from ._material_helpers import _BLANK, _F, _I, _check_cards
from .cards import _parse_id, _parse_mixed_row, _parse_row_floats, _parse_row_ints

if TYPE_CHECKING:
    from .starter import _RadState


def _header(hdr: list[str], lines: list[str], lo: int, hi: int, ctx: str) -> tuple[int, str]:
    if len(hdr) != 3:
        raise ValueError(f"Expected /PROP/<type>/<prop_id> in {ctx}")
    _check_cards(lines, lo, hi, ctx)
    pid = _parse_id(hdr[2], "prop_id", ctx)
    return pid, lines[0].strip() or f"prop_{pid}"


def _parse_prop_truss(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    pid, name = _header(hdr, lines, 2, 2, ctx)
    area, gap = _parse_row_floats(lines[1], 2, ctx=ctx)
    prop = TrussProperty(pid, name, area=area, gap_ini=gap)
    prop.validate()
    st.model.add_property(prop)


def _parse_prop_beam(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    pid, name = _header(hdr, lines, 4, 5, ctx)
    # Native Ismstr occupies the second I10. Also permit one free-format value.
    if lines[1] == lines[1].lstrip():
        ismstr, = _parse_row_ints(lines[1], 1, ctx=ctx)
    else:
        ismstr, = _parse_mixed_row(lines[1], [_BLANK, _I], ctx=ctx)
    dm, df = _parse_row_floats(lines[2], 2, ctx=ctx)
    area, iyy, izz, ixx = _parse_row_floats(lines[3], 4, ctx=ctx)
    ishear = 0
    if len(lines) == 5:
        row = lines[4]
        if row != row.lstrip():
            # prop_p3_beam.cfg:209. A partial mask still occupies its own end.
            mask = [("i", 1)] * 3
            *releases, ishear = _parse_mixed_row(
                row, [("blank", 3), *mask, ("blank", 1), *mask, _I], ctx=ctx,
            )
        else:
            # Free format permits the compact "0 1" or both explicit masks.
            tokens = row.split()
            count = 2 if len(tokens) == 2 and all(len(t) == 1 for t in tokens) else 3
            *releases, ishear = _parse_row_ints(row, count, ctx=ctx)
        if any(releases):
            raise ValueError(f"Unsupported Wdof rotation release in {ctx}")
    # hm_read_prop03.F:135 assigns Df=0.01 even for an explicit zero.
    prop = BeamProperty(pid, name, area=area, iyy=iyy, izz=izz, ixx=ixx, dm=dm,
                        df=df or 0.01, ismstr=int(ismstr), ishear=int(ishear))
    prop.validate()
    st.model.add_property(prop)


@dataclass
class _PendingSpringCurve:
    prop: SpringProperty
    curve_id: int
    ctx: str

    def resolve(self, model: Model) -> None:
        curve = model.curves.get(self.curve_id)
        if curve is None:
            raise ValueError(f"{self.ctx}: undefined /FUNCT/{self.curve_id} for fct_ID11")
        # A /FUNCT may also be used by another model with different units.
        self.prop.force_curve = (curve.x.copy(), curve.y.copy())


def _spring_rows(rows: list[str], ctx: str) -> tuple[float, float, int, float, float, float]:
    """Parse one K/C, function/rupture and scale triplet, including trailing blanks."""
    k, c, a, b, d = _parse_row_floats(rows[0], 5, ctx=ctx)
    if a or b or d:
        raise ValueError(f"Unsupported spring coefficients A/B/D in {ctx}")
    fid, h, f2, f3, f4, lo, hi = _parse_mixed_row(
        rows[1] if len(rows) > 1 else "", [_I] * 5 + [_BLANK, _F, _F], ctx=ctx,
    )
    if h or f2 or f3 or f4:
        raise ValueError(f"Unsupported H1 or fct_ID21/31/41 in {ctx}")
    if fid < 0:
        raise ValueError(f"Invalid fct_ID11={fid} in {ctx}")
    f, e, scale, hscale = _parse_row_floats(rows[2] if len(rows) > 2 else "", 4, ctx=ctx)
    if any(v not in (0, 1) for v in (f, e, hscale)):
        raise ValueError(f"Unsupported F1/E1/HScale1 in {ctx}")
    return k, c, _check_int32_id(int(fid), "fct_ID11", ctx), lo, hi, scale or 1.0


def _parse_prop_spring(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    pid, name = _header(hdr, lines, 3, 5, ctx)
    mass, sensor, flag, ileng = _parse_mixed_row(
        lines[1], [_F, ("blank", 30), _I, _I, _I], ctx=ctx, required=1,
    )
    if sensor or flag:
        raise ValueError(f"Unsupported sens_ID/Isflag in {ctx}")
    k, c, fid, lo, hi, scale = _spring_rows(lines[2:], ctx)
    # hm_read_prop04.F:225-230 applies AScale1 after defaulting the limits.
    # r1def3.F:237-238 compares physical elongation for either Ileng.
    prop = SpringProperty(pid, name, mass=mass, k=k, c=c, ileng=int(ileng),
                          a_scale=scale, delta_min=(lo or -1.0e30) * scale,
                          delta_max=(hi or 1.0e30) * scale)
    prop.validate()
    st.model.add_property(prop)
    if fid:
        st.spring_curves.append(_PendingSpringCurve(prop, fid, ctx))


def _parse_prop_spr_beam(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    # The final function/scale cards and seven rate cards can all be blank.
    pid, name = _header(hdr, lines, 18, 27, ctx)
    mass, inertia, skew, sensor, flag, fail, ileng, fail2 = _parse_mixed_row(
        lines[1], [_F, _F] + [_I] * 6, ctx=ctx, required=2,
    )
    if skew or sensor or flag or fail or fail2:
        raise ValueError(f"Unsupported skew_ID/sens_ID/Isflag/Ifail/Ifail2 in {ctx}")
    stiffness, damping = [], []
    for i in range(6):
        start = 2 + 3 * i
        k, c, fid, lo, hi, scale = _spring_rows(lines[start:start + 3], f"{ctx} mode {i + 1}")
        # prop_p13_spr_beam.cfg emits +/-1e30 for disabled failure limits.
        if fid or lo not in (0, -1.0e30) or hi not in (0, 1.0e30) or scale != 1:
            raise ValueError(f"Unsupported TYPE13 curve, failure limits or AScale in {ctx} mode {i + 1}")
        stiffness.append(k)
        damping.append(c)
    if len(lines) > 20:
        rate = _parse_mixed_row(lines[20], [_F, _F, _F, _I], ctx=ctx)
        if any(rate) or any(any(_parse_row_floats(line, 4, ctx=ctx)) for line in lines[21:]):
            raise ValueError(f"Unsupported TYPE13 velocity or rate scaling in {ctx}")
    prop = SpringBeamProperty(pid, name, mass=mass, inertia=inertia, ileng=int(ileng),
                              k=tuple(stiffness), c=tuple(damping))
    prop.validate()
    st.model.add_property(prop)
