# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Section options for solids, Belytschko–Tsay quads and axial trusses.

OpenCourant hm_cfg_files/config/CFG/Keyword971_R10.1/PROPERTY/SectShll.cfg,
Keyword971_R7.1/PROPERTY/sect_beam.cfg and
reader/source/dyna2rad/dyna2rad/_private/convertprops.cxx.
"""

from __future__ import annotations

from miniexp.model import ShellProperty, SolidProperty, TrussProperty

from .cards import Card, Row
from .fields import count, integer, number, positive_id, width, zeros
from .state import State


def _shell(header: Row, data: Row) -> ShellProperty:
    zeros(header, 4, 8)
    if integer(header, 1) != 2 or integer(header, 3) != 2:
        raise header.error("only Belytschko-Tsay ELFORM=2 with NIP=2 supported")
    # SectShll.cfg:199 defaults SHRF to 1. Our BT kernel uses a fixed 5/6.
    if number(header, 2, 0.) != 5. / 6.:
        raise header.error("require explicit SHRF=0.8333333333333334 (5/6)")
    zeros(data, 4, 8)
    thickness = number(data, 0)
    if thickness <= 0 or any(number(data, i) != thickness for i in range(1, 4)):
        raise data.error("require four equal positive shell thicknesses")
    # Retain the BT family and fixed thickness. dyna2rad selects QEPH and
    # Ithick=1, which changes the formulation for this elastic input.
    return ShellProperty(positive_id(header, 0), thickness=thickness, ishell=1,
                         n_ipts=2, type1_integration=True)


def _truss(header: Row, data: Row) -> TrussProperty:
    zeros(header, 2, 7)
    if integer(header, 1) != 3:
        raise header.error("require truss ELFORM=3")
    zeros(data, 1, 3)
    area = number(data, 0)
    if area <= 0:
        raise data.error("require positive truss area")
    return TrussProperty(positive_id(header, 0), area=area)


def structural(card: Card, state: State) -> None:
    count(card, 2)
    header, data = card.rows
    prop = (_shell if card.keyword == "*SECTION_SHELL" else _truss)(header, data)
    try:
        state.model.add_property(prop)
    except ValueError as exc:
        raise header.error(str(exc)) from exc


def solid(card: Card, state: State, viscous: bool) -> None:
    count(card, 1)
    row = card.rows[0]
    width(row, 2)
    if integer(row, 1) != 1:
        raise row.error("only explicit SECTION_SOLID ELFORM=1 supported")
    sid = positive_id(row, 0)
    if sid in state.model.properties:
        raise row.error(f"duplicate section ID {sid}")
    # convertprops.cxx:220-251 and 396-422. Explicit global IHQ=2
    # selects viscous FB, otherwise follow the translator's Isolid=24.
    state.model.add_property(SolidProperty(
        sid, isolid=1 if viscous else 24, hg_stiff=0. if viscous else .15,
    ))
