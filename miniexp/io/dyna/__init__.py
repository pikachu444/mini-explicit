# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Direct LS-DYNA comma-format reader with explicit consistent units.

OpenCourant reader/source/dyna2rad/dyna2rad/_private/convertprops.cxx,
hm_cfg_files/config/CFG/Keyword971/CONTROL_CARDS/control_termination.cfg,
hm_cfg_files/config/CFG/Keyword971_R9.3/CURVE/define_curve.cfg.
"""

from __future__ import annotations

from pathlib import Path

from miniexp.io.units import resolve_unit_scale
from miniexp.model import Model, OutputRequest
from miniexp.model.motion import RequestError

from . import conditions, materials, mesh, sections
from .cards import Card, read_cards
from .constraints import CONSTRAINT_KEYWORDS, resolve_constraints
from .fields import count, integer, number, positive_id, width, zeros
from .state import State


_CONTROLS = {
    "*CONTROL_TERMINATION": "t_end",
    "*CONTROL_TIMESTEP": "cfl",
    "*DATABASE_BINARY_D3PLOT": "dt_vtk",
    "*DATABASE_GLSTAT": "dt_history",
}
_SINGLE = {*_CONTROLS, "*CONTROL_HOURGLASS", "*TITLE"}


def _configure(single: dict[str, Card], model: Model) -> None:
    cfg = {}
    for keyword, card in single.items():
        count(card, 1)
        row = card.rows[0]
        if keyword == "*TITLE":
            model.title = row.fields[0]
        elif keyword == "*CONTROL_HOURGLASS":
            width(row, 2)
            if integer(row, 0) != 2 or number(row, 1) != .05:
                raise row.error("only IHQ=2 with QH=0.05 supported")
        elif keyword == "*CONTROL_TIMESTEP":
            width(row, 2)
            factor = number(row, 1)
            if number(row, 0) != 0 or not 0. < factor <= 1.:
                raise row.error("require DTINIT=0 and 0 < TSSFAC <= 1")
            cfg["cfl"] = factor
        else:
            width(row, 1)
            interval = number(row, 0)
            if interval <= 0:
                raise row.error(f"{keyword} requires positive time")
            cfg[_CONTROLS[keyword]] = interval
    if cfg:
        if "t_end" not in cfg:
            source = next(card for key, card in single.items() if key in _CONTROLS)
            raise source.error("output and timestep controls require *CONTROL_TERMINATION")
        model.output = OutputRequest(**cfg)


def curve(card: Card, state: State) -> None:
    head, *rows = card.rows
    width(head, 8)
    cid = positive_id(head, 0)
    if cid in state.model.curves:
        raise head.error(f"duplicate curve ID {cid}")
    if integer(head, 1, 0) or any(number(head, i, 1.) != 1. for i in (2, 3)):
        raise head.error("only LCID with SIDR=0 and unit scales supported")
    zeros(head, 4, 8)
    x, y = [], []
    for row in rows:
        width(row, 2)
        t = number(row, 0)
        if x and t <= x[-1]:
            raise row.error("curve abscissae must be strictly increasing")
        x.append(t)
        y.append(number(row, 1))
    if len(rows) < 2:
        raise head.error("curve requires at least two data points")
    state.model.add_curve(cid, x, y)
    state.curve_rows[cid] = tuple(rows)


# Stable passes resolve forward references without changing order within a family.
_PHASES = (
    {"*NODE": mesh.nodes, "*DEFINE_CURVE": curve},
    {"*SET_NODE_LIST": mesh.node_set,
     "*MAT_001": materials.material, "*MAT_ELASTIC": materials.material,
     "*MAT_003": materials.material, "*MAT_PLASTIC_KINEMATIC": materials.material,
     "*MAT_024": materials.tabulated, "*MAT_PIECEWISE_LINEAR_PLASTICITY": materials.tabulated,
     "*SECTION_SHELL": sections.structural, "*SECTION_BEAM": sections.structural},
    {"*PART": mesh.part},
    {"*ELEMENT_SOLID": mesh.elements, "*ELEMENT_SHELL": mesh.elements, "*ELEMENT_BEAM": mesh.elements,
     "*LOAD_NODE_POINT": conditions.load, "*LOAD_NODE_SET": conditions.load,
     "*BOUNDARY_SPC_SET": conditions.spc, "*BOUNDARY_SPC_NODE": conditions.spc,
     "*INITIAL_VELOCITY": conditions.initial_velocity, "*RIGIDWALL_PLANAR": conditions.planar_wall,
     "*BOUNDARY_PRESCRIBED_MOTION_SET": conditions.prescribed_motion},
    {"*DATABASE_HISTORY_NODE_SET": conditions.history},
)


def load_k(path: str | Path, *, in_units: tuple[str, str, str]) -> Model:
    """Read the supported comma-format subset. No implicit unit conversion.

    Output intervals request mini-explicit frames and histories. They do not
    select native LS-DYNA binary or ASCII file formats.
    """
    if not isinstance(in_units, tuple) or len(in_units) != 3 or not all(isinstance(u, str) for u in in_units):
        raise ValueError(f"{path}: in_units must be a (mass, length, time) tuple")
    resolve_unit_scale(in_units, in_units, ctx=str(path))
    model = Model(Path(path).stem)
    model.units = model.source_units = in_units
    state = State(model)
    single: dict[str, Card] = {}
    solid_cards = []
    constraints = []
    pending = []
    for card in read_cards(path):
        key = card.keyword
        if key in _SINGLE:
            if key in single:
                raise card.error(f"duplicate {key}")
            single[key] = card
        elif key == "*SECTION_SOLID":
            solid_cards.append(card)
        elif key in CONSTRAINT_KEYWORDS:
            constraints.append(card)
        elif any(key in phase for phase in _PHASES):
            pending.append(card)
        else:
            raise card.error(f"unsupported keyword {key}")
        if not card.rows:
            raise card.error(f"empty {key}")

    _configure(single, model)
    viscous = "*CONTROL_HOURGLASS" in single
    if viscous and (not solid_cards or any(c.keyword in ("*SECTION_SHELL", "*SECTION_BEAM") for c in pending)):
        raise single["*CONTROL_HOURGLASS"].error("global hourglass control requires solid-only sections")
    for card in solid_cards:
        try:
            sections.solid(card, state, viscous)
        except ValueError as exc:
            raise card.error(f"{card.keyword}: {exc}") from exc
    for phase in _PHASES:
        for card in pending:
            handler = phase.get(card.keyword)
            if handler is not None:
                try:
                    handler(card, state)
                except ValueError as exc:
                    raise card.error(f"{card.keyword}: {exc}") from exc
    conditions.check_constraints(state)
    resolve_constraints(constraints, state)
    try:
        model.validate()
    except RequestError as exc:
        source = state.request_rows[exc.request_type][exc.index]
        if exc.request_type == "motion" and exc.request_field == "curve":
            source = conditions.motion_error_source(state, exc.index, source)
        raise source.error(str(exc)) from exc
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return model
