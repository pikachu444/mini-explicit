# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Global boundary conditions, nodal loads and selected time histories.

OpenCourant hm_cfg_files/config/CFG/Keyword971_R8.0/LOADS/initial_velocity.cfg,
Keyword971_R6.1/RIGIDWALL/rigidwall_planar.cfg,
Keyword971_R7.1/LOADS/boundary_prescribed_motion_set.cfg and
Keyword971_R6.1/OUTPUTBLOCK/database_history_node_set.cfg,
Keyword971_R6.1/LOAD/load_node_point.cfg and load_node_set.cfg,
reader/source/dyna2rad/dyna2rad/_private/convertloads.cxx.
"""

from __future__ import annotations

import math

import numpy as np

from .cards import Card, Row
from .fields import count, integer, number, positive_id, width, zeros
from .state import State


def spc(card: Card, state: State) -> None:
    for row in card.rows:
        width(row, 8)
        target = positive_id(row, 0)
        selection = (state.group(row, target) if card.keyword == "*BOUNDARY_SPC_SET"
                     else [state.node(row, target)])
        flags = tuple(integer(row, i, 0) for i in range(2, 8))
        if integer(row, 1, 0) or not any(flags) or not set(flags) <= {0, 1}:
            raise row.error("SPC requires CID=0 and at least one active binary DOF")
        state.model.add_bc(selection, *map(bool, flags))
        state.record("boundary condition", row)


def check_constraints(state: State) -> None:
    """Reject ineffective rotations and initial velocities erased by fixed DOFs."""
    model = state.model
    active = None
    fixed = np.zeros((model.num_nodes, 3), dtype=bool) if model.initial_velocities else None
    for i, bc in enumerate(model.bcs):
        if fixed is not None:
            fixed[bc.node_indices] |= (bc.fix_x, bc.fix_y, bc.fix_z)
        if not (bc.fix_rx or bc.fix_ry or bc.fix_rz):
            continue
        if active is None:
            active = np.zeros(model.num_nodes, dtype=bool)
            for mesh in model.element_meshes:
                if model.properties[model.parts[mesh.part_id].property_id].has_rotational_dofs:
                    active[mesh.conn] = True
        if not active[bc.node_indices].all():
            raise state.request_rows["boundary condition"][i].error("SPC rotation requires shell nodes")
    if fixed is not None:
        for i, velocity in enumerate(model.initial_velocities):
            moving = np.array((velocity.vx, velocity.vy, velocity.vz)) != 0.
            if (fixed[velocity.node_indices] & moving).any():
                raise state.request_rows["initial velocity"][i].error(
                    "nonzero initial velocity on an SPC-fixed translation")


def initial_velocity(card: Card, state: State) -> None:
    count(card, 2)
    head, data = card.rows
    zeros(head, 1, 5)
    zeros(data, 3, 6)
    nodes = state.group(head, positive_id(head, 0))
    if state.moving.intersection(nodes):
        raise head.error("overlapping initial velocity selections")
    state.moving.update(nodes)
    state.model.add_inivel(nodes, *(number(data, i) for i in range(3)))
    state.record("initial velocity", data)


def planar_wall(card: Card, state: State) -> None:
    count(card, 2)
    head, data = card.rows
    zeros(head, 1, 4)
    zeros(data, 6, 7)
    nodes = state.group(head, positive_id(head, 0))
    origin = tuple(number(data, i) for i in range(3))
    direction = tuple(number(data, i + 3) - origin[i] for i in range(3))
    length = math.hypot(*direction)
    if not math.isfinite(length) or length == 0:
        raise data.error("wall requires distinct tail and head points with finite separation")
    state.model.add_rwall(origin, tuple(c / length for c in direction), node_indices=nodes)


def prescribed_motion(card: Card, state: State) -> None:
    for row in card.rows:
        width(row, 6)
        if integer(row, 5) != 0:
            raise row.error("explicit VID=0 required")
        nodes = state.group(row, positive_id(row, 0))
        axis, vad = integer(row, 1), integer(row, 2)
        if axis not in (1, 2, 3) or vad not in (0, 2):
            raise row.error("only DOF=1..3, VAD=0 (velocity) or 2 (displacement) supported")
        cid = positive_id(row, 3)
        if cid not in state.model.curves:
            raise row.error(f"unknown curve ID {cid}")
        state.model.add_motion(nodes, axis - 1, cid, kind="velocity" if vad == 0 else "displacement",
                               scale=number(row, 4, 1.))
        state.record("motion", row)


def load(card: Card, state: State) -> None:
    for row in card.rows:
        width(row, 5)
        target, dof, cid = positive_id(row, 0), integer(row, 1), positive_id(row, 2)
        if dof not in (1, 2, 3) or integer(row, 4, 0) != 0:
            raise row.error("require global translational DOF 1..3 and CID=0")
        curve = state.model.curves.get(cid)
        if curve is None:
            raise row.error(f"unknown load curve ID {cid}")
        if curve.x[0] != 0.:
            raise state.curve_rows[cid][0].error("load curve must start at t=0")
        if curve.y[-1] != curve.y[-2]:
            raise state.curve_rows[cid][-1].error("load curve must have a flat final segment")
        force = [0., 0., 0.]
        force[dof - 1] = number(row, 3)
        if not force[dof - 1]:
            raise row.error("require explicit nonzero load scale factor")
        # The solver casts force and curve amplitude separately before multiplication.
        with np.errstate(over="ignore", under="ignore"):
            scaled = np.float32(force[dof - 1]) * curve.y.astype(np.float32)
        invalid = ~np.isfinite(scaled) | ((curve.y != 0.) & (scaled == 0.))
        if invalid.any():
            point = state.curve_rows[cid][np.flatnonzero(invalid)[0]]
            raise row.error(f"scaled load outside float32 range at curve {cid} ({point.path}:{point.line})")
        indices = (state.group(row, target) if card.keyword == "*LOAD_NODE_SET"
                   else [state.node(row, target)])
        state.model.add_load(indices, *force, curve_id=cid)


def motion_error_source(state: State, index: int, source: Row) -> Row:
    """Identify the original knot for invalid motion endpoints."""
    motion = state.model.motions[index]
    curve = state.model.curves[motion.curve_id]
    rows = state.curve_rows[motion.curve_id]
    if motion.scale == 0.:
        return source
    if curve.x[0] != 0. or (motion.kind == "displacement" and curve.y[0] != 0.):
        return rows[0]
    if state.model.output and curve.x[-1] < state.model.output.t_end:
        return rows[-1]
    return source


def history(card: Card, state: State) -> None:
    # Reaction channels exist only on constrained translations.
    constrained = [set() for _ in range(3)]
    for bc in state.model.bcs:
        for axis, fixed in enumerate((bc.fix_x, bc.fix_y, bc.fix_z)):
            if fixed:
                constrained[axis].update(bc.node_indices)
    for motion in state.model.motions:
        constrained[motion.axis].update(motion.node_indices)
    for row in card.rows:
        zeros(row, 1, 4)
        nodes = state.group(row, positive_id(row, 0))
        fields = [f"{field}_{axis}" for axis in "xyz" for field in ("displacement", "velocity")]
        fields.extend(f"reaction_{axis}" for axis, fixed in zip("xyz", constrained) if fixed.issuperset(nodes))
        state.model.add_node_history(nodes, fields)
        state.record("node history", row)
