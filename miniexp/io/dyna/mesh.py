# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Nodes, sets, parts and ordered element connectivity.

OpenCourant reader/source/dyna2rad/dyna2rad/_private/convertprops.cxx.
"""

from __future__ import annotations

from miniexp.model import Part
from .cards import Card
from .fields import count, integer, number, positive_id, width, zeros
from .state import State


def nodes(card: Card, state: State) -> None:
    coords = []
    ids = []
    for row in card.rows:
        zeros(row, 4, 6)
        nid = positive_id(row, 0)
        if nid in state.nodes:
            raise row.error(f"duplicate node ID {nid}")
        state.nodes[nid] = len(state.nodes)
        coords.append([number(row, i) for i in range(1, 4)])
        ids.append(nid)
    state.model.add_nodes(coords, ids)


def node_set(card: Card, state: State) -> None:
    head, *rows = card.rows
    zeros(head, 1, 5)
    sid = positive_id(head, 0)
    if sid in state.sets:
        raise head.error(f"duplicate node set ID {sid}")
    members = {}
    for row in rows:
        width(row, 8)
        for i in range(len(row.fields)):
            nid = integer(row, i, 0)
            if nid == 0:
                continue
            index = state.node(row, nid)
            if index in members:
                raise row.error(f"duplicate node {nid} in set {sid}")
            members[index] = None
    if not members:
        raise head.error(f"empty node set {sid}")
    state.sets[sid] = list(members)


def part(card: Card, state: State) -> None:
    count(card, 2)
    title, row = card.rows
    zeros(row, 3, 8)
    pid, sec, mid = (positive_id(row, i) for i in range(3))
    if sec not in state.model.properties:
        raise row.error(f"unknown section ID {sec}")
    if mid not in state.model.materials:
        raise row.error(f"unknown material ID {mid}")
    if pid in state.model.parts:
        raise row.error(f"duplicate part ID {pid}")
    state.model.add_part(Part(pid, title.fields[0], mid, sec))


_ELEMENTS = {"*ELEMENT_SOLID": ("hex8", 8, 10), "*ELEMENT_SHELL": ("shell4", 4, 6),
             "*ELEMENT_BEAM": ("truss", 2, 5)}


def elements(card: Card, state: State) -> None:
    kind, size, maximum = _ELEMENTS[card.keyword]
    model = state.model
    blocks: dict[int, dict[int, list[int]]] = {}
    for row in card.rows:
        zeros(row, size + 2, maximum)
        eid, pid = positive_id(row, 0), positive_id(row, 1)
        if eid in state.element_ids:
            raise row.error(f"duplicate element ID {eid}")
        state.element_ids.add(eid)
        if pid not in model.parts:
            raise row.error(f"unknown part ID {pid}")
        if pid not in blocks:
            p = model.parts[pid]
            prop = model.properties[p.property_id]
            if kind not in prop.supported_elem_types:
                raise row.error(f"part {pid} has incompatible section for {kind}")
            material = model.materials[p.material_id]
            if kind != "hex8" and p.material_id not in state.elastic_ids:
                raise row.error(f"{kind} requires MAT_001")
            if kind == "hex8" and prop.isolid == 24:
                use_heph = material.supports_heph
                if state.heph.setdefault(prop.prop_id, use_heph) != use_heph:
                    raise row.error("separate sections required for HEPH and FB")
                prop.heph = use_heph
                if use_heph:
                    prop.q1_quad, prop.q2_lin = 1.1, .05
            material.validate_section(kind, prop)
            blocks[pid] = {}
        conn = [state.node(row, positive_id(row, i)) for i in range(2, size + 2)]
        if len(set(conn)) != size:
            raise row.error(f"{kind} requires {size} distinct nodes")
        blocks[pid][eid] = conn
    for pid, entries in blocks.items():
        model.add_elements(kind, pid, list(entries.values()), list(entries))
