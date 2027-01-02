# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Complete solid rigid groups and one permanent, coincident solid interface.

OpenCourant hm_cfg_files/config/CFG/Keyword971_R6.1/RIGIDBODY/constrained_nodal_rigid_body.cfg,
hm_cfg_files/config/CFG/Keyword971/SETS/segment.cfg,
hm_cfg_files/config/CFG/Keyword971/CONTACT/NodesToSurface.cfg,
reader/source/dyna2rad/dyna2rad/_private/convertrigids.cxx and
reader/source/dyna2rad/dyna2rad/_private/convertcontacts.cxx.
"""

from __future__ import annotations

from copy import copy
from dataclasses import replace

import numpy as np

from miniexp.model import ContactSurfaceSpec, TiedContact
from .cards import Card, Row
from .fields import count, integer, number, positive_id, width, zeros
from .state import State


_BODY = "*CONSTRAINED_NODAL_RIGID_BODY"
_TIE = "*CONTACT_TIED_NODES_TO_SURFACE"
_SURFACE = "*SET_SEGMENT"
CONSTRAINT_KEYWORDS = frozenset({_BODY, _TIE, _SURFACE})


def _rigid_groups(cards: list[Card], state: State) -> None:
    model = state.model
    attached = np.zeros(model.num_nodes, dtype=bool)
    owners = np.zeros(model.num_nodes, dtype=np.int32)
    for mesh in model.element_meshes:
        attached[mesh.conn] = True
    xyz = model.nodes
    centers = []
    references = []
    # Allocate only after resolving every source ID. Synthetic references must
    # never turn a missing input node into an apparently valid selection.
    candidate = max(state.nodes, default=0) + 1
    for index, card in enumerate(cards, 1):
        count(card, 1)
        row, = card.rows
        width(row, 7)
        pid = positive_id(row, 0)
        if pid in model.parts:
            raise row.error(f"rigid PID {pid} already used by a part")
        if any(integer(row, i) for i in (1, 3, 4, 5, 6)):
            raise row.error("require CID=PNODE=IPRT=DRFLAG=RRFLAG=0")
        members = state.group(row, positive_id(row, 2))
        if not attached[members].all():
            raise row.error("rigid nodes must belong to complete hex8 elements")
        owners[members] = index
        if candidate > 2147483647:
            candidate = 1
        while candidate in state.nodes:
            candidate += 1
        references.append(candidate)
        candidate += 1
        # convertrigids.cxx uses tiny nonzero inertia. The common model
        # recomputes the center of mass and inertia from the carriers alone.
        model.add_rigid_body(pid, model.num_nodes + len(centers), members)
        centers.append(np.mean(xyz[members], axis=0))
        state.record("rigid body", row)
    # build_element_blocks preserves mesh order and cannot split a mesh
    # between the deformable update and the rigid mass-only formulation.
    for mesh in model.element_meshes:
        first = owners[mesh.conn[:, 0]]
        if first.any() and not first.all():
            raise cards[first.max() - 1].rows[0].error("require separate rigid and deformable meshes")
    model.add_nodes(centers, references)


def _surface(card: Card, state: State) -> tuple[int, ContactSurfaceSpec]:
    header, *facets = card.rows
    sid = positive_id(header, 0)
    zeros(header, 1, 5)
    if not facets:
        raise header.error("empty segment set")
    segments = []
    seen = set()
    for row in facets:
        zeros(row, 4, 8)
        face = [state.node(row, positive_id(row, i)) for i in range(4)]
        key = frozenset(face)
        if len(key) != 4 or key in seen:
            raise row.error("require distinct, nonrepeated quadrilateral segments")
        seen.add(key)
        segments.append(face)
    return sid, ContactSurfaceSpec(segments=segments)


def _invalid_segment(surface: Card, error: ValueError, state: State) -> Row | None:
    """Locate a failed main facet without duplicating the common geometry rules."""
    # Projection and ownership conflicts between sets belong to the interface.
    # Only failures local to a single main segment can be isolated by bisection.
    if str(error) not in {
        "Tied main quads must be planar parallelograms",
        "Degenerate tied main face",
        "Tied main face requires a single compatible exterior parent",
        "Tied main quad must follow parent perimeter",
    }:
        return None
    probe = copy(state.model)
    tie, = probe.ties
    segments = tie.main.segments
    first, end = 0, len(segments)
    while end - first > 1:
        mid = (first + end) // 2
        probe.ties = [replace(tie, main=ContactSurfaceSpec(segments=segments[first:mid]))]
        try:
            probe.build_tied_mapping()
        except ValueError as exc:
            # Removing facets may leave a secondary without a projection.
            # That error occurs after the checks on individual main faces.
            if exc.args == error.args:
                end = mid
                continue
        first = mid
    return surface.rows[first + 1]


def _tie(card: Card, surface: Card, state: State) -> None:
    count(card, 3)
    header, friction, scale = card.rows
    for row in card.rows:
        width(row, 8)
    if tuple(integer(header, i) for i in range(2, 8)) != (4, 0, 0, 0, 0, 0):
        raise header.error("require SSTYPE=4, MSTYPE=0, no boxes or print flags")
    if tuple(number(friction, i) for i in range(8)) != (0, 0, 0, 0, 0, 0, 0, 1e20):
        raise friction.error("require frictionless permanent tie with BT=0, DT=1e20")
    if state.model.output and state.model.output.t_end >= 1e20:
        raise friction.error("tie death time must exceed termination")
    if tuple(number(scale, i) for i in range(8)) != (1, 1, 0, 0, 1, 1, 1, 1):
        raise scale.error("require unit scales and zero SST, MST")
    secondary = state.group(header, positive_id(header, 0))
    sid, main = _surface(surface, state)
    if positive_id(header, 1) != sid:
        raise header.error("unknown main segment set")
    # This direct zero-offset constraint shares the TYPE2 Spotflag 5 mapping.
    # The translator's Spotflag 28 is outside the supported model.
    try:
        state.model.add_tie(TiedContact(secondary, main, interface_id=1))
        state.model.build_tied_mapping()
    except ValueError as exc:
        source = _invalid_segment(surface, exc, state) or header
        raise source.error(str(exc)) from exc


def resolve_constraints(cards: list[Card], state: State) -> None:
    """Resolve after all source sets, meshes and loading are available."""
    if not cards:
        return
    model = state.model
    if model.failures or model.contacts or model.rigid_walls:
        raise cards[0].error("constraints do not support deletion, penalty contact or walls")
    if any(mesh.elem_type != "hex8" for mesh in model.element_meshes):
        raise cards[0].error("constraints require hex8 solids only")
    bodies = [card for card in cards if card.keyword == _BODY]
    if bodies:
        for card in cards:
            if card.keyword != _BODY:
                raise card.error("rigid bodies cannot be combined with ties or segment sets")
        _rigid_groups(bodies, state)
        return
    by_keyword = {}
    for card in cards:
        if card.keyword in by_keyword:
            raise card.error(f"only one {card.keyword} supported")
        by_keyword[card.keyword] = card
    if _TIE not in by_keyword or _SURFACE not in by_keyword:
        raise cards[0].error("require one tied interface and one segment set")
    _tie(by_keyword[_TIE], by_keyword[_SURFACE], state)
