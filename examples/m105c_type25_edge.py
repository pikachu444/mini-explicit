# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Deformable TYPE25 shell lips with a shared contact interface, in SI.

Keep the mesh, inertia and loading of the TYPE11 controls for direct comparison.
The terminal T and the crossed lip strike distinct points of the same free edge.
See OpenCourant engine/source/interfaces/intsort/i25optcd_edg.F:118-138.
"""

from __future__ import annotations

import numpy as np

from examples.m105b_edge_contact import FRICTION, LENGTH, SPEED, EdgeImpact, _strips
from miniexp import ContactSurfaceSpec, Part, PenaltyContact


def _interface(case: EdgeImpact, *, edges: bool = True, mu: float = 0.) -> EdgeImpact:
    case.model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1]),
        secondary_surface=ContactSurfaceSpec(part_ids=[p for p in case.model.parts if p != 1]),
        symmetric=True, formulation="interpolated_gap_linear", penalty_law="linear",
        edge_mode=int(edges), friction_coeff=mu, vis_n=0.,
    ))
    return case


def crossed(angle: float = 90.) -> EdgeImpact:
    """Four square bays per strip, with an interior crossing at each lip's midpoint."""
    return _interface(_strips(angle))


def flange(edges: bool = True) -> EdgeImpact:
    """A folded return and an independent terminal T on the same receiving strip."""
    case = _strips(90., fold=True)
    model = case.model
    model.add_part(Part(3, "T junction", 1, 1))
    # The leading corner lies above the lower lip at x=L/4. Its opposite
    # corner is a full bay away, clear of the lower lip throughout impact.
    xyz = model.nodes[case.upper[:10]] + LENGTH * np.array([.25, .5, 0.])
    nodes = model.add_nodes(xyz)
    cells = np.arange(0, len(nodes) - 2, 2)[:, None] + [0, 1, 3, 2]
    model.add_elements("shell4", 3, nodes[cells])
    model.add_inivel(nodes, vz=-SPEED)
    return _interface(case, edges=edges)


def oblique(mu: float = FRICTION) -> EdgeImpact:
    """Slide, separate, then drive the strips back together with equal opposite pulses."""
    return _interface(_strips(90., reload=True), mu=mu)
