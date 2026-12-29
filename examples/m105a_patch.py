# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CGS-1-derived elastic contact patch in kg, m and s.

The two-pass contact law follows OpenCourant engine/source/interfaces/
int24/i24for3.F and int25/i25for3.F. This project case uses a uniform
pressure reference and does not reproduce an official NAFEMS deck.
"""

from __future__ import annotations

import numpy as np

from examples.m9_contact import grid
from examples.taylor_bar.mesh import hex_layer_prism_to_tet4
from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part,
    PenaltyContact, SolidProperty,
)

CELLS = 8
LAYERS = 3
DEPTH = .01
WIDTH = CELLS * DEPTH
PRESSURE = 1.e6
YOUNG = 1.e9
DENSITY = 1000.
TRANSIT = 2. * DEPTH / np.sqrt(YOUNG / DENSITY)
RAMP = 40. * TRANSIT


def _plane(quads: np.ndarray, kind: str) -> np.ndarray:
    # Match the diagonal of hex_layer_prism_to_tet4 on each horizontal face.
    if kind == "tet4":
        return quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3)
    return quads


def contact_patch(
    kind: str, ratio: int, formulation: str, swap: bool = False, *, cap_kind: str | None = None,
) -> Model:
    """Compress two initially touching slabs with matched or 2:1 contact meshes.

    The lateral guides impose uniaxial strain. With zero Poisson ratio they
    carry no traction in the uniform continuum solution. The only vertical
    restraint is at the base. Both contact skins are free to deform.
    """
    cap_kind = kind if cap_kind is None else cap_kind
    if not {kind, cap_kind} <= {"hex8", "tet4"} or ratio not in (1, 2):
        raise ValueError("Expected hex8 or tet4, with refinement 1 or 2")
    m = Model("CGS-1-derived contact patch")
    m.add_material(ElasticMaterial(1, "elastic", DENSITY, E=YOUNG, nu=0.))
    m.add_property(SolidProperty(1))
    s = np.linspace(0., 1., 201)
    m.add_curve(1, RAMP * s, s**3 * (10. - 15. * s + 6. * s**2))
    surfaces = []
    for part, refinement, element in ((1, 1, kind), (2, ratio, cap_kind)):
        m.add_part(Part(part, "base" if part == 1 else "cap", 1, 1))
        n = CELLS * refinement
        axis = np.linspace(-.5 * WIDTH, .5 * WIDTH, n + 1)
        z0, z1 = (-DEPTH, 0.) if part == 1 else (0., DEPTH)
        z = np.linspace(z0, z1, LAYERS * refinement + 1)
        xyz, bricks = grid(axis, axis, z)
        ids = m.add_nodes(xyz)
        conn = bricks if element == "hex8" else hex_layer_prism_to_tet4(xyz, bricks)
        m.add_elements(element, part, ids[conn])
        m.add_bc(ids, fix_x=True, fix_y=True)
        top = _plane(ids[bricks[-n*n:, 4:]], element)
        if part == 1:
            m.add_bc(ids[xyz[:, 2] == -DEPTH], fix_z=True)
            faces = top
        else:
            faces = _plane(ids[bricks[:n*n, :4]], element)[:, ::-1]
            # Integrate the traction over each triangle or quadrilateral.
            # Corner and edge weights follow actual incidence on the loaded cap.
            nodes, count = np.unique(top, return_counts=True)
            load = PRESSURE * WIDTH**2 / top.size
            for multiplicity in np.unique(count):
                m.add_load(nodes[count == multiplicity], fz=-load * multiplicity, curve_id=1)
        surfaces.append(ContactSurfaceSpec(segments=faces))
    if swap:
        surfaces.reverse()
    m.add_contact(PenaltyContact(
        surface=surfaces[0], secondary_surface=surfaces[1], symmetric=True,
        formulation=formulation, penalty_law="linear",
    ))
    m.output = OutputRequest(t_end=RAMP + 10. * TRANSIT)
    return m
