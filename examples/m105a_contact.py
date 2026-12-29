# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Symmetric impact and folded-strip benchmarks in kg, m, s.

The surface selections exercise OpenCourant starter/source/interfaces/
int24/hm_read_inter_type24.F and int25/hm_read_inter_type25.F. The meshes
are project examples, independent of the shipped INT_25 QA decks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from examples.m9_contact import grid
from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, PenaltyContact,
    ShellProperty, SolidProperty,
)


@dataclass(frozen=True)
class Impact:
    """Body partitions and independently identified skins in lower/upper order."""

    model: Model
    bodies: tuple[np.ndarray, np.ndarray]
    fronts: tuple[np.ndarray, np.ndarray]
    backs: tuple[np.ndarray, np.ndarray]
    depth: float
    gap: float


def _material(model: Model) -> None:
    model.add_material(ElasticMaterial(1, "steel", 7800., E=210e9, nu=.29))


def _tetrahedra(bricks: np.ndarray) -> np.ndarray:
    """Six positive-volume tetrahedra about the 0–6 diagonal per cell."""
    ring = [1, 2, 3, 7, 4, 5, 1]
    return np.vstack([bricks[:, [0, i, j, 6]] for i, j in zip(ring, ring[1:])])


def two_blocks(
    element: str = "hex8", formulation: str = "type24", *,
    nonmatching: bool = False, oblique: bool = False, swap: bool = False,
    reflected: bool = False, coarse: bool = False,
) -> Impact:
    """Impact of two equal-mass elastic blocks or sheets.

    The guided problem compresses the complete exterior skins along z. The
    free sliding experiment uses two explicitly oriented end patches offset
    along both in-plane axes to separate sliding from contact at sharp rims.
    Use coarse=True to reproduce the original one-layer hourglass study.
    """
    if element not in ("hex8", "tet4", "shell4", "tri3"):
        raise ValueError(f"Unknown impact element {element}")
    shell = element in ("shell4", "tri3")
    gap = .001 if shell else 0.
    model = Model(f"{element} impact")
    _material(model)
    model.add_property(ShellProperty(1, thickness=gap) if shell else SolidProperty(1))
    bodies, fronts, backs, surfaces = [], [], [], []
    for part, side in ((1, -1), (2, 1)):
        model.add_part(Part(part, f"body {part}", 1, 1))
        # Central inversion of a nonmatching experiment exchanges *meshes*
        # as well as reversing the offset and velocity of every material point.
        # Swapping the two contact labels is a separate operation.
        fine = nonmatching and part == (1 if reflected else 2)
        count, layers = (4 if fine else 2), 1
        if element == "hex8" and not coarse:
            # Resolve tangential traction and the two free, overhanging
            # edges with the default material and hourglass parameters.
            layers = 3
            if oblique:
                count = 30 if nonmatching and not fine else 32
            else:
                count = 12 if fine else 6
        axis = np.linspace(-.01, .01, count + 1)
        z0 = side * .5 * (gap + 10.e-6)
        levels = [z0] if shell else np.linspace(*sorted([z0, z0 + side * .01]), layers + 1)
        xyz, cells = grid(axis, axis, levels)
        if oblique:
            xyz[:, :2] += side * np.array([.00095, .00065])
        ids = model.add_nodes(xyz)
        bodies.append(ids)
        fronts.append(ids[xyz[:, 2] == z0])
        backs.append(ids[xyz[:, 2] == z0 + side * .01])
        if element == "tet4":
            cells = _tetrahedra(cells)
        elif element == "tri3":
            cells = np.vstack([cells[:, [0, 1, 2]], cells[:, [0, 2, 3]]])
        # Both shell sheets have the same winding. Their contact sides differ.
        model.add_elements(element, part, ids[cells])
        if oblique and not shell:
            faces = []
            for local in model.properties[1].contact_surface_topology(element):
                face = cells[:, local]
                faces.extend(ids[face[np.all(xyz[face, 2] == z0, axis=1)]])
            surfaces.append(ContactSurfaceSpec(segments=faces))
        else:
            surfaces.append(ContactSurfaceSpec(part_ids=[part]))
        if not oblique:
            model.add_bc(ids, fix_x=True, fix_y=True)
        model.add_inivel(ids, vx=-side * (8. if oblique else 0.), vz=-side * 10.)

    if swap:
        surfaces.reverse()
    model.add_contact(PenaltyContact(
        surface=surfaces[0], secondary_surface=surfaces[1], symmetric=True,
        penalty_law="linear", formulation=formulation, friction_coeff=.15 if oblique else 0.,
    ))
    model.output = OutputRequest(t_end=12.e-6, dt_max=3.e-8 if oblique and layers > 1 else 1.e-8)
    # V/A at the impact face of a tetrahedron is one third of its height.
    depth = .01 / 3 if element == "tet4" else .01 / layers
    return Impact(model, tuple(bodies), tuple(fronts), tuple(backs), depth, gap)


def folded_strip(formulation: str = "type24", *, element: str = "tet4") -> Impact:
    """A continuous thin solid strip with a preformed 180° return.

    Both ends approach the symmetry plane. The unforced bend joins those
    ends through shared nodes. Contact covers the two lips on a single
    surface, with opposing outward normals on the inside of the fold. The
    coarse hex8 version is retained to reproduce the hourglass study.
    """
    model = Model("folded strip")
    _material(model)
    model.add_part(Part(1, "fold", 1, 1))
    model.add_property(SolidProperty(1))
    # Each station runs from the outside to the inside through the thickness.
    stations = []
    for x, z in ((0., 1.001), (4., 1.001), (8., 1.001), (12., 1.001),
                 (16., 2.), (20., 4.), (24., 5.)):
        stations.append([(x, -z-1), (x, -z+1)])
    for angle in (-np.pi/4, 0.):
        stations.append([(24. + r*np.cos(angle), r*np.sin(angle)) for r in (6., 4.)])
    stations += [[(x, -z) for x, z in row] for row in stations[-2::-1]]
    section = np.asarray(stations) * .001
    # Resolve the 8 mm width in thickness-sized intervals for tetrahedra.
    rows = 4 if element == "tet4" else 2
    xyz, bricks = grid(np.arange(len(section)), np.linspace(-.004, .004, rows + 1), [0, 1])
    xyz[:, ::2] = section[xyz[:, 0].astype(int), xyz[:, 2].astype(int)]
    ids = model.add_nodes(xyz)
    # The first and last three bays on both rails form the contact zone.
    cells = bricks.reshape(rows, -1, 8)
    lips = (cells[:, :3].reshape(-1, 8), cells[:, -3:].reshape(-1, 8))
    if element == "tet4":
        # Mirror the lower half across the return's centerline. Correct
        # the winding after reflection, keeping the center cut conforming.
        mirror = ids.reshape(2, rows + 1, -1)[:, :, ::-1].ravel()
        half = _tetrahedra(cells[:, :len(section)//2].reshape(-1, 8))
        model.add_elements("tet4", 1, np.vstack([half, mirror[half[:, [0, 2, 1, 3]]]]))
        skin = np.vstack([lips[0][:, [4, 5, 6]], lips[0][:, [4, 6, 7]]])
        segments = np.vstack([skin, mirror[skin[:, ::-1]]])
    elif element == "hex8":
        model.add_elements("hex8", 1, bricks)
        segments = np.vstack(lips)[:, 4:]
    else:
        raise ValueError(f"Unknown fold element {element}")
    fronts = tuple(np.unique(lip[:, 4:]) for lip in lips)
    backs = tuple(np.unique(lip[:, :4]) for lip in lips)
    bodies = (ids[xyz[:, 2] < 0], ids[xyz[:, 2] > 0])
    for side, body in zip((-1, 1), bodies):
        model.add_inivel(body[xyz[body, 0] <= .012], vz=-side * 5.)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=segments),
        penalty_law="linear", formulation=formulation, symmetric=True, self_contact=True,
    ))
    model.output = OutputRequest(t_end=2.6e-6, dt_max=2.e-9)
    return Impact(model, bodies, fronts, backs, .002 / (3 if element == "tet4" else 1), 0.)
