# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free-flight crossed shell edges, folded flanges and oblique re-impact (SI).

The leading edges cross in plan at their midpoints. They approach along z,
in the planes of both strips. No node projects onto the opposite strip near
first contact. For parent deletion see OpenCourant
engine/source/interfaces/interf/check_edge_state.F:129-146,200-221.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from miniexp import (
    ContactSurfaceSpec, EdgeContact, ElasticMaterial, JohnsonCookMaterial, Model,
    OutputRequest, Part, ShellProperty,
)


LENGTH = .01  # One square bay, also the length of the contact edge.
THICKNESS = .0005
CLEARANCE = 48.e-6
SPEED = 6.
DENSITY = 7800.
YOUNG = 210.e9
FRICTION = .2


@dataclass(frozen=True)
class EdgeImpact:
    model: Model
    angle: float
    lower: np.ndarray
    upper: np.ndarray
    tab: np.ndarray | None = None
    gap: float = THICKNESS


def _strips(angle: float, *, fold: bool = False, delete: bool = False,
            reload: bool = False) -> EdgeImpact:
    m = Model("Crossed shell lips")
    m.add_material(ElasticMaterial(1, "steel", DENSITY, E=YOUNG, nu=.29))
    m.add_property(ShellProperty(1, thickness=THICKNESS))
    if reload:
        # A triangular body acceleration pulse with integral 12 m/s
        # reverses the rebound without prescribing either lip's motion.
        m.add_curve(1, np.array([35., 45., 55.]) * 1.e-6, [0., 1., 0.])
    strips = []
    for part, side, theta in ((1, -1, 0.), (2, 1, np.deg2rad(angle))):
        m.add_part(Part(part, "strip", 1, 1))
        width = np.array([np.cos(theta), np.sin(theta), 0.])
        stations = np.zeros((5, 3))
        stations[:, 2] = side * (.5 * (THICKNESS + CLEARANCE) + LENGTH * np.arange(5))
        if fold:
            # Right-angle return at the trailing end, two further bays.
            across = np.array([-width[1], width[0], 0.])
            stations = np.vstack([stations, stations[-1] + LENGTH * np.outer([1, 2], across)])
        xyz = stations[:, None] + .5 * LENGTH * np.outer([-1, 1], width)
        nodes = m.add_nodes(xyz.reshape(-1, 3))
        strips.append(nodes)
        cells = np.arange(0, len(nodes) - 2, 2)[:, None] + [0, 1, 3, 2]
        m.add_elements("shell4", part, nodes[cells])
        m.add_inivel(nodes, vx=-side * (8. if reload else 0.), vz=-side * SPEED)
        if reload:
            # Lump each bay's loading consistently with the shell inertia.
            force = -side * DENSITY * LENGTH**2 * THICKNESS * (2. * SPEED / 1.e-5) / 4.
            m.add_load(np.r_[nodes[:2], nodes[-2:]], fz=force, curve_id=1)
            m.add_load(nodes[2:-2], fz=2. * force, curve_id=1)

    lower, upper = strips
    tab = None
    if delete:
        # The tab and the lower strip each contribute the same lip to their
        # respective lines. Stretch the tab until it fails in tension.
        m.add_material(JohnsonCookMaterial(2, "tab", DENSITY, E=YOUNG, nu=.29,
                                           A=50.e6, eps_max=.0002))
        m.add_part(Part(3, "tear tab", 2, 1))
        tab = m.add_nodes(m.nodes[lower[:2]] + [0., LENGTH, 0.])
        m.add_elements("shell4", 3, [[lower[1], lower[0], tab[0], tab[1]]])
        m.add_inivel(tab, vy=20., vz=SPEED)
    m.output = OutputRequest(t_end=(100. if reload else 55. if fold else 35.) * 1.e-6,
                             dt_max=1.e-7)
    return EdgeImpact(m, angle, lower, upper, tab)


def crossed(angle: float = 90.) -> EdgeImpact:
    """Head-on TYPE11 impact. At 7° the endpoints still miss by more than a gap."""
    case = _strips(angle)
    case.model.add_contact(EdgeContact(
        surface=ContactSurfaceSpec(part_ids=[1]), secondary_surface=ContactSurfaceSpec(part_ids=[2]),
        gap_min=case.gap,
    ))
    return case


def flange(edges: bool = True, delete: bool = False) -> EdgeImpact:
    """Compare free flight, edge catching and loss of a two-parent lip."""
    if delete and not edges:
        raise ValueError("The tab deletion case requires edge contact")
    case = _strips(90., fold=True, delete=delete)
    if edges:
        case.model.add_contact(EdgeContact(
            surface=ContactSurfaceSpec(part_ids=[1]),
            secondary_surface=ContactSurfaceSpec(part_ids=[2, 3] if delete else [2]),
            gap_min=case.gap, delete_segments_on_fail=delete,
        ))
    return case


def oblique(mode: str) -> EdgeImpact:
    """TYPE11 sliding and re-impact with the same prescribed impulse in all runs."""
    if mode not in ("none", "viscous", "incremental"):
        raise ValueError(f"Unknown edge friction mode {mode!r}")
    case = _strips(90., reload=True)
    case.model.add_contact(EdgeContact(
        surface=ContactSurfaceSpec(part_ids=[1]), secondary_surface=ContactSurfaceSpec(part_ids=[2]),
        gap_min=case.gap, friction_coeff=0. if mode == "none" else FRICTION,
        friction_form="viscous" if mode == "none" else mode,
    ))
    return case
