# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Small multi-element contact problems in kg, m, s."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, JohnsonCookFailure, JohnsonCookMaterial,
    Model, OutputRequest, Part, PenaltyContact, ShellProperty, SolidProperty,
)


def grid(x: Sequence[float], y: Sequence[float], z: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Structured bricks or a single layer of +z quads, x varying fastest."""
    nodes = np.array([(a, b, c) for c in z for b in y for a in x], dtype=float)
    nx, ny = len(x), len(y)
    ids = np.arange(len(nodes)).reshape(len(z), ny, nx)
    base = ids[:, :-1, :-1].reshape(len(z), -1, 1)
    faces = base + [0, 1, nx + 1, nx]
    if len(z) == 1:
        return nodes, faces[0]
    return nodes, np.concatenate((faces[:-1], faces[1:]), axis=2).reshape(-1, 8)


def ironing(form: str) -> Model:
    """A loaded polyamide shoe sliding across a fully backed aluminium sheet."""
    m = Model("ironing")
    m.add_material(ElasticMaterial(1, "polyamide", 1150., E=1.6e9, nu=.39))
    m.add_material(ElasticMaterial(2, "aluminium", 2700., E=70e9, nu=.33))
    m.add_property(SolidProperty(1))
    m.add_property(ShellProperty(2, thickness=.001))
    m.add_part(Part(1, "shoe", 1, 1))
    m.add_part(Part(2, "sheet", 2, 2))
    # Preload each linear spring by its share of the 2 MPa resultant.
    load = 2e6 * .03**2 / 16
    z0 = .001 - load / (.5 * 70e9 * .001)
    pitch = .01
    axis = pitch * np.arange(4)
    xyz, conn = grid(.005 + axis, .005 + axis, z0 + pitch * np.arange(3))
    shoe = m.add_nodes(xyz)
    m.add_elements("hex8", 1, conn)
    xyz, conn = grid(pitch * np.arange(9), pitch * np.arange(5), [0.])
    sheet = m.add_nodes(xyz)
    m.add_elements("shell4", 2, sheet[conn])
    m.add_bc(sheet, True, True, True, True, True, True)
    m.add_load(shoe[-16:], fz=-load)
    m.add_inivel(shoe, vx=60.)
    m.add_contact(PenaltyContact(
        ContactSurfaceSpec(part_ids=[2]), shoe[:16], penalty_law="linear",
        friction_form=form, friction_coeff=.25,
    ))
    m.output = OutputRequest(t_end=460e-6, dt_max=.5e-6)
    return m


def indentation(law: str) -> Model:
    """A shallow cylindrical nose and a free aluminium slab."""
    m = Model("curved impact")
    m.add_material(ElasticMaterial(1, "aluminium", 2700., E=70e9, nu=.33))
    m.add_property(SolidProperty(1))
    m.add_part(Part(1, "indenter", 1, 1))
    m.add_part(Part(2, "slab", 1, 1))
    xyz, conn = grid(.008 * np.arange(-3, 4), [-.008, 0., .008], .008 * np.arange(4))
    # Translate each column by the circular sag. The nearest row starts
    # 0.1 mm outside the 1 mm interaction range.
    radius = 1.
    xyz[:, 2] += .0011 + radius - np.sqrt(radius**2 - xyz[:, 0]**2)
    nose = m.add_nodes(xyz)
    m.add_elements("hex8", 1, conn)
    xyz, conn = grid(.01 * np.arange(-4, 5), [-.012, 0., .012], .01 * np.arange(-3, 1))
    slab = m.add_nodes(xyz)
    m.add_elements("hex8", 2, slab[conn])
    m.add_inivel(nose, vz=-35.)
    m.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=slab[conn[-16:, 4:]]), nose[:21],
        gap_min=.001, penalty_law=law,
    ))
    m.output = OutputRequest(t_end=35e-6, dt_max=.1e-6)
    return m


def perforation() -> Model:
    """An eccentric steel punch impacting a clamped aluminium sheet."""
    m = Model("shell erosion")
    m.add_material(ElasticMaterial(1, "steel", 7850., E=210e9, nu=.3))
    m.add_material(JohnsonCookMaterial(
        2, "aluminium", 2700., E=70e9, nu=.33, A=265e6, B=426e6, n=.34,
    ))
    m.add_failure(JohnsonCookFailure(fail_id=1, mat_id=2, D1=.1))
    m.add_property(SolidProperty(1))
    m.add_property(ShellProperty(2, thickness=.001))
    m.add_part(Part(1, "punch", 1, 1))
    m.add_part(Part(2, "sheet", 2, 2))
    # Off-axis impact breaks the fourfold symmetry of the central cells.
    axis = .006 * np.arange(-1, 2)
    xyz, conn = grid(axis + .001, axis + .0005, .003 + .006 * np.arange(4))
    punch = m.add_nodes(xyz)
    m.add_elements("hex8", 1, conn)
    axis = .01 * np.arange(-3, 4)
    xyz, conn = grid(axis, axis, [0.])
    sheet = m.add_nodes(xyz)
    m.add_elements("shell4", 2, sheet[conn])
    rim = sheet[np.max(np.abs(xyz), axis=1) == axis[-1]]
    m.add_bc(rim, True, True, True, True, True, True)
    m.add_inivel(punch, vz=-200.)
    m.add_contact(PenaltyContact(
        ContactSurfaceSpec(part_ids=[2]), punch, delete_segments_on_fail=True,
    ))
    m.output = OutputRequest(t_end=200e-6, dt_max=.2e-6)
    return m
