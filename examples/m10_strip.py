# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CGS-9-derived self-contact of a curved column under a slow load cycle.

The geometry and loading are original. See OpenCourant
engine/source/interfaces/intsort/inter7_candidate_pairs.F90 and
engine/source/interfaces/int07/i7for3.F for the directed contact convention.
"""

from __future__ import annotations

import numpy as np

from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, PenaltyContact,
    ShellProperty,
)

GAP = .0006
MESHES = (6, 7, 8)
PEAK_LOAD = 12.
END_TIME = .003


def curved_strip(n: int, duration: float = END_TIME) -> Model:
    """Use n chords per limb and n-2 per half bend. Both pins start at rest."""
    if n not in MESHES:
        raise ValueError(f"Choose n from {MESHES} to preserve nonincident clearance")
    m = Model("CGS-9-derived curved column")
    m.add_material(ElasticMaterial(1, "elastic polymer", 1200., E=2e9, nu=.3))
    m.add_property(ShellProperty(1, thickness=GAP, n_ipts=2))
    m.add_part(Part(1, "continuous strip", 1, 1))

    # Coordinates in mm. Sample the cubic bend by arc length so that
    # neighboring vertices stay farther apart than the physical gap.
    s = np.linspace(1., 0., n + 1)
    limb = np.column_stack((-1.2 * np.sin(np.pi * s), .45 + 5.6 * s))

    def arc(u: np.ndarray) -> np.ndarray:
        weights = np.array([(1-u)**3, 3*u*(1-u)**2, 3*u*u*(1-u), u**3]).T
        return weights @ np.array([[0., .45], [1.5, .45], [3., 2.4], [3., 0.]])

    par = np.linspace(0., 1., 4097)
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(arc(par), axis=0), axis=1))]
    u = np.interp(np.linspace(0., length[-1], n - 1)[1:], length, par)
    half = np.vstack((limb, arc(u)))
    line = np.vstack((half, half[-2::-1] * [1., -1.])) * .001
    xyz = np.zeros((len(line), 2, 3))
    xyz[:, :, ::2] = line[:, None]
    xyz[:, :, 1] = [-.002, .002]
    ids = m.add_nodes(xyz.reshape(-1, 3)).reshape(-1, 2)
    m.add_elements("shell4", 1, np.column_stack((ids[:-1], ids[1:, ::-1])))
    m.add_bc(ids.ravel(), fix_y=True, fix_rx=True, fix_rz=True)
    # Both end pins and both lips slide freely along z. The lip guides
    # prevent rotation of the corners while the imperfect limbs bow out.
    m.add_bc(ids[[0, n, -1-n, -1]].ravel(), fix_x=True)
    m.add_bc(ids[[n, -1-n]].ravel(), fix_ry=True)

    def smoothstep(q: np.ndarray) -> np.ndarray:
        return q**3 * (10 - 15*q + 6*q*q)

    phase = np.linspace(0., 1., 1001)
    # Ease into closure around half load and reverse the same path on release.
    ramp = 4 * np.minimum(phase, 1 - phase)
    scale = .5 * (smoothstep(np.minimum(ramp, 1.)) + smoothstep(np.maximum(ramp - 1., 0.)))
    m.add_curve(1, duration * phase, scale)
    m.add_load(ids[0], fz=-PEAK_LOAD / 2, curve_id=1)
    m.add_load(ids[-1], fz=PEAK_LOAD / 2, curve_id=1)
    m.add_contact(PenaltyContact(
        ContactSurfaceSpec(part_ids=[1]), ids.ravel(), gap_min=GAP, self_contact=True,
    ))
    m.output = OutputRequest(t_end=duration, dt_max=.5e-6, dt_vtk=1e-8)
    return m
