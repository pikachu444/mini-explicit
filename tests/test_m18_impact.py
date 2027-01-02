# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rupture and subsequent impact of two guided elastic blocks in kg, m, s.

OpenCourant engine/source/elements/spring/r1def3.F and
engine/source/interfaces/int25/i25dst3_3.F provide the component laws.
The switching of spring exclusions is a Python-only assembly option.
"""

from __future__ import annotations

import numpy as np
import pytest

from examples.m9_contact import grid
from m10_replay import ReplaySolver
from miniexp import (
    STATUS_OK, ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part,
    PenaltyContact, SolidProperty, SolverConfig, SpringProperty,
)


GAP = 1. / 256.
LIMIT = 1. / 256.
MASS = 1. / 16.
K = 128.
K_PASS = 256.


def _assembly() -> tuple[Model, np.ndarray, np.ndarray]:
    """The fronts open first, then the inward-moving backs drive the collision."""
    model = Model("joint opening and return")
    model.add_material(ElasticMaterial(1, "elastic", 8., E=1024., nu=0.))
    model.add_property(SolidProperty(1))
    bodies, fronts, surfaces = [], [], []
    for pid, sign in ((1, -1), (2, 1)):
        model.add_part(Part(pid, "block", 1, 1))
        z = sign * GAP / 2
        xyz, cells = grid([-.5, .5], [-.5, .5], sorted([z, z + sign]))
        nodes = model.add_nodes(xyz)
        front = nodes[xyz[:, 2] == z]
        model.add_elements("hex8", pid, nodes[cells])
        model.add_bc(nodes, fix_x=True, fix_y=True)
        model.add_inivel(front, vz=sign / 8.)
        model.add_inivel(nodes[xyz[:, 2] != z], vz=-sign / 4.)
        bodies.append(nodes)
        fronts.append(front)
        # Select the facing skin only. The two facets have opposing normals.
        order = [0, 1, 3, 2] if sign < 0 else [0, 2, 3, 1]
        surfaces.append(ContactSurfaceSpec(segments=[front[order]]))

    model.add_property(SpringProperty(2, mass=MASS, k=K, delta_max=LIMIT))
    model.add_part(Part(3, "attachments", None, 2))
    ids = (101, 102, 103, 104)
    model.add_elements("spring", 3, np.column_stack(fronts), elem_ids=ids)
    model.add_contact(PenaltyContact(
        surface=surfaces[0], secondary_surface=surfaces[1], symmetric=True,
        formulation="type25", penalty_law="linear", stiffness=K_PASS, vis_n=0.,
        spring_exclusion_ids=ids,
    ))
    model.output = OutputRequest(t_end=.5, dt_max=1. / 2048.)
    return model, np.array(bodies), np.array(fronts)


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_rupture_and_recontact(device: str, precision: str) -> None:
    model, bodies, fronts = _assembly()
    solver = ReplaySolver(model, SolverConfig(
        device=device, precision=precision, allow_cpu_fallback=False, energy_log_every=1,
    ))
    spring, = (state for handler, state in solver.block_states if handler.elem_type == "spring")
    samples = []

    def observe(time: float, x: np.ndarray, v: np.ndarray, mass: np.ndarray, active: np.ndarray,
                axial: np.ndarray, normal: np.ndarray, potential: np.ndarray) -> None:
        samples.append((time, x, v, mass, active, axial, normal, potential[0]))

    result = solver.replay(
        observe, x=solver.x, v=solver.v, mass=solver.mass, active=spring.active,
        axial=spring.resultants.flatten(), normal=solver.contact_normal_force,
        potential=solver.contact_states[0].elastic_energy,
    )
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert len(samples) == result.cycles + 1
    time, x, v, mass, active, axial, normal, potential = (
        np.array(field, dtype=float) for field in zip(*samples)
    )
    dt = np.diff(time)
    assert np.all(np.isfinite(dt) & (dt > 0.) & (dt <= model.output.dt_max))
    tol = 1.e-4 if precision == "float32" else 1.e-8
    lower, upper = fronts
    clearance = x[:, upper, 2] - x[:, lower, 2]
    extension = clearance - GAP
    live = np.maximum.accumulate(extension, axis=0) <= LIMIT
    np.testing.assert_array_equal(active, live)
    np.testing.assert_allclose(axial, K * extension * live, atol=tol * K * LIMIT, rtol=0.)
    np.testing.assert_array_equal(axial[~live], 0.)
    rupture = np.flatnonzero(~live.any(axis=1))[0]
    assert 0 < rupture < clearance.mean(axis=1).argmax()
    # Every drift is linear between sampled endpoints. Check both back faces
    # independently of the search radius and the chosen contact candidates.
    assert np.all(x[:, upper, 2].min(axis=1) > x[:, bodies[0, :4], 2].max(axis=1))
    assert np.all(x[:, lower, 2].max(axis=1) < x[:, bodies[1, 4:], 2].min(axis=1))
    assert clearance.min() < 0. < clearance[-1].min()
    expected_mass = np.ones_like(mass)  # 8 kg per brick shared by eight nodes
    for face in fronts:
        expected_mass[:, face] += .5 * MASS * live
    np.testing.assert_allclose(mass, expected_mass, rtol=tol)

    # At coincident plan-view corners both TYPE25 passes have unit weight.
    # Recover both load paths from geometry without reading the solver forces.
    penetration = np.maximum(-clearance, 0.)
    contact = 2. * K_PASS * penetration
    expected = np.zeros_like(normal)
    expected[:, upper, 2] = contact
    expected[:, lower, 2] = -contact
    peak = contact.max()
    assert peak > 0. and not np.any(contact[:rupture])
    np.testing.assert_allclose(normal, expected, atol=tol * peak, rtol=0.)
    assert np.max(np.abs(np.cross(x, normal).sum(axis=1))) <= tol * peak  # 1 m span
    np.testing.assert_allclose(potential, K_PASS * (penetration**2).sum(axis=1),
                               atol=tol * potential.max(), rtol=0.)

    # Step 4b retains v at t-dt_old/2. Integrate the actual kick durations
    # and charge outgoing spring mass at the velocity before the next kick.
    kicks = .5 * (np.r_[0., dt[:-1]] + dt)
    load = (contact - K * extension * live).sum(axis=1)
    impulse = np.cumsum(load[:-1] * kicks)
    momentum = mass * v[:, :, 2]
    p0 = np.abs(momentum[0]).sum()
    outgoing = np.cumsum(-np.diff(mass, axis=0) * v[1:, :, 2], axis=0)
    change = momentum[1:] + outgoing - momentum[0]
    momentum_error = np.max(np.abs(change.sum(axis=1))) / p0
    assert momentum_error <= tol
    impulse_error = np.max(np.abs(change[:, bodies[1]].sum(axis=1) - impulse)) / p0
    assert impulse_error <= tol
    upper_p = momentum[:, bodies[1]].sum(axis=1)
    assert upper_p[rupture] < 0. < upper_p[-1]

    # Internal work retains the last intact spring energy on deletion. Add
    # only removed kinetic energy. The half-step KE offset introduces O(dt).
    records = result.energy_history.records
    total = np.array([r.kinetic_energy + r.internal_energy + r.hourglass_energy
                      for r in records]) + potential
    total[1:] += np.cumsum((-.5 * np.diff(mass, axis=0) * v[1:, :, 2]**2).sum(axis=1))
    error = np.max(np.abs(total / total[0] - 1.))
    contact_impulse = np.dot(contact[:-1].sum(axis=1), kicks)
    print(f"{time[rupture]=:.8g} {clearance.min()=:.8g} {contact_impulse=:.8g} "
          f"{impulse_error=:.6g} {momentum_error=:.6g} {error=:.6g} "
          f"{dt.min()=:.8g} {upper_p[-1]=:.8g}")
    assert error <= .02
