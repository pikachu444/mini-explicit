# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tier 2 crossed shell edges, flange catching, erosion and oblique re-impact.

Reference paths in OpenCourant engine/source/interfaces/ are int11/i11dst3.F,
int11/i11for3.F and int11/i11cor3.F.
Replay every accepted drift in batches without per-frame device readback.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest

from examples.m105b_edge_contact import (
    CLEARANCE, DENSITY, FRICTION, LENGTH, SPEED, THICKNESS, EdgeImpact, crossed, flange, oblique,
)
from m10_replay import ReplaySolver
from miniexp import STATUS_OK, SolverConfig

pytestmark = pytest.mark.slow


@dataclass(frozen=True)
class Trace:
    time: np.ndarray
    distance: np.ndarray
    signed_gap: np.ndarray
    normal: np.ndarray
    friction: np.ndarray
    dissipation: np.ndarray
    active: np.ndarray
    impulse: float
    slip: np.ndarray


def _lip_kinematics(x: np.ndarray, v: np.ndarray, case: EdgeImpact) -> tuple[np.ndarray, np.ndarray]:
    """Independent SVD solve, with strict interiority checked at every sample."""
    a, b, c, d = x[:, np.r_[case.lower[:2], case.upper[:2]]].transpose(1, 0, 2)
    basis = np.stack([b - a, c - d], axis=-1)
    weights = np.einsum("ijk,ik->ij", np.linalg.pinv(basis), c - a)
    assert np.all((weights > 0.) & (weights < 1.))
    residual = np.einsum("ijk,ik->ij", basis, weights) - (c - a)
    distance = np.linalg.norm(residual, axis=1)
    # Interpolate material velocities at a fixed pair of current weights.
    # Differentiating the closest-point trajectory would erase sliding.
    va, vb, vc, vd = v.transpose(1, 0, 2)
    rel = va - vc + weights[:, :1] * (vb - va) - weights[:, 1:] * (vd - vc)
    slip = np.linalg.norm(np.cross(rel, residual), axis=1) / distance
    return distance, slip


def trace(case: EdgeImpact, device: str = "cpu", precision: str = "float64") -> Trace:
    solver = ReplaySolver(case.model, SolverConfig(
        device=device, precision=precision, energy_log_every=1, allow_cpu_fallback=False,
    ))
    sources = dict(x=solver.x, v=solver.v)
    if solver.contact_states:
        edges, = solver.contact_states
        conn = edges.conn.numpy()
        lip, = np.flatnonzero(np.all(conn == case.lower[:2], axis=1))
        sources.update(active=edges.active, minimum=edges.min_distance,
                       normal=solver.contact_normal_force, friction=solver.contact_friction_force)
        if case.tab is not None:
            assert np.diff(edges.parent_indptr.numpy())[lip] == 2
    if case.tab is not None:
        sources.update(mass=solver.mass, inertia=solver.rot_mass, spin=solver.omega)

    frames = []
    mass = solver.mass.numpy().copy()
    inertia = solver.rot_mass.numpy().copy()
    lost_momentum = np.zeros(3)
    lost_ke = 0.
    mass_scale = mass.sum() * SPEED
    front = np.r_[case.lower[:2], case.upper[:2]]
    remote = np.setdiff1d(np.arange(solver.num_nodes), front)

    def observe(time: float, x: np.ndarray, v: np.ndarray, **fields: np.ndarray) -> None:
        nonlocal mass, inertia, lost_ke
        assert np.isfinite(v).all() and np.isfinite(x).all()
        force = drag = np.zeros(3)
        active, minimum = False, np.inf
        if solver.contact_states:
            # No contact on the side rails, the return bend or the deleted tab.
            assert not fields["normal"][remote].any() and not fields["friction"][remote].any()
            force = fields["normal"][case.upper].sum(axis=0)
            drag = fields["friction"][case.upper].sum(axis=0)
            active, minimum = fields["active"][lip], fields["minimum"][0]
            assert np.linalg.norm(drag) <= (FRICTION + 1.e-6) * np.linalg.norm(force)
        v = v.astype(float)
        if case.tab is not None:
            # At the deletion clock both sets of inertias share the same
            # staggered velocity. Accepted IE and HG stay on the energy ledger.
            dm, di = mass - fields["mass"], inertia - fields["inertia"]
            lost_momentum[:] += dm @ v
            lost_ke += .5 * (dm @ (v**2).sum(axis=1) + di @ (fields["spin"].astype(float)**2).sum(axis=1))
            mass, inertia = fields["mass"], fields["inertia"]
        frames.append((x, mass @ v + lost_momentum, mass[case.upper] @ v[case.upper, 2],
                       force[2], np.linalg.norm(drag), lost_ke, active, minimum, v[front]))

    run = solver.replay(observe, **sources)
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    records = run.energy_history.records
    assert len(records) == len(frames) == run.cycles + 1
    x, momentum, axial, normal, drag, lost, active, measured, v = map(np.asarray, zip(*frames))
    time = np.array([r.time for r in records])
    dissipation = np.array([-r.contact_friction_work for r in records])
    distance, slip = _lip_kinematics(x.astype(float), v, case)
    # A bound for the entire drift, including intervals with no search hits.
    # All lower-to-upper vertex separations are affine during a drift. A
    # positive minimum at both ends certifies every convex pair of edge points.
    signed = x[:, case.upper, 2].min(axis=1) - x[:, case.lower, 2].max(axis=1)
    # KE is at t-dt_old/2, work at t. Bound the O(dt) mismatch over all steps.
    balance = np.array([r.energy_balance_ratio for r in records]) + lost / records[0].kinetic_energy
    residual = np.linalg.norm(momentum - momentum[0], axis=1).max() / mass_scale
    tolerance = 1.e-8 if precision == "float64" else 1.e-4
    dt = np.diff(time)
    kicks = .5 * (dt + np.r_[0., dt[:-1]])
    impulse = kicks @ normal[:-1]
    print(f"{case.angle:g} deg, {device} {precision}, {run.cycles} steps, "
          f"min d={distance.min():.9g} m, peak={normal.max():.9g} N, J={impulse:.9g} Ns, "
          f"momentum={residual:.9g}, balance={abs(balance-1.).max():.9g}, "
          f"lost KE={lost[-1]:.9g} J, friction loss={dissipation[-1]:.9g} J")
    assert residual <= tolerance and abs(balance - 1.).max() <= .02
    if not solver.contact_states or case.tab is not None:
        assert not normal.any() and not drag.any() and signed[-1] < 0.
        if case.tab is not None:
            # The lip's other parent survives. Losing the tab must still
            # remove the edge in the very frame in which mass disappears.
            switches = np.flatnonzero(np.diff(active)) + 1
            assert active[0] == 1 and active[-1] == 0 and len(switches) == 1
            assert 0 < switches[0] < np.flatnonzero(distance < case.gap)[0]
            np.testing.assert_array_equal(lost > 0., active == 0)
            np.testing.assert_array_equal(run.mass[case.tab], 0.)
            assert (run.mass[case.lower[:2]] > 0.).all()
            assert mass.sum() == pytest.approx(12. * DENSITY * case.gap * LENGTH**2)
            print(f"edge removed at {time[switches[0]]:.9g} s")
    else:
        assert (active == 1).all()
        assert (signed > 0.).all()
        loaded = np.flatnonzero(normal > 0.)
        assert len(loaded) > 1 and np.all(normal >= 0.)
        assert time[loaded[0]] == pytest.approx(CLEARANCE / (2. * SPEED), rel=.05)
        assert 0. < 1. - distance.min() / case.gap <= .30
        assert (normal[1:][(np.diff(distance) < 0.) & (distance[1:] < case.gap)] > 0.).all()
        in_gap = distance < case.gap
        error = np.abs(measured[in_gap] - distance[in_gap]).max() / LENGTH
        print(f"distance/L error={error:.9g}, onset={time[loaded[0]]:.9g} s, "
              f"max p/g={1.-distance.min()/case.gap:.9g}")
        assert error <= (1.e-10 if precision == "float64" else 1.e-5)
        if not case.model.loads:
            assert axial[0] < 0. < axial[-1]
            assert impulse == pytest.approx(axial[-1] - axial[0], rel=tolerance)
    print(f"final signed separation={signed[-1]:.9g} m")
    return Trace(time, distance, signed, normal, drag, dissipation, active, impulse, slip)


@pytest.mark.parametrize("angle", [90., 45.])
def test_crossed_edges(angle: float) -> None:
    case = crossed(angle)
    run = trace(case)
    assert run.distance[-1] > case.gap and not run.friction.any()


def test_flange_edge_catching() -> None:
    control = trace(flange(edges=False))
    run = trace(flange())
    assert control.signed_gap[-1] < 0. < run.signed_gap[-1]


@cache
def _reference(name: str, precision: str) -> Trace:
    return trace(_representative(name), precision=precision)


def _representative(name: str) -> EdgeImpact:
    if name == "near_parallel":
        return crossed(7.)
    if name == "erosion":
        return flange(delete=True)
    return oblique(name)


@pytest.mark.parametrize("name,precision", [
    ("near_parallel", "float32"), ("erosion", "float64"), ("incremental", "float32"),
])
def test_device_replay(name: str, precision: str, device: str) -> None:
    """Repeat the ill-conditioned geometry, parent deletion and friction history."""
    reference = _reference(name, "float64")
    host = _reference(name, precision)
    assert host.impulse == pytest.approx(reference.impulse, rel=.01)
    if device != "cpu":
        run = trace(_representative(name), device, precision)
        assert run.impulse == pytest.approx(host.impulse, rel=.002)
        assert run.dissipation[-1] == pytest.approx(host.dissipation[-1], rel=.002)
        np.testing.assert_array_equal(run.active, host.active)


@pytest.mark.parametrize("mode", ["none", "viscous", "incremental"])
def test_oblique_reimpact(mode: str) -> None:
    run = _reference(mode, "float64")
    # The pulse begins in free flight. Require two physical contact episodes
    # separated by positive clearance, independently of friction history.
    separated = run.distance > THICKNESS
    assert np.all(separated[(run.time >= 35.e-6) & (run.time <= 45.e-6)])
    assert not run.friction[separated].any()
    for event in (run.time < 35.e-6, run.time > 45.e-6):
        contact = event & (run.normal > 0.)
        assert contact.any() and run.slip[contact].max() > 0.
        if mode == "none":
            assert not run.friction.any() and not run.dissipation.any()
        else:
            assert run.friction[contact].max() > 0.
            assert run.dissipation[contact][-1] > run.dissipation[contact][0]
