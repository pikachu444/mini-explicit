# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tier 2 TYPE25 impact, simultaneous T contact and oblique re-impact.

OpenCourant engine/source/interfaces/int25/i25dst3e.F and i25for3e.F.
ReplaySolver batches all drift endpoints, including those outside contact.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest

from examples.m105b_edge_contact import CLEARANCE, FRICTION, LENGTH, SPEED, THICKNESS, YOUNG, EdgeImpact
from examples.m105c_type25_edge import crossed, flange, oblique
from m10_replay import ReplaySolver
from miniexp import STATUS_OK, SolverConfig
from test_m105b_benchmarks import _lip_kinematics

pytestmark = pytest.mark.slow


@dataclass(frozen=True)
class Trace:
    time: np.ndarray
    distance: np.ndarray
    normal: np.ndarray
    junction: np.ndarray
    friction: np.ndarray
    dissipation: np.ndarray
    slip: np.ndarray
    impulse: float
    junction_impulse: float


def _tee_offset(x: np.ndarray, lower: np.ndarray, junction: np.ndarray) -> np.ndarray:
    """Solve for the T foot independently, allowing it to reach the terminal corner."""
    a, b, c, d = x[:, np.r_[lower[:2], junction[:2]]].transpose(1, 0, 2)
    basis = np.stack([b - a, c - d], axis=-1)
    weights = np.einsum("ijk,ik->ij", np.linalg.pinv(basis), c - a)
    # Minimize over the T first with an unbounded receiving line. Verify
    # the new lower foot remains strictly interior after clipping the T.
    offset = c - a + np.clip(weights[:, 1:], 0., 1.) * (d - c)
    s = np.sum(offset * (b - a), axis=1) / np.sum((b - a)**2, axis=1)
    assert np.all((s > 0.) & (s < 1.))
    return offset - s[:, None] * (b - a)


def trace(case: EdgeImpact, device: str = "cpu", precision: str = "float64") -> Trace:
    """Replay the common four-node crossing and independently resolve its closest line pair."""
    solver = ReplaySolver(case.model, SolverConfig(
        device=device, precision=precision, energy_log_every=1, allow_cpu_fallback=False,
    ))
    state, = solver.contact_states
    spec, = case.model.contacts
    mass = solver.mass.numpy().copy()
    lip = np.r_[case.lower[:2], case.upper[:2]]
    junction = np.setdiff1d(np.arange(solver.num_nodes), np.r_[case.lower, case.upper])
    remote = np.setdiff1d(np.arange(solver.num_nodes), np.r_[lip, junction[:2]])
    frames = []

    def observe(time: float, x: np.ndarray, v: np.ndarray, n: np.ndarray, t: np.ndarray,
                potential: np.ndarray, **fields: np.ndarray) -> None:
        assert np.isfinite(v).all() and np.isfinite(x).all()
        assert not n[remote].any() and not t[remote].any()
        v = v.astype(float)
        frames.append((x, v[lip], mass @ v, mass[case.upper] @ v[case.upper, 2],
                       n[case.upper].sum(axis=0), n[junction, 2].sum(), t[case.upper].sum(axis=0),
                       np.sum(t * v), potential[0], fields["minimum"][0] if fields else np.inf))

    sources = dict(x=solver.x, v=solver.v, n=solver.contact_normal_force,
                   t=solver.contact_friction_force, potential=state.elastic_energy)
    if spec.edge_mode:
        sources["minimum"] = state.minimum_distance
    run = solver.replay(observe, **sources)
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    records = run.energy_history.records
    assert len(records) == len(frames) == run.cycles + 1
    x, v, momentum, axial, force, tee, drag, power, energy, measured = map(np.asarray, zip(*frames))
    time = np.array([r.time for r in records])
    dissipation = np.array([-r.contact_friction_work for r in records])
    # Staggered KE and external work differ by O(dt) during the reload.
    balance = max(abs(r.energy_balance_ratio - 1.) for r in records)
    # Independently replace the normal work ledger by instantaneous
    # contact storage. No dashpot or irreversible normal law is active.
    stored = np.array([r.total_energy for r in records]) + energy + dissipation
    closure = np.max(np.abs(stored / records[0].total_energy - 1.))
    residual = np.linalg.norm(momentum - momentum[0], axis=1).max() / (mass.sum() * SPEED)
    distance, slip = _lip_kinematics(x.astype(float), v, case)
    normal = force[:, 2]
    friction = np.linalg.norm(drag, axis=1)
    dt = np.diff(time)
    kicks = .5 * (dt + np.r_[0., dt[:-1]])
    impulse = kicks @ normal[:-1]
    tol = 1.e-8 if precision == "float64" else 1.e-4
    print(f"TYPE25 {case.angle:g} deg {device} {precision}, {run.cycles} steps, "
          f"momentum={residual:.9g}, balance={balance:.9g}, closure={closure:.9g}, "
          f"max p/g={1.-distance.min()/case.gap:.9g}, "
          f"peak={normal.max():.9g} N, T={tee.max():.9g} N, J={impulse:.9g} Ns, "
          f"friction loss={dissipation[-1]:.9g} J")
    assert residual <= tol and balance <= .02 and closure <= .02
    assert np.all(friction <= (spec.friction_coeff + 1.e-6) * np.linalg.norm(force, axis=1))
    assert power.max() <= tol  # instantaneous traction opposes the interpolated slip
    if not case.model.loads:
        assert impulse == pytest.approx(axial[-1] - axial[0], abs=tol * mass.sum() * SPEED)

    # Every convex combination of moving endpoints stays on the same
    # side during the entire affine drift if both endpoint clocks do.
    signed = x[:, case.upper, 2].min(axis=1) - x[:, case.lower, 2].max(axis=1)
    if spec.edge_mode:
        loaded = np.flatnonzero(normal > 0.)
        assert len(loaded) > 1 and np.all(signed > 0.)
        assert time[loaded[0]] == pytest.approx(CLEARANCE / (2. * SPEED), rel=.05)
        assert 0. < 1. - distance.min() / case.gap <= .30
        # One spring per local contact, k = E*t/2 in automatic mode 0.
        # Distances come from SVD solves, independent of Warp.
        error = 1.e-10 if precision == "float64" else 1.e-5
        p = np.maximum(case.gap - distance, 0.)
        k = .5 * YOUNG * THICKNESS
        np.testing.assert_allclose(np.linalg.norm(force, axis=1), k * p, atol=error * k * THICKNESS)
        expected_energy = .5 * k * p**2
        nearest = distance
        if junction.size:
            assert np.any((normal > 0.) & (tee > 0.))
            offset = _tee_offset(x.astype(float), case.lower, junction)
            d = np.linalg.norm(offset, axis=1)
            assert np.all(offset[:, 2] > 0.) and 0. < 1. - d.min() / case.gap <= .30
            compression = np.maximum(case.gap - d, 0.)
            np.testing.assert_allclose(tee, k * compression * offset[:, 2] / d, atol=error * k * THICKNESS)
            expected_energy += .5 * k * compression**2
            nearest = np.minimum(distance, d)
        np.testing.assert_allclose(energy, expected_energy, atol=error * k * THICKNESS**2)
        in_gap = nearest < case.gap
        distance_error = np.max(np.abs(measured[in_gap] - nearest[in_gap])) / LENGTH
        print(f"onset={time[loaded[0]]:.9g} s, distance/L error={distance_error:.9g}")
        assert distance_error <= error
    else:
        # The pre-existing rounded node-to-surface law still sees the T.
        # Only the interior crossing has no node in range.
        assert tee.max() > 0. and not normal.any() and signed[-1] < 0.
    return Trace(time, distance, normal, tee, friction, dissipation, slip, impulse, kicks @ tee[:-1])


@cache
def _run(name: str, device: str, precision: str) -> Trace:
    if name == "flange":
        case = flange()
    elif name in ("smooth", "friction"):
        case = oblique(0. if name == "smooth" else FRICTION)
    else:
        case = crossed(float(name))
    return trace(case, device, precision)


@pytest.mark.parametrize("name", ["90", "45", "7", "flange", "smooth", "friction"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_type25_impact(name: str, device: str, precision: str) -> None:
    run = _run(name, device, precision)
    host = _run(name, "cpu", precision)
    reference = _run(name, "cpu", "float64")
    for other, baseline, limit in ((run, host, .002), (host, reference, .01)):
        assert other.impulse == pytest.approx(baseline.impulse, rel=limit)
        assert other.dissipation[-1] == pytest.approx(baseline.dissipation[-1], rel=limit)
        assert other.junction_impulse == pytest.approx(baseline.junction_impulse, rel=limit)
    if name in ("smooth", "friction"):
        free = run.distance > THICKNESS
        assert np.all(free[(run.time >= 35.e-6) & (run.time <= 45.e-6)])
        assert not run.friction[free].any() and np.all(run.dissipation >= 0.)
        for window in (run.time < 35.e-6, run.time > 45.e-6):
            loaded = window & (run.normal > 0.)
            assert loaded.any() and run.slip[loaded].max() > 0.
            if name == "smooth":
                assert not run.friction.any() and not run.dissipation.any()
            else:
                assert run.friction[loaded].max() > 0.
                assert run.dissipation[loaded][-1] > run.dissipation[loaded][0]
    else:
        assert run.distance[-1] > THICKNESS and not run.friction.any()


def test_folded_flange_without_edges() -> None:
    trace(flange(edges=False))
