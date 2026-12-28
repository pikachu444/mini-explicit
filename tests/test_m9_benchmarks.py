# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dynamic contact regressions in SI units, including qualitative contact spreading."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np
import pytest

from examples.m9_contact import indentation, ironing, perforation
from miniexp import EnergyHistory, Model, RunResult, Solver, SolverConfig, STATUS_OK

pytestmark = pytest.mark.slow


class _Frames:
    """Use requested output frames to observe forces before each kick."""

    def __init__(self, solver: Solver) -> None:
        self.solver = solver
        self.positions: list[np.ndarray] = []
        self.velocities: list[np.ndarray] = []
        self.forces: list[np.ndarray] = []
        self.active: list[np.ndarray] = []

    def write_frame(self, time: float, points: np.ndarray, point_data: dict,
                    cell_data: dict, **kwargs) -> None:
        s = self.solver
        self.positions.append(points)
        self.velocities.append(point_data["velocity"])
        # The initial frame precedes force assembly. Advanced indexing
        # takes an independent snapshot even on the CPU.
        contact = s.model.contacts[0]
        ids = contact.slave_nodes
        force = s.contact_normal_force.numpy()[ids]
        if contact.friction_coeff:
            force += s.contact_friction_force.numpy()[ids]
        self.forces.append(force)
        active = cell_data["active"]
        if contact.delete_segments_on_fail:
            # The sheet is the second block, in the original segment order.
            np.testing.assert_array_equal(s.contact_states[0].surface.seg_active.numpy(), active[12:])
        self.active.append(active.copy())

    def finalize(self, history: EnergyHistory) -> tuple[None, None]:
        return None, None


@dataclass
class _Trace:
    run: RunResult
    time: np.ndarray
    x: np.ndarray
    v: np.ndarray
    force: np.ndarray
    active: np.ndarray
    balance: np.ndarray


def _simulate(model: Model, device: str) -> _Trace:
    solver = Solver(model, SolverConfig(
        device=device, precision="float64", allow_cpu_fallback=False, energy_log_every=1,
    ))
    frames = _Frames(solver)
    run = solver.run(frames)
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    records = run.energy_history.records
    assert len(frames.positions) == len(records) == run.cycles + 1
    trace = _Trace(run, np.array([r.time for r in records]), np.array(frames.positions),
                   np.array(frames.velocities), np.array(frames.forces), np.array(frames.active),
                   np.array([r.energy_balance_ratio for r in records]))
    for values in (trace.x, trace.v, trace.force, trace.balance, run.mass, *run.cell_fields.values()):
        assert np.isfinite(values).all()
    # A final clipped step can be arbitrarily short.
    dt = np.diff(trace.time)
    assert dt[-1] > 0 and dt[:-1].min() > model.output.dt_vtk
    return trace


@pytest.fixture(scope="module")
def case(request: pytest.FixtureRequest) -> tuple[Model, _Trace]:
    model = request.param()
    model.output.dt_vtk = model.output.dt_max / 10
    return model, _simulate(model, "cpu")


@pytest.fixture
def trace(case: tuple[Model, _Trace], device: str) -> _Trace:
    model, cpu = case
    if device == "cpu":
        return cpu
    gpu = _simulate(model, device)
    np.testing.assert_array_equal(gpu.active, cpu.active)
    for field, atol in (("time", 1e-15), ("x", 1e-12), ("v", 1e-8),
                        ("force", 1e-6), ("balance", 1e-10)):
        np.testing.assert_allclose(getattr(gpu, field), getattr(cpu, field), atol=atol, rtol=1e-9)
    np.testing.assert_allclose(gpu.run.mass, cpu.run.mass, rtol=1e-12)
    return gpu


@pytest.mark.parametrize("case", [partial(ironing, form) for form in ("viscous", "incremental")],
                         indirect=True, ids=["viscous", "incremental"])
def test_ironing(trace: _Trace) -> None:
    r = trace.run
    bottom = trace.x[:, :16]
    assert 0 < bottom[:, :, 2].min() < .001
    assert np.all((bottom[:, :, :2] > 0) & (bottom[:, :, :2] < [.08, .04]))
    travel = bottom[-1, :, 0] - bottom[0, :, 0]
    assert travel.min() > 2 * .01
    # Count transitions only while the slave is carrying normal load.
    col = np.floor(bottom[:, :, 0] / .01)
    loaded = trace.force[:, :, 2] > 0
    crossings = ((np.diff(col, axis=0) == 1) & loaded[:-1] & loaded[1:]).sum(axis=0)
    assert crossings.min() >= 1 and crossings.sum() >= 2 * len(crossings)

    vx = np.average(trace.v[:, :48, 0], axis=1, weights=r.mass[:48])
    drag = -trace.force[1:, :, 0].sum(axis=1)
    nominal = .25 * 2e6 * .03**2
    # The top load launches a compression wave. Bound the step-to-step
    # fluctuations as well as checking the mean Coulomb impulse.
    # The first incremental kick has no slip history (dt12 = 0).
    assert vx[1] <= vx[0] + 1e-12 and np.all(np.diff(vx[1:]) < 0) and vx[-1] > 0
    assert np.max(np.abs(np.diff(drag))) < .2 * nominal
    assert (vx[0] - vx[-1]) * r.mass[:48].sum() == pytest.approx(nominal * r.final_time, rel=.02)
    work = r.energy_history.records[-1].contact_friction_work
    assert work < 0 and work == pytest.approx(-nominal * travel.mean(), rel=.02)
    # KE is staggered by dt/2, while external work uses the full drift.
    assert np.max(np.abs(trace.balance - 1)) < 5e-5
    print(f"[{r.device}] crossings {crossings.sum()}, min dx {travel.min()*1e3:.6f} mm, "
          f"min clearance {bottom[:, :, 2].min()*1e3:.7f} mm, vx {vx[-1]:.6f} m/s, "
          f"work {work:.7f} J, balance {trace.balance[-1]:.9f}")


@pytest.mark.parametrize("case", [partial(indentation, law) for law in ("linear", "hyperbolic_gap")],
                         indirect=True, ids=["linear", "hyperbolic_gap"])
def test_curved_impact(trace: _Trace) -> None:
    r = trace.run
    # This conservative bound separates every nose point from even the
    # highest point of any bilinear patch on the moving slab.
    clearance = trace.x[:, :21, 2].min(axis=1) - trace.x[:, -27:, 2].max(axis=1)
    assert 0 < clearance.min() < .001
    engaged = trace.force[:, :, 2] > 0
    assert engaged.all(axis=1).any() and not engaged[-1].any()
    onset = trace.time[engaged.argmax(axis=0)].reshape(3, 7)
    assert np.all(np.diff(onset[:, 3:], axis=1) > 0)
    assert np.all(np.diff(onset[:, 3::-1], axis=1) > 0)
    momentum = np.einsum("tnj,n->tj", trace.v, r.mass)
    drift = np.linalg.norm(momentum - momentum[0], axis=1).max()
    assert drift < 1e-11 * np.linalg.norm(momentum[0])
    assert np.average(r.v[:84, 2], weights=r.mass[:84]) > np.average(r.v[84:, 2], weights=r.mass[84:])
    # Compression has an O(dt) offset between staggered KE and integer-time IE.
    assert np.max(abs(trace.balance - 1)) < .007
    assert trace.balance[-1] == pytest.approx(1., abs=.001)
    records = r.energy_history.records
    assert records[-1].total_energy / records[0].kinetic_energy <= 1.005
    hg_fraction = records[-1].hourglass_energy / records[0].kinetic_energy
    print(f"[{r.device}] center {onset[:, 3].min()*1e6:.6f} us, "
          f"outer {onset[:, [0, -1]].min()*1e6:.6f} us, min clearance bound "
          f"{clearance.min()*1e3:.7f} mm, max dP {drift:.4g} kg m/s, "
          f"balance {trace.balance[-1]:.9f}, final HG/KE0 {hg_fraction:.4%}")


@pytest.mark.parametrize("case", [perforation], indirect=True)
def test_perforation(trace: _Trace) -> None:
    r = trace.run
    assert trace.active[:, :12].all()
    alive = trace.active[:, 12:].astype(bool)
    assert alive[0].all() and not np.any(alive[1:] & ~alive[:-1])
    center = np.arange(36).reshape(6, 6)[2:4, 2:4].ravel()
    assert not alive[-1, center].any()
    failures = np.unique(np.argmax(~alive[:, center], axis=0))
    assert len(failures) >= 2 and 0 < failures[0] < failures[-1] < r.cycles
    assert np.any(trace.force[:failures[0], :, 2] > 0)
    np.testing.assert_array_equal(trace.force[failures[0]:], 0.)

    sheet = r.cell_blocks[1][1]
    # Sample the discarded bilinear patches at interior points. At least
    # one would still be in range if the deleted faces remained searchable.
    after = trace.x[failures[-1]:]
    u, v = np.meshgrid(np.arange(1, 5) / 5, np.arange(1, 5) / 5)
    weights = np.stack([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v], axis=-1).reshape(-1, 4)
    ghost = np.einsum("ij,tfjk->tfik", weights, after[:, sheet[center]])
    assert any(np.any(np.linalg.norm(ghost - node[:, None, None, :], axis=-1) < .001)
               for node in after[:, :36].transpose(1, 0, 2))

    # Reconstruct the lumped mass from surviving connectivity, including
    # the exact zero of orphans. Eroded mass carries kinetic energy away.
    live = sheet[alive[-1]]
    count = np.bincount(live.ravel(), minlength=len(r.mass))
    np.testing.assert_allclose(r.mass[36:], count[36:] * (2700 * .001 * .01**2 / 4), rtol=1e-12)
    assert r.mass[:36].sum() == pytest.approx(7850 * .012**2 * .018)
    assert (r.mass[:36] > 0).all() and (r.mass[36:] == 0).any()
    neighbors = alive[-1] & np.isin(sheet, sheet[center]).any(axis=1)
    assert neighbors.any() and np.all(r.cell_fields["eff_plastic_strain"][12:][neighbors] > 0)
    assert np.all(r.cell_fields["von_mises"][12:][neighbors] > 0)
    clearance = r.x[live, 2].min() - r.x[:36, 2].max()
    assert clearance > .001
    vz = np.average(trace.v[:, :36, 2], axis=1, weights=r.mass[:36])
    assert -200 < vz[-1] < 0
    np.testing.assert_allclose(vz[failures[0]:], vz[-1], atol=1e-10, rtol=0)
    print(f"[{r.device}] central failure times {trace.time[failures]*1e6} us, "
          f"{(~alive[-1]).sum()} deleted, {len(live)} live, exit vz {vz[-1]:.6f} m/s, "
          f"clearance {clearance*1e3:.6f} mm, min dt {np.diff(trace.time).min()*1e6:.7f} us")
