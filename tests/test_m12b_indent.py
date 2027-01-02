# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Guided 36-brick punch on a 48-brick slab through loading and release.

OpenCourant engine/source/constraints/general/rbody/rgbodfp.F:231-278 and
engine/source/constraints/general/impvel/fixvel.F:193-197,364-376.
The contact resultant acts on the punch. The prescribed-axis reaction is
the force supplied by the actuator, including the punch inertia.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from m10_replay import ReplaySolver
from miniexp import STATUS_OK, SolverConfig
from miniexp.io.rad import load_rad
from miniexp.model import NodeHistorySample
from miniexp.node_history import NodeRecorder


DECKS = Path(__file__).resolve().parents[1] / "examples" / "m12b"
TOOL_MASS = 2700. * .048 * .016 * .024
REVERSAL = 33.e-6


class _PunchRecorder(NodeRecorder):
    """Batch the single driven node on the same device as ReplaySolver."""

    def __init__(self, solver: ReplaySolver):
        super().__init__(solver.model, solver.prec, solver.device, solver._motion,
                         row_limit=solver.resource_plan.node_history_row_limit)
        assert self._ids.tolist() == [193] and not self.has_fixed_reaction
        self._rows = wp.empty((ReplaySolver.batch_size, self._data.shape[1]),
                              device=self._device, dtype=self._data.dtype)
        self._clock: list[tuple[int, float, float, float]] = []

    def record(self, cycle: int, time: float, dt: float, kick_dt: float,
               x: wp.array, x0: wp.array, v: wp.array, drift_error: wp.array | None = None) -> None:
        assert self._row_limit is None or len(self.samples) + len(self._clock) < self._row_limit
        wp.launch(self._gather, dim=1, device=self._device,
                  inputs=[self._index, x, x0, v, drift_error, *self._driven, self._data])
        width = self._data.shape[1]
        wp.copy(self._rows, self._data, dest_offset=len(self._clock) * width, count=width)
        self._clock.append((cycle, time, dt, kick_dt))
        if len(self._clock) == ReplaySolver.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self._clock:
            return
        rows = self._rows.numpy()[:len(self._clock)]
        assert np.isfinite(rows).all()
        if self._origin is None:
            self._origin = rows[0, :3].copy()
        for (cycle, time, dt, kick_dt), row in zip(self._clock, rows, strict=True):
            self.samples.append(NodeHistorySample(
                cycle=cycle, time=time, dt=dt, kick_dt=kick_dt, node_id=int(self._ids[0]),
                displacement=tuple(row[:3] - self._origin), velocity=tuple(row[3:6]),
                reaction=tuple(row[6:9]), impulse=tuple(row[9:12]), work=tuple(row[12:15]),
            ))
        self._clock.clear()


@dataclass
class Trace:
    time: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    force: np.ndarray
    impulse: np.ndarray
    work: np.ndarray
    contact: np.ndarray
    internal: np.ndarray
    mechanical: np.ndarray
    balance: np.ndarray
    contact_impulse: np.ndarray
    kick: np.ndarray


def _peak(data: np.ndarray) -> float:
    return float(np.max(np.abs(data)))


def _check_transfer(fields: dict[str, np.ndarray], displacement: np.ndarray) -> None:
    """Use separate nodal reductions on the two sides of TYPE7."""
    tool = fields["contact_force"]
    specimen = fields["specimen_force"]
    peak = _peak(tool)
    assert peak > 0.
    # Arms are measured from the tool centre at force evaluation. Rotation
    # is fully constrained, so the guide moment must cancel the applied one.
    radius = np.hypot(.024, .008)
    guide = -fields["torque"]
    assert _peak(tool + specimen) <= .002 * peak
    assert _peak(fields["force"] - tool) <= .002 * peak
    assert _peak(guide + fields["contact_torque"]) <= .002 * peak * radius
    assert _peak(guide - fields["specimen_torque"]) <= .002 * peak * radius
    center = fields["center"]
    np.testing.assert_allclose(center[:, 2] - center[0, 2], displacement, atol=.002 * .00023)
    assert _peak(center[:, :2]) <= .002 * radius
    assert _peak(fields["omega"]) == 0.


@cache
def _mini(folder: Path, cfl: float, device: str, precision: str) -> Trace:
    """Sample the most recent committed kick and the end of its drift."""
    root = "indent" if folder == DECKS else "xpull"
    model = load_rad(folder / f"{root}_0000.rad", folder / f"{root}_0001.rad")
    if folder == DECKS:
        model.output.cfl = cfl
    assert model.output.cfl == cfl and model.output.t_end == 70.e-6
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    solver._recorder = recorder = _PunchRecorder(solver)
    body = solver.rigid
    # OpenCourant 20261011 Starter, RIGID BODY INITIALIZATION and PART 1.
    tol = 2.e-5 if precision == "float32" else 1.e-10
    assert body.mass.numpy()[0] == pytest.approx(TOOL_MASS, rel=tol)
    np.testing.assert_allclose(body.center.numpy()[0], [0., 0., .0132013431], rtol=1.e-7, atol=tol * .024)
    np.testing.assert_allclose(np.linalg.eigvalsh(body.inertia.numpy()[0]),
                               [4.5126194595709e-6, 1.1678515200001e-5, 1.3006085059572e-5], rtol=tol)
    frames = []

    def observe(time: float, **values: np.ndarray) -> None:
        frames.append({name: data[0] for name, data in values.items()})

    result = solver.replay(observe, force=body.force, torque=body.torque, center=body.center,
                           contact_force=body.contact_force, contact_torque=body.contact_torque,
                           specimen_force=body.specimen_force, specimen_torque=body.specimen_torque,
                           omega=body.omega)
    assert result.status_code == STATUS_OK and result.reached_t_end and result.final_time == 70.e-6
    recorder.flush()
    samples = result.node_history
    records = result.energy_history.records
    assert len(frames) == len(samples) == len(records) == result.cycles + 1
    assert all(s.node_id == 193 and s.time == e.time for s, e in zip(samples, records, strict=True))
    time = np.array([s.time for s in samples])
    assert np.all(np.diff(time) > 0.)
    displacement = np.array([s.displacement[2] for s in samples])
    fields = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}
    _check_transfer(fields, displacement)
    internal = np.array([e.internal_energy for e in records])
    mechanical = np.array([e.kinetic_energy + e.hourglass_energy for e in records]) + internal
    work = np.array([s.work[2] for s in samples])
    np.testing.assert_allclose(work, [e.external_work for e in records], rtol=tol, atol=tol)
    balance = mechanical - work - np.array([e.contact_normal_work + e.contact_friction_work for e in records])
    kick = np.array([s.kick_dt for s in samples])
    contact = fields["contact_force"][:, 2]
    return Trace(time, displacement, np.array([s.velocity[2] for s in samples]),
                 np.array([s.reaction[2] for s in samples]), np.array([s.impulse[2] for s in samples]),
                 work, contact, internal, mechanical, balance, np.cumsum(kick * contact), kick)


def _residuals(trace: Trace) -> tuple[float, float]:
    t, z = trace.time, trace.displacement
    dt = np.diff(t)
    # fixvel.F samples the specified velocity at each drift midpoint. The
    # kick spans consecutive velocity midpoints, including a half kick at t=0.
    v = np.interp((t[1:] + t[:-1]) / 2, np.array([0., 10., 23., 43., 56., 66., 70.]) * 1.e-6,
                  [0., -10., -10., 10., 10., 0., 0.])
    kick = .5 * (dt + np.r_[0., dt[:-1]])
    np.testing.assert_allclose(trace.kick[1:], kick, rtol=2.e-5)
    np.testing.assert_allclose(trace.velocity[1:], v, atol=2.e-5 * 10.)
    np.testing.assert_allclose(z[1:], np.cumsum(v * dt), atol=.002 * .00023)
    assert np.interp(REVERSAL, t, z) == pytest.approx(-.00023, rel=.002)
    assert abs(z[-1]) <= .002 * .00023
    assert trace.contact[t < REVERSAL].max() > 0.
    assert trace.contact[t >= REVERSAL].max() > 0.
    assert trace.contact[-1] == 0.
    required = TOOL_MASS * np.diff(np.r_[0., v]) / kick - trace.contact[1:]
    assert _peak(trace.force[1:] - required) <= .002 * _peak(trace.force)
    impulse = TOOL_MASS * trace.velocity - trace.contact_impulse
    assert _peak(trace.impulse - impulse) <= .002 * _peak(trace.impulse)
    work = np.cumsum(required * np.diff(z))
    scale = _peak(trace.work)
    # KE at t-dt/2 lags the actual drive work through t. Compare the
    # maximum O(dt) imbalance during the stroke, including velocity ramps.
    return _peak(trace.work[1:] - work) / scale, _peak(trace.balance) / scale


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_indent_unload(device: str, precision: str) -> None:
    peak_errors = []
    for cfl in (.1, .05):
        trace = _mini(DECKS, cfl, device, precision)
        drift, balance = _residuals(trace)
        peak_errors.append(balance)
        print(device, precision, cfl, "steps", len(trace.time)-1, "peak contact N", _peak(trace.contact),
              "drive N", _peak(trace.force), "impulse N s", trace.impulse[-1], "work J", trace.work[-1],
              "work and energy residuals", drift, balance)
        assert drift <= .05 and balance <= .05
    assert peak_errors[1] < peak_errors[0]
