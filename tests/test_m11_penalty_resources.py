# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Penalty tie energy output, final synchronization and allocation accounting.

OpenCourant engine/source/interfaces/interf/i2for25.F and engine/source/output/th/hist2.F.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from m11_penalty_deck import penalty_deck
from miniexp import EnergyHistory, OutputRequest, Solver, SolverConfig, estimate_model_memory
from miniexp.io.rad import load_rad


@pytest.mark.host
def test_penalty_history_balance() -> None:
    history = EnergyHistory()
    history.append(0, 0., 0., 10., penalty_tied=(0., 0.))
    record = history.append(1, 1., 1., 2., internal_energy=1., external_work=2., penalty_tied=(5., 4.))
    assert record.total_energy == 10.
    assert record.energy_ratio == record.energy_balance_ratio == 1.
    assert record.contact_normal_work == record.contact_friction_work == 0.
    for invalid in [(0., -1.), (-1., 0.), (np.inf, 0.), (0., np.nan)]:
        with pytest.raises(RuntimeError):
            history.append(2, 2., 1., 2., penalty_tied=invalid)


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_penalty_final_sync_and_memory(tmp_path: Path, device: str, precision: str, n: int) -> None:
    path = tmp_path / "xpull_0000.rad"
    path.write_text(penalty_deck(n)[0], encoding="ascii")
    model = load_rad(path)
    dt = 1.e-9
    model.output = OutputRequest(t_end=dt, dt_max=dt)
    solver = Solver(model, SolverConfig(precision=precision, device=device, allow_cpu_fallback=False))
    assert solver.tied is None and solver.effective_mass is solver.mass
    state = solver.penalty_tied
    live = sum(a.capacity for a in vars(state).values() if isinstance(a, wp.array))
    estimate = solver.resource_plan.estimate
    assert live == estimate.contact_bytes
    bare_model = load_rad(path)
    bare_model.ties.clear()
    bare = estimate_model_memory(bare_model, solver.element_blocks, precision)
    assert estimate.total_bytes - bare.total_bytes == live + 2 * 8
    start = solver.v.numpy().copy()
    np.testing.assert_array_equal(start[:8, 2], 0.)
    np.testing.assert_allclose(start[8:, 2], .1)
    result = solver.run()
    assert result.cycles == 1 and result.reached_t_end
    initial, final = result.energy_history.records
    assert initial.tied_elastic == initial.tied_dissipation == 0.
    assert final.tied_elastic > 0. and final.tied_dissipation > 0.
    assert final.tied_elastic == state.energy.numpy()[0]
    assert final.tied_dissipation == state.energy.numpy()[1]
    # The only accepted drift advances the penalty spring exactly once.
    conn = state.mapping
    relative = result.v[conn.secondary] - np.einsum("ij,ijk->ik", conn.weights, result.v[conn.main])
    speed2 = np.sum(relative**2, axis=1)
    tol = 1.e-5 if precision == "float32" else 1.e-10
    assert final.tied_elastic == pytest.approx(.5 * dt**2 * (state.stiffness.numpy() @ speed2), rel=tol, abs=0.)
    assert final.tied_dissipation == pytest.approx(dt * (state.damping.numpy() @ speed2), rel=tol, abs=0.)
    out = result.energy_history.write_csv(tmp_path / "energy.csv")
    with out.open(encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 2
    assert float(rows[-1]["tied_elastic"]) == final.tied_elastic
    assert float(rows[-1]["tied_dissipation"]) == final.tied_dissipation
    assert "effective_kinetic_energy" not in rows[-1]
