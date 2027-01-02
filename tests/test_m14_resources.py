# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Distributed loading shares one device resultant and one work path."""

import numpy as np
import pytest

from miniexp import Model, OutputRequest, Solver, SolverConfig, STATUS_LOAD_NUMERICS, estimate_model_memory


def _patch() -> Model:
    model = Model()
    for x, y in ((0., 0.), (1., 0.), (1., 1.), (0., 1.)):
        model.add_node(x, y, 0.)
    model.add_point_mass(range(4), 1.)
    model.output = OutputRequest(t_end=1., dt_max=1.)
    return model


@pytest.mark.host
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_distributed_memory(precision: str) -> None:
    model = _patch()
    model.add_curve(1, [0., 1.], [1., 2.])
    model.add_gravity(range(4), az=-1., curve_id=1)
    model.add_pressure([[0, 1, 2, 3]], 4., curve_id=1, time_scale=2.)
    est = estimate_model_memory(model, [], precision)
    assert est.load_bytes == 4 * 24 + 4 * 4 + 16
    assert est.host_curve_bytes == 2 * 2 * 16
    assert est.host_load_scratch_bytes >= 4 * 3 * 8
    model.add_load([2], fy=1., curve_id=1)
    mixed = estimate_model_memory(model, [], precision)
    assert mixed.load_bytes == est.load_bytes + 4 + 3 * np.dtype(precision).itemsize
    assert mixed.host_curve_bytes == est.host_curve_bytes + 2 * 16


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_shared_load_resultant(device: str, precision: str) -> None:
    model = _patch()
    model.add_gravity(range(4), az=-1.)
    model.add_pressure([[0, 1, 2, 3]], 4.)
    model.add_load([2], fy=1.)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    arrays = [solver._external_force, solver._gravity[0].nodes, solver._pressure[0].faces,
              solver._loads[0].nodes, solver._loads[0].forces]
    assert all(str(a.device) == device for a in arrays)
    assert solver.resource_plan.estimate.load_bytes == sum(a.numpy().nbytes for a in arrays)
    result = solver.run()
    expected = np.zeros((4, 3))
    expected[2, 1] = .5
    np.testing.assert_array_equal(result.v, expected)
    assert result.energy_history.records[-1].external_work == .5


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_collapsed_face_aborts_before_kick(device: str, precision: str) -> None:
    model = _patch()
    model.add_pressure([[0, 1, 2, 3]], 1.)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    x = solver.x.numpy().copy()
    x[1] = x[0]  # Nonzero diagonal cross with a collapsed corner.
    solver.x.assign(x)
    with pytest.raises(RuntimeError, match="pressure face"):
        solver.run()
    assert solver.last_status_code == STATUS_LOAD_NUMERICS
    np.testing.assert_array_equal(solver.v.numpy(), 0.)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_collapse_on_last_pressure_drift(device: str, precision: str) -> None:
    model = _patch()
    model.add_pressure([[0, 1, 2, 3]], 4.)
    model.add_inivel([1, 2], vx=-1.)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    with pytest.raises(RuntimeError, match="pressure face"):
        solver.run()
    assert solver.last_status_code == STATUS_LOAD_NUMERICS
    np.testing.assert_array_equal(solver._external_force.numpy()[:, 2], 1.)
    np.testing.assert_array_equal(solver.x.numpy()[:, 0], 0.)


@pytest.mark.parametrize("gravity", [True, False])
def test_distributed_load_clock_cannot_restart(device: str, gravity: bool) -> None:
    model = _patch()
    if gravity:
        model.add_gravity(range(4), az=1.)
    else:
        model.add_pressure([[0, 1, 2, 3]], 4.)
    solver = Solver(model, SolverConfig(device=device, allow_cpu_fallback=False))
    result = solver.run()
    assert result.energy_history.records[-1].external_work == 2.
    with pytest.raises(RuntimeError, match="new Solver"):
        solver.run()


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("moving", [False, True])
def test_pressure_preserves_small_face_at_large_offset(device: str, precision: str, moving: bool) -> None:
    h = 1. / 1024
    offset = 8200. - h * .25 if moving else 8192.
    points = np.array([[0., 0., 0.], [20.45, 19.55, 0.], [10.55, 10.45, 0.]]) * h
    points += [offset, offset, 0.]
    expected = .5 * np.cross(points[1] - points[0], points[2] - points[0])[2]
    tol = 2e-5 if precision == "float32" else 1e-11
    for steps in (1, 2):
        model = Model()
        model.add_nodes(points)
        model.add_point_mass(range(3), 1.)
        model.add_pressure([[0, 1, 2, 2]], 1.)
        if moving:
            model.add_inivel(range(3), vx=.25, vy=.25)
        model.output = OutputRequest(t_end=steps * h, dt_max=h)
        solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
        result = solver.run()
        assert result.status_code == 0 and result.cycles == steps
        # The three masses see equal acceleration. Neither a large offset nor
        # rigid translation can change the oriented area at either kick.
        force = solver._external_force.numpy()[:, 2].sum()
        print(f"{precision} moving={moving} kick={steps} Fz={force:.12g}")
        assert force > 0.
        assert force == pytest.approx(expected, rel=tol, abs=0.)


@pytest.mark.host
def test_sparse_pressure_validation_fits_host_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _patch()
    model.add_nodes(np.zeros((100_000, 3)))
    model.add_pressure([[0, 1, 2, 3]], 4.)
    estimate = estimate_model_memory(model, [])
    assert 8 * model.num_nodes + 4 * 3 * 8 <= estimate.host_load_bytes < 24 * model.num_nodes

    def full_snapshot(_model: Model) -> np.ndarray:
        pytest.fail("A single pressure face must not materialize the full mesh")

    monkeypatch.setattr(Model, "nodes", property(full_snapshot))
    model.validate()
