# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent SI checks of prescribed motion on staggered clocks.

OpenCourant engine/source/constraints/general/impvel/fixvel.F:193-197,364-376.
The actuator acts on the model. Its impulse uses the kick interval, whereas
mini-explicit's work uses the full drift, so KE and work can differ by O(dt).
"""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import STATUS_OK, Model, OutputRequest, Part, Solver, SolverConfig, SpringProperty


@pytest.fixture(params=["float32", "float64"])
def config(device: str, request: pytest.FixtureRequest) -> SolverConfig:
    return SolverConfig(device=device, precision=request.param, energy_log_every=1, allow_cpu_fallback=False)


@pytest.mark.parametrize("kind", ["velocity", "displacement"])
def test_loaded_mass_kink_and_unload(config: SolverConfig, kind: str) -> None:
    """Prescribe the same motion at drift endpoints, including the clipped last step."""
    t = np.array([0., .125, .375, .625, .875, 1.])
    dt = np.diff(t)
    kick = (dt + np.r_[0., dt[:-1]]) / 2
    # Integrate the piecewise linear velocity by hand at each midpoint.
    v = np.array([.125, .5, .5, 0., -.5])
    u = np.cumsum(v * dt)
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 2.)
    model.add_load([0], fy=.75)
    if kind == "velocity":
        model.add_curve(1, [0., .375, .875, 1.], [0., .75, -.25, -.75])
    else:
        model.add_curve(1, t, np.r_[0., u])
    model.add_motion([0], 1, 1, kind=kind)
    model.add_node_history([0], ("displacement_y", "velocity_y", "reaction_y"))
    model.output = OutputRequest(t_end=1., dt_init=.125, dt_max=.25)
    result = Solver(model, config).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    reaction = 2 * np.diff(np.r_[0., v]) / kick - .75
    impulse = 2 * v - .75 * np.cumsum(kick)
    work = np.cumsum(reaction * v * dt)
    observed = [(s.time, s.dt, s.kick_dt, s.displacement[1], s.velocity[1],
                 s.reaction[1], s.impulse[1], s.work[1]) for s in result.node_history]
    expected = np.column_stack((t[1:], dt, kick, u, v, reaction, impulse, work))
    tol = 2e-5 if config.precision == "float32" else 1e-11
    np.testing.assert_allclose(observed, np.vstack((np.zeros(8), expected)), rtol=0, atol=tol)
    np.testing.assert_allclose([e.external_work for e in result.energy_history.records],
                               np.r_[0., work + .75 * u], rtol=0, atol=tol)
    np.testing.assert_allclose([result.x[0, 1], result.v[0, 1]], [u[-1], v[-1]], rtol=0, atol=tol)


def test_two_driven_axes_preserve_free_axis(config: SolverConfig) -> None:
    """One velocity kink lies inside a drift. Sample it at the midpoint."""
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_inivel([0], vx=-1., vy=.5)
    model.add_curve(1, [0., .125, .25, .5], [0., 1., 1., 0.])
    model.add_curve(2, [0., .5, 1.], [0., .5, .25])
    model.add_motion([0], 0, 1, kind="velocity")
    model.add_motion([0], 2, 2, kind="displacement", time_scale=.5, scale=-.5)
    model.add_node_history([0], ("reaction_x", "reaction_z"))
    model.output = OutputRequest(t_end=.5, dt_max=.25)
    result = Solver(model, config).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    _, first, last = result.node_history
    # All target values, kick intervals and the mass are exactly representable.
    assert first.reaction == (16., 0., -8.)
    assert last.reaction == (-2., 0., 6.)
    assert last.impulse == (1.5, 0., .5)
    assert last.work == (3.75, 0., 2.75)
    np.testing.assert_array_equal(result.x[0], [.375, .25, -.125])
    np.testing.assert_array_equal(result.v[0], [.5, .5, .5])
    assert result.energy_history.records[-1].external_work == 6.5


def _reversal_errors(config: SolverConfig, h: float) -> np.ndarray:
    """v=t−3(t−1/3)₊. Neither the kink nor the endpoint is on the step grid."""
    end = 5 / 6
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_curve(1, [0., 1 / 3, 1.], [0., 1 / 3, -1.])
    model.add_motion([0], 0, 1, kind="velocity")
    model.add_node_history([0], ("displacement_x", "velocity_x", "reaction_x"))
    model.output = OutputRequest(t_end=end, dt_max=h)
    result = Solver(model, config).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    samples = result.node_history[1:]
    assert 0 < samples[-1].dt < h
    t = np.r_[np.arange(0., end, h), end]
    mid = (t[1:] + t[:-1]) / 2
    v = mid - 3 * np.maximum(mid - 1 / 3, 0.)
    reaction = np.diff(np.r_[0., v]) / np.diff(np.r_[0., mid])
    dx = v * np.diff(t)
    exact_steps = np.column_stack((np.cumsum(dx), v, reaction, v, np.cumsum(reaction * dx)))
    actual = np.array([(s.displacement[0], s.velocity[0], s.reaction[0], s.impulse[0], s.work[0])
                       for s in samples])
    tol = 2e-5 if config.precision == "float32" else 1e-11
    np.testing.assert_allclose(actual, exact_steps, rtol=0, atol=tol)
    # Continuum U=t²/2−3(t−1/3)₊²/2, J=v, W=v²/2 at T, not the last midpoint.
    return np.abs(actual[-1, [0, 3, 4]] - [-1 / 36, -2 / 3, 2 / 9])


def test_off_grid_reversal_converges(config: SolverConfig) -> None:
    errors = np.array([_reversal_errors(config, 1 / n) for n in (16, 32, 64)])
    print(f"M12 {config.device}/{config.precision} reversal U, J, W errors:\n{errors}")
    assert np.all(errors[-1] < errors[0]), errors
    assert np.all(errors[-1] <= [1e-4, .006, .01]), errors


def _chain_errors(config: SolverConfig, steps: int) -> np.ndarray:
    """Two 1 m springs of mass 2 kg imply lumped masses (1, 2, 1) kg."""
    model = Model()
    model.add_nodes([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], node_ids=[11, 22, 33])
    model.add_property(SpringProperty(1, mass=2., k=8.))
    model.add_part(Part(1, "spring", None, 1))
    model.add_elements("spring", 1, [[0, 1], [1, 2]])
    model.add_bc([0], fix_x=True)
    model.add_curve(1, [0., 1.], [0., .125])
    model.add_motion([2], 0, 1, kind="velocity")
    model.add_node_history([0, 2], ("reaction_x",))
    model.output = OutputRequest(t_end=1., dt_max=1 / steps)
    result = Solver(model, config).run()
    assert result.status_code == STATUS_OK and result.reached_t_end and result.cycles == steps

    # 2 u'' + 16 u = 8 U, U=t²/16. Reactions belong to the start of each drift.
    t = np.linspace(0., 1., steps + 1)
    tip = t**2 / 16
    middle = tip / 2 - (1 - np.cos(np.sqrt(8) * t)) / 128
    support = -8 * middle[:-1]
    actuator = .125 + 8 * (tip[:-1] - middle[:-1])
    reactions = []
    impulse = 0.
    for node_id in (11, 33):
        samples = [s for s in result.node_history if s.node_id == node_id]
        np.testing.assert_array_equal([s.time for s in samples], t)
        reactions.append([s.reaction[0] for s in samples[1:]])
        impulse += samples[-1].impulse[0]
    tol = 2e-5 if config.precision == "float32" else 1e-11
    assert impulse == pytest.approx(result.mass @ result.v[:, 0], abs=tol)

    energy = result.energy_history.records[-1]
    # Last stress/energy update includes the final drift, without a second kick.
    potential = 4 * np.sum((np.diff(result.x[:, 0]) - 1)**2)
    assert energy.internal_energy == pytest.approx(potential, abs=tol)
    total = energy.kinetic_energy + energy.internal_energy
    return np.array([
        abs((result.x[1, 0] - 1) / middle[-1] - 1),
        np.max(np.abs(reactions - np.array([support, actuator]))) / actuator.max(),
        abs(energy.external_work / total - 1),
    ])


def test_accelerated_spring_chain_converges(config: SolverConfig) -> None:
    """Refine time only. Spatial discretization is identical to the analytic oscillator."""
    errors = np.array([_chain_errors(config, steps) for steps in (16, 32, 64)])
    print(f"M12 {config.device}/{config.precision} displacement, reaction, work errors:\n{errors}")
    assert np.all(np.isfinite(errors))
    assert np.all(errors[-1] < errors[0]), errors
    assert np.all(errors[-1] <= [.002, .002, .03]), errors


@pytest.mark.parametrize("knot, expected", [
    (.5, [2., 2., 2.]),
    (.4, [1.04, 1.36, 1.04]),
])
def test_discontinuous_speed_work_envelope(config: SolverConfig, knot: float, expected: list[float]) -> None:
    """A slope jump conserves impulse but drift work depends on knot alignment."""
    for steps, work in zip((16, 32, 64), expected, strict=True):
        model = Model()
        model.add_node(0., 0., 0.)
        model.add_point_mass([0], 1.)
        model.add_inivel([0], vx=1.)
        model.add_curve(1, [0., knot, 1.], [0., knot, 2 * knot - 1.])
        model.add_motion([0], 0, 1, kind="displacement")
        model.add_node_history([0], ("reaction_x",))
        model.output = OutputRequest(t_end=1., dt_max=1 / steps)
        result = Solver(model, config).run()
        assert result.status_code == STATUS_OK and result.reached_t_end
        last = result.node_history[-1]
        tol = 2e-5 if config.precision == "float32" else 1e-11
        np.testing.assert_allclose([last.impulse[0], last.work[0], last.velocity[0]],
                                   [-2., work, -1.], atol=tol, rtol=0.)
