# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Safety checks for a driven node with no element or load status pass."""

import numpy as np
import pytest

from miniexp import Model, OutputRequest, Solver, SolverConfig, STATUS_LOAD_NUMERICS


def _drive(speed: float, *, origin: float = 0., mass: float | None = 1.) -> Model:
    model = Model()
    model.add_node(origin, 0., 0.)
    if mass is not None:
        model.add_point_mass([0], mass)
    model.add_curve(1, [0., 1.], [speed, speed])
    model.add_motion([0], 0, 1, kind="velocity")
    model.output = OutputRequest(t_end=1., dt_max=1.)
    return model


@pytest.fixture(params=["float32", "float64"])
def config(device: str, request: pytest.FixtureRequest) -> SolverConfig:
    return SolverConfig(device=device, precision=request.param, allow_cpu_fallback=False)


def test_unattached_motion_fails_at_setup(config: SolverConfig) -> None:
    with pytest.raises(ValueError, match="positive nodal mass"):
        Solver(_drive(1., mass=None), config)


def test_velocity_underflow_cannot_turn_motion_into_a_support(device: str) -> None:
    config = SolverConfig(device=device, precision="float32", allow_cpu_fallback=False)
    with pytest.raises(ValueError, match="Unrepresentable motion"):
        Solver(_drive(1.e-50), config).run()


def test_reversal_keeps_the_target_when_kick_would_cancel(config: SolverConfig) -> None:
    # v_old + k*a rounds to zero in both precisions. The drive must set
    # the prescribed velocity directly, also for the final drift and work.
    model = _drive(1.)
    model.add_inivel([0], vx=-(2.**55))
    result = Solver(model, config).run()
    assert result.v[0, 0] == result.x[0, 0] == 1.
    assert result.energy_history.records[-1].external_work == 2.**56


@pytest.mark.parametrize("end", [
    .001, pytest.param(1., marks=pytest.mark.slow), pytest.param(1.0000002, marks=pytest.mark.slow),
])
def test_uniform_motion_has_no_reaction(config: SolverConfig, end: float) -> None:
    """An exactly representable slope must survive a non-binary or short final step."""
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_inivel([0], vx=1., vy=1.)
    model.add_curve(1, [0., 2.], [0., 2.])
    model.add_curve(2, [0., 2.], [1., 1.])
    model.add_motion([0], 0, 1, kind="displacement")
    model.add_motion([0], 1, 2, kind="velocity")
    model.add_node_history([0], ("reaction_x", "reaction_y"))
    model.output = OutputRequest(t_end=end, dt_max=.001, dt_history=.001)
    result = Solver(model, config).run()
    assert result.reached_t_end and len(result.node_history) == result.cycles + 1
    assert max(abs(row.reaction[0]) for row in result.node_history) == 0.
    for row in result.node_history:
        assert row.velocity[:2] == (1., 1.)
        assert row.displacement[0] == row.displacement[1]
        assert row.impulse[:2] == row.work[:2] == (0., 0.)


def test_displacement_crosses_ramp_hold_and_reversal(config: SolverConfig) -> None:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_curve(1, [0., .25, .5, 1., 2.], [0., 1., 1., .5, .5])
    model.add_motion([0], 0, 1, kind="displacement", time_scale=.5, scale=-.5)
    model.add_node_history([0], ("velocity_x", "displacement_x"))
    model.output = OutputRequest(t_end=1., dt_max=.5, dt_history=.5)
    _, first, last = Solver(model, config).run().node_history
    # Three pieces in one drift, then a full drift on a plateau.
    assert (first.velocity[0], last.velocity[0]) == (-.5, 0.)
    assert first.displacement[0] == last.displacement[0] == -.25


@pytest.mark.slow
def test_fine_loaded_ramp_preserves_acceleration(config: SolverConfig) -> None:
    """A difference of rounded midpoint velocities amplifies errors by 1/k."""
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 2.)
    model.add_load([0], fy=.75)
    model.add_curve(1, [0., .375, .875, 1.], [0., .75, -.25, -.75])
    model.add_motion([0], 1, 1, kind="velocity")
    model.add_node_history([0], ("reaction_y", "velocity_y", "displacement_y"))
    model.output = OutputRequest(t_end=1., dt_init=.0005, dt_max=.001, dt_history=.0005)
    result = Solver(model, config).run()
    rows = result.node_history[1:]
    assert result.reached_t_end and len(rows) == result.cycles == 1001

    # The first and final drifts have half the regular duration.
    t = np.r_[0., (np.arange(1000) + .5) / 1000, 1.]
    dt = np.diff(t)
    mid = t[:-1] + dt / 2
    kick = np.diff(np.r_[0., mid])
    v = np.where(mid <= .375, 2 * mid, np.where(mid <= .875, 1.5 - 2 * mid, 3.25 - 4 * mid))
    reaction = 2 * np.diff(np.r_[0., v]) / kick - .75
    expected = np.column_stack((v, reaction, 2 * v - .75 * mid, np.cumsum(reaction * v * dt)))
    actual = np.array([(s.velocity[1], s.reaction[1], s.impulse[1], s.work[1]) for s in rows])
    tol = 2e-5 if config.precision == "float32" else 1e-11
    np.testing.assert_allclose(actual, expected, rtol=0., atol=tol)
    assert rows[-1].impulse[1] + .75 * mid[-1] == pytest.approx(2 * result.v[0, 1], rel=0., abs=tol)
    assert result.energy_history.records[-1].external_work == pytest.approx(
        expected[-1, 3] + .75 * (v @ dt), rel=0., abs=tol,
    )


def test_first_kick_uses_each_nodes_initial_velocity(config: SolverConfig) -> None:
    model = Model()
    model.add_nodes([[0., 0., 0.], [1., 0., 0.]])
    model.add_point_mass([0, 1], 1.)
    model.add_inivel([0], vx=.1)
    model.add_curve(1, [0., 1.], [.1, .1])
    model.add_motion([0, 1], 0, 1, kind="velocity")
    model.add_node_history([0, 1], ("reaction_x",))
    model.output = OutputRequest(t_end=.002, dt_max=.001, dt_history=.001)
    result = Solver(model, config).run()
    _, _, a, b, c, d = result.node_history
    assert a.reaction[0] == c.reaction[0] == d.reaction[0] == 0.
    assert b.impulse[0] == pytest.approx(.1)


@pytest.mark.parametrize("failure", ["reaction", "work", "coordinate"])
def test_final_motion_status_reaches_host(config: SolverConfig, failure: str) -> None:
    if failure == "reaction":
        model = _drive(2., mass=1.e308)
    elif failure == "work":
        # Finite reaction of 2e300 N, but the drift is 1e10 m.
        model = _drive(1.e10, mass=1.e290)
    elif config.precision == "float32":
        model = _drive(1.e38, origin=3.e38)
    else:
        # A light mass keeps the reaction and work representable.
        model = _drive(1.1e307, origin=1.7e308, mass=1.e-307)
    solver = Solver(model, config)
    with pytest.raises(RuntimeError, match="Nonfinite"):
        solver.run()
    assert solver.last_status_code == STATUS_LOAD_NUMERICS


def test_unexpected_deletion_cannot_leave_a_massless_drive(config: SolverConfig) -> None:
    """Defend against a new deletion path missing the model capability check."""
    solver = Solver(_drive(1.), config)
    solver.status_buf.assign(np.array([0, 0, 1, 0], dtype=np.int32))
    with pytest.raises(RuntimeError, match="deletion.*reaction"):
        solver._check_status_or_raise(1, .1)


def test_launch_uses_packed_motion_count(config: SolverConfig) -> None:
    model = Model()
    model.add_nodes([[0., 0., 0.], [1., 0., 0.]])
    model.add_point_mass([0, 1], 1.)
    model.add_curve(1, [0., 1.], [1., 1.])
    model.add_motion([0, 1], 0, 1, kind="velocity")
    model.output = OutputRequest(t_end=1.)
    solver = Solver(model, config)
    # Shrinking the mutable input must not change the packed device extent.
    model.motions[0].node_indices.resize(1, refcheck=False)
    np.testing.assert_array_equal(solver.run().v[:, 0], [1., 1.])


def test_motion_cannot_reuse_an_advanced_clock(config: SolverConfig) -> None:
    model = _drive(1.)
    model.add_node_history([0], ("velocity_x",))
    solver = Solver(model, config)
    result = solver.run()
    with pytest.raises(RuntimeError, match="new Solver"):
        solver.run()
    assert [row.time for row in result.node_history] == [0., 1.]


def test_motion_cannot_extend_a_validated_clock(config: SolverConfig) -> None:
    model = _drive(1.)
    solver = Solver(model, config)
    model.output.t_end = 2.
    with pytest.raises(ValueError, match="t_end"):
        solver.run()


def test_sub_ulp_drifts_accumulate_at_large_origin(device: str) -> None:
    model = Model()
    model.add_node(1.e5, 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_curve(1, [0., 1.e-6], [0., 1.e-9])
    model.add_motion([0], 0, 1, kind="displacement")
    model.add_node_history([0], ("displacement_x",))
    model.output = OutputRequest(t_end=1.e-6, dt_max=1.e-9)
    result = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False)).run()
    assert result.x[0, 0] == 1.e5 + 1.e-9
    assert result.node_history[-1].displacement[0] == pytest.approx(1.e-9, rel=1.e-11, abs=0.)


def test_first_kick_is_invariant_to_velocity_offset(config: SolverConfig) -> None:
    model = Model()
    model.add_nodes([[0., 0., 0.], [1., 0., 0.]])
    model.add_point_mass([0, 1], 2.)
    model.add_load([0, 1], fy=.75)
    for i, offset in enumerate((.5, .1)):
        model.add_inivel([i], vy=offset)
        model.add_curve(i + 1, [0., .375, .875, 1.], np.array([0., .75, -.25, -.75]) + offset)
        model.add_motion([i], 1, i + 1, kind="velocity")
    model.add_node_history([0, 1], ("reaction_y",))
    model.output = OutputRequest(t_end=.0015, dt_init=.0005, dt_max=.001, dt_history=.0005)
    result = Solver(model, config).run()
    tol = 2e-5 if config.precision == "float32" else 1e-11
    assert len(result.node_history) == 6
    for sample in result.node_history[2:]:
        assert sample.reaction[1] == pytest.approx(3.25, abs=tol)
