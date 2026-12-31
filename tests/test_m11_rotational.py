# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shell tie transfer, scalar inertia and drift against independent mechanics."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

from miniexp.model import ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, ShellProperty, TiedContact
from miniexp.solver import Solver, SolverConfig


def _shells(gap: float) -> Model:
    m = Model()
    m.add_material(ElasticMaterial(1, "solid", 8., E=100., nu=.25))
    m.add_property(ShellProperty(1, "shell", thickness=.1, n_ipts=5, ishell=1))
    for part, x, width, z in [(1, 0., 1., 0.), (2, 1., .5, gap)]:
        m.add_part(Part(part, "plate", 1, 1))
        ids = m.add_nodes([(x + i, .5 + width * j, z) for i, j in
                           [(0, -.5), (1, -.5), (1, .5), (0, .5)]])
        m.add_elements("shell4", part, [ids])
    m.add_tie(TiedContact([4, 7], ContactSurfaceSpec(segments=[[0, 1, 2, 3]]), dsearch=.2))
    m.output = OutputRequest(t_end=.0001, dt_max=.0001)
    return m


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("gap", [0., .125])
def test_shell_inertia_force_and_reaction(device: str, precision: str, gap: float) -> None:
    m = _shells(gap)
    m.add_bc([1, 2], True, True, True, True, True, True)
    m.add_load([4], fx=8., fy=-4., fz=1.)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    tied = solver.tied
    tol = 1.e-5 if precision == "float32" else 1.e-10
    inertia = solver.rot_mass.numpy().copy()
    expected = inertia.copy()
    expected[[1, 2]] += inertia[[4, 7]] + gap**2 * solver.mass.numpy()[[4, 7]]
    expected[[4, 7]] = 0.
    np.testing.assert_allclose(solver.effective_rot_mass.numpy(), expected, rtol=tol, atol=0.)
    moment = np.zeros((8, 3), dtype=solver.prec.np_float)
    moment[4] = [1., 3., 7.]
    solver.moment.assign(moment)
    tied.transfer(solver.f, solver.status_buf, solver.moment)
    np.testing.assert_allclose(solver.moment.numpy()[[1, 2]], np.outer([.75, .25], moment[4]), atol=tol)
    result = solver.run()
    np.testing.assert_array_equal(result.x, result.x0)
    np.testing.assert_array_equal(result.omega, 0.)
    np.testing.assert_array_equal(solver.rot_mass.numpy(), inertia)
    np.testing.assert_allclose(solver.moment.numpy()[[1, 2]], np.outer([.75, .25], [4.*gap, 8.*gap, 0.]), atol=tol)
    np.testing.assert_allclose(solver.f.numpy()[[1, 2]], np.outer([.75, .25], [8., -4., 1.]), atol=tol)
    assert sum(a.capacity for a in vars(tied).values() if isinstance(a, wp.array)) == solver.resource_plan.estimate.contact_bytes


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_shell_cross_term_and_courant_bound(device: str, precision: str) -> None:
    """Scalar offset inertia omits m v dot (omega x r). Measure that term."""
    tol = 1.e-5 if precision == "float32" else 1.e-10
    steps = []
    for gap in (0., .125):
        m = _shells(gap)
        m.add_inivel([0, 1, 2, 3], vx=1., wy=2.)
        m.add_inivel([4, 5, 6, 7], vx=1.+2.*gap, wy=2.)
        m.output = OutputRequest(t_end=1., cfl=.1, max_cycles=1)
        solver = Solver(m, SolverConfig(device=device, precision=precision))
        v0 = solver.v.numpy().astype(float)
        omega0 = solver.omega.numpy().astype(float)
        mass = solver.effective_mass.numpy()
        inertia = solver.effective_rot_mass.numpy()
        np.testing.assert_allclose(solver.compute_effective_linear_momentum(), mass @ v0, atol=tol)
        np.testing.assert_allclose(solver.compute_linear_momentum(), solver.mass.numpy() @ v0, atol=tol)
        expected = .5 * (mass @ np.sum(v0**2, axis=1) + inertia @ np.sum(omega0**2, axis=1))
        orbital = np.cross(m.nodes, mass[:, None]*v0).sum(axis=0)
        result = solver.run()
        first, last = result.energy_history.records
        assert result.cycles == 1 and result.terminated_by_max_cycles
        assert first.effective_kinetic_energy == pytest.approx(expected, rel=tol)
        np.testing.assert_allclose(first.effective_angular_momentum, orbital + inertia @ omega0, atol=tol)
        cross = result.mass[[4, 7]].sum() * 2. * gap
        assert first.lumping_energy_gap == pytest.approx(-cross, abs=tol)
        assert last.effective_kinetic_energy == pytest.approx(solver.compute_effective_kinetic_energy(), rel=tol)
        steps.append(result.final_time)
    assert steps[1] == pytest.approx(steps[0]/math.sqrt(2.), rel=tol)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_offset_chord_acceleration_and_work(device: str, precision: str) -> None:
    """I2ROT3's HALF in the chord expansion and continuous centripetal acceleration."""
    gap = .125
    errors = []
    tol = 1.e-5 if precision == "float32" else 1.e-10
    for dt in (.05, .025, .0125):
        solver = Solver(_shells(gap), SolverConfig(device=device, precision=precision))
        force = np.zeros((8, 3), dtype=solver.prec.np_float)
        force[4] = [2., 0., 4.]
        solver.f.assign(force)
        tied = solver.tied
        tied.transfer(solver.f, solver.status_buf, solver.moment)
        w = np.zeros_like(force)
        w[:4, 1] = 2.
        solver.omega.assign(w)
        tied.restore(solver.x, solver.v, solver.a, dt, solver.status_buf, solver.omega, solver.alpha)
        assert solver.status_buf.numpy()[0] == 0
        a = solver.a.numpy()[4].astype(float)
        v = solver.v.numpy()[4].astype(float)
        r = np.array([math.sin(2.*dt), 0., math.cos(2.*dt)]) * gap
        chord = (r - [0., 0., gap]) / dt
        np.testing.assert_allclose(tied.arm.numpy()[0], r, atol=tol)
        np.testing.assert_allclose(a, [0., 0., -4.*gap], atol=tol)
        np.testing.assert_allclose(v, chord, atol=tol)
        power = np.dot(force[4], np.array([2.*gap, 0., 0.]) - v)
        assert tied.work.numpy()[0] == pytest.approx(dt * power, abs=tol)
        momentum_gap = solver.compute_linear_momentum() - solver.compute_effective_linear_momentum()
        np.testing.assert_allclose(momentum_gap, solver.mass.numpy()[[4, 7]].sum() * chord, atol=tol)
        tangent = np.array([2.*gap, 0., 0.])
        errors.append((np.linalg.norm(v - tangent - dt*a/2), np.linalg.norm(v - tangent - dt*a)))
    half, full = np.asarray(errors).T
    np.testing.assert_allclose(half[:-1]/half[1:], 4., rtol=.01)
    np.testing.assert_allclose(full[:-1]/full[1:], 2., rtol=.01)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_shell_offset_first_kick_and_drift(device: str, precision: str) -> None:
    """Apply a transverse lever force and recover the actual displacement work."""
    m = _shells(.125)
    m.add_load([4], fx=8.)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    result = solver.run()
    tol = 1.e-5 if precision == "float32" else 1.e-10
    dt = result.final_time
    expected = np.array([.75, .25]) / solver.effective_rot_mass.numpy()[[1, 2]]
    np.testing.assert_allclose(solver.alpha.numpy()[[1, 2], 1], expected, rtol=tol)
    np.testing.assert_allclose(result.omega[[1, 2], 1], .5 * dt * expected, rtol=tol)
    assert result.omega[4, 1] == pytest.approx(.5 * dt * (expected @ [.75, .25]), rel=tol)
    assert result.energy_history.records[-1].external_work == pytest.approx(8.*dt*result.v[4, 0], rel=tol)
    if precision == "float64":
        assert result.x[4, 0] - 1. == pytest.approx(dt * result.v[4, 0], abs=3.e-16)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("shift", [2.**22, -2.**22])
def test_offset_rotation_requires_local_precision(device: str, precision: str, shift: float) -> None:
    from test_m11_shell_mapping import _patch

    m = _patch(.125)
    m._nodes[0][:] += [shift, 0., 0.]
    cfg = SolverConfig(device=device, precision=precision)
    with pytest.raises(ValueError, match="offset rotation"):
        Solver(m, cfg)

    # Translate after setup. The main face keeps all its edges and the initial
    # normal arm is representable, but rotation introduces a 0.075 m x term.
    solver = Solver(_patch(.125), cfg)
    solver.x.assign(m.nodes.astype(solver.prec.np_float))
    solver.omega.fill_([0., math.atan2(.6, .8), 0.])
    solver.tied.restore(solver.x, solver.v, solver.a, 1., solver.status_buf, solver.omega, solver.alpha)
    with pytest.raises(RuntimeError, match="tied"):
        solver._check_status_or_raise(1, 1.)

    # The guard is relative to a finite lever arm only.
    zero = _patch(0.)
    zero._nodes[0][:] += [shift, 0., 0.]
    solver = Solver(zero, cfg)
    np.testing.assert_array_equal(solver.x.numpy(), zero.nodes)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("corner", [(1.5, -.5), (1.4, -.6)])
def test_secondary_corner_after_projection(device: str, precision: str, corner: tuple[float, float]) -> None:
    from test_m11_shell_mapping import _patch

    solver = Solver(_patch(.125), SolverConfig(device=device, precision=precision))
    x = solver.x.numpy().copy()
    x[6, :2] = corner
    # Stale dependent coordinates must not be read before restoration.
    x[7] = [0., -.7, .125]
    solver.x.assign(x)
    solver.tied.restore(solver.x, solver.v, solver.a, 0., solver.status_buf, solver.omega, solver.alpha)
    with pytest.raises(RuntimeError, match="tied"):
        solver._check_status_or_raise(1, 0.)


def test_secondary_corner_collapses_during_single_precision_packing(device: str) -> None:
    from test_m11_shell_mapping import _patch

    m = _patch(.125)
    m._nodes[0][6, :2] = (1.5 + 1.e-8, -.5)
    m.validate()
    with pytest.raises(ValueError, match="corner"):
        Solver(m, SolverConfig(device=device, precision="float32"))


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("gap", [0., .125])
def test_secondary_whole_reversal_without_spin(device: str, precision: str, gap: float) -> None:
    """Reversing the free edge flips every corner and both diagonals together."""
    from test_m11_shell_mapping import _patch

    solver = Solver(_patch(gap), SolverConfig(device=device, precision=precision))
    x = solver.x.numpy().copy()
    x[[5, 6], 0] = .5
    face = x[4:8]
    normal = np.cross(face[2] - face[0], face[3] - face[1])
    corners = np.cross(np.roll(face, -1, axis=0) - face, np.roll(face, 1, axis=0) - face)
    np.testing.assert_array_equal(normal, [0., 0., -1.])
    np.testing.assert_array_equal(corners @ normal, .5)
    solver.x.assign(x)
    solver.tied.restore(solver.x, solver.v, solver.a, .01, solver.status_buf, solver.omega, solver.alpha)
    with pytest.raises(RuntimeError, match="tied"):
        solver._check_status_or_raise(1, .01)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("gap", [0., .125])
def test_secondary_half_turn_with_spin(device: str, precision: str, gap: float) -> None:
    """A legitimate half-turn reverses the material normal with the geometry."""
    from test_m11_shell_mapping import _patch

    solver = Solver(_patch(gap), SolverConfig(device=device, precision=precision))
    x = solver.x.numpy().copy()
    x[:, [0, 2]] *= -1.
    solver.x.assign(x)
    solver.omega.fill_([0., math.pi, 0.])
    solver.tied.restore(solver.x, solver.v, solver.a, 1., solver.status_buf, solver.omega, solver.alpha)
    assert solver.status_buf.numpy()[0] == 0
    np.testing.assert_allclose(solver.x.numpy(), x, rtol=0., atol=1.e-5 if precision == "float32" else 1.e-10)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_secondary_director_uses_restored_center_spin(device: str, precision: str) -> None:
    """The free edge and the tied edge both contribute to the cell spin."""
    from test_m11_shell_mapping import _patch

    solver = Solver(_patch(0.), SolverConfig(device=device, precision=precision))
    cells = solver.tied.mapping.shell_cells
    rates = np.zeros((8, 3), dtype=solver.prec.np_float)
    rates[:4, 1] = .5
    rates[[5, 6], 1] = 1.5
    rates[[4, 7], 1] = -4.  # stale before the tied projection
    solver.omega.assign(rates)
    for step in (1, 2):
        solver.tied.restore(solver.x, solver.v, solver.a, .25, solver.status_buf, solver.omega, solver.alpha)
        assert solver.status_buf.numpy()[0] == 0
        theta = np.where(np.any(cells == 5, axis=1), 1., .5) * (.25 * step)
        expected = np.column_stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)])
        np.testing.assert_allclose(solver.tied.shell_directors.numpy(), expected, rtol=0., atol=1.e-10)
