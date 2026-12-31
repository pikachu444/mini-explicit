# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spotflag 25 checks against OpenCourant engine/source/interfaces/interf/i2for25.F
and engine/source/time_step/dtnoda.F, including finite-slip power conjugacy.
"""

from __future__ import annotations

import numpy as np
import pytest

from miniexp.model import ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, SolidProperty
from miniexp.solver import Solver, SolverConfig


pytestmark = pytest.mark.parametrize("precision", ["float32", "float64"])


def _patch(*, secondary: tuple[int, ...] = (8,), size: float = .5, speed: float = 0.,
           upper_density: float = 8.) -> Model:
    from miniexp.model import TiedContact, TiePenalty

    m = Model()
    m.add_property(SolidProperty(1))
    for pid, z, side, rho in [(1, -1, 1., 8.), (2, 0, size, upper_density)]:
        m.add_material(ElasticMaterial(pid, "elastic", rho, E=100., nu=0.))
        m.add_part(Part(pid, "cell", pid, 1))
        nodes = m.add_nodes([(x * side, y * side, h) for h in (z, z + 1)
                             for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))])
        m.add_elements("hex8", pid, [nodes])
    m.add_tie(TiedContact(secondary, ContactSurfaceSpec(segments=[[4, 5, 6, 7]]), penalty=TiePenalty()))
    if speed:
        m.add_inivel(range(8, 16), vz=speed)
    m.output = OutputRequest(t_end=.01)
    return m


def _k(size: float = .5) -> float:
    # Istf=2 averages K_bulk * (V/4)^(1/3) of the two cells.
    return (100. / 3.) * .5 * (np.cbrt(.25) + np.cbrt(.25 * size**2))


def _tol(precision: str) -> float:
    return 1.e-5 if precision == "float32" else 1.e-10


def _apply(s: Solver, x: np.ndarray, v: np.ndarray, dt: float, *, cap: float = .5,
           cfl: float = .75, valid: bool = True) -> np.ndarray:
    from miniexp import STATUS_TIED_NUMERICS

    s.x.assign(x.astype(s.prec.np_float))
    s.v.assign(v.astype(s.prec.np_float))
    s.f.zero_()
    s.dt_min_buf.fill_(cap)
    s.penalty_tied.apply(s.x, s.v, s.f, dt, cfl, s.dt_min_buf, s.status_buf, s.mass)
    assert s.status_buf.numpy()[0] == (0 if valid else STATUS_TIED_NUMERICS)
    return s.f.numpy().astype(float)


@pytest.mark.parametrize("width", [0., 2.**-20])
def test_penalty_solver_reference_edge(device: str, precision: str, width: float) -> None:
    m = _patch(secondary=(8, 9, 10, 11), speed=.1)
    m._nodes[1][1] = m._nodes[1][0] + [width, 0., 0.]
    config = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    if width == 0.:
        with pytest.raises(ValueError, match="zero-length hex8 edge"):
            Solver(m, config)
    else:
        solver = Solver(m, config)
        x = solver.x.numpy()
        assert x[9, 0] - x[8, 0] == width


def test_corner_initial_damping_and_spring(device: str, precision: str) -> None:
    """Three zero shape weights still contribute reciprocals to harmonic mass."""
    m = _patch()
    s = Solver(m, SolverConfig(device=device, precision=precision))
    assert s.tied is None
    state = s.penalty_tied
    tol = _tol(precision)
    k = _k()
    c = .05 * np.sqrt(2 * k / (1 / .25 + 4 / 1.))
    np.testing.assert_allclose(state.stiffness.numpy(), [k], rtol=1.e-12)
    np.testing.assert_allclose(state.damping.numpy(), [c], rtol=1.e-12)
    np.testing.assert_array_equal(s.effective_mass.numpy(), np.repeat([1., .25], 8))
    x = m.nodes.copy()
    v = np.zeros_like(x)
    slip = np.array([.5, -.25, 1.])
    dt = 1 / 128
    diss = 0.
    gap = np.zeros(3)
    for step, rate in [(0., slip), (dt, slip), (dt, -.5 * slip), (dt, np.zeros(3))]:
        v[8] = rate
        gap += step * rate
        x[8] = x[4] + gap
        diss += c * step * (rate @ rate)
        f = _apply(s, x, v, step)
        expected = k * gap + c * rate
        np.testing.assert_allclose(f[8], -expected, rtol=tol, atol=0.)
        np.testing.assert_allclose(f[4:8].sum(axis=0), expected, rtol=tol, atol=0.)
        np.testing.assert_allclose(state.energy.numpy(), [.5 * k * (gap @ gap), diss], rtol=tol, atol=0.)
        if not step:
            np.testing.assert_array_equal(f[5:8], 0.)


def test_shared_face_stability(device: str, precision: str) -> None:
    """Four ties, equal nodal masses. The lower-left corner must control dt."""
    m = _patch(secondary=(8, 9, 10, 11), upper_density=32.)
    s = Solver(m, SolverConfig(device=device, precision=precision))
    kstab = _k() * (np.sqrt(1 + .05**2) + .05)**2
    expected = np.zeros(16)
    expected[4:8] = kstab * np.array([2.25, .75, .25, .75])
    expected[8:12] = kstab
    x = m.nodes
    for cap in (.5, .03125):
        _apply(s, x, np.zeros_like(x), 0., cap=cap)
        np.testing.assert_allclose(s.penalty_tied.nodal_stiffness.numpy(), expected, rtol=1.e-12)
        # The native nodal bound controls here. The existing rate also includes
        # element damping, hence add inverse steps before inverting again.
        critical = .75 * np.sqrt(2 / (2.25 * kstab))
        assert s.dt_min_buf.numpy()[0] == pytest.approx(1 / (1 / cap + 1 / critical), rel=_tol(precision))


def test_slip_shear_and_rigid_velocity(device: str, precision: str) -> None:
    """A shear gradient sees the slipped point, but a superposed spin does no work."""
    m = _patch(secondary=(10,))
    s = Solver(m, SolverConfig(device=device, precision=precision))
    tol = _tol(precision)
    c = .05 * np.sqrt(2 * _k() / 8)
    x = m.nodes
    delta = .125
    x[10, 0] += delta
    v = np.zeros_like(x)
    v[4:8, 1] = 2. * (x[4:8, 0] - .5)
    # I2LOCEQ's moment correction has a nonzero transpose action at finite slip.
    # Interpolating the four velocities alone would incorrectly yield zero.
    f = _apply(s, x, v, 0.)
    np.testing.assert_allclose(f[10], [0., 2 * c * delta, 0.], atol=c * tol)
    np.testing.assert_allclose(f.sum(axis=0), 0., atol=c * tol)
    np.testing.assert_allclose(np.cross(x, f).sum(axis=0), 0., atol=c * tol)
    x[10, 2] += delta
    spin = np.cross([.25, -1., 2.], x) + [1., .25, -.5]
    f = _apply(s, x, spin, .125)
    np.testing.assert_allclose(f, 0., atol=c * tol)
    np.testing.assert_allclose(s.penalty_tied.energy.numpy(), 0., atol=_k() * tol)


def test_slipped_skew_face_virtual_power(device: str, precision: str) -> None:
    """Arbitrary rates on a sheared, rotated and translated main face."""
    m = _patch(secondary=(10,))
    s = Solver(m, SolverConfig(device=device, precision=precision))
    tol = _tol(precision)
    x = m.nodes
    x[10] += [.125, -.0625, .25]
    x[:, 0] += .5 * x[:, 1]
    x = x[:, [2, 0, 1]] + [1., -2., .5]
    v = np.random.default_rng(11).normal(size=x.shape)
    dt = .03125
    f = _apply(s, x, v, dt)
    elastic, dissipated = s.penalty_tied.energy.numpy()
    assert elastic > 0 and dissipated > 0
    scale = np.linalg.norm(f[10])
    np.testing.assert_allclose(f.sum(axis=0), 0., atol=scale * tol)
    np.testing.assert_allclose(np.cross(x - x[10], f).sum(axis=0), 0., atol=scale * tol)
    # Starting unloaded, the end force works against the entire increment.
    assert -dt * np.sum(f * v) == pytest.approx(2 * elastic + dissipated, rel=tol)


def test_open_spring_quarter_turn(device: str, precision: str) -> None:
    """At a finite radius, chord velocities differ from rigid spin by O(dt)."""
    tol = _tol(precision)
    gap = .125
    target = .5 * _k() * gap**2
    errors = []
    for steps in (8, 16, 32):
        m = _patch(secondary=(10,))
        s = Solver(m, SolverConfig(device=device, precision=precision))
        base = m.nodes
        base[8:, 2] += gap
        _apply(s, base, base - m.nodes, 1.)
        previous = base
        angle = .5 * np.pi / steps
        for i in range(1, steps + 1):
            co, si = np.cos(i * angle), np.sin(i * angle)
            current = base @ np.array([[1., 0., 0.], [0., co, si], [0., -si, co]])
            _apply(s, current, (current - previous) * steps, 1 / steps)
            previous = current
        # Projecting each chord onto the new normal adds gap * (1 - cos(angle)).
        elastic = s.penalty_tied.energy.numpy()[0]
        assert elastic / target == pytest.approx((1 + steps * (1 - np.cos(angle)))**2, rel=tol)
        errors.append(abs(elastic / target - 1.))
    assert errors[2] < .55 * errors[1] < .55**2 * errors[0]


@pytest.mark.parametrize("fault", ["mass", "velocity", "collapsed", "inverted"])
def test_invalid_penalty_state(device: str, precision: str, fault: str) -> None:
    """Invalid inputs on a zero-weight corner cannot be ignored."""
    m = _patch()
    s = Solver(m, SolverConfig(device=device, precision=precision))
    x = m.nodes
    v = np.zeros_like(x)
    if fault == "mass":
        mass = s.mass.numpy().copy()
        mass[6] = 0.
        s.mass.assign(mass)
    elif fault == "velocity":
        v[6, 1] = np.nan
    elif fault == "collapsed":
        x[6] = x[5]
    else:
        x[6] = [.25, .25, 0.]
    _apply(s, x, v, .01, valid=False)


def test_half_step_kick_and_energy_convergence(device: str, precision: str) -> None:
    """First kick is dt/2. At fixed end time, KE(t-dt/2) leaves a first-order residual."""
    tol = _tol(precision)
    k = _k(1.)
    c = .05 * np.sqrt(2 * k / 5)
    end = 1 / 16
    errors = []
    for steps in (16, 32, 64):
        dt = end / steps
        m = _patch(secondary=(8, 9, 10, 11), size=1., speed=1.)
        m.output = OutputRequest(t_end=end, dt_max=dt, dt_history=dt)
        s = Solver(m, SolverConfig(device=device, precision=precision))
        result = s.run()
        assert result.reached_t_end and result.cycles == steps
        records = result.energy_history.records
        assert len(records) == steps + 1
        first = records[1]
        # Four nodal pairs of unit masses, plus four untouched moving upper nodes.
        kick = .5 * c * dt
        rate = 1 - 2 * kick
        assert first.kinetic_energy == pytest.approx(2 * (1 + kick**2 + (1 - kick)**2), rel=tol)
        assert first.tied_elastic == pytest.approx(2 * k * (dt * rate)**2, rel=tol)
        assert first.tied_dissipation == pytest.approx(4 * c * dt * rate**2, rel=tol)
        dissipation = np.array([r.tied_dissipation for r in records])
        assert np.all(np.diff(dissipation) >= 0.)
        np.testing.assert_allclose(s.compute_linear_momentum(), [0., 0., 8.], atol=8 * tol)
        errors.append(max(abs(r.energy_balance_ratio - 1.) for r in records))
    assert 0 < errors[2] < .6 * errors[1] < .6**2 * errors[0]
    assert errors[0] <= .03
