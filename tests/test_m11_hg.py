# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hex8 FB mode metrics, conjugate work and stiffness-limited time step.

Mode order follows OpenCourant engine/source/elements/solid/solidez/szhour3.F.
"""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import (
    ElasticMaterial, JohnsonCookMaterial, Model, OutputRequest, Part, SolidProperty, Solver, SolverConfig,
)


_SIGNS = np.array([
    [-1., -1., -1.], [1., -1., -1.], [1., 1., -1.], [-1., 1., -1.],
    [-1., -1., 1.], [1., -1., 1.], [1., 1., 1.], [-1., 1., 1.],
])
_MODES = np.prod(_SIGNS, axis=1, keepdims=True) * np.column_stack((_SIGNS, np.ones(8)))


def _brick(edges: np.ndarray, device: str, precision: str, stiffness: float,
           *, plastic: bool = False, viscous: float = 0., bulk: float = 0.) -> Solver:
    model = Model()
    if plastic:
        model.add_material(JohnsonCookMaterial(
            mat_id=1, name="plastic", rho=1., E=2., nu=0., A=1., B=1., n=1., C=0., eps0_dot=1.,
        ))
    else:
        model.add_material(ElasticMaterial(1, "elastic", 1., E=2., nu=0.))
    model.add_property(SolidProperty(1, hg_stiff=stiffness, hg_visc=viscous, q1_quad=0., q2_lin=bulk))
    model.add_part(Part(1, "brick", 1, 1))
    model.add_nodes(.5 * _SIGNS @ edges)
    model.add_elements("hex8", 1, np.arange(8).reshape(1, 8))
    model.output = OutputRequest(1.)
    return Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("scale", [1.e-3, 1., 1.e3])
def test_skew_brick_modes_and_dt(device: str, precision: str, scale: float) -> None:
    """An affine brick's complementary lengths are its actual edge spans."""
    angle = .71
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    edges = scale * np.array([[2., .25, .125], [0., .5, .125], [0., 0., 1.]]) @ rotation
    # Rotate and permute the material axes. Exercise all four modes together.
    edges = edges[[1, 2, 0]]
    rates = np.array([[1., 2., 3.], [2., 3., -1.], [-1., 1., 2.], [2., -1., 1.]]) @ rotation
    solver = _brick(edges, device, precision, stiffness=96.)  # force the HG bound active
    solver.v.assign((_MODES @ rates / 8.).astype(precision))
    solver.dt_min_buf.fill_(1.e20)
    dt = scale * 1.e-3
    solver._launch_internal_forces(dt, .5)
    assert not solver.status_buf.numpy()[0]
    volume = np.linalg.det(edges)
    lengths = np.r_[np.linalg.norm(edges, axis=1), np.cbrt(volume)]
    k = 96. * lengths / 12.  # G = 1
    expected = k[:, None] * rates * dt
    tol = 1.e-5 if precision == "float32" else 1.e-10
    np.testing.assert_allclose(solver.block_states[0][1].hg_state.numpy().reshape(4, 3),
                               expected, atol=0., rtol=tol)
    work = .5 * dt * np.sum(expected * rates)
    assert solver.energy_buf.numpy()[1] == pytest.approx(work, rel=tol, abs=0.)
    # Orthogonal sign patterns have norm squared 8. Trace bounds all modes.
    acoustic = 2. * np.linalg.norm(np.linalg.inv(edges))**2  # c^2 = 2
    critical = 1. / np.sqrt(acoustic + 8. * k.sum() / (4. * (volume / 8.)))
    assert solver.dt_min_buf.numpy()[0] == pytest.approx(.5 * critical, rel=tol, abs=0.)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_combined_damped_critical_step(device: str, precision: str) -> None:
    """Check the positive root with both pressure and hourglass damping."""
    spans = np.array([1., 1., 1. / 3.])
    solver = _brick(np.diag(spans), device, precision, .15, viscous=.05, bulk=.06)
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(0., .9)
    assert not solver.status_buf.numpy()[0]
    volume = spans.prod()
    mass = volume / 8.
    length = np.cbrt(volume)
    speed = np.sqrt(2.)
    acoustic = speed * np.linalg.norm(1. / spans)
    elastic = 8. * (.15 / 12.) * (spans.sum() + length)
    viscous = 32. * .05 * speed * length**2 / 4.
    # At the central difference stability boundary the amplification
    # polynomial has a root at -1, giving a t² + b t = 1.
    a = acoustic**2 + elastic / (4. * mass)
    b = 2. * .06 * acoustic + viscous / (2. * mass)
    t = solver.dt_min_buf.numpy().item() / .9
    tol = 1.e-5 if precision == "float32" else 1.e-10
    assert t > 0. and a*t*t + b*t == pytest.approx(1., rel=tol)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_bending_work_additive_across_width(device: str, precision: str) -> None:
    """A transverse subdivision leaves u_x = curvature*x*z unchanged."""
    def work(width: float) -> float:
        solver = _brick(np.diag([2., width, .5]), device, precision, stiffness=.15)
        velocity = np.zeros((8, 3), dtype=precision)
        velocity[:, 0] = .25 * _SIGNS[:, 0] * _SIGNS[:, 2]
        solver.v.assign(velocity)
        solver.dt_min_buf.fill_(1.e20)
        solver._launch_internal_forces(.001, .5)
        assert not solver.status_buf.numpy()[0]
        return float(solver.energy_buf.numpy()[1])

    full = work(2.)
    assert full > 0.
    tol = 1.e-5 if precision == "float32" else 1.e-10
    assert work(.5) + work(1.5) == pytest.approx(full, rel=tol, abs=0.)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_plastic_brick_keeps_isotropic_metric(device: str, precision: str) -> None:
    """The plastic law keeps its scalar scale even below yield on a nonsquare section."""
    solver = _brick(np.diag([2., 1., .5]), device, precision, stiffness=96., plastic=True)
    velocity = np.zeros((8, 3), dtype=precision)
    velocity[:, 0] = _MODES[:, 0] / 8.
    solver.v.assign(velocity)
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(.001, .5)
    assert not solver.status_buf.numpy()[0]
    # Unit volume, G = 1, four equal rates, sign vectors of norm sqrt(8).
    k = 96. / 12.
    tol = 1.e-5 if precision == "float32" else 1.e-10
    assert solver.block_states[0][1].hg_state.numpy()[0, 0] == pytest.approx(k * .001, rel=tol)
    critical = 2. * np.sqrt((1. / 8.) / (8. * 4. * k))
    assert solver.dt_min_buf.numpy()[0] == pytest.approx(.5 * critical, rel=tol)
