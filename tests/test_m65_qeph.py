# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/elements/shell/coquez/czfintn.F and czproj.F

"""QEPH projection scale and signed physical stiffness."""

import numpy as np
import pytest

from miniexp import (
    ElasticMaterial, JohnsonCookMaterial, Solver, SolverConfig, ZerilliArmstrongMaterial,
)
from miniexp.io.units import resolve_unit_scale
from test_m6_shell4 import _build_plate_mesh
from test_m65_advanced_shells import GMM, PRECISIONS, SI, _evaluate, _model


@PRECISIONS
@pytest.mark.parametrize("side", [1.e-7, 1.e-11])
def test_tiny_square_projection(device, prec, side):
    thickness = 0.05 * side
    expected = (70e9 / (1. - 0.3**2)) * 1.e-6 * thickness * side / 2.
    forces = []
    for units in (SI, GMM):
        scale = resolve_unit_scale(SI, units)
        length = side * scale.length
        x, q, _, _ = _build_plate_mesh(length, length, 1, 1)
        material = ElasticMaterial(1, "Al", 2700.*scale.density, E=70e9*scale.stress, nu=0.3)
        model = _model("qeph", x, q, material=material)
        model.properties[1].thickness = thickness * scale.length
        sol = Solver(model, SolverConfig(device=device, precision=prec))
        v = x * [1.e5*scale.strain_rate, 0., 0.]
        f, m = _evaluate(sol, x, v, 0.*x, 1.e-11*scale.time)
        assert np.isfinite(f).all() and np.isfinite(m).all()
        forces.append(f[0, 0]/scale.force)
    print(f"[QEPH tiny {device}/{prec}] SI, g-mm-ms Fx (N)={forces}")
    np.testing.assert_allclose(forces, expected, atol=0., rtol=3.e-6 if prec == "float32" else 1.e-11)


@PRECISIONS
def test_auxetic_stabilization(device, prec):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    mat = ElasticMaterial(1, "auxetic", 2700., E=1.e9, nu=-0.5)
    model = _model("qeph", x, q, material=mat)
    sol = Solver(model, SolverConfig(device=device, precision=prec))
    v = np.zeros_like(x)
    v[q[0], 0] = [1., -1., 1., -1.]
    f, m = _evaluate(sol, x, v, 0.*x, 1.e-6)
    a11 = mat.E / (1. - mat.nu**2)
    stress = 2.*a11*1.e-6 / 0.1
    tol = 2.e-6 if prec == "float32" else 1.e-11
    np.testing.assert_allclose(sol.block_states[0][1].hg_state.numpy()[0, :2],
                               [stress, -mat.nu*stress], rtol=tol)
    ie, loss = sol.energy_buf.numpy()[:2]
    assert ie == pytest.approx(0.5*(4./3.)*a11*0.01*1.e-12, rel=tol)
    assert np.isfinite(f).all() and np.isfinite(m).all() and np.isfinite(loss) and loss > 0.


@PRECISIONS
def test_qeph_rate_dependent_ideal_plastic_zero_stiffness(device, prec):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    material = JohnsonCookMaterial(
        1, "JC-rate-ideal", 2700., E=70e9, nu=0.3, A=150e6, B=0., C=0.2,
        eps0_dot=1.0, rate_mode="total",
    )
    model = _model("qeph", x, q, material=material, hm=0., hf=0., hr=0.)
    sol = Solver(model, SolverConfig(device=device, precision=prec))
    mode = np.zeros_like(x)
    mode[q[0], 0] = [1., -1., 1., -1.]
    v = x * [500., -500., 0.] + 2. * mode
    _evaluate(sol, x, v, 0. * x, 1.e-5)
    block = sol.block_states[0][1]
    assert np.all(block.state.numpy()[:, 0] > 0.)
    hg_mem = block.hg_state.numpy()[0, [0, 1, 6, 7]]
    atol = 1.e-6 if prec == "float64" else 1.e-1
    np.testing.assert_allclose(hg_mem, 0., atol=atol)


@PRECISIONS
def test_qeph_zerilli_armstrong_unit_invariance(device, prec):
    unit_systems = (SI, ("Mg", "mm", "s"), GMM, ("kg", "mm", "ms"))
    energies = []
    for units in unit_systems:
        scale = resolve_unit_scale(SI, units)
        length = 0.1 * scale.length
        x, q, _, _ = _build_plate_mesh(length, length, 1, 1)
        material = ZerilliArmstrongMaterial(
            1, "ZA", 2700. * scale.density, E=70e9 * scale.stress, nu=0.3,
            C0=100e6 * scale.stress, C1=500e6 * scale.stress,
            C3=0.002, C4=0.0004, C5=0., temp_ref=300.,
            eps0_dot=1.0 * scale.strain_rate,
        )
        model = _model("qeph", x, q, material=material, hm=0., hf=0., hr=0.)
        model.properties[1].thickness = 0.01 * scale.length
        sol = Solver(model, SolverConfig(device=device, precision=prec))
        mode = np.zeros_like(x)
        mode[q[0], 0] = [1., -1., 1., -1.]
        dt = 1.e-5 * scale.time
        amp = 69.4018e-6 * scale.length
        _evaluate(sol, x, (amp / dt) * mode, 0. * x, dt)
        energies.append(float(sol.energy_buf.numpy()[0]) / scale.energy)
    print(f"[QEPH ZA units {device}/{prec}] IE (J)={energies}")
    rtol = 1.e-10 if prec == "float64" else 1.e-4
    np.testing.assert_allclose(energies, energies[0], rtol=rtol, atol=0.)
