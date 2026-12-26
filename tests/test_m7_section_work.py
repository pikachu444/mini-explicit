# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""An accepted last increment contributes work even when all fibers fail."""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import JohnsonCookMaterial, PlasticStrainFailure, Solver, SolverConfig
from miniexp.model import CompositeFailure
from test_m6_shell4 import _build_plate_mesh
from test_m65_advanced_shells import _evaluate, _model
from test_m7_composite import DT, SQUARE, _material, _plate


def _check_last_increment(control: Solver, failing: Solver, x: np.ndarray, v: np.ndarray) -> float:
    """Compare only the last increment, excluding any earlier viscous work."""
    block = failing.block_states[0][1]
    if block.hg_state.shape[1]:
        block.hg_state.fill_(1.)
    before = control.energy_buf.numpy()[0]
    _evaluate(control, x, v, 0*x, DT)
    accepted = control.energy_buf.numpy()[0] - before
    assert accepted > 0 and control.block_states[0][1].active.numpy().all()

    initial = failing.energy_buf.numpy().copy()
    f, m = _evaluate(failing, x, v, 0*x, DT)
    assert not block.active.numpy().any() and not block.stress.numpy().any()
    assert not block.hg_state.numpy().any() and not f.any() and not m.any()
    final = failing.energy_buf.numpy().copy()
    assert final[0] - initial[0] == pytest.approx(accepted, rel=2e-12)
    assert final[1] == initial[1]
    # Subsequent force evaluations must not book the increment a second time.
    _evaluate(failing, x, v, 0*x, DT)
    np.testing.assert_array_equal(failing.energy_buf.numpy(), final)
    return accepted


@pytest.mark.parametrize("prec", ["float64", "float32"])
@pytest.mark.parametrize("kind, ish3n", [("bt", 2), ("qeph", 2), ("tri3", 1), ("tri3", 2)])
def test_isotropic_full_deletion_work(device: str, prec: str, kind: str, ish3n: int) -> None:
    x, q, _, _ = _build_plate_mesh(.12, .10, 1, 1)

    def plate(limit: float) -> Solver:
        mat = JohnsonCookMaterial(1, "Al", 2700., E=70e9, nu=.3, A=150e6, B=100e6, n=.3)
        model = _model(kind, x, q, material=mat, ish3n=ish3n)
        model.add_failure(PlasticStrainFailure(fail_id=1, mat_id=1, eps_p_max=limit))
        return Solver(model, SolverConfig(device=device, precision=prec))

    _check_last_increment(plate(.1), plate(.0001), x, x * [.005 / DT, 0., 0.])


@pytest.mark.parametrize("prec", ["float64", "float32"])
@pytest.mark.parametrize("tri", [0, 1, 2], ids=["BT", "Ish3n1", "Ish3n2"])
def test_law25_full_deletion_work(device: str, prec: str, tri: int) -> None:
    # Match the constitutive history with a dry control. Dm on the failing
    # patch gives nonzero viscous history that must be released without work.
    def plate(limit: float, dm: float) -> Solver:
        mat = _material(nu12=0., sig_1yc=1200e6, sig_2yc=200e6,
                        failure=CompositeFailure(1, 1, wp_max=limit))
        return _plate(device, prec, mat, tri=tri, dm=dm)

    control, failing = plate(1e9, 0.), plate(1e3, .05)
    # Preserve the previous end geometry so the triangle's convected axes
    # see pure shear. _evaluate expects midpoint positions, not initial ones.
    def shear_step(old: np.ndarray, gamma: float) -> tuple[np.ndarray, np.ndarray]:
        inc = np.array([[0., gamma/2, 0.], [gamma/2, 0., 0.], [0., 0., 0.]])
        mid = old @ np.linalg.inv(np.eye(3) - .5*inc)
        return mid, mid @ inc / DT

    x, v = shear_step(SQUARE[:3] if tri else SQUARE, .0198)
    for sol in (control, failing):
        _evaluate(sol, x, v, 0*x, DT)
    block = failing.block_states[0][1]
    assert block.viscous.numpy().any() and block.active.numpy().all()
    x, v = shear_step(x + .5*DT*v, .0004)
    accepted = _check_last_increment(control, failing, x, v)
    # The perfect-plastic correction holds tau at 99 MPa over this step.
    # 99 MPa * .0004 * .008 m * 1 m² = 316.8 J, half for a triangle.
    assert accepted == pytest.approx(158.4 if tri else 316.8, rel=3e-6)
    assert not block.viscous.numpy().any()
