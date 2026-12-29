# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CGS-3-derived elastic line contact, OpenCourant formulations from
engine/source/interfaces/int24/i24dst3.F and
engine/source/interfaces/int25/i25dst3_3.F.
"""

from __future__ import annotations

import numpy as np
import pytest

from examples.m105a_hertz import (
    DEPTH, HALF_WIDTH, LINE_LOAD, RADIUS, HertzResult, hertz_model, run_hertz,
)


@pytest.mark.host
@pytest.mark.parametrize("resolution", [6, 12])
def test_hertz_geometry_and_loading(resolution: int) -> None:
    """The reference pressure is never prescribed at the interface."""
    model, arc = hertz_model("type25", resolution)
    model.validate()
    x, _, z = model.nodes[arc].T
    np.testing.assert_allclose(x**2 + (z - RADIUS)**2, RADIUS**2, rtol=1.e-14)
    assert np.min(z) == 0.
    for load in model.loads:
        assert np.all(model.nodes[load.node_indices, 2] == DEPTH)
    total = sum(len(load.node_indices) * load.fz for load in model.loads)
    assert total == pytest.approx(-LINE_LOAD * HALF_WIDTH / resolution, rel=1.e-14)


@pytest.fixture(scope="module")
def samples() -> dict[tuple[str, str, str], HertzResult]:
    """Compare completed runs without launching a CPU solve inside a CUDA test."""
    return {}


@pytest.mark.slow
@pytest.mark.parametrize("formulation", ["type24", "type25"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_hertz_line_contact(
    formulation: str, precision: str, device: str,
    samples: dict[tuple[str, str, str], HertzResult],
) -> None:
    # Eight cells per analytic half-width on both devices. The twelve-cell
    # refinement is retained in the figure generator for convergence checks.
    r = run_hertz(formulation, device, precision, resolution=8)
    print(f"{device} {precision} {formulation} {r.cycles} steps, half-width {r.half_width:.7g} m "
          f"({r.width_error:.4%}), peak {r.pressure.max():.7g} Pa ({r.peak_error:.4%}), "
          f"reaction error {r.reaction_error:.4%}, L2 {r.profile_error:.4%}, "
          f"HG/IE max {r.hg_history_max:.4%} (hold {r.hg_fraction:.4%}), "
          f"KE/IE={r.kinetic_ratio:.5%}, p/h={r.penetration_ratio:.6g}, balance={r.balance_error:.5%}, "
          f"onset (s) {r.onset.tolist()}")
    assert r.width_error <= .10
    assert r.peak_error <= .15
    assert r.reaction_error <= .02
    assert r.profile_error <= .12
    assert 0. <= r.hg_fraction <= r.hg_history_max <= .05
    assert r.kinetic_ratio <= .05
    assert 0. < r.penetration_ratio <= .02
    assert r.balance_error <= .01
    assert np.all(np.isfinite(r.onset)) and np.all(np.diff(r.onset, axis=1) > 0.)
    for (kind, prec, target), other in samples.items():
        if kind != formulation or (prec != precision and target != device):
            continue
        tolerance = .002 if prec == precision else .01
        assert np.linalg.norm(r.pressure - other.pressure) <= tolerance * np.linalg.norm(other.pressure)
        assert r.half_width == pytest.approx(other.half_width, rel=tolerance)
    samples[formulation, precision, device] = r
