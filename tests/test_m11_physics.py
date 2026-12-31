# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M11 nonmatching patch and axial pulse transmission, SI units."""

from __future__ import annotations

from functools import cache

import pytest

from m11_physics import bar, measure

pytestmark = [pytest.mark.slow, pytest.mark.parametrize("precision", ["float64", "float32"])]


@cache
def _run(case: str, element: str, ratio: int, h: float, topology: str,
         device: str, precision: str) -> dict[str, float]:
    # Cache only scalars. A filtered CUDA or float32 run can independently
    # produce the CPU and double precision baselines it needs.
    metrics = measure(bar(case, element, ratio, h, topology), case, device, precision)
    print(case, element, ratio, h, topology, device, precision, metrics)
    return metrics


def _compare(case: str, element: str, ratio: int, h: float, topology: str,
             device: str, precision: str) -> dict[str, float]:
    args = case, element, ratio, h, topology
    metrics = _run(*args, device, precision)
    names = ("arrival", "amplitude", "energy") if case == "wave" else ("reaction", "displacement", "stress")
    if device != "cpu":
        cpu = _run(*args, "cpu", precision)
        for key in names:
            assert metrics[key] == pytest.approx(cpu[key], rel=.002)
    if precision == "float32":
        double = _run(*args, device, "float64")
        for key in names:
            assert metrics[key] == pytest.approx(double[key], rel=.01)
    return metrics


def _constraint(metrics: dict[str, float], precision: str) -> None:
    assert metrics["mass"] <= 1.e-12
    assert metrics["residual"] <= (1.e-10 if precision == "float64" else 1.e-5)


@pytest.mark.parametrize("element", ["hex8", "tet4"])
@pytest.mark.parametrize("ratio", [2, 3])
def test_nonmatching_tension(element: str, ratio: int, device: str, precision: str) -> None:
    tied, full = [_compare("tension", element, ratio, .025, topology, device, precision)
                  for topology in ("tied", "continuous")]
    _constraint(tied, precision)
    for key, expected, tolerance in (("reaction", 1000., .005), ("displacement", .0001, .01),
                                     ("stress", 100000., .02)):
        assert full[key] == pytest.approx(expected, rel=tolerance)
        assert tied[key] == pytest.approx(expected, rel=tolerance)
        assert tied[key] == pytest.approx(full[key], rel=tolerance)
    for metrics in (tied, full):
        assert metrics["cv"] <= .05
        assert metrics["kinetic"] <= .05
        assert metrics["displacement"] == pytest.approx(metrics["integrated"], rel=.01)


@pytest.mark.parametrize("h", [.01, .005])
def test_wave_transmission(h: float, device: str, precision: str) -> None:
    # Incident work from the raised cosine is F_peak^2 * 3T / (8*rho*c*A).
    incident = 1000.**2 * .375 * .0004 / 10000.
    tied, matching, full = [_compare("wave", "hex8", 2, h, topology, device, precision)
                            for topology in ("tied", "matching", "continuous")]
    for metrics in (tied, matching):
        _constraint(metrics, precision)
        assert abs(metrics["work"]) <= .01 * incident
        assert metrics["effective_balance"] <= .01 * incident
    for metrics in (tied, matching, full):
        assert metrics["balance"] <= .01 * incident
    # Bound the extra upstream signal at any common time by the sum of
    # peak magnitudes, even when the runs choose different Courant steps.
    for reference in (matching, full):
        assert tied["reflection"] + reference["reflection"] <= .05 * .1
    for key, expected, tolerance in (("arrival", .00095, .02), ("amplitude", .1, .05),
                                     ("energy", incident, .05)):
        for metrics in (matching, full):
            assert metrics[key] == pytest.approx(expected, rel=tolerance)
            assert tied[key] == pytest.approx(metrics[key], rel=tolerance)
        assert tied[key] == pytest.approx(expected, rel=tolerance)
