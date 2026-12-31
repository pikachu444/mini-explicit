# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Nonmatching bending with a solid or tied shell interface."""

from __future__ import annotations

from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pytest

from m11_bending import measure, solid
from m11_bending_deck import bending_deck
from miniexp.io.rad import load_rad

pytestmark = pytest.mark.slow
CASES = [("shell4", 0.), ("shell4", .002), ("hex8", 0.)]


@cache
def _run(kind: str, offset: float, control: bool, device: str, precision: str) -> dict[str, float]:
    """Cache scalar results only, sharing controls across independent comparisons."""
    if kind == "shell4":
        files = bending_deck(offset, continuous=control and not offset, matching=control and bool(offset))
        with TemporaryDirectory() as folder:
            starter = Path(folder) / "xpull_0000.rad"
            starter.write_text(files[0], encoding="ascii")
            (Path(folder) / "xpull_0001.rad").write_text(files[1], encoding="ascii")
            model = load_rad(starter)
    elif kind == "refined":
        model = solid(control, nx=20, nz=4)
    elif kind == "matching":
        model = solid(False, left=4)
    elif kind == "coarse":
        model = solid(True, right=2)
    else:
        model = solid(control)
    start = perf_counter()
    metrics = measure(model, device, precision)
    print(kind, offset, control, device, precision, metrics, f"{perf_counter()-start:.2f}s", flush=True)
    return metrics


def _equilibrium(response: dict[str, float], tied: bool) -> None:
    assert response["kinetic"] <= .05
    assert response["root"] == pytest.approx(response["applied_root"], rel=.02)
    if tied:
        assert response["joint"] == pytest.approx(response["applied_joint"], rel=.02)


def _qualification(tied: dict[str, float], full: dict[str, float]) -> None:
    limits = {"displacement": .03, "rotation": .03, "energy": .05}
    errors = {key: abs(tied[key] / full[key] - 1.) for key in limits}
    print("Relative errors vs control", errors)
    assert all(errors[k] <= limits[k] for k in limits), (errors, limits)


def _checked(kind: str, offset: float, control: bool, device: str, precision: str) -> dict[str, float]:
    response = _run(kind, offset, control, device, precision)
    _equilibrium(response, not control or bool(offset))
    if kind == "shell4":
        # The eccentric axial force adds a constant moment on the left
        # half only. Integrate curvature and (L-x)*curvature separately.
        length, joint, ei = .2, .1, 70.e9 * .04 * .01**3 / 12.
        u = (10. * length**3 / 3. - 100. * offset * joint * (length - joint/2.)) / ei
        angle = -(10. * length**2 / 2. - 100. * offset * joint) / ei
        assert response["displacement"] == pytest.approx(u, rel=.03)
        assert response["rotation"] == pytest.approx(angle, rel=.03)
    for key in ("displacement", "rotation", "root", "joint", "energy"):
        if device != "cpu":
            cpu = _run(kind, offset, control, "cpu", precision)
            assert response[key] == pytest.approx(cpu[key], rel=.002)
        if precision == "float32":
            double = _run(kind, offset, control, device, "float64")
            assert response[key] == pytest.approx(double[key], rel=.01)
    return response


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize(("kind", "offset"), CASES)
def test_cantilever_control(kind: str, offset: float, device: str, precision: str) -> None:
    """Collect and time the continuous or matching reference independently."""
    _checked(kind, offset, True, device, precision)


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize(("kind", "offset"), CASES)
def test_cantilever(kind: str, offset: float, device: str, precision: str) -> None:
    # A filtered run independently computes and validates any missing control.
    full = _checked(kind, offset, True, device, precision)
    tied = _checked(kind, offset, False, device, precision)
    _qualification(tied, full)


def test_solid_matching_cpu() -> None:
    """Identical mesh partitions isolate the effect of the constraint."""
    matching = _run("matching", 0., False, "cpu", "float64")
    full = _run("hex8", 0., True, "cpu", "float64")
    _equilibrium(matching, True)
    for key in ("displacement", "rotation", "root", "energy"):
        assert matching[key] == pytest.approx(full[key], rel=1.e-10)


def test_solid_hourglass_cpu() -> None:
    """Independent two-layer bending estimate for two monolithic meshes.

    With u_x = curvature*x*z the xz hourglass mode is 2*curvature*h*d.
    Divide its spring energy by the elastic energy at z = +/-d/2. The
    complementary length is the transverse width. The old scalar cbrt(V)
    predicted ratios of 0.251984 and 0.400000 for the same curvature.
    See miniexp/elements/_hex8_kernels.py, Flanagan-Belytschko stiffness.
    """
    h, d = .02, .005
    for kind, width in (("coarse", .02), ("hex8", .01)):
        metrics = _run(kind, 0., True, "cpu", "float64")
        _equilibrium(metrics, False)
        stiffness_over_E = .15 * .5 * width / 12.
        expected = 16. * stiffness_over_E * h / (width * d)
        assert metrics["hg_ratio"] == pytest.approx(expected, rel=.01)


def test_solid_refinement_cpu() -> None:
    """Retain the width transition, halve both axial and depth spacing."""
    tied, full = [_run("refined", 0., control, "cpu", "float64") for control in (False, True)]
    _equilibrium(tied, True)
    _equilibrium(full, False)
    _qualification(tied, full)
