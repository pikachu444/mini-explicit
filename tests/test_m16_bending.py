# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""HEPH bending with independent axial and thickness refinement.

OpenCourant engine/source/elements/solid/solidez/szhour3.F includes physical
stabilization in INTERNAL ENERGY. HOURGLASS ENERGY is artificial work only.
"""

from __future__ import annotations

import csv
from functools import cache
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pytest

from m11_bending import measure, solid
from m11_bending_deck import T1
from m16_bending import bending_deck
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _native

MESHES = [(10, 2), (20, 2), (10, 4), (20, 4)]
TOPOLOGIES = [True, False]
Metrics = dict[str, float]


@pytest.mark.host
@pytest.mark.parametrize(("nx", "nz"), MESHES)
@pytest.mark.parametrize("continuous", TOPOLOGIES)
def test_heph_deck(tmp_path: Path, nx: int, nz: int, continuous: bool) -> None:
    source = solid(continuous, nx=nx, nz=nz)
    paths = [tmp_path / f"xpull_{j:04d}.rad" for j in range(2)]
    for path, content in zip(paths, bending_deck(nx, nz, continuous), strict=True):
        path.write_text(content, encoding="ascii")
    parsed = load_rad(*paths)
    assert parsed.properties[1].heph
    np.testing.assert_allclose(parsed.nodes, source.nodes, atol=1.e-16, rtol=0.)
    for a, b in zip(parsed.element_meshes, source.element_meshes, strict=True):
        np.testing.assert_array_equal(a.conn, b.conn)
    for a, b in zip(parsed.ties, source.ties, strict=True):
        np.testing.assert_array_equal(a.main.segments, b.main.segments)
        np.testing.assert_array_equal(a.secondary_nodes, b.secondary_nodes)
    np.testing.assert_array_equal(parsed.bcs[0].node_indices, source.bcs[0].node_indices)
    for a, b in zip(parsed.loads, source.loads, strict=True):
        np.testing.assert_array_equal(a.node_indices, b.node_indices)
        assert a.fz == pytest.approx(b.fz)
    assert sum(len(load.node_indices)*load.fz for load in parsed.loads) == pytest.approx(10.)
    np.testing.assert_allclose(parsed.curves[1].x[:-1], source.curves[1].x)
    np.testing.assert_allclose(parsed.curves[1].y[:-1], source.curves[1].y)
    assert parsed.output.t_end == pytest.approx(5*T1)
    assert parsed.output.cfl == .8


def _reference(folder: Path, nx: int, nz: int, continuous: bool) -> Metrics:
    raw, _, cycles = _native(folder, *bending_deck(nx, nz, continuous), timeout=180)
    starter = (folder / "xpull_0000.out").read_text(errors="replace")
    flags = re.findall(r"Isolid +Ismstr +Icpre +Iframe +IHKT.*\n +24 +2 +3 +2 +1\b", starter)
    assert len(flags) == (1 if continuous else 2)
    if not continuous:
        assert re.search(r"SEARCH FORMULATION[. ]+2\s*$", starter, re.M)
        assert re.search(r"FORMULATION LEVEL[. ]+0\s*$", starter, re.M)
    model = solid(continuous, nx=nx, nz=nz)
    tip = np.flatnonzero(model.nodes[:, 0] == .2)
    z = model.nodes[tip, 2]
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    assert [name.split()[:2] for name in names[24:] if name] == [
        ["tip", str(j+1)] for j in tip for _ in range(2)]
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    assert np.isfinite(data).all() and data.shape[1] == 24 + 2*len(tip)
    t = data[:, 0]
    assert t[0] == 0. and 0. <= 5*T1-t[-1] <= 1.e-6 and np.all(np.diff(t) > 0.)
    np.testing.assert_allclose(data[:, 6], .216)
    # Fit u_x = translation + z*theta_y on the same symmetric tip as M11.
    dx, dz = data[:, 24::2], data[:, 25::2]
    window = t >= 4.5*T1
    clock = np.r_[4.5*T1, t[t > 4.5*T1]]

    def mean(y: np.ndarray) -> float:
        return float(np.trapezoid(np.interp(clock, t, y), clock) / np.ptp(clock))

    ie, ke, dt, work, hg = data[:, [1, 2, 7, 9, 12]].T
    metrics = dict(displacement=mean(dz.mean(axis=1)), rotation=mean(dx @ z / (z @ z)),
                   dt=float(dt.min()), internal=float(ie[-1]), artificial=float(np.abs(hg).max()),
                   kinetic=float(np.max(ke[window] / ie[window])), cycles=cycles, end=float(t[-1]),
                   balance=float(np.max(np.abs((ie + ke + hg - work)[window] / work[window]))))
    print(nx, nz, continuous, "OpenCourant", metrics, flush=True)
    return metrics


@pytest.fixture(scope="module", params=MESHES, ids=lambda m: f"{m[0]}x{m[1]}")
def references(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
               ) -> dict[bool, tuple[Path, Metrics]]:
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    base = tmp_path_factory.mktemp("heph")
    result = {}
    for continuous in TOPOLOGIES:
        folder = base / ("full" if continuous else "tied")
        result[continuous] = folder, _reference(folder, *request.param, continuous)
    return result


def _beam(metrics: Metrics) -> None:
    ei = 70.e9 * .04 * .01**3 / 12.
    assert metrics["displacement"] == pytest.approx(10.*.2**3 / (3.*ei), rel=.03)
    assert metrics["rotation"] == pytest.approx(-10.*.2**2 / (2.*ei), rel=.03)
    assert metrics["kinetic"] <= .05
    assert metrics["balance"] <= .01
    assert metrics["dt"] > 0. and metrics["internal"] > 0.
    assert metrics["artificial"] == 0.


@pytest.mark.slow
@pytest.mark.native
def test_native_reference(references: dict[bool, tuple[Path, Metrics]]) -> None:
    for _, metrics in references.values():
        _beam(metrics)


@cache
def _run(folder: Path, end: float, device: str, precision: str) -> Metrics:
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    assert model.properties[1].heph
    # Replay batches the same tip coordinates with internal fields. Suppress
    # duplicate per-cycle nodal output after reading both unmodified decks.
    request, = model.node_histories
    np.testing.assert_array_equal(request.node_indices, np.flatnonzero(model.nodes[:, 0] == .2))
    model.node_histories.clear()
    metrics = measure(model, device, precision, sample_end=end, diagnostics=True)
    print(folder.name, device, precision, metrics, flush=True)
    return metrics


@pytest.mark.slow
@pytest.mark.native
@pytest.mark.parametrize("continuous", TOPOLOGIES, ids=["full", "tied"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_heph_bending(references: dict[bool, tuple[Path, Metrics]], continuous: bool,
                      device: str, precision: str) -> None:
    folder, native = references[continuous]
    response = _run(folder, native["end"], device, precision)
    _beam(response)
    for key, limit in (("displacement", .03), ("rotation", .03), ("dt", .05), ("internal", .05)):
        assert response[key] == pytest.approx(native[key], rel=limit), key
    assert response["root"] == pytest.approx(response["applied_root"], rel=.02)
    if not continuous:
        assert response["joint"] == pytest.approx(response["applied_joint"], rel=.02)
        full, ref = references[True]
        control = _run(full, ref["end"], device, precision)
        for key, limit in (("displacement", .03), ("rotation", .03), ("energy", .05)):
            assert response[key] == pytest.approx(control[key], rel=limit), key
    for key in ("displacement", "rotation", "root", "joint", "energy", "dt", "internal"):
        if device != "cpu":
            cpu = _run(folder, native["end"], "cpu", precision)
            assert response[key] == pytest.approx(cpu[key], rel=.002), key
        if precision == "float32":
            double = _run(folder, native["end"], device, "float64")
            assert response[key] == pytest.approx(double[key], rel=.01), key
