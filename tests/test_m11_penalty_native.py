# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free-cube TYPE2 penalty transfer, conservation and common-deck reference.

OpenCourant engine/source/interfaces/interf/i2for25.F and
engine/source/output/th/{hist2,thnod}.F.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from functools import cache
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pytest

from m10_replay import ReplaySolver
from m11_penalty_deck import penalty_deck
from miniexp import SolverConfig
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _native

pytestmark = pytest.mark.slow


@dataclass
class Response:
    time: np.ndarray
    velocity_time: np.ndarray
    gap: np.ndarray
    stored: np.ndarray
    dissipated: np.ndarray
    impulse: np.ndarray

    def metrics(self, end: float) -> dict[str, float]:
        assert 29.7e-6 < end <= min(self.time[-1], self.velocity_time[-1])

        def peak(y: np.ndarray) -> float:
            return max(y[self.time < end].max(), np.interp(end, self.time, y))

        return dict(gap=peak(self.gap), stored=peak(self.stored),
                    dissipated=np.interp(end, self.time, self.dissipated),
                    impulse=np.interp(end, self.velocity_time, self.impulse))


def _grid(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent tributary masses and material-point interpolation."""
    u, v = np.indices((n+1, n+1))[::-1].reshape(2, -1) / n
    weights = np.column_stack(((1-u)*(1-v), u*(1-v), u*v, (1-u)*v))
    counts = np.ones(n+1)
    counts[1:-1] = 2
    upper = np.tile(np.outer(counts, counts).ravel(), 2) * (.001 / (8*n*n))
    return np.column_stack((2*u-1, 2*v-1)), weights, np.r_[np.full(8, .001/8), upper]


def _initial_acceleration(n: int) -> np.ndarray:
    """At zero extension all force comes from the uniform velocity jump.

    OpenCourant starter/source/interfaces/inter3d1/{asstifi,iniend}.F and
    engine/source/interfaces/interf/i2for25.F:296-372. Istf=2 averages
    the secondary and mean main stiffness. All four main nodes have the
    same tributary volume and enter the harmonic mass even at a corner.
    """
    _, weights, mass = _grid(n)
    face = slice(8, 8+len(weights))
    stiffness = (1.e9 / 3.) * np.cbrt(2.*mass / 1000.)
    damping = .05 * np.sqrt((stiffness[4]+stiffness[face]) / (4./mass[4]+1./mass[face]))
    az = np.zeros_like(mass)
    az[face] = -.1*damping / mass[face]
    az[[4, 5, 7, 6]] = .1 * (weights.T @ damping) / mass[4]
    return az


def _response(n: int, time: np.ndarray, dt_old: np.ndarray, dz: np.ndarray, vz: np.ndarray,
              stored: np.ndarray, dissipated: np.ndarray) -> Response:
    _, weights, mass = _grid(n)
    gap = dz[:, 8:8+len(weights)] - dz[:, [4, 5, 7, 6]] @ weights.T
    impulse = (vz[0, 8:] - vz[:, 8:]) @ mass[8:]
    # Staggered CDM velocity samples precede the corresponding drift endpoints.
    tv = time - .5*dt_old
    assert np.all(np.diff(time) > 0.) and np.all(np.diff(tv) > 0.)
    assert np.isfinite([time, tv, stored, dissipated, impulse]).all()
    assert np.isfinite(gap).all() and np.min(stored) >= 0.
    assert dissipated[0] == 0. and np.min(np.diff(dissipated)) >= 0.
    return Response(time, tv, np.abs(gap).max(axis=1), stored, dissipated, impulse)


@pytest.fixture(scope="module", params=(1, 2))
def cubes(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[int, Path]:
    n = request.param
    folder = tmp_path_factory.mktemp(f"penalty{n}")
    starter, engine, _ = penalty_deck(n)
    (folder / "xpull_0000.rad").write_text(starter, encoding="ascii")
    (folder / "xpull_0001.rad").write_text(engine, encoding="ascii")
    return n, folder


@cache
def _run(n: int, folder: Path, device: str, precision: str) -> Response:
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    st, weights, mass = _grid(n)
    mapping = model.build_tied_mapping()
    np.testing.assert_array_equal(mapping.secondary, np.arange(8, 8+len(st)))
    np.testing.assert_array_equal(mapping.main, np.tile([4, 5, 7, 6], (len(st), 1)))
    np.testing.assert_array_equal(mapping.facet_ids, 1)
    np.testing.assert_allclose(mapping.st, st, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(mapping.weights, weights, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(mapping.search_lengths, .01, rtol=1.e-12)
    assert model.output.cfl == .025 and model.output.dt_history == 1.e-8
    model.output = replace(model.output, output_dir=None)
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    assert solver.penalty_tied is not None and solver.tied is None
    np.testing.assert_allclose(solver.mass.numpy(), mass, rtol=1.e-12)
    frames = []

    def observe(t: float, x: np.ndarray, v: np.ndarray) -> None:
        frames.append((x[:, 2].astype(float), v.astype(float)))

    result = solver.replay(observe, x=solver.x, v=solver.v)
    assert result.status_code == 0 and result.reached_t_end
    records = result.energy_history.records
    z = np.stack([x for x, _ in frames])
    velocity = np.stack([v for _, v in frames])
    tolerance = 1.e-10 if precision == "float64" else 1.e-5
    first_kick = velocity[1, :, 2] - velocity[0, :, 2]
    expected = .5*records[1].dt * _initial_acceleration(n)
    assert np.max(np.abs(first_kick - expected)) / .1 <= tolerance
    momentum = np.einsum("i,tij->tj", mass, velocity)
    drift = np.max(np.linalg.norm(momentum - [0., 0., 1.e-4], axis=1)) / 1.e-4
    # Use physical KE and separate contact channels, independently of the
    # solver's total. KE(t-dt_old/2) vs stored energy at t leaves O(dt) error.
    energy = np.array([r.kinetic_energy + r.internal_energy + r.hourglass_energy +
                       r.tied_elastic + r.tied_dissipation for r in records])
    balance = np.max(np.abs(energy / 5.e-6 - 1.))
    print(n, device, precision, "momentum", drift, "balance", balance)
    assert drift <= tolerance
    assert balance <= .03
    time = np.array([r.time for r in records])
    assert time[-1] == pytest.approx(3.e-5, abs=1.e-15)
    return _response(n, time, np.array([r.dt for r in records]), z-z[0], velocity[:, :, 2],
                     np.array([r.tied_elastic for r in records]),
                     np.array([r.tied_dissipation for r in records]))


def _compare(actual: Response, reference: Response, tolerance: float) -> None:
    end = min(actual.velocity_time[-1], reference.velocity_time[-1])
    values, expected = actual.metrics(end), reference.metrics(end)
    print("common time", end, "mini", values, "reference", expected)
    for key, value in values.items():
        assert expected[key] > 0.
        assert value == pytest.approx(expected[key], rel=tolerance, abs=0.), key


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_penalty_cubes(cubes: tuple[int, Path], device: str, precision: str) -> None:
    response = _run(*cubes, device, precision)
    assert min(response.metrics(response.velocity_time[-1]).values()) > 0.
    if device != "cpu":
        _compare(response, _run(*cubes, "cpu", precision), .002)
    if precision == "float32":
        _compare(response, _run(*cubes, device, "float64"), .01)


def _check_mapping(log: str, n: int) -> None:
    for label, value in (("FORMULATION LEVEL", 25), ("SEARCH FORMULATION", 2),
                         ("PROJECTION FLAG", 1), ("IGNORE FLAG", 1000),
                         ("DELETION FLAG CASE FAILURE OF MAIN ELEMENT SET TO", 1000),
                         ("STIFFNESS FACTOR", 1.), ("STIFFNESS FORMULATION", 2),
                         ("CRITICAL DAMPING FACTOR", .05)):
        assert set(map(float, re.findall(rf"{label}[. ]+(\S+)", log))) == {value}
    assert set(map(float, re.findall(r"SEARCH DISTANCE[. ]+(\S+)", log))) == {0., .01}
    st, _, _ = _grid(n)
    sections = re.split(r"NODE +SEGMENT +S +T +DIST\s*\n", log)
    assert len(sections) >= 2
    for section in sections[1:]:
        rows = np.loadtxt(section.splitlines()[:len(st)])
        np.testing.assert_array_equal(rows[:, 0], np.arange(9, 9+len(st)))
        np.testing.assert_array_equal(rows[:, 1:6], np.tile([1, 5, 6, 8, 7], (len(st), 1)))
        np.testing.assert_array_equal(rows[:, 6:8], st)
        np.testing.assert_array_equal(rows[:, 8], 0.)


@pytest.fixture(scope="module")
def reference(cubes: tuple[int, Path]) -> Response:
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    n, folder = cubes
    starter = (folder / "xpull_0000.rad").read_text(encoding="ascii")
    engine = (folder / "xpull_0001.rad").read_text(encoding="ascii")
    raw, vtk, cycles = _native(folder / "common", starter, engine)
    details = folder / "details"
    gauges = penalty_deck(n)[2]
    extra, vtk2, cycles2 = _native(details, starter.replace("/END", gauges + "/END"), engine)
    assert cycles == cycles2 and vtk == vtk2
    _check_mapping((details / "xpull_0000.out").read_text(errors="replace"), n)
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    probe = np.loadtxt(BytesIO(extra), delimiter=",", skiprows=1)
    assert np.isfinite(probe).all()
    np.testing.assert_array_equal(data, probe[:, :24])
    # th_to_csv terminates the header, but not the data rows, with a comma.
    headers = next(csv.reader([raw.splitlines()[0].decode("ascii").removesuffix(",")]))
    columns = {label.strip(): col for label, col in zip(headers, data.T, strict=True)}
    np.testing.assert_allclose(columns["MASS"], .002)
    np.testing.assert_array_equal(columns["ADDED MASS"], 0.)
    np.testing.assert_allclose(columns["Z-MOMENTUM"], 1.e-4)
    nodal = probe[:, 24:].reshape(len(data), 8+2*(n+1)**2, 3)
    np.testing.assert_array_equal(nodal[0, :8, 1], 0.)
    np.testing.assert_array_equal(nodal[0, 8:, 1], .1)
    # th_to_csv supplies seven significant digits.
    np.testing.assert_allclose(nodal[0, :, 2], _initial_acceleration(n), rtol=1.e-6)
    return _response(n, columns["time"], np.r_[0., columns["TIME STEP"][:-1]],
                     nodal[:, :, 0], nodal[:, :, 1], columns["ELASTIC CONTACT ENERGY"],
                     columns["DAMPING CONTACT ENERGY"])


@pytest.mark.native
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_native_penalty_cubes(cubes: tuple[int, Path], reference: Response,
                              device: str, precision: str) -> None:
    _compare(_run(*cubes, device, precision), reference, .10)
