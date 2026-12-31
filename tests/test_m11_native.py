# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Common-deck TYPE2 comparison against the installed OpenCourant.

OpenCourant starter/source/interfaces/inter3d1/i2tid3.F, and
engine/source/output/th/{bcs1th,thnod}.F.
"""

from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pytest

from m11_native_bar import bar_deck
from m11_physics import measure
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _native

pytestmark = [pytest.mark.slow, pytest.mark.native]


def _check_mapping(log: str, folder: Path) -> None:
    from miniexp.model.tied import build_tied_mapping

    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    mapping = build_tied_mapping(model)
    for label, value in (("FORMULATION LEVEL", 0), ("HIERARCHICAL SOLVING LEVEL", 0),
                         ("SEARCH FORMULATION", 2), ("PROJECTION FLAG", 1),
                         ("IGNORE FLAG", 1000), ("DELETION FLAG CASE FAILURE OF MAIN ELEMENT SET TO", 1000)):
        assert re.search(rf"{label}[. ]+{value}\s*$", log, re.M)
    distances = re.findall(r"SEARCH DISTANCE[. ]+(\S+)", log)
    assert set(map(float, distances)) == {0., .1}
    np.testing.assert_allclose(mapping.search_lengths, .1, rtol=1.e-12)
    sections = re.split(r"NODE +SEGMENT +S +T +DIST\s*\n", log)
    assert len(sections) >= 2
    for section in sections[1:]:
        rows = np.loadtxt(section.splitlines()[:9])
        assert rows.shape == (9, 9)
        np.testing.assert_array_equal(rows[:, 0], model.node_ids[mapping.secondary])
        np.testing.assert_array_equal(rows[:, 1], mapping.facet_ids)
        np.testing.assert_array_equal(rows[:, 2:6], model.node_ids[mapping.main])
        np.testing.assert_allclose(rows[:, 6:8], mapping.st, atol=1.e-12, rtol=0)
        np.testing.assert_array_equal(rows[:, 8], 0.)


def _metrics(case: str, data: np.ndarray, names: list[str]) -> tuple[float, dict[str, float]]:
    def channels(label: str, count: int) -> np.ndarray:
        indices = [j for j, name in enumerate(names) if name.startswith(label + " ")]
        assert len(indices) == count
        return data[:, indices]

    t = data[:, 0]
    assert np.all(np.diff(t) > 0.)
    assert np.allclose(data[:, names.index("MASS")], 10.)
    assert np.max(np.abs(data[:, names.index("ADDED MASS")])) < 1.e-12
    if case == "wave":
        dt = data[:, names.index("TIME STEP")]
        assert np.all((dt > 0.) & (dt <= 2.e-6))
        # THNOD stores the staggered velocity. Use the preceding kick interval.
        t = t - .5 * np.r_[0., dt[:-1]]
        assert t[-1] > .001095
        clock = np.r_[.00055, t[t > .00055]]
        speed = np.interp(clock, t, channels("gauge", 9).mean(axis=1))
        return t[-1], dict(arrival=clock[speed.argmax()], amplitude=speed.max(),
                           energy=1.e4 * np.trapezoid(speed**2, clock))

    assert t[-1] > .01198
    hold = np.r_[.01, t[t > .01]]

    def mean(values: np.ndarray) -> float:
        return np.trapezoid(np.interp(hold, t, values), hold) / np.ptp(hold)

    # BCS1TH:141 accumulates signed impulse (MS*A*DT12), not force.
    impulse = channels("support", 4).sum(axis=1)
    force = -(impulse[-1] - np.interp(.01, t, impulse)) / np.ptp(hold)
    stress = channels("axial", 100)
    # Left 20 cells are four times as large as each of the right 80.
    return t[-1], dict(reaction=force, displacement=mean(channels("end", 9).mean(axis=1)),
                       stress=mean(.5*(stress[:, :20].mean(axis=1) + stress[:, 20:].mean(axis=1))))


@pytest.fixture(scope="module", params=("tension", "wave"))
def reference(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
              ) -> tuple[str, Path, float, dict[str, float]]:
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    case = request.param
    base = tmp_path_factory.mktemp("type2")
    folder = base / "common"
    starter, engine, output = bar_deck(case)
    history, vtk, cycles = _native(folder, starter, engine)
    # Supplement only the output requests, retaining the common-deck solve.
    details = base / "details"
    raw, vtk2, cycles2 = _native(details, starter.replace("/END", output + "/END"), engine)
    assert cycles2 == cycles and vtk2 == vtk
    _check_mapping((details / "xpull_0000.out").read_text(errors="replace"), folder)
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    assert np.isfinite(data).all()
    np.testing.assert_array_equal(data[:, :24], np.loadtxt(BytesIO(history), delimiter=",", skiprows=1))
    return case, folder, *_metrics(case, data, names)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_native_tied_bar(
    reference: tuple[str, Path, float, dict[str, float]], device: str, precision: str,
) -> None:
    case, folder, end, native = reference
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    mini = measure(model, case, device, precision, sample_end=end)
    for key, value in native.items():
        tolerance = .03 if case == "tension" else (.02 if key == "arrival" else .05)
        assert np.isfinite(value) and value > 0.
        print(f"[{case} {device} {precision}] {key}: OC={value:.9g}, mini={mini[key]:.9g}")
        assert mini[key] == pytest.approx(value, rel=tolerance)
