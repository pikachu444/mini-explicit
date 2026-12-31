# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenCourant shell joint with and without a finite initial arm.

OpenCourant starter/source/elements/shell/coque/{cinmas,cgrtails}.F,
starter/source/interfaces/inter3d1/i2tid3.F,
engine/source/output/th/{bcs1th,thnod}.F and
engine/source/interfaces/interf/{i2for3,i2vit3}.F.
"""

from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pytest

from m11_bending_deck import T1, bending_deck
from test_m7_native import ROOT, _native, _ints as i

pytestmark = [pytest.mark.native, pytest.mark.slow]


def _diagnostics(starter: str) -> str:
    # IDROT=1 outputs integrated angle, which is otherwise omitted (warning 774).
    cards = [
        "/IOFLAG", i(1) + " "*50 + i(1),
        "/TH/NODE/1", "root", "REACYY", *(i(j, 0) for j in range(1, 4)),
        "/TH/NODE/2", "joint", "DX        DZ        DRY", *(i(j, 0) for j in range(16, 24)),
        "/TH/NODE/3", "right", "DX        DZ        AX        AZ        ARY       DRY",
        *(i(j, 0) for j in range(24, 49)),
    ]
    return starter.replace("/END", "\n".join(cards) + "\n/END")


def _run_reference(base: Path, offset: float) -> tuple[Path, str, np.ndarray]:
    folder = base / "common"
    starter, engine = bending_deck(offset)
    # cgrtails.F:785 switches LAW1 with N>1 to global integration.
    options = dict(starter_warnings=(1084, 1084), timeout=180)
    history, vtk, cycles = _native(folder, starter, engine, **options)
    extra = base / "details"
    raw, vtk2, cycles2 = _native(extra, _diagnostics(starter), engine, **options)
    assert cycles2 == cycles and vtk2 == vtk
    log = (extra / "xpull_0000.out").read_text(errors="replace")
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    expected = [("root", j) for j in range(1, 4)]
    expected.extend(("joint", j) for j in range(16, 24) for _ in range(3))
    expected.extend(("right", j) for j in range(24, 49) for _ in range(6))
    assert [name.split()[:2] for name in names[24:] if name] == [[k, str(j)] for k, j in expected]
    assert re.search(r"DX\s+DZ\s+AX\s+AZ\s+ARY\s+DRY", log)
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    assert np.isfinite(data).all()
    np.testing.assert_array_equal(data[:, :24], np.loadtxt(BytesIO(history), delimiter=",", skiprows=1))
    return folder, log, data


def _check_mapping(folder: Path, log: str, offset: float) -> None:
    from miniexp.io.rad import load_rad
    from miniexp.model.tied import build_tied_mapping

    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    mapping = build_tied_mapping(model)
    assert mapping.rotational
    assert "FORMULATION IS SWITCHED TO GLOBAL INTEGRATION N=0" in log
    for label, value in (("FORMULATION LEVEL", 0), ("HIERARCHICAL SOLVING LEVEL", 0),
                         ("SEARCH FORMULATION", 2), ("PROJECTION FLAG", 1)):
        assert re.search(rf"{label}[. ]+{value}\s*$", log, re.M)
    distance = .005 if offset else .02
    assert float(re.findall(r"SEARCH DISTANCE[. ]+(\S+)", log)[-1]) == pytest.approx(distance)
    np.testing.assert_allclose(mapping.search_lengths, distance, rtol=1.e-12)
    sections = re.split(r"NODE +SEGMENT +S +T +DIST\s*\n", log)
    assert len(sections) >= 2
    for section in sections[1:]:
        rows = np.loadtxt(section.splitlines()[:5])
        assert rows.shape == (5, 9)
        np.testing.assert_array_equal(rows[:, 0], model.node_ids[mapping.secondary])
        np.testing.assert_array_equal(rows[:, 1], mapping.facet_ids)
        np.testing.assert_array_equal(rows[:, 2:6], model.node_ids[mapping.main])
        np.testing.assert_allclose(rows[:, 6:8], mapping.st, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(rows[:, 8], offset, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(mapping.offsets[:, 2], rows[:, 8], atol=1.e-12, rtol=0)


def _metrics(data: np.ndarray, offset: float) -> dict[str, float]:
    t = data[:, 0]
    assert data.shape[1] == 201 and np.all(np.diff(t) > 0.)
    assert 4.99*T1 < t[-1] <= 5*T1
    np.testing.assert_allclose(data[:, 6], .216, atol=1.e-12)
    assert np.max(np.abs(data[:, 17])) < 1.e-12
    start = 4.5*T1
    clock = np.r_[start, t[t > start]]

    def mean(values: np.ndarray) -> float:
        return float(np.trapezoid(np.interp(clock, t, values), clock) / np.ptp(clock))

    # THNOD writes the three groups in order and each channel by variable ID.
    # At a symmetric section all nodes rotate by the same angle about y.
    joint = data[:, 27:51].reshape(-1, 8, 3)
    main = joint[:, :3].mean(axis=1)
    dx, dz, theta = main.T
    rotation = np.column_stack((offset*np.sin(theta), offset*(np.cos(theta)-1), np.zeros_like(t)))
    # TH CSV has seven significant digits. Check the moving arm in metres.
    np.testing.assert_allclose(joint[:, 3:] - main[:, None], np.repeat(rotation[:, None], 5, axis=1),
                               rtol=0., atol=2.e-11)

    # BCS1TH accumulates reaction angular impulse at the three clamped nodes.
    impulse = data[:, 24:27].sum(axis=1)
    root = (impulse[-1] - np.interp(start, t, impulse)) / np.ptp(clock)

    # REACYY excludes TYPE2. Cut immediately after the secondary nodes and
    # recover the transmitted moment from the right side's dynamic equilibrium.
    # With each mass and acceleration at its current arm about the main edge,
    # M_y = (r_tip x F)_y - sum((r x ma)_y + I*alpha_y).
    ux, uz, ax, az, alpha, angle = data[:, 51:].reshape(-1, 25, 6).transpose(2, 0, 1)
    x = ux + np.repeat(np.arange(1, 6)*.02, 5) - dx[:, None]
    z = uz + offset - dz[:, None]
    area = .02*.01
    shares = np.outer([2, 2, 2, 2, 1], [1, 2, 2, 2, 1])
    mass = 2700*.01*area*.25 * shares.ravel()
    inertia = mass*(area/9 + .01**2/12)  # cinmas.F:925,1380
    weights = np.array([1, 2, 2, 2, 1]) / 8
    applied = (z[:, -5:]*(100 if offset else 0) - x[:, -5:]*10) @ weights
    # Only the constant-load hold enters the integral.
    transmitted = applied - (z*ax - x*az) @ mass - alpha @ inertia
    return dict(displacement=mean(uz[:, -5:].mean(axis=1)), rotation=mean(angle[:, -5:].mean(axis=1)),
                root=float(root), joint=mean(transmitted))


@pytest.fixture(scope="module", params=(0., .002))
def reference(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
              ) -> tuple[Path, float, dict[str, float]]:
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    folder, log, data = _run_reference(tmp_path_factory.mktemp("shell_joint"), request.param)
    _check_mapping(folder, log, request.param)
    return folder, float(data[-1, 0]), _metrics(data, request.param)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_native_tied_bending(
    reference: tuple[Path, float, dict[str, float]], device: str, precision: str,
) -> None:
    from m11_bending import measure
    from miniexp.io.rad import load_rad

    folder, end, native = reference
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    mini = measure(model, device, precision, sample_end=end)
    for key, value in native.items():
        assert np.isfinite(value) and value != 0.
        print(f"[{device} {precision}] {key}: OC={value:.9g}, mini={mini[key]:.9g}")
        assert mini[key] == pytest.approx(value, rel=.05)
