# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Identical-deck punch loading and release on a fixed-base slab.

OpenCourant engine/source/engine/resol.F:7573–7660,8530,
engine/source/output/{reaction_forces_th.F,th/thnod.F,th/hist2.F},
engine/source/constraints/general/impvel/fixvel.F:195,372–376.
The main-node history resolves axial impulse. The independent specimen
moment and locked-axis torque checks are in test_m12b_indent.py.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pytest

from test_m7_native import ROOT, _floats, _native
from test_m12b_indent import DECKS, REVERSAL, TOOL_MASS, _mini, _peak

EDGES = (0., REVERSAL, 69.e-6)


@dataclass
class Metrics:
    drive_impulse: np.ndarray
    contact_impulse: np.ndarray
    work: np.ndarray
    peak_force: np.ndarray


def _metrics(time: np.ndarray, drive: np.ndarray, contact: np.ndarray, work: np.ndarray,
             force: np.ndarray, contact_force: np.ndarray) -> Metrics:
    assert time[0] == 0. and time[-1] >= EDGES[-1] and np.all(np.diff(time) > 0.)
    increments = [np.diff(np.interp(EDGES, time, y)) for y in (drive, contact, work)]
    assert np.all(increments[1] > 0.) and increments[2][0] > 0. > increments[2][1]
    return Metrics(*increments, np.array([_peak(force), _peak(contact_force)]))


def _reference(folder: Path, cfl: float) -> Metrics:
    # The shared native runner uses xpull for the root name and temporary files.
    starter = (DECKS / "indent_0000.rad").read_text(encoding="ascii").replace("\nindent\n", "\nxpull\n")
    engine = (DECKS / "indent_0001.rad").read_text(encoding="ascii").replace("/RUN/indent/", "/RUN/xpull/")
    raw, _, cycles = _native(folder, starter, engine.replace(_floats(.1, 0), _floats(cfl, 0)))
    log = (folder / "xpull_0000.out").read_text(errors="replace")
    assert re.search(r"^ +193 +0 +0 +Z +1 +0 +", log, re.M)
    assert re.search(r"PRIMARY NODE +193\s+NEW X,Y,Z .*\s+NEW MASS +0.4976640E-01", log)
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    assert np.isfinite(data).all()

    def column(name: str) -> np.ndarray:
        return data[:, names.index(name)]

    t, dt = column("time"), column("TIME STEP")
    assert cycles >= len(t) - 1 and t[-1] <= 70.e-6 <= t[-1] + dt[-1]
    np.testing.assert_allclose(np.diff(t), dt[:-1], atol=1.e-10)
    total_mass = TOOL_MASS + .08 * .024 * .03 * 2700.
    np.testing.assert_allclose(column("MASS"), total_mass)
    # hist2.F stores XMASS - MASS0_START. Separate summation orders give
    # a constant -1.39e-16 kg even without mass scaling on this deck.
    added = column("ADDED MASS")
    np.testing.assert_array_equal(added, added[0])
    assert abs(added[0]) <= 8 * np.finfo(np.float64).eps * total_mass
    punch = data[:, [j for j, name in enumerate(names) if name.startswith("punch ")]]
    assert punch.shape[1] == 3
    displacement, velocity, reaction = punch.T
    assert np.interp(REVERSAL, t, displacement) == pytest.approx(-.00023, rel=.002)
    assert abs(displacement[-1]) <= .002 * .00023

    # At t=0 the first imposed-velocity kick is already in REACZ. DZ and VZ
    # are the preceding drift and its half-step velocity. /TFILE samples each
    # cycle, so REACZ[:-1] and VZ[1:] describe exactly the same kicks.
    kick = .5 * (dt[:-1] + np.r_[0., dt[:-2]])
    drive = np.r_[0., reaction[:-1]]
    assert drive[1] == pytest.approx(-TOOL_MASS * 1.e6 * kick[0], rel=1.e-5)
    contact = TOOL_MASS * velocity - drive
    force = np.diff(drive) / kick
    contact_force = np.diff(contact) / kick
    work = column("EXTERNAL WORK")
    # hist2.F:299–329 already includes the damping contribution in CONTACT ENERGY.
    energy = sum(column(name) for name in ("INTERNAL ENERGY", "KINETIC ENERGY", "ROTATION ENERGY",
                                           "CONTACT ENERGY", "HOURGLASS ENERGY"))
    balance = _peak(energy - work) / _peak(work)
    result = _metrics(t, drive, contact, work, force, contact_force)
    print(f"native CFL={cfl} cycles={cycles} residual={balance:.6g} {result}")
    assert balance <= .05
    return result


@pytest.fixture(scope="module", params=(.1, .05))
def indentation(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
                ) -> tuple[Path, float, Metrics]:
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    folder = tmp_path_factory.mktemp("indent") / "common"
    return folder, request.param, _reference(folder, request.param)


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_indent(indentation: tuple[Path, float, Metrics], device: str, precision: str) -> None:
    folder, cfl, native = indentation
    run = _mini(folder, cfl, device, precision)
    actual = _metrics(run.time, run.impulse, run.contact_impulse, run.work, run.force, run.contact)
    print(f"{device} {precision} CFL={cfl} {actual}")
    for channel in ("drive_impulse", "contact_impulse", "work"):
        reference = getattr(native, channel)
        np.testing.assert_allclose(getattr(actual, channel), reference, rtol=0.,
                                   atol=.10 * _peak(reference), err_msg=channel)
    np.testing.assert_allclose(actual.peak_force, native.peak_force, rtol=.15, atol=0.)
