# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenCourant qa-tests/miniqa/INTERF/INT_25/hexa8, original and output-only probe.

RBODY order: starter/source/output/th/hm_read_thgrou.F:1167-1176,1577-1589.
History writer: engine/source/output/th/hist2.F:1041-1044.
"""

from __future__ import annotations

import csv
from hashlib import sha256
import os
from pathlib import Path
import re

import numpy as np
import pytest

from miniexp.io.rad import load_rad
from m19_native import _run
from test_m7_native import ROOT

Deck = tuple[bytes, bytes]
SOURCE = Path(os.environ.get("OPENCOURANT_SOURCE", Path(__file__).resolve().parents[2] / "OpenCourant")) / (
    "qa-tests/miniqa/INTERF/INT_25/hexa8/data"
)
NAMES = ("model_00_0000.rad", "model_00_0001.rad")
DIGESTS = ("6acdc0be3b1c0f033952b6d29b47102ad43a617bf86b6f420b2387ca3a158335",
           "9611033b0902b8bbc678a2ee21c119681260d2c2aa57a72fd274de807edc99b2")


@pytest.fixture(scope="module")
def decks() -> tuple[Deck, Deck]:
    if not all((SOURCE / name).is_file() for name in NAMES):
        pytest.skip("OpenCourant hexa8 QA input unavailable")
    starter, engine = ((SOURCE / name).read_bytes() for name in NAMES)
    # Normalize checkout line endings for provenance only. Run the original bytes.
    assert tuple(sha256(raw.replace(b"\r\n", b"\n")).hexdigest() for raw in (starter, engine)) == DIGESTS
    # Request displacement after the nine default rigid-body outputs.
    before, after = starter.split(b"/TH/RBODY/1")
    edited = before + b"/TH/RBODY/1" + after.replace(b"DEF       ", b"DEF       DX        ", 1)
    return (starter, engine), (edited, engine + b"\n/TFILE\n 0.005\n")


def _write(folder: Path, deck: Deck) -> None:
    folder.mkdir()
    for name, payload in zip(NAMES, deck):
        (folder / name).write_bytes(payload)


@pytest.mark.host
def test_reject_unhandled_material_row(
    tmp_path: Path, decks: tuple[Deck, Deck],
) -> None:
    for label, deck in zip(("original", "probe"), decks):
        folder = tmp_path / label
        _write(folder, deck)
        with pytest.raises(ValueError, match=r"Unexpected extra card .* /MAT/PLAS_JOHNS/1 .*line 38"):
            load_rad(folder / NAMES[0], folder / NAMES[1])


def _solve(folder: Path, deck: Deck) -> tuple[int, list[str]]:
    _write(folder, deck)
    for app, name in zip(("starter", "engine"), NAMES):
        _run(folder, app, "-i", name)
        log = (folder / name).with_suffix(".out").read_text(errors="replace")
        assert "NORMAL TERMINATION" in log
        if app == "starter":
            assert re.search(r"^\s*0 WARNING\(S\)", log, re.M)
        print(folder.name, [line.strip() for line in log.splitlines()
                            if "MEMORY USAGE " in line or "TOTAL MEMORY USED" in line])
    assert float(re.search(r"FINAL TIME[ .]+(\S+)", log)[1]) == 5.
    count = int(re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)", log)[1])
    trace = [line.split() for line in log.splitlines()
             if "DELETE SOLID ELEMENT NUMBER" in line or re.match(r"^\s*\d+\s+[\d.]+\s+\S+\s+NODE ", line)]
    steps = [row for row in trace if row[0] != "DELETE"]
    assert count > 8000 and [int(row[0]) for row in steps] == list(range(0, 8001, 1000))
    for row in steps:
        assert float(row[2]) > 0 and len(row) == 13
        assert np.isfinite(np.array(row[1:3] + [row[5].rstrip("%")] + row[6:], float)).all()
    deleted = [row[-1] for row in trace if row[0] == "DELETE"]
    assert len(deleted) == len(set(deleted)) == 24
    print(folder.name, "cycles", count, "last print", trace[-1])
    return count, [" ".join(row) for row in trace]


@pytest.mark.native
def test_original_and_output_probe(
    tmp_path: Path, decks: tuple[Deck, Deck],
) -> None:
    if not all((ROOT / "exec" / f"{app}_win64.exe").is_file()
               for app in ("starter", "engine", "th_to_csv")):
        pytest.skip("OpenCourant solver or output converter unavailable")
    original = _solve(tmp_path / "original", decks[0])
    probe = tmp_path / "probe"
    assert _solve(probe, decks[1]) == original
    _run(probe, "th_to_csv", "model_00T01")
    with (probe / "model_00T01.csv").open(encoding="latin1") as stream:
        header = next(csv.reader(stream))
        data = np.loadtxt(stream, delimiter=",")
    assert len(header) == 40 and data.shape == (1000, 40) and np.isfinite(data).all()
    assert all("TH RBODY" in label and "End_2" in label for label in header[30:])
    # engine/source/constraints/general/rbody/rgbodfp.F:261 accumulates
    # AFM1 * DT1 in FX. Divide its increments by actual sample spacings.
    time, impulse, dx = data[:, 0], data[:, 30], data[:, 39]
    assert time[0] == 0 and np.all(np.diff(time) > 0) and 4.99 <= time[-1] <= 5.
    assert np.all(data[:, header.index("TIME STEP")] > 0)
    force = np.diff(impulse) / np.diff(time)
    peak = np.argmax(abs(force))
    assert abs(force[peak]) > 0
    print("samples, peak force (kN), interval (ms), final impulse (N s), t and DX (mm)",
          len(time), force[peak], time[peak:peak + 2], impulse[-1], time[-1], dx[-1])
    for key in ("INTERNAL ENERGY", "PLASTIC WORK", "KINETIC ENERGY", "CONTACT ENERGY", "EXTERNAL WORK"):
        print(key, data[-1, header.index(key)])
    # Constant speed is 25 mm / 10 ms. Allow one actual drift at most.
    np.testing.assert_allclose(dx, -2.5 * time, atol=2.5 * data[:, header.index("TIME STEP")].max())
    work = data[:, header.index("EXTERNAL WORK")]
    assert work[-1] > 0
    assert np.max(abs(work - 2.5 * impulse)) / work.max() <= .02
    # Diagnostic only. No independent ledger for energy removed by failure.
    total = sum(data[:, header.index(key)] for key in
                ("INTERNAL ENERGY", "KINETIC ENERGY", "CONTACT ENERGY", "HOURGLASS ENERGY"))
    print("unadjusted energy residual / peak external work", np.max(abs(total - work)) / work.max())
