# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenCourant reference for the checked-in Radioss side of the Taylor pair."""

import csv
import math
from pathlib import Path
import re
import shutil

import pytest

from miniexp import STATUS_OK, Solver, SolverConfig
from miniexp.io.rad import load_rad
from m19_native import ROOT, _run


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.skipif(not (ROOT / "exec/starter_win64.exe").is_file(),
                    reason="OpenCourant binary unavailable")
def test_original_taylor_energy(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "examples/taylor_bar"
    starter, engine = source / "taylor_bar_0000.rad", source / "taylor_bar_0001.rad"
    for deck in (starter, engine):
        shutil.copyfile(deck, tmp_path / deck.name)
    for program, deck in (("starter", starter), ("engine", engine)):
        _run(tmp_path, program, "-i", deck.name)
        log = (tmp_path / deck.with_suffix(".out").name).read_text(errors="replace")
        if program == "starter":
            # Three omitted card tails and a possible symmetry/wall conflict.
            # Keep the original warnings visible and reject any change in them.
            warnings = re.findall(r"^WARNING ID\s*:\s*(\d+)", log, re.M)
            assert warnings == ["100217", "100217", "100217", "312"], log[-1500:]
            assert "TERMINATION WITH WARNING" in log and re.search(r"^\s*0 ERROR\(S\)", log, re.M)
        else:
            assert "NORMAL TERMINATION" in log, log[-1500:]

    _run(tmp_path, "th_to_csv", "taylor_barT01")
    with (tmp_path / "taylor_barT01.csv").open(encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) > 1
    names = ("time", "INTERNAL ENERGY", "HOURGLASS ENERGY", "KINETIC ENERGY")
    assert all(math.isfinite(float(row[key])) for key in names for row in rows)
    time, ie, hg, ke = (float(rows[-1][key]) for key in names)
    assert abs(time - 80e-6) <= 2.5e-6 and ie > 0 and ie + hg > 0 and ke >= 0

    result = Solver(load_rad(starter, engine), SolverConfig(device="cpu", precision="float64")).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert abs(result.final_time - 80e-6) < 1e-11
    record = result.energy_history.records[-1]
    print("OpenCourant time, IE, HG, KE", time, ie, hg, ke)
    print("mini time, IE, HG, KE", result.final_time, record.internal_energy,
          record.hourglass_energy, record.kinetic_energy)
    # Keep M2's combined energy comparison across HEPH and FB stabilization.
    assert abs(record.internal_energy + record.hourglass_energy - (ie + hg)) / (ie + hg) < .05
    assert abs(record.kinetic_energy - ke) < .5
