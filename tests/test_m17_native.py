# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Guided tensile plateau in two adjacent unit honeycomb bricks.

OpenCourant starter/source/properties/solid/hm_read_prop06.F,
starter/source/materials/mat/mat028/hm_read_mat28.F and
engine/source/materials/mat/mat028/sigeps28.F.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pytest

from m10_replay import ReplaySolver
from miniexp import STATUS_OK, SolverConfig
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _floats as f, _ints as i, _native

pytestmark = [pytest.mark.slow, pytest.mark.native]


def _deck() -> tuple[str, str]:
    units = "                  kg                   m                   s"
    caps = [i(1, 1, 1, 1) + f(1, 1, 1), f(0, 0, 0)]
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/MAT/LAW28/1", "core", f(100), f(1.e6, 1.e6, 1.e6), f(5.e5, 5.e5, 5.e5),
        *caps, *caps, "/FUNCT/1", "constant cap", f(-1, 1.e4), f(1, 1.e4),
        "/PROP/TYPE6/1", "aligned", i(1, 2) + " "*10 + i(0, 0, 0, 0, 0) + f(0),
        f(1.5, .06, 0), f(0, 0, 0) + i(0, 1, 0), f(0), f(0),
        "/PART/1", "coupon", i(1, 1), "/NODE",
        *(i(1+x+2*y+6*z) + f(x, y, z) for z in range(2) for y in range(3) for x in range(2)),
        "/BRICK/1", i(1, 1, 2, 4, 3, 7, 8, 10, 9), i(2, 3, 4, 6, 5, 9, 10, 12, 11),
        "/GRNOD/NODE/1", "left", i(1, 3, 5, 7, 9, 11),
        "/GRNOD/NODE/2", "right", i(2, 4, 6, 8, 10, 12),
        "/BCS/1", "support", "   111 000" + i(0, 1),
        "/BCS/2", "guide", "   011 000" + i(0, 2),
        "/FUNCT/2", "speed", f(0, 0), f(.002, 1), f(.030, 1), f(.032, 0), f(.036, 0),
        "/IMPVEL/1", "pull", i(2) + "         X" + i(0, 0, 2), f(1, 1), "/END",
    ]
    engine = ["/RUN/xpull/1", f(.036), "/TFILE", f(1.e-7), "/ANIM/DT", f(0, .018),
              "/DT", f(.005, 0), "/PRINT/1", "/END"]
    return "\n".join(rows)+"\n", "\n".join(engine)+"\n"


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, np.ndarray, np.ndarray]:
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    folder = tmp_path_factory.mktemp("law28") / "native"
    raw, _, cycles = _native(folder, *_deck())
    log = (folder / "xpull_0000.out").read_text(errors="replace")
    assert "HONEYCOMB LAW" in log and "ORTHOTROPIC SOLID PROPERTY SET" in log
    for field, expected in (("SOLID FORMULATION FLAG", 1), ("SMALL STRAIN FLAG", 2),
                            ("ORTHOTROPIC PLANE NUMBER", 1), ("ORTHOTROPIC ANGLE", 0),
                            ("YIELD FUNCTION 11,22,33 FLAG", 1), ("YIELD FUNCTION 12,23,31 FLAG", 1)):
        value = re.search(re.escape(field) + r"[. ]+=\s*(\S+)", log)
        assert value and float(value[1]) == expected, field
    assert raw.startswith(b'"time","INTERNAL ENERGY","KINETIC ENERGY"')
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    t, internal = data[:, 0], data[:, 1]
    assert cycles >= len(t) > 100 and np.isfinite(data).all() and np.all(data[:, 7] > 0)
    assert t[0] == 0 and t[-1] >= .035 and np.all(np.diff(t) > 0)
    np.testing.assert_allclose(data[:, 6], 200., rtol=1.e-6)
    # 2 m² × 10 kPa × (30 mm travel minus half of 10 mm elastic ramp).
    assert internal[-1] == pytest.approx(500., rel=.03)
    print("LAW28 native", cycles, t[-1], internal[-1])
    return folder, t, internal


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_native_honeycomb(reference: tuple[Path, np.ndarray, np.ndarray],
                          device: str, precision: str) -> None:
    folder, clock, target = reference
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    result = solver.replay(lambda time: None)
    assert result.status_code == STATUS_OK and result.reached_t_end
    records = result.energy_history.records
    t = np.array([r.time for r in records])
    internal = np.array([r.internal_energy for r in records])
    assert t[0] <= clock[0] and clock[-1] <= t[-1] and np.all(np.diff(t) > 0)
    error = np.max(abs(np.interp(clock, t, internal) - target)) / np.max(abs(target))
    print("LAW28", device, precision, internal[-1], "peak-normalized error", error)
    assert error <= .03
