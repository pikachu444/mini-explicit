# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant starter/source/properties/shell/hm_read_prop09.F
# OpenCourant starter/source/properties/shell/hm_read_prop10.F
# OpenCourant engine/source/materials/mat/mat025/mat25_tsaiwu_c.F90
# OpenCourant engine/source/materials/mat_share/mulawc.F90

"""Common-deck OpenCourant comparisons for a guided, initially moving edge.

Both solvers read the same input files. An extra native run adds tensor
output, guarded by identical time histories and nodal coordinates.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from miniexp import Solver, SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad

ROOT = Path(r"C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant")
pytestmark = pytest.mark.skipif(
    not (ROOT / "exec/starter_win64.exe").is_file(), reason="OpenCourant binary unavailable",
)


def _floats(*values: float) -> str:
    return "".join(f"{v:20.12e}" for v in values)


def _ints(*values: int) -> str:
    return "".join(f"{v:10d}" for v in values)


def _deck(law: int, case: str) -> tuple[str, str]:
    # Native output precedes the stop clock by up to a full stable step.
    # Stop just after its last sample, within 2 ps of the recorded time.
    stop = {32: 9.819806e-6, 43: 9.835873e-6, 25: 9.742236e-6}[law]
    multi = case in ("cross-ply", "failure")
    count = (4 if multi else 1) if law == 25 else 3
    f, i = _floats, _ints
    blank = " " * 10
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "plate", i(1, 1), "/PROP/TYPE10/1" if law == 25 else "/PROP/TYPE9/1",
        "shell", i(1, 2, 0, 0) + 2*blank + f(0), f(.01, .01, .01, 0, 0),
        i(count, 0) + f(.001, 5/6) + blank + i(2 if law == 32 else 0, 1),
    ]
    if law == 25:
        rows.extend([f(1, 0, 0) + i(0) + blank + i(0, 0), f(0, 90, 90, 0) if multi else f(0)])
    else:
        rows.append(f(1, 0, 0, int(case)) + i(0, 0))
    rows.extend([f"/MAT/LAW{law}/1", "test", f(2700)])
    if law == 32:
        rows.extend([f(70e9, .3), f(2e9, .01, .5, 0, 0), f(0, 0),
                     f(1.8, 1.1, 1.5) + 2*blank + i(1)])
    elif law == 43:
        rows.extend([f(70e9, .3), i(0) + blank + f(0, 0), f(1.8, 1.1, 1.5, 0) + i(1),
                     f(0, 0, 0, 0) + i(0), i(1) + blank + f(1, 0), "/FUNCT/1",
                     "hardening", f(0, 200e6), f(.01, 280e6), f(.05, 300e6)])
    else:
        fail = case == "failure"
        strength = 100e6 if fail else 1e9
        rows.extend([
            f(70e9, 15e9, .25) + i(0) + blank + f(0), f(6e9, 4e9, 5e9, 0, 0),
            f(0, 0, 0, 0, 0), f(4e4 if fail else 0, 1) + i(6 if fail else 0) + blank + f(0),
            f(0, 1, 0), f(strength, 5e8, strength, 5e8, 1),
            f(3e8, 3e8, 0, 0) + i(0), f(0, 0, 0), i(0) + f(0),
        ])
    rows.extend([
        "/NODE", i(1) + f(-.1, 0, 0), i(2) + f(0, 0, 0),
        i(3) + f(0, .1, 0), i(4) + f(-.1, .1, 0), "/SHELL/1", i(1, 1, 2, 3, 4),
        "/GRNOD/NODE/1", "left", i(1, 4), "/GRNOD/NODE/2", "right", i(2, 3),
        "/BCS/1", "fix left", "   111 111" + i(0, 1),
        "/BCS/2", "guide right", "   011 111" + i(0, 2),
        "/INIVEL/TRA/1", "pull", f(50, 0, 0) + i(2), "/END",
    ])
    engine = ["/RUN/xpull/1", f(stop), "/TFILE", f(1e-8), "/ANIM/DT", f(0, 1e-8),
              "/DT", "0.025 0.0", "/PRINT/1", "/END"]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n"


def _native(
    folder: Path, starter: str, engine: str, *,
    starter_warnings: tuple[int, ...] = (), timeout: int = 60, prewrite_engine: bool = False,
) -> tuple[bytes, str, int]:
    folder.mkdir()
    if prewrite_engine:
        # TETRA10 Starter checks the Engine deck for /DT1TET10 (warning 1606).
        (folder / "xpull_0001.rad").write_text(engine, encoding="ascii")
    env = dict(os.environ, OPENRADIOSS_PATH=str(ROOT), RAD_CFG_PATH=str(ROOT / "hm_cfg_files"),
               OMP_NUM_THREADS="1")
    paths = [ROOT / "extlib" / lib / "win64" for lib in ("intelOneAPI_runtime", "hm_reader", "h3d/lib")]
    env["PATH"] = os.pathsep.join([*map(str, paths), str(ROOT / "exec"), env["PATH"]])

    def run(name: str, *args: str) -> str:
        result = subprocess.run([str(ROOT / "exec" / f"{name}_win64.exe"), *args], cwd=folder,
                                env=env, capture_output=True, text=True, errors="replace", timeout=timeout)
        assert result.returncode == 0, result.stdout[-1000:] + result.stderr[-1000:]
        return result.stdout

    for n, (name, text) in enumerate((("starter", starter), ("engine", engine))):
        path = folder / f"xpull_{n:04d}.rad"
        path.write_text(text, encoding="ascii")
        run(name, "-i", path.name)
        log = path.with_suffix(".out").read_text(errors="replace")
        if name == "starter" and starter_warnings:
            warnings = tuple(map(int, re.findall(r"^WARNING ID\s*:\s*(\d+)", log, re.M)))
            assert warnings == starter_warnings and "TERMINATION WITH WARNING" in log, log[-1500:]
            assert re.search(r"^\s*0 ERROR\(S\)", log, re.M)
        else:
            assert "NORMAL TERMINATION" in log, log[-1000:]
    cycles = int(re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)", log).group(1))
    run("th_to_csv", "xpullT01")
    last = max(folder.glob("xpullA*"), key=lambda path: int(path.name.split("A")[-1]))
    return (folder / "xpullT01.csv").read_bytes(), run("anim_to_vtk", last.name), cycles


@pytest.mark.native
@pytest.mark.parametrize("law,case", [
    (32, "0"), (32, "45"), (32, "90"), (43, "0"), (43, "45"), (43, "90"),
    (25, "single"), (25, "cross-ply"), (25, "failure"),
])
def test_native_guided_extension(tmp_path: Path, law: int, case: str) -> None:
    starter, engine = _deck(law, case)
    with TemporaryDirectory(dir=tmp_path) as temp:
        base = Path(temp) / "common"
        history, geom, cycles = _native(base, starter, engine)
        model = load_rad(base / "xpull_0000.rad", base / "xpull_0001.rad")
        tensors = "/ANIM/SHELL/TENS/STRESS/ALL\n/ANIM/SHELL/TENS/STRESS/MEMB\n"
        extra, vtk, count = _native(Path(temp) / "stress", starter,
                                    engine.replace("\n/DT\n", "\n" + tensors + "/DT\n"))
        assert count == cycles and history == extra
        assert geom.split("CELL_DATA")[0] == vtk.split("CELL_DATA")[0]

    row = list(csv.DictReader(history.decode("latin1").splitlines()))[-1]
    time = float(row["time"])
    ux = float(geom.split("POINTS 4 float\n")[1].split()[3])

    def stress(layer: str) -> float:
        label = f"2DELEM_Stress_({layer})"
        for header, values in zip(vtk.splitlines(), vtk.splitlines()[1:]):
            if header in (f"TENSORS {label} float", f"TENSORS {label}_ float"):
                return float(values.split()[0])
        raise AssertionError(f"Missing native tensor {label}")

    native = np.array([float(row["INTERNAL ENERGY"]), float(row["KINETIC ENERGY"]),
                       ux*1e3, stress("layer__1" if law == 25 else "membrane")*1e-6])
    solver = Solver(model, SolverConfig(device="cpu", precision="float64"))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert abs(time - result.final_time) < 3e-12
    rec = result.energy_history.records[-1]
    block = solver.block_states[0][1]
    sig = block.stress.numpy()[:, 0, 0]
    mini = np.array([rec.internal_energy, rec.kinetic_energy, result.x[1, 0]*1e3, sig[0]*1e-6])
    pairs = [f"{a:.7g}/{b:.7g} ({100*(b/a-1):+.4f}%)" for a, b in zip(native, mini)]
    print(f"[LAW{law} {case}] OC/mini cycles {cycles}/{result.cycles} "
          f"IE J, KE J, ux mm, xx MPa  {'  '.join(pairs)}")
    # The stored half-step velocity gives an O(dt) offset in KE. On rupture
    # the 0.8 per-cycle decay makes residual stress depend on cycle count.
    assert np.all(np.isfinite(mini)) and np.all(native > 0)
    assert mini[2] == pytest.approx(native[2], rel=.01)
    if case == "failure":
        np.testing.assert_array_equal(block.fail_state.numpy()[:, 0], [1, 0, 0, 1])
        assert 0 < sig[0] < sig[1] and 0 < stress("layer__1") < stress("layer__2")
        assert sig[1] == pytest.approx(stress("layer__2"), rel=.01)
    else:
        np.testing.assert_allclose(mini[[0, 3]], native[[0, 3]], rtol=.01)
