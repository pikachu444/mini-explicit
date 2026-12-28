# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay an existing 80 ns tube trace changing only the /BEGIN work length.

Projection reference: OpenCourant engine/source/elements/shell/coquez/
czcorc.F:338-361, czcorp5.F:217-251 and czproj.F:1078-1147.
The diagnostic reports sensitivity. The original SI qualification is unchanged.
"""

import argparse
import csv
from io import BytesIO
from pathlib import Path
import re

import numpy as np

from miniexp import SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from m10_native_tube import _bin, _integral
from m10_tube_trace import STEP, _Trace, _TraceSolver
from test_m7_native import _native
from tube_metrics import compare_force, synchronized_impulse


def _millimetres(folder: Path) -> str:
    starter = (folder / "xpull_0000.rad").read_text(encoding="ascii")
    si = f"{'kg':>20}{'m':>20}{'s':>20}"
    mm = f"{'kg':>20}{'mm':>20}{'s':>20}"
    assert starter.count(f"{si}\n{si}") == 1
    return starter.replace(f"{si}\n{si}", f"{si}\n{mm}")


def _native_mm(src: Path, dest: Path) -> dict:
    # 754 reports unequal input and work units. The rear guide also gives 312 in SI.
    history, _, _ = _native(dest, _millimetres(src), (src / "xpull_0001.rad").read_text(),
                            starter_warnings=(754, 312), timeout=360)
    listing = (dest / "xpull_0000.out").read_text(errors="replace")
    mass = float(re.search(r"TOTAL MASS AND MASS CENTER\s+-+\s+MASS\s+X\s+Y\s+Z\s+(\S+)", listing)[1])
    header = next(csv.reader([history.split(b"\n", 1)[0].decode("latin1")]))
    rows = np.loadtxt(BytesIO(history), delimiter=",", skiprows=1)
    assert np.isfinite(rows).all() and np.all(rows[:, header.index("TIME STEP")] == STEP)
    added = rows[:, header.index("ADDED MASS")]
    # TH differences of two independently summed masses can start one ulp apart.
    # No increase is allowed during the run.
    # Match TH_TO_CSV's seven significant digits when representing one ulp.
    assert added[0] in (0., -float(f"{np.spacing(mass):.6e}")) and np.all(added == added[0])
    impulse = rows[:, header.index("Z-MOMENTUM")] / 1000 + 40 * mass
    impulse[0] = 0.
    dz = {}
    for i in range(24, len(header)-4, 2):
        group, node, _, var = header[i].split()
        assert group == "rings" and int(var) == i
        assert header[i+1].split()[:2] == [group, node]
        dz[int(node)] = rows[:, i] / 1000
    z = np.mean([dz[i] for i in range(1, 41)], axis=0)
    travel = -np.mean([dz[i] for i in range(1201, 1241)], axis=0)
    return dict(time=rows[:, 0], impulse=impulse, z=z, travel=travel,
                ie=rows[:, header.index("INTERNAL ENERGY")] / 1.e6)


def _mini_mm(src: Path, dest: Path) -> dict:
    starter, engine = (dest / f"xpull_{n:04d}.rad" for n in range(2))
    starter.write_text(_millimetres(src), encoding="ascii")
    engine.write_bytes((src / engine.name).read_bytes())
    model = load_rad(starter, engine)
    assert model.nodes[-1, 2] == 180. and model.properties[1].thickness == 1.5
    model.output.dt_init = model.output.dt_max = STEP
    solver = _TraceSolver(model, SolverConfig(device="cpu", precision="float64", energy_log_every=1))
    sink = _Trace()
    run = solver.run(sink)
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    t, j, _, _, _, z, _, u, _ = np.asarray(sink.rows).T
    return dict(time=t, impulse=synchronized_impulse(t, j) / 1000, z=z / 1000,
                travel=(u-u[0]) / 1000, ie=np.array([r.internal_energy for r in run.energy_history.records]) / 1.e6)


def compare(source: Path, output: Path) -> None:
    output.mkdir(parents=True)
    for name, solve in (("native", _native_mm), ("mini", _mini_mm)):
        subdir = "native" if name == "native" else ""
        mm = solve(source / subdir, output / subdir)
        np.savez(output / f"{name}.npz", **mm)
        with np.load(source / f"{name}.npz") as data:
            si = dict(data)
        for q in (mm, si):
            np.testing.assert_allclose(q["time"], STEP*np.arange(34376), atol=5.e-10, rtol=0.)
            q.update(_bin(q["time"], q["impulse"], q["travel"], .00275))
        print(name, "peak (N), EA (J)", mm["force"].max(), _integral(mm))
        for bins in (5, 25, 275):
            pair = [dict(stroke=q["stroke"][:bins+1], force=q["force"][:bins]) for q in (mm, si)]
            dz = (mm["z"][bins*125] - si["z"][bins*125])*1.e6
            print(f"{bins*10} us, height change {dz:.7g} um, L2 vs SI {compare_force(*pair):.7%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="SI output from m10_tube_trace.py --exponent")
    parser.add_argument("output", type=Path, help="New folder for kg-mm-s decks and results")
    args = parser.parse_args()
    compare(args.source, args.output)

