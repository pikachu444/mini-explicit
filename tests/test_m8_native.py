# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant starter/source/properties/truss/hm_read_prop02.F
# OpenCourant starter/source/properties/beam/hm_read_prop03.F
# OpenCourant starter/source/properties/spring/hm_read_prop04.F
# OpenCourant starter/source/properties/spring/hm_read_prop13.F
# OpenCourant engine/source/output/sortie_main.F

"""Identical Starter and Engine decks for four two-node formulations."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from miniexp import Solver, SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _floats, _ints, _native

pytestmark = [
    pytest.mark.native,
    pytest.mark.skipif(
        not all((ROOT / "exec" / f"{name}_win64.exe").is_file()
                for name in ("starter", "engine", "th_to_csv", "anim_to_vtk")),
        reason="OpenCourant solver or output converter unavailable",
    ),
]


def _deck(kind: int) -> tuple[str, str]:
    f, i = _floats, _ints
    blank = " " * 10
    units = "                  kg                   m                   s"
    material = kind in (2, 3)
    rotational = kind in (3, 13)
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "bar", i(1, int(material)), f"/PROP/TYPE{kind}/1", "section",
    ]
    if kind == 2:
        rows.append(f(.01, 0))
    elif kind == 3:
        rows.extend([blank + i(4), f(0, .01), f(.01, 1e-5, 8e-6, 1.8e-5), blank + i(0)])
    else:
        if kind == 4:
            rows.append(f(2) + 3 * blank + i(0, 0, 0))
        else:
            rows.append(f(2, .5) + i(0, 0, 0, 0, 0, 0))
        stiffness = (1e4,) if kind == 4 else (1e4, 8e3, 6e3, 500, 600, 700)
        for k in stiffness:
            rows.extend([f(k, 0, 0, 0, 0), i(0, 0, 0, 0, 0) + blank + f(0, 0), f(0, 0, 0, 0)])
        if kind == 13:
            rows.extend([f(0, 0, 0) + i(0)] + [f(0, 0, 0, 0)] * 6)
    if material:
        rows.extend(["/MAT/LAW1/1", "elastic", f(1000), f(1e9, .3)])

    # The tip starts at the origin so single precision resolves small deflections.
    count = 4 if kind == 3 else 1
    rows.append("/NODE")
    rows.extend(i(j + 1) + f(j / count - 1, 0, 0) for j in range(count + 1))
    rows.append({2: "/TRUSS/1", 3: "/BEAM/1"}.get(kind, "/SPRING/1"))
    suffix = i(0) + f(0, 1, 0) if kind == 3 else ""
    rows.extend(i(j, j, j + 1) + suffix for j in range(1, count + 1))
    velocity = {3: (0, 1, 0), 13: (.5, 1, .25)}.get(kind, (1, 0, 0))
    rows.extend([
        "/GRNOD/NODE/1", "root", i(1), "/GRNOD/NODE/2", "tip", i(count + 1),
        "/BCS/1", "clamp", ("   111 111" if rotational else "   111 000") + i(0, 1),
        "/INIVEL/TRA/1", "impulse", f(*velocity) + i(2), "/END",
    ])
    stop = {2: .001, 3: .0025, 4: .023, 13: .016}[kind]
    engine = ["/RUN/xpull/1", f(stop), "/TFILE", f(stop / 100), "/ANIM/DT", f(0, .095 * stop),
              "/DT", "0.01 0.0", "/PRINT/1", "/END"]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n"


@dataclass(frozen=True)
class _Reference:
    kind: int
    folder: Path
    time: np.ndarray
    kinetic: np.ndarray
    internal: np.ndarray
    frame_time: float
    tip: np.ndarray
    cycles: int
    mass: float


@pytest.fixture(scope="module", params=[2, 3, 4, 13], ids=lambda p: f"TYPE{p}")
def native_case(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> _Reference:
    kind = request.param
    folder = tmp_path_factory.mktemp(f"native_type{kind}") / "xpull"
    history, vtk, cycles = _native(folder, *_deck(kind))
    rows = list(csv.DictReader(history.decode("latin1").splitlines()))
    time = np.array([float(r["time"]) for r in rows])
    kinetic = np.array([float(r["KINETIC ENERGY"]) + float(r["ROTATION ENERGY"]) for r in rows])
    internal = np.array([float(r["INTERNAL ENERGY"]) for r in rows])
    assert cycles > 0 and len(time) > 50 and np.all(np.diff(time) > 0)
    assert kinetic[0] > 0 and internal.max() > .1 * kinetic[0]
    frame_time = float(vtk.split("TIME 1 1 double\n")[1].split()[0])
    n = 5 if kind == 3 else 2
    points = vtk.split(f"POINTS {n} float\n")[1].split("CELLS")[0]
    tip = np.fromstring(points, sep=" ").reshape(n, 3)[-1]
    assert np.linalg.norm(tip) > 0
    return _Reference(kind, folder, time, kinetic, internal, frame_time, tip, cycles, float(rows[0]["MASS"]))


class _TipHistory:
    """Keep positions at the deck's animation times to align the two clocks."""

    def __init__(self) -> None:
        self.times: list[float] = []
        self.positions: list[np.ndarray] = []

    def write_frame(self, time: float, points: np.ndarray, **kwargs) -> None:
        self.times.append(time)
        self.positions.append(points[-1].copy())

    def finalize(self, history):
        return None, None


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_bar_response(native_case: _Reference, device: str, precision: str) -> None:
    kind, folder = native_case.kind, native_case.folder
    t, ke = native_case.time, native_case.kinetic
    stamp, tip = native_case.frame_time, native_case.tip
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    samples = _TipHistory()
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    run = solver.run(output_sink=samples)
    assert run.status_code == STATUS_OK and run.reached_t_end
    assert run.mass.sum() == pytest.approx(native_case.mass, rel=1e-6)
    assert 0 < stamp < run.final_time and .95 * run.final_time < t[-1] <= run.final_time
    position = np.array([np.interp(stamp, samples.times, x) for x in np.array(samples.positions).T])
    rel_tip = np.linalg.norm(position - tip) / np.linalg.norm(tip)

    # Compare the entire response where both clocks have samples. Native TH
    # reports KE at t. Our stored velocity is staggered at t - dt_old/2.
    records = run.energy_history.records
    times = np.array([r.time for r in records])
    half = times - .5 * np.array([r.dt for r in records])
    common = t <= half[-1]
    kin = np.interp(t[common], half, [r.kinetic_energy for r in records])
    err_ke = np.max(np.abs(kin - ke[common])) / ke[0]
    # OpenCourant engine/source/elements/beam/pforc3.F calls PDAMP3 after
    # material energy accumulation. Our IE includes this dissipation.
    details = f"tip {rel_tip:.5%}, max |dKE|/KE0 {err_ke:.5%}"
    if kind != 3:
        internal = np.interp(t, times, [r.internal_energy for r in records])
        err_ie = np.max(np.abs(internal - native_case.internal)) / ke[0]
        details += f", max |dIE|/KE0 {err_ie:.5%}"
        assert err_ie < .01, details
    print(f"[TYPE{kind} {device} {precision}] OC/mini cycles {native_case.cycles}/{run.cycles}, {details}")
    assert rel_tip < .01 and err_ke < .01, details
