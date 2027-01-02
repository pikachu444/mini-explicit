# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M19 LAW28 negative input probe and separate synthetic compression control.

OpenCourant starter/source/materials/mat/mat028/hm_read_mat28.F,
engine/source/materials/mat/mat028/sigeps28.F and
engine/source/output/{reaction_forces_th,th/thnod}.F,
engine/source/constraints/general/rwall/rgwal0.F:480-507,
engine/source/engine/resol.F:6503,7701 and engine/source/output/th/thkin.F.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pytest

from examples.bench_m13 import _peak_ram
from m19_native import _run, check_result, sample_vram
from miniexp import Solver, SolverConfig
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _floats as f, _ints as i, _native


@pytest.fixture(scope="module")
def original() -> Path:
    checkout = Path(os.environ.get("OPENCOURANT_SOURCE", Path(__file__).resolve().parents[2] / "OpenCourant"))
    path = checkout / "qa-tests/miniqa/SOLIDES/TYPE6_LAW28/data/LAW28_0000.rad"
    if not path.is_file():
        pytest.skip("OpenCourant LAW28 original unavailable")
    return path


@pytest.mark.host
def test_original_and_controls_removed(tmp_path: Path, original: Path) -> None:
    path = original
    with pytest.raises(ValueError, match="/RANDOM"):
        load_rad(path)
    # Only remove the include and Starter controls before the material.
    # The unedited material must still be rejected before model construction.
    raw = path.read_bytes()
    start = raw.index(b"#include qadiags.inc")
    end = raw.index(b"/MAT/LAW28/1", start)
    diagnostic = tmp_path / path.name
    diagnostic.write_bytes(raw[:start] + raw[end:])
    with pytest.raises(ValueError, match="G=E/2"):
        load_rad(diagnostic, path.with_name("LAW28_0001.rad"))


@pytest.mark.native
def test_native_original(tmp_path: Path, original: Path) -> None:
    """Read the CC BY-NC 4.0 QA data locally, including the diagnostic include."""
    for name in ("starter", "engine", "th_to_csv"):
        if not (ROOT / "exec" / f"{name}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {name} unavailable")
    digests = {
        "LAW28_0000.rad": "b5949465feb309fc38b01fd1d3fa7887871f528086df8e69ae06b3dbe75fa411",
        "LAW28_0001.rad": "a6fb434c889a94b8df1f5a1deaff34a8860a8be60a135c8575f82503c0ffbfd9",
        "qadiags.inc": "130b846f8a588888aa1839d18a7a147c1f8f9d5c2fcf93f92ff85dac96609a26",
    }
    for name, digest in digests.items():
        raw = original.with_name(name).read_bytes()
        assert sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == digest
        (tmp_path / name).write_bytes(raw)
    _run(tmp_path, "starter", "-i", original.name)
    starter = (tmp_path / "LAW28_0000.out").read_text(errors="replace")
    assert re.findall(r"^WARNING ID\s*:\s*(\d+)", starter, re.M) == ["100214"]
    assert "TERMINATION WITH WARNING" in starter and re.search(r"^\s*0 ERROR\(S\)", starter, re.M)
    assert "FNX FNY FNZ FTX FTY FTZ" in " ".join(starter.split())
    assert "DX DY DZ VX VY VZ" in " ".join(starter.split())
    _run(tmp_path, "engine", "-i", "LAW28_0001.rad")
    engine = (tmp_path / "LAW28_0001.out").read_text(errors="replace")
    assert "NORMAL TERMINATION" in engine and float(re.search(r"FINAL TIME[ .]+(\S+)", engine)[1]) == 50
    _run(tmp_path, "th_to_csv", "LAW28T01")
    with (tmp_path / "LAW28T01.csv").open(encoding="latin1") as stream:
        header = next(csv.reader(stream))
        data = np.loadtxt(stream, delimiter=",")
    assert len(header) == data.shape[1] == 104 and np.isfinite(data).all()
    assert all("Rigid walls" in name for name in header[33:39])
    assert all("TH nodes" in name for name in header[50:])
    t = data[:, 0]
    assert t[0] == 0 and np.all(np.diff(t) > 0) and 49.5 <= t[-1] <= 50
    assert np.all(data[:, header.index("TIME STEP")] > 0)
    # RGWALT accumulates the normal impulse in FSAV(3), not force.
    # DT12 spans successive staggered velocities at t + dt/2.
    impulse = data[:, 35]
    kick = t + .5 * data[:, header.index("TIME STEP")]
    assert np.all(np.diff(kick) > 0)
    mean_force = np.diff(impulse) / np.diff(kick)
    dz = data[:, 52::6]
    np.testing.assert_array_equal(dz[:, :4], 0.)
    top = dz[:, 4:8].mean(axis=1)
    ie = data[:, header.index("INTERNAL ENERGY")]
    ke = data[:, header.index("KINETIC ENERGY")]
    hg = data[:, header.index("HOURGLASS ENERGY")]
    work = data[:, header.index("EXTERNAL WORK")]
    balance = np.max(abs(ie + ke + hg - work - ke[0])) / ke[0]
    print("original cycles", re.search(r"TOTAL NUMBER OF CYCLES\s*:\s*(\d+)", engine)[1],
          "samples", len(t), "last", t[-1], "impulse", impulse[-1], "peak mean", mean_force.max(),
          "min DZ", top.min(), t[top.argmin()], "peak IE", ie.max(), "last IE", ie[-1],
          "plastic work", data[-1, header.index("PLASTIC WORK")], "balance", balance)
    assert balance <= .02


def _synthetic() -> tuple[str, str]:
    """Aligned synthetic case in kg, mm, ms. No external deck is required."""
    units = "                  kg                  mm                  ms"
    modulus = 6.4289999
    limit = [i(1, 1, 1, 1) + f(1, 1, 1), f(0, 0, 0)]
    starter = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/MAT/LAW28/1", "aligned", f(7.80000038e-5), f(*([modulus] * 3)),
        f(*([modulus/2] * 3)), *limit, *limit,
        "/FUNCT/1", "cap", f(-1e10, 1e10), f(1e10, 1e10),
        "/PROP/TYPE6/1", "aligned", i(1, 2) + " "*10 + i(0, 0, 0, 0, 0) + f(0),
        f(1.1, .05, .1), f(0, 0, 0) + i(0, 1, 0), f(0), f(0),
        "/PART/1", "cube", i(1, 1), "/NODE",
        *(i(j) + f(x, y, z) for j, (x, y, z) in enumerate(
            ((x, y, z) for z in (0, 100) for x, y in ((0, 0), (100, 0), (100, 100), (0, 100))), 1)),
        "/BRICK/1", i(1, *range(1, 9)),
        "/GRNOD/NODE/2", "base", i(1, 2, 3, 4), "/BCS/1", "base", "   001 000" + i(0, 2),
        "/GRNOD/NODE/3", "drive", i(5, 6, 7, 8),
        "/FUNCT/2", "compression", f(0, 0), f(10, -.05), f(40, -.05), f(50, 0),
        "/IMPVEL/1", "drive", i(2) + "         Z" + i(0, 0, 3), f(1, 1),
        "/TH/NODE/1", "support", "REACZ", *(i(j, 0) for j in range(1, 5)),
        "/TH/NODE/2", "top", "DZ", *(i(j, 0) for j in range(5, 9)), "/END",
    ]
    engine = ["/RUN/xpull/1", f(50), "/TFILE", f(.5), "/ANIM/DT", f(0, 25),
              "/DT", f(.05, 0), "/END"]
    return "\n".join(starter)+"\n", "\n".join(engine)+"\n"


@pytest.mark.host
def test_synthetic_control(tmp_path: Path) -> None:
    for n, deck in enumerate(_synthetic()):
        (tmp_path / f"xpull_{n:04d}.rad").write_text(deck, encoding="ascii")
    model = load_rad(tmp_path / "xpull_0000.rad")
    assert model.output.t_end == 50 and model.output.cfl == .05
    assert len(model.node_ids) == 8 and len(model.node_histories) == 2
    assert model.motions[0].axis == 2


@dataclass
class _Trace:
    t: np.ndarray
    dz: np.ndarray
    impulse: np.ndarray
    internal: np.ndarray
    work: np.ndarray
    mechanical: np.ndarray

    def balance(self) -> float:
        assert self.t[0] == 0 and np.all(np.diff(self.t) > 0)
        assert all(np.isfinite(field).all() for field in vars(self).values())
        return np.max(np.abs(self.mechanical - self.work)) / np.max(np.abs(self.work))


@pytest.fixture(scope="module")
def control(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, _Trace]:
    for name in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{name}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {name} unavailable")
    folder = tmp_path_factory.mktemp("m19part") / "control"
    start = perf_counter()
    raw, _, cycles = _native(folder, *_synthetic())
    print("native incl. converters", perf_counter() - start)
    for path in sorted(folder.glob("*.out")):
        for line in path.read_text(errors="replace").splitlines():
            if "MEMORY USAGE " in line or "TOTAL MEMORY USED" in line:
                print(line.strip())
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    assert np.isfinite(data).all()
    t, dt = data[:, 0], data[:, names.index("TIME STEP")]
    assert cycles >= len(t) == 100 and np.all(dt > 0) and 49.5 <= t[-1] <= 50
    np.testing.assert_allclose(data[:, names.index("MASS")], 78.0000038, rtol=1e-6)
    np.testing.assert_array_equal(data[:, names.index("ADDED MASS")], 0)
    support = data[:, [j for j, name in enumerate(names) if name.startswith("support ")]]
    top = data[:, [j for j, name in enumerate(names) if name.startswith("top ")]]
    assert support.shape[1] == top.shape[1] == 4
    # Native REACZ includes the upcoming kick. Relabel at its drift endpoint.
    assert np.all(np.diff(t + dt) > 0)
    impulse = np.interp(t, np.r_[0., t + dt], np.r_[0., support.sum(axis=1)])
    internal = data[:, names.index("INTERNAL ENERGY")]
    mechanical = internal + data[:, names.index("KINETIC ENERGY")] + data[:, names.index("HOURGLASS ENERGY")]
    trace = _Trace(t, top.mean(axis=1), impulse, internal, data[:, names.index("EXTERNAL WORK")], mechanical)
    print("native control", cycles, t[-1], trace.dz[-1], impulse[-1], internal[-1], trace.balance())
    assert trace.dz[-1] == pytest.approx(-2., rel=.05)
    assert internal[-1] == pytest.approx(.5 * 6.4289999 * 100 * 2**2, rel=.03)
    assert trace.balance() <= .02
    return folder, trace


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_synthetic_compression(control: tuple[Path, _Trace], device: str, precision: str) -> None:
    folder, reference = control
    memory = {}
    with sample_vram(device, memory):
        start = perf_counter()
        model = load_rad(folder / "xpull_0000.rad")
        solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
        result = solver.run()
        elapsed = perf_counter() - start
    check_result(result, device, precision)
    assert result.final_time == 50
    records = result.energy_history.records
    t = np.array([r.time for r in records])
    nodes = {j: [] for j in range(1, 9)}
    for sample in result.node_history:
        nodes[sample.node_id].append(sample)
    for rows in nodes.values():
        np.testing.assert_array_equal([s.time for s in rows], t)
    support = np.sum([[s.impulse[2] for s in nodes[j]] for j in range(1, 5)], axis=0)
    top = np.mean([[s.displacement[2] for s in nodes[j]] for j in range(5, 9)], axis=0)
    trace = _Trace(t, top, support, np.array([r.internal_energy for r in records]),
                   np.array([r.external_work for r in records]),
                   np.array([r.internal_energy + r.kinetic_energy + r.hourglass_energy for r in records]))
    balance = trace.balance()
    # Compare interval means on the native clock, never instantaneous force
    # against impulse. Velocity in KE lags the drift by half a time step.
    clock = reference.t
    assert t[0] <= clock[0] and t[-1] >= clock[-1]

    # Half travel is the unique interior event on the monotone loading ramp.
    def half_travel(curve: _Trace) -> float:
        index = np.flatnonzero(curve.dz <= -1.)[0]
        assert index > 0
        pair = slice(index - 1, index + 1)
        return float(np.interp(1., -curve.dz[pair], curve.t[pair]))

    event = half_travel(trace)
    native_event = half_travel(reference)
    assert abs(event - native_event) <= 2 * model.output.dt_history

    def error(values: np.ndarray, target: np.ndarray) -> float:
        return np.max(np.abs(values - target)) / np.max(np.abs(target))

    force = np.diff(np.interp(clock, t, support)) / np.diff(clock)
    target = np.diff(reference.impulse) / np.diff(clock)
    errors = (error(force, target), error(np.interp(clock, t, top), reference.dz),
              error(np.interp(clock, t, trace.internal), reference.internal))
    print("control", device, precision, len(t), top[-1], support[-1], trace.internal[-1],
          "force peaks", force.max(), target.max(), "errors", errors, "balance", balance,
          "events", event, native_event, "seconds", elapsed, "peak RAM", _peak_ram(), memory)
    assert balance <= .02 and np.all(np.array(errors) <= [.05, .05, .03])
