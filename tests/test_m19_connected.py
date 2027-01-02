# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CRA2V44, first Engine only. See docs/m19_connected.md for the missing link.

OpenCourant qa-tests/miniqa/RESTART/cra2/data/CRA2V44_000[01].rad,
engine/source/input/freform.F and engine/source/output/th/{bcs1th,thnod}.F.
"""

from __future__ import annotations

import csv
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from examples.bench_m13 import _peak_ram
from miniexp import Solver, SolverConfig
from miniexp.io.rad import load_rad
from m19_native import check_result, sample_vram
from test_m7_native import ROOT, _native

QA = Path(os.environ.get("OPENCOURANT_SOURCE", Path(__file__).resolve().parents[2] / "OpenCourant")) / (
    "qa-tests/miniqa/RESTART/cra2/data"
)
SUPPORT = range(49, 850, 50)
GAUGE = (1, 17, 33)


def _diagnostic(linked: bool) -> tuple[str, str]:
    """Patch only the pinned QA text. The solver's reader handles all card parsing."""
    starter, engine = (QA / f"CRA2V44_{n:04d}.rad" for n in (0, 1))
    if not starter.is_file() or not engine.is_file():
        pytest.skip("Set OPENCOURANT_SOURCE to the b86362f checkout")
    source, run_source = [p.read_bytes().replace(b"\r\n", b"\n") for p in (starter, engine)]
    assert sha256(source).hexdigest() == "e0379ad27fc20191d414a85883ce1e50b7d91e63484e1365fecfcc954289adeb"
    assert sha256(run_source).hexdigest() == "a3b7ed8b9a9435a5d64b4cb190f4bd4eb05d85fd6c0083c798fcf38e2e83c9cc"
    rows = source.decode("ascii").splitlines()
    # Physical source line numbers in b86362f. Keep every node including the
    # 17 unused ones, the original connectivity and all nonzero coefficients.
    rows[20] = "xpull"
    for n in (60, 73, 86):
        rows[n - 1] = rows[n - 1].removesuffix(f"{0:20}")
    for n in (991, 1191, 1583):
        rows[n - 1] = rows[n - 1].removesuffix(f"{0:10}")
    for n in (1786, 1795, 1804):
        rows[n - 1] = rows[n - 1].replace(f"{0:10}{0:10}", f"{1:10}{2:10}", 1)
        rows[n + 3] = rows[n + 3].replace(f"{0:10}", f"{3:10}", 1)
    # Control block including the copyright-only include, zero thermal rows,
    # and original TH selections are replaced in this local diagnostic only.
    out = [line for n, line in enumerate(rows, 1)
           if n < 1840 and not 31 <= n <= 56 and n not in (68, 81, 94)]
    for idx, title, channel, ids in ((1, "support", "REACX", SUPPORT), (2, "gauge", "DX", GAUGE)):
        out.extend([f"/TH/NODE/{idx}", title, f"{channel:>10}", *(f"{i:10}{0:10}" for i in ids)])
    lines = run_source.decode("ascii").splitlines()
    run = lines[:3] + ["/RUN/xpull/1", f"{2.5:20}", "/TFILE", f"{.05:20}", "/ANIM/DT", f"{0:20}{2:20}"]
    if linked:
        run.extend(lines[lines.index("/VEL/TRA/XYZ"):])
    return "\n".join([*out, "/END", ""]), "\n".join([*run, "/END", ""])


@pytest.mark.host
def test_cra2_link_rejected(tmp_path: Path) -> None:
    starter, engine = _diagnostic(True)
    (tmp_path / "xpull_0000.rad").write_text(starter, encoding="ascii")
    (tmp_path / "xpull_0001.rad").write_text(engine, encoding="ascii")
    with pytest.warns(UserWarning, match="Iplas=0"), pytest.raises(ValueError, match="/VEL/TRA/XYZ"):
        load_rad(tmp_path / "xpull_0000.rad")


@pytest.fixture(scope="module")
def free_edge(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, np.ndarray]:
    if not all((ROOT / "exec" / f"{name}_win64.exe").is_file()
               for name in ("starter", "engine", "anim_to_vtk", "th_to_csv")):
        pytest.skip("OpenCourant tools unavailable")
    path = tmp_path_factory.mktemp("cra2") / "free"
    # Each omitted all-zero thermal row produces exactly one missing-card warning.
    raw, _, cycles = _native(path, *_diagnostic(False), starter_warnings=(100217,) * 3)
    log = (path / "xpull_0000.out").read_text(errors="replace")
    assert "500927.9833484" in log and log.count("1       2       2       3       0       0") == 3
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    assert names[:10] == ["time", "INTERNAL ENERGY", "KINETIC ENERGY", "X-MOMENTUM", "Y-MOMENTUM",
                          "Z-MOMENTUM", "MASS", "TIME STEP", "ROTATION ENERGY", "EXTERNAL WORK"]
    assert names[12] == "HOURGLASS ENERGY"
    assert [s.split()[:2] for s in names[24:]] == (
        [["support", str(i)] for i in SUPPORT] + [["gauge", str(i)] for i in GAUGE])
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    assert cycles > len(data) >= 50 and np.all(np.isfinite(data)) and np.all(data[:, 7] > 0)
    assert data[0, 0] == 0 and np.all(np.diff(data[:, 0]) > 0) and 2.45 <= data[-1, 0] <= 2.5
    np.testing.assert_allclose(data[:, 6], 500927.9833484, rtol=1e-6)
    return path, data


class _FreeEdgeMismatch(AssertionError):
    """Measured CRA2 response discrepancy, distinct from setup or safety errors."""


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.xfail(strict=True, raises=_FreeEdgeMismatch, reason="CRA2 disconnected drive, docs/m19_connected.md")
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_cra2_free_edge(free_edge: tuple[Path, np.ndarray], device: str, precision: str) -> None:
    path, data = free_edge
    memory = {}
    with sample_vram(device, memory):
        start = perf_counter()
        with pytest.warns(UserWarning, match="Iplas=0"):
            model = load_rad(path / "xpull_0000.rad")
        assert model.num_nodes == 850 and model.output.cfl == .9
        result = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)).run()
        elapsed = perf_counter() - start
    check_result(result, device, precision)
    assert result.final_time == 2.5 and result.omega is not None
    np.testing.assert_array_equal(model.node_ids, np.arange(1, 851))
    np.testing.assert_allclose(result.mass.sum(), 500927.9833484, rtol=1e-6)
    np.testing.assert_array_equal(result.mass[49::50], 0.)
    records = result.energy_history.records
    t = np.array([r.time for r in records])
    clock = data[:, 0]
    assert t[0] == 0 and np.all(np.diff(t) > 0) and t[-1] >= clock[-1]
    nodes = {i: [] for i in (*SUPPORT, *GAUGE)}
    for sample in result.node_history:
        nodes[sample.node_id].append(sample)
    for series in nodes.values():
        np.testing.assert_array_equal([s.time for s in series], t)

    # REACX includes the next kick. Compare mean reaction on the original
    # native time bins, without extrapolating the incomplete final bin.
    kicks = clock + data[:, 7]
    assert np.all(np.diff(kicks) > 0)
    reference = np.interp(clock, np.r_[0., kicks], np.r_[0., data[:, 24:41].sum(axis=1)])
    impulses = np.sum([[s.impulse[0] for s in nodes[i]] for i in SUPPORT], axis=0)
    # No mass loss or applied loads. Compare the last staggered velocity
    # directly to all recorded X support kicks through the final drift.
    drive, = model.initial_velocities
    np.testing.assert_array_equal(model.node_ids[drive.node_indices], np.arange(1, 802, 50))
    assert drive.vx == 5.
    dp = result.mass @ result.v[:, 0] - drive.vx * result.mass[drive.node_indices].sum()
    hg_ratio = max(abs(r.hourglass_energy) for r in records) / max(abs(r.internal_energy) for r in records)
    assert np.isfinite([dp, impulses[-1], hg_ratio]).all()
    print("CRA2 balance", device, precision, "dP", dp, "J", impulses[-1], "gap", dp - impulses[-1],
          "HG/peak IE", hg_ratio, "native", max(abs(data[:, 12])) / max(abs(data[:, 1])))
    balance_rtol = 1e-5 if precision == "float32" else 1e-10
    assert abs(dp - impulses[-1]) <= balance_rtol * abs(impulses[-1])
    observed = np.interp(clock, t, impulses)
    force, target = (np.diff(trace) / np.diff(clock) for trace in (observed, reference))
    peak, ref_peak = (clock[1:][np.argmax(abs(f))] for f in (force, target))
    dx = np.column_stack([np.interp(clock, t, [s.displacement[0] for s in nodes[i]]) for i in GAUGE])
    disp = np.max(abs(dx - data[:, 41:]), axis=0) / np.max(abs(data[:, 41:]), axis=0)
    ie = np.interp(clock, t, [r.internal_energy for r in records])
    total = np.array([r.total_energy for r in records])
    native_total = data[:, [1, 2, 8, 12]].sum(axis=1) - data[:, 9]
    errors = np.array([np.max(abs(force - target)) / np.max(abs(target)),
                       np.linalg.norm(force - target) / np.linalg.norm(target),
                       abs(observed[-1] / reference[-1] - 1), *disp,
                       np.max(abs(ie - data[:, 1])) / np.max(abs(data[:, 1])),
                       np.max(abs(total / total[0] - 1)), np.max(abs(native_total / native_total[0] - 1)),
                       abs(peak - ref_peak)])
    print("CRA2", device, precision, records[-1].cycle, elapsed, _peak_ram(), memory,
          "peaks", peak, ref_peak, "impulse", observed[-1], reference[-1],
          "IE", ie[-1], data[-1, 1], "DX", dx[-1], "errors", errors)
    assert np.isfinite(errors).all()
    limit = np.array([.05] * 6 + [.03, .01, .01, 2 * max(np.diff(clock).max(), np.diff(t).max())])
    # Only the measured pattern is deferred. A changed discrepancy, a new
    # conservation error or a peak-time mismatch must fail independently.
    affected = [0, 1, 2, 4, 5, 6]
    outside = np.flatnonzero(errors > limit)
    if np.array_equal(outside, affected) and np.allclose(
        errors[affected], [.14944, .10099, .07491, .28827, .17697, .06866], rtol=.005, atol=0.
    ):
        raise _FreeEdgeMismatch(errors)
    assert not outside.size, errors
