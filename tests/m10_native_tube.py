# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native square-tube reference on the same 1,200-quad deck as mini.

OpenCourant engine/source/output/anim/generate/genani.F,
engine/source/output/th/hist2.F, engine/source/constraints/general/rwall/rgwall.F,
engine/source/engine/resol.F and engine/source/interfaces/int07/i7dst3.F.
"""

from __future__ import annotations

import csv
from pathlib import Path
import re
from struct import Struct

import numpy as np
import pytest
from scipy.spatial import cKDTree

from examples.m10_tube import THICKNESS, tube_deck
from miniexp.io.rad import load_rad
from test_m7_native import _native
from tube_metrics import _geometry, compare_force


def _native_frames(
    folder: Path, times: np.ndarray, nodes: np.ndarray, conn: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode only this deck's no-skew, 2D ANIM layout, checking each drift."""
    # genani.F:1127–1248. Three 81-byte titles, ten flags, eight counts.
    # The single wall contributes its marker plus four plane corners, and
    # two display elements. Neither is part of the physical shell surface.
    header = Struct(">if243x10i8i")
    nn, ne = len(nodes), len(conn)
    cell_offset = header.size + 12 * (nn + 5)
    live_offset = cell_offset + 16 * (ne + 2)
    batch, pressure, travel, folds = [], [], [], []
    assert len(list(folder.glob("xpullA*"))) == len(times)
    for step, t in enumerate(times):
        data = (folder / f"xpullA{step + 1:03d}").read_bytes()
        magic, stamp, *flags = header.unpack_from(data)
        assert magic == 21548 and flags[-8:] == [nn + 5, ne + 2, 2, 0, 0, 0, 0, 0]
        assert abs(stamp - t) <= 6e-10  # TH converter rounds to 7 significant digits.
        xyz = np.frombuffer(data, ">f4", 3 * nn, header.size).reshape(-1, 3)
        if step == 0:
            # Native repartitioning changes both node and face order. Check
            # the entire oriented connectivity before reusing its permutation.
            _, order = cKDTree(xyz).query(nodes)
            np.testing.assert_array_equal(np.sort(order), np.arange(nn))
            np.testing.assert_array_equal(xyz[order], nodes.astype(np.float32))
            cells = np.frombuffer(data, ">i4", 4 * ne, cell_offset).reshape(-1, 4)
            mapped = np.argsort(order)[cells]
            assert sorted(map(tuple, mapped)) == sorted(map(tuple, conn))
            connectivity = data[cell_offset:live_offset]
        assert data[cell_offset:live_offset] == connectivity
        assert data[live_offset:live_offset + ne] == b"\x01" * ne
        points = xyz[order].astype(np.float64)
        assert np.isfinite(points).all() and points[-40:, 2].min() > THICKNESS
        travel.append(points[-40:, 2].mean())
        centers = points.reshape(-1, 40, 3)[:, 5::10, 2]
        backwards = np.diff(centers, axis=0) < 0.
        folds.append((backwards & ~np.vstack((np.zeros((1, 4), bool), backwards[:-1]))).sum(axis=0))
        batch.append(points)
        if len(batch) == 33 or step == len(times) - 1:
            pressure.extend(_geometry(batch, conn)[1:])
            batch = batch[-1:]
    return travel[0] - np.asarray(travel), np.asarray(folds), np.asarray(pressure)


def _bin(time: np.ndarray, impulse: np.ndarray, travel: np.ndarray, end: float) -> dict[str, np.ndarray]:
    """Use full 10 µs bins and the shared fraction of the last bin."""
    clock = np.linspace(0., .00275, 276)
    assert clock[-2] < end <= min(clock[-1], time[-1])
    clock[-1] = end
    return dict(force=np.diff(np.interp(clock, time, impulse)) / np.diff(clock),
                stroke=np.interp(clock, time, travel))


def _integral(data: dict[str, np.ndarray]) -> float:
    return float(data["force"] @ np.diff(np.clip(data["stroke"], .018, .09)))


def _read_reference(folder: Path, history: bytes, cycles: int) -> dict[str, np.ndarray]:
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    starter, engine = ((folder / f"xpull_{n:04d}.out").read_text(errors="replace") for n in (0, 1))
    assert "DE-ACTIVATED FROM INTERFACE" not in engine
    assert "40 INCOMPATIBLE KINEMATIC CONDITIONS" in starter
    for label, expected in (
        ("TOTAL ADDED MASS", 16.), ("MINIMUM GAP", THICKNESS), ("STIFFNESS FACTOR", 1.),
        ("CRITICAL DAMPING FACTOR", .05), ("NUMBER OF INTEGRATION POINTS", 4),
        ("SHELL FORMULATION FLAG", 24), ("PLASTICITY FORMULATION FLAG", 1),
        ("SHELL NUMERICAL DAMPING", .015), ("SHELL THICKNESS", THICKNESS),
        ("THICKNESS VARIATION FLAG", 0), ("SHEAR AREA REDUCTION FACTOR", 5/6),
    ):
        match = re.search(rf"^ +{label}[. =]+([0-9.eE+-]+) *$", starter, re.M)
        assert match and float(match[1]) == pytest.approx(expected), label
    rows = list(csv.DictReader(history.decode("latin1").splitlines()))

    def column(name: str) -> np.ndarray:
        values = np.array([float(row[name]) for row in rows])
        assert len(values) == cycles and np.isfinite(values).all()
        return values

    t = column("time")
    assert t[0] == 0. and np.all(np.diff(t) > 0.)
    assert t[-1] <= model.output.t_end <= t[-1] + column("TIME STEP")[-1]
    assert not np.any(column("ADDED MASS"))
    mass = float(re.search(r"TOTAL MASS AND MASS CENTER\s+-+\s+MASS\s+X\s+Y\s+Z\s+(\S+)", starter)[1])
    np.testing.assert_allclose(column("MASS"), mass, rtol=1e-6)
    # RESOL applies the wall before the very first TH record. The bottom
    # ring has already stopped at t=0. Use pre-impact momentum for the
    # left endpoint, preserving that instantaneous impulse in bin one.
    impulse = column("Z-MOMENTUM") + 40. * mass
    assert impulse[0] > 0.
    print(f"Native initial ring impulse {impulse[0]:.9g} N s")
    impulse[0] = 0.
    ke = column("KINETIC ENERGY") + column("ROTATION ENERGY")
    ie, hg = column("INTERNAL ENERGY"), column("HOURGLASS ENERGY")
    # hist2.F:299–329 includes the contact channels once in CONTACT ENERGY.
    balance = (ke + ie + hg + column("CONTACT ENERGY") - column("EXTERNAL WORK")) / (800. * mass)
    travel, folds, compression = _native_frames(folder, t, model.nodes, model.build_element_blocks()[0].conn)
    result = dict(time=t, impulse=impulse, travel=travel, balance=balance, ke=ke, ie=ie,
                  hg=hg, folds=folds, compression=compression, **_bin(t, impulse, travel, t[-1]))
    ea = _integral(result)
    active = compression > 0.
    # Use the same late-contact requirement as the mini observer. A single
    # early collision cannot establish sustained self-contact.
    elastic = column("ELASTIC CONTACT ENERGY")[1:]
    assert np.any(active & (elastic > 0.) & (t[1:] >= .002))
    assert ie[-1] > 0. and abs(hg[-1] / ie[-1]) <= .05
    order = np.argsort(compression[active])
    duration = np.cumsum(np.diff(t)[active][order])
    p95 = compression[active][order][np.searchsorted(duration, .95 * duration[-1])]
    print(f"Native tube {cycles} cycles, peak {result['force'].max():.6f} N, "
          f"mean {ea/.072:.6f} N, EA {ea:.6f} J, folds {folds[-1]}, "
          f"p/g {compression.max():.8f}, p95 {p95:.8f}, contact {duration[-1]*1e6:.6f} us, "
          f"balance error {abs(balance-1.).max():.8%}, final stroke {travel[-1]*1e3:.6f} mm")
    np.savez(folder / "native.npz", **result)
    assert travel[-1] >= .09 and np.all(np.diff(result["stroke"]) > 0.)
    assert np.median(folds[-1]) >= 2 and np.any(np.median(folds, axis=1) == 1)
    assert compression.max() <= .35 and p95 <= .20 and abs(balance - 1.).max() <= .03
    return result


def collect_native_tube(folder: Path) -> dict[str, np.ndarray]:
    # Warning 312 refers to the guided rear nodes in the wall set. They
    # have free axial motion and remain strictly clear in every frame.
    history, _, cycles = _native(folder, *tube_deck(), starter_warnings=(312,), timeout=300)
    return _read_reference(folder, history, cycles)


def compare_tube(ref: dict[str, np.ndarray], run: dict[str, np.ndarray]) -> dict[str, float]:
    """Compare on the native terminal clock without any phase or amplitude fit."""
    aligned = _bin(run["time"], run["impulse"], run["travel"], ref["time"][-1])
    ea, ref_ea = _integral(aligned), _integral(ref)
    q = dict(peak=abs(aligned["force"].max() / ref["force"].max() - 1.),
             mean=abs((ea / .072) / (ref_ea / .072) - 1.), ea=abs(ea / ref_ea - 1.),
             l2=compare_force(aligned, ref),
             folds=abs(np.median(run["folds"][-1]) - np.median(ref["folds"][-1])))
    print("Native tube errors " + " ".join(f"{key}={v:.9g}" for key, v in q.items()))
    return q
