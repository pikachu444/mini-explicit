# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay the punch's complete nodal traction history on the isolated slab.

OpenCourant engine/source/loads/general/force.F90:226-241,298-320
uses the current force for acceleration and both endpoints for work.
This diagnostic fixes the loading, so it excludes contact feedback.
"""

from __future__ import annotations

import csv
from functools import cache
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from m10_replay import ReplaySolver
from miniexp import SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _floats, _ints, _native
from test_m12b_indent import DECKS

TOP = range(166, 193)
CFG = SolverConfig(device="cpu", precision="float64", energy_log_every=1)
CFL = .05


@cache
def _source() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model = load_rad(DECKS / "indent_0000.rad", DECKS / "indent_0001.rad")
    model.output.cfl = CFL
    model.node_histories.clear()
    solver = ReplaySolver(model, CFG)
    samples = []

    def collect(time: float, force: np.ndarray, x: np.ndarray, v: np.ndarray) -> None:
        np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-8)
        # Views would pin all nodal fields for each replay batch.
        samples.append((time, force[165:192].copy(), x[165:192].copy(), v[165:192].copy()))

    result = solver.replay(collect, force=solver.contact_normal_force, x=solver.x, v=solver.v)
    assert result.status_code == STATUS_OK and result.reached_t_end
    t, force, x, v = map(np.stack, zip(*samples, strict=True))
    np.testing.assert_array_equal(force[[0, -2, -1]], 0.)
    assert np.max(-force[:, :, 2].sum(axis=1)) > 1.e5
    trap = _work("coupled slab", t, force, x - x[0], v)
    return t, force, trap


def _deck(time: np.ndarray, force: np.ndarray, cfl: float) -> tuple[str, str]:
    raw = (DECKS / "indent_0000.rad").read_text(encoding="ascii").replace("\nindent\n", "\nxpull\n")
    nodes = raw.split("/NODE\n")[1].split("/BRICK/1")[0].splitlines()
    slab = [row for row in nodes if 85 <= int(row[:10]) <= 192]
    assert len(slab) == 108
    rows = [raw.split("/PART/1")[0].rstrip(),
            "/PART/2" + raw.split("/PART/2")[1].split("/NODE")[0].rstrip(),
            "", "", "/NODE", *slab, "/BRICK/2" + raw.split("/BRICK/2")[1].split("/GRNOD")[0].rstrip(),
            "/GRNOD/NODE/8" + raw.split("/GRNOD/NODE/8")[1].split("/RBODY")[0].rstrip(),
            "/BCS/2" + raw.split("/BCS/2")[1].split("/FUNCT")[0].rstrip()]
    for j, node in enumerate(TOP):
        if not np.any(force[:, j]):
            continue
        rows.extend([f"/GRNOD/NODE/{node}", "surface", _ints(node)])
        for k, axis in enumerate("XYZ"):
            values = force[:, j, k]
            if not np.any(values):
                continue
            lid = node * 10 + k
            # Only trim redundant zeros outside the entire loading interval.
            active = np.flatnonzero(values)
            start, stop = int(active[0]) - 1, int(active[-1]) + 2
            rows.extend([f"/FUNCT/{lid}", "force"])
            if start:
                rows.append(_floats(0., 0.))
            rows.extend(_floats(time[i], values[i]) for i in range(start, stop))
            rows.extend([_floats(time[-1], 0.), f"/CLOAD/{lid}", "contact replay",
                         _ints(lid) + f"{axis:>10}" + _ints(0, 0, node) + " "*10 + _floats(1., 1.)])
    rows.extend(["/TH/NODE/1", "surface", "".join(f"{a:>10}" for a in ("DX", "DY", "DZ", "VX", "VY", "VZ")),
                 *(_ints(n, 0) for n in TOP), "/END"])
    engine = (DECKS / "indent_0001.rad").read_text(encoding="ascii")
    engine = engine.replace("/RUN/indent/", "/RUN/xpull/").replace(_floats(.1, 0), _floats(cfl, 0))
    return "\n".join(rows) + "\n", engine


def _work(label: str, t: np.ndarray, f: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    dt = np.diff(t)
    kick = .5 * (dt + np.r_[0., dt[:-1]])
    du = np.diff(u, axis=0)

    def integrate(df: np.ndarray, dx: np.ndarray) -> np.ndarray:
        return np.r_[0., np.cumsum(np.sum(df * dx, axis=(1, 2)))]

    midpoint = integrate(f[:-1] * kick[:, None, None], .5 * (v[1:] + v[:-1]))
    trap = integrate(.5 * (f[:-1] + f[1:]), du)
    drift = integrate(f[:-1], du)
    print(label, len(t)-1, "peak |center dz|", abs(u[:, 13, 2]).max(),
          "33/69 us midpoint/trap/drift", [np.interp([33e-6, 69e-6], t, w) for w in (midpoint, trap, drift)])
    return trap


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.parametrize("cfl", [CFL, CFL / 2])
def test_slab_replay(tmp_path: Path, cfl: float) -> None:
    """Check transfer and energy accounting. Record inter-solver response differences."""
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    folder = tmp_path / "comparison"
    source, force, coupled = _source()
    raw, _, _ = _native(folder, *_deck(source, force, cfl))
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    assert np.isfinite(data).all()
    indices = [i for i, name in enumerate(names) if name.startswith("surface")]
    assert [int(names[i].split()[1]) for i in indices] == [n for n in TOP for _ in range(6)]
    native = data[:, indices].reshape(len(data), len(TOP), 6)
    np.testing.assert_allclose(data[:, names.index("MASS")], 2700. * .08 * .024 * .03)
    np.testing.assert_array_equal(data[:, names.index("CONTACT ENERGY")], 0.)
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    assert model.output.cfl == cfl and not model.contacts
    model.node_histories.clear()
    solver = ReplaySolver(model, CFG)
    samples = []

    def collect(time: float, x: np.ndarray, v: np.ndarray) -> None:
        samples.append((time, x[-len(TOP):].copy(), v[-len(TOP):].copy()))

    result = solver.replay(collect, x=solver.x, v=solver.v)
    assert result.status_code == STATUS_OK and result.reached_t_end
    t, x, v = map(np.stack, zip(*samples, strict=True))
    energy = np.array([[e.internal_energy, e.hourglass_energy, e.kinetic_energy, e.external_work]
                       for e in result.energy_history.records])
    columns = ["INTERNAL ENERGY", "HOURGLASS ENERGY", "KINETIC ENERGY", "EXTERNAL WORK"]
    for name, time, disp, vel, values in [
        ("native", data[:, 0], native[:, :, :3], native[:, :, 3:], data[:, [names.index(n) for n in columns]]),
        ("mini", t, x - x[0], v, energy),
    ]:
        assert time[0] == 0. and time[-1] > 69.e-6 and np.all(np.diff(time) > 0.)
        sampled = np.stack([np.interp(time, source, y) for y in force.reshape(len(source), -1).T], axis=1)
        trap = _work(name, time, sampled.reshape(disp.shape), disp, vel)
        # The half-step KE offset is O(dt). Apply M12b's peak-work balance
        # bound, leaving the physical response disagreement visible.
        limit = .05 * np.max(np.abs(values[:, 3]))
        assert np.max(np.abs(values[:, :3].sum(axis=1) - values[:, 3])) <= limit
        assert np.max(np.abs(trap - values[:, 3])) <= limit
        if name == "mini":
            assert np.max(np.abs(trap - np.interp(time, source, coupled))) <= limit
        for instant in (33.e-6, 69.e-6):
            e = np.array([np.interp(instant, time, y) for y in values.T])
            print(name, instant, "IE HG KE W", e, "total", e[:3].sum(),
                  "trap - W", np.interp(instant, time, trap) - e[3])
    center = np.interp(data[:, 0], t, x[:, 13, 2] - x[0, 13, 2])
    print("max |dz difference|", abs(center - native[:, 13, 2]).max())
