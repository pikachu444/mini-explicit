# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Identical-deck axial tension with imposed velocity or displacement.

OpenCourant engine/source/engine/resol.F:7317,7573–7660,8530,
engine/source/output/{reaction_forces_th,th/bcs1th,th/thnod}.F and
engine/source/constraints/general/impvel/fixvel.F.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pytest

from miniexp import Solver, SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _floats, _native

DECKS = Path(__file__).resolve().parents[1] / "examples" / "m12_tension"
SPEED = .05
STIFFNESS = 1.e7  # EA/L, SI
RELATIVE_LIMITS = {"DX": .002, "VX": .001, "drive impulse": .02, "support impulse": .02,
                   "work": .02, "internal energy": .02, "mean force": .03}


@pytest.mark.host
@pytest.mark.parametrize("card", ["impvel", "impdisp"])
def test_tension_input(card: str) -> None:
    model = load_rad(DECKS / card / "xpull_0000.rad")
    assert model.output.t_end == .02
    assert len(model.motions) == 1
    motion, = model.motions
    assert motion.kind == ("velocity" if card == "impvel" else "displacement")
    assert motion.axis == 0
    np.testing.assert_array_equal(model.node_ids[motion.node_indices], [41, 42, 43, 44])
    assert len(model.node_histories) == 2


@dataclass
class Trace:
    time: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    impulse: np.ndarray
    support: np.ndarray
    work: np.ndarray
    internal: np.ndarray
    mechanical: np.ndarray

    def increment(self, data: np.ndarray) -> float:
        # Exclude the discrete velocity jump at startup from refinement.
        start, end = np.interp([.01, .01995], self.time, data)
        return end - start


def _reference(folder: Path, card: str, cfl: float) -> Trace:
    starter = (DECKS / card / "xpull_0000.rad").read_text(encoding="ascii")
    engine = (DECKS / card / "xpull_0001.rad").read_text(encoding="ascii")
    engine = engine.replace(_floats(.1, 0), _floats(cfl, 0))
    raw, _, cycles = _native(folder, starter, engine)
    log = (folder / "xpull_0000.out").read_text(errors="replace")
    assert re.search(rf"^ +N{card.upper()}:.* +1 *$", log, re.M)
    assert re.findall(r"^ +(\d+) +0 +0 +X +1 +0 +", log, re.M) == ["41", "42", "43", "44"]
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    assert np.isfinite(data).all()
    t, dt = data[:, 0], data[:, names.index("TIME STEP")]
    assert cycles >= len(t) - 1 and .01995 <= t[-1] <= .02
    assert t[0] == 0. and np.all(np.diff(t) > 0.) and np.all(dt > 0.)
    np.testing.assert_allclose(data[:, names.index("MASS")], 10.)
    np.testing.assert_array_equal(data[:, names.index("ADDED MASS")], 0.)
    support = data[:, [j for j, n in enumerate(names) if n.startswith("support ")]]
    end = data[:, [j for j, n in enumerate(names) if n.startswith("end ")]]
    assert support.shape[1] == 4 and end.shape[1] == 12

    # REACX is cumulative impulse through the upcoming kick. The initial
    # sample already contains m_end * SPEED. Label each by the drift end.
    def align(reaction: np.ndarray) -> np.ndarray:
        return np.interp(t, np.r_[0., t + dt], np.r_[0., reaction.sum(axis=1)])

    assert end[0, 2::3].sum() == pytest.approx(.5 * SPEED)
    internal = data[:, names.index("INTERNAL ENERGY")]
    mechanical = internal + data[:, names.index("KINETIC ENERGY")] + data[:, names.index("HOURGLASS ENERGY")]
    return Trace(t, end[:, 0::3].mean(axis=1), end[:, 1::3].mean(axis=1),
                 align(end[:, 2::3]), align(support), data[:, names.index("EXTERNAL WORK")],
                 internal, mechanical)


@pytest.fixture(scope="module", params=("impvel", "impdisp"))
def reference(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
              ) -> list[tuple[Path, float, Trace]]:
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    base = tmp_path_factory.mktemp(request.param)
    return [(base / str(cfl), cfl, _reference(base / str(cfl), request.param, cfl))
            for cfl in (.2, .1, .05)]


def _mini(folder: Path, cfl: float, device: str, precision: str) -> Trace:
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    assert model.output.cfl == cfl
    result = Solver(model, SolverConfig(device=device, precision=precision,
                                        allow_cpu_fallback=False)).run()
    assert result.status_code == STATUS_OK and result.reached_t_end and result.final_time == .02
    energy = result.energy_history.records
    t = np.array([e.time for e in energy])
    nodes = {i: [] for i in (1, 2, 3, 4, 41, 42, 43, 44)}
    for s in result.node_history:
        nodes[s.node_id].append(s)
    for samples in nodes.values():
        np.testing.assert_array_equal([s.time for s in samples], t)
    support = np.sum([[s.impulse[0] for s in nodes[i]] for i in range(1, 5)], axis=0)
    end = np.sum([[(s.displacement[0], s.velocity[0], s.impulse[0])
                   for s in nodes[i]] for i in range(41, 45)], axis=0)
    return Trace(t, end[:, 0]/4, end[:, 1]/4, end[:, 2], support,
                 np.array([e.external_work for e in energy]), np.array([e.internal_energy for e in energy]),
                 np.array([e.internal_energy + e.hourglass_energy + e.kinetic_energy for e in energy]))


def _metrics(trace: Trace, end: float) -> np.ndarray:
    t = trace.time
    assert np.all(np.diff(t) > 0.) and t[-1] >= end
    # Two wave transit times per window suppress the startup oscillation.
    edges = np.r_[np.arange(10) * .002, end]
    mean_force = np.diff(np.interp(edges, t, trace.impulse)) / np.diff(edges)
    target = STIFFNESS * np.interp(.5 * (edges[:-1] + edges[1:]), t, trace.displacement)
    curve_error = np.max(np.abs(mean_force - target)) / (STIFFNESS * SPEED * end)
    assert curve_error <= .08
    # The velocity in KE lags the displacement by half the last drift.
    balance = np.interp(end, t, trace.mechanical - trace.work) / (.5 * STIFFNESS * (SPEED * end)**2)
    print(f"curve error={curve_error:.6g} energy residual={balance:.6g}")
    assert abs(balance) <= .02
    impulse = np.interp(end, t, trace.impulse)
    force = (impulse - np.interp(.015, t, trace.impulse)) / (end - .015)
    return np.array([np.interp(end, t, trace.displacement), np.interp(end, t, trace.velocity),
                     impulse, -np.interp(end, t, trace.support), np.interp(end, t, trace.work),
                     np.interp(end, t, trace.internal), force])


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_tension(reference: list[tuple[Path, float, Trace]], device: str, precision: str) -> None:
    gaps = []
    residuals = []
    corrected = []
    for folder, cfl, native in reference:
        mini = _mini(folder, cfl, device, precision)
        t = native.time[-1]
        u = SPEED * t
        impulse = .5 * STIFFNESS * u * t
        energy = .5 * STIFFNESS * u**2
        exact = np.array([u, SPEED, impulse, impulse, energy, energy, .5 * STIFFNESS * SPEED * (.015 + t)])
        actual, expected = _metrics(mini, t), _metrics(native, t)
        work_gap = mini.increment(mini.work) - native.increment(native.work)
        mechanical_gap = mini.increment(mini.mechanical) - native.increment(native.mechanical)
        gaps.append(abs(work_gap))
        residuals.append(abs(work_gap - mechanical_gap))
        # The driven face carries half of the last element's 1 kg mass.
        # The first force-times-drift is 2mv² versus the native mv²/2.
        startup = 1.5 * .5 * SPEED**2
        full_gap = (np.interp(.01995, mini.time, mini.work)
                    - np.interp(.01995, native.time, native.work))
        corrected.append(abs(full_gap - startup))
        print(f"{folder.parent.name} {device} {precision} CFL={cfl} t={t} "
              f"full gap={full_gap:.8g} balance gap={work_gap - mechanical_gap:.8g} "
              f"mini={actual} native={expected} work gap={work_gap:.6g} mechanical gap={mechanical_gap:.6g}")
        for values, target in ((actual, exact), (expected, exact), (actual, expected)):
            for (name, limit), value, goal in zip(RELATIVE_LIMITS.items(), values, target, strict=True):
                assert value == pytest.approx(goal, rel=limit), name
    assert gaps[-1] < gaps[0]
    assert corrected[-1] < corrected[0]
    assert np.all(np.diff(residuals) < 0.)
