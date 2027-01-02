# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""TYPE4 joint equilibrium and same-deck rupture in pull and lap shear.

See OpenCourant engine/source/elements/spring/r1def3.F:235-244.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pytest

from examples.m18_joint import joint_deck
from m10_replay import ReplaySolver
from miniexp import STATUS_OK, SolverConfig
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _native


@dataclass(frozen=True)
class History:
    time: np.ndarray
    momentum: np.ndarray
    rupture: float


def _simulate(folder: Path, device: str, precision: str) -> History:
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    frames = []

    def observe(time: float, **values: np.ndarray) -> None:
        frames.append(values)

    state = solver.block_states[0][1]
    result = solver.replay(observe, x=solver.x, v=solver.v, force=solver.f,
                           active=state.active, mass=solver.mass)
    assert result.status_code == STATUS_OK and result.reached_t_end
    records = result.energy_history.records
    time = np.array([r.time for r in records])
    step = np.diff(time)
    assert np.isfinite(time).all() and np.all(step > 0) and len(time) == len(frames)
    x, v, force, active, mass = (np.stack([row[k] for row in frames]).astype(float)
                                 for k in ("x", "v", "force", "active", "mass"))
    tol = 1.e-4 if precision == "float32" else 1.e-8
    chord = x[:, 2:] - x[:, :2]
    length = np.linalg.norm(chord, axis=2)
    extension = length - length[0]
    failed = np.maximum.accumulate(extension > .0625, axis=0)
    assert failed[-1].all() and not failed[0].any()
    first = int(np.argmax(failed[:, 0]))
    np.testing.assert_array_equal(active[:, :2], ~failed)
    np.testing.assert_array_equal(active[:, 2], 1.)
    np.testing.assert_array_equal(mass[:first], np.broadcast_to([1, 1, 2, 2], (first, 4)))
    np.testing.assert_array_equal(mass[first:], np.broadcast_to([0, 0, 1, 1], (len(time)-first, 4)))
    # The unstrained transverse spring gives no contribution. Each remaining
    # pair has equal and opposite forces along its current chord.
    root = (100 * extension * ~failed / length)[:, :, None] * chord
    scale = 2 * 100 * .0625
    np.testing.assert_allclose(force, np.concatenate([root, -root], axis=1), rtol=0, atol=scale*tol)
    assert np.max(abs(force.sum(axis=1))) <= scale * tol
    assert np.max(abs(np.cross(x, force).sum(axis=1))) <= scale * tol  # 1 m lever
    assert not force[first:].any() and not state.resultants.numpy().any()

    # Include the two removed tip masses at their release velocity. Step 4b
    # stores v at t-dt_old/2, so each kick spans adjacent half steps.
    half = time - .5 * np.r_[0, step]
    impulse = np.cumsum(force[:-1, 2:, 0].sum(axis=1) * np.diff(half))
    momentum = np.sum(mass * v[:, :, 0], axis=1)
    momentum[first:] += v[first, 2:, 0].sum()
    np.testing.assert_allclose(momentum[1:] - 4., impulse, rtol=0, atol=4*tol)
    # IE retains work up to the last intact sample. Stored strain energy
    # then represents rupture loss. KE has the same O(dt) stagger as v.
    internal = np.array([r.internal_energy for r in records])
    stored = 50 * np.sum(extension[:first]**2, axis=1)
    np.testing.assert_allclose(internal[:first], stored, rtol=0, atol=2*tol)
    np.testing.assert_allclose(internal[first:], stored[-1], rtol=0, atol=2*tol)
    energy = internal + np.array([r.kinetic_energy for r in records])
    energy[first:] += .5 * np.sum(v[first, 2:]**2)
    error = np.max(abs(energy - 2.)) / 2.
    print(device, precision, "rupture", time[first], "impulse", -impulse[-1],
          "max energy error", error, "min dt", step.min())
    assert error <= .02
    return History(half, momentum, time[first])


@pytest.mark.parametrize("shear", [False, True], ids=["pull", "shear"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_joint_balance(tmp_path: Path, shear: bool, device: str, precision: str) -> None:
    for n, text in enumerate(joint_deck(shear)):
        (tmp_path / f"xpull_{n:04d}.rad").write_text(text, encoding="ascii")
    _simulate(tmp_path, device, precision)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_threshold_and_unloading(tmp_path: Path, device: str, precision: str) -> None:
    """Exact, binary-representable equality stays attached per r1def3.F."""
    starter, _ = joint_deck(False)
    path = tmp_path / "xpull_0000.rad"
    path.write_text(starter, encoding="ascii")
    solver = ReplaySolver(load_rad(path), SolverConfig(device=device, precision=precision,
                                                       allow_cpu_fallback=False))
    x = solver.x.numpy().copy()
    for cycle, displacement in enumerate((.0625, .0625 + 2.**-18, .03125), 1):
        x[2:, 0] = displacement
        solver.x.assign(x)
        solver.f.zero_()
        solver.dt_min_buf.fill_(1.e20)
        solver._launch_internal_forces(.001, .7)
        assert solver.status_buf.numpy()[2] == int(cycle == 2)
        assert solver._check_status_or_raise(cycle, cycle * .001) == STATUS_OK
        np.testing.assert_array_equal(solver.block_states[0][1].active.numpy(),
                                      [int(cycle == 1), int(cycle == 1), 1])
        expected = np.array([6.25, 6.25, -6.25, -6.25]) if cycle == 1 else np.zeros(4)
        np.testing.assert_array_equal(solver.f.numpy()[:, 0], expected)


@pytest.fixture(scope="module", params=[False, True], ids=["pull", "shear"])
def native_joint(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
                 ) -> tuple[Path, History]:
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    folder = tmp_path_factory.mktemp("joint") / "native"
    raw, _, cycles = _native(folder, *joint_deck(request.param))
    assert raw.startswith(b'"time","INTERNAL ENERGY","KINETIC ENERGY","X-MOMENTUM"')
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    time = data[:, 0]
    assert cycles > len(time) > 100 and np.all(np.diff(time) > 0) and np.isfinite(data).all()
    assert np.all(data[:, 7] > 0) and time[0] == 0. and time[-1] > .13
    np.testing.assert_allclose(data[:, 6], 6.)  # Native retains spring inertia.
    log = (folder / "xpull_0001.out").read_text(errors="replace")
    pattern = r"RUPTURE OF SPRING ELEMENT NUMBER\s+(\d+)"
    assert sorted(re.findall(pattern, log)) == ["1", "2"]
    after = log.rsplit("RUPTURE OF SPRING ELEMENT NUMBER", 1)[1]
    stamp = re.search(r"^\s*\d+\s+(\S+)\s+\S+\s+SPRIN\s+3\b", after, re.M)
    assert stamp
    return folder, History(time, data[:, 3], float(stamp[1]))


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_joint(native_joint: tuple[Path, History], device: str, precision: str) -> None:
    folder, target = native_joint
    actual = _simulate(folder, device, precision)
    interval = max(np.diff(target.time).max(), np.diff(actual.time).max())
    # Compare momentum change at the last common pre-rupture TH sample.
    end = target.time < min(actual.rupture, target.rupture)
    stamp = target.time[end][-1]
    reference = target.momentum[0] - target.momentum[end][-1]
    impulse = actual.momentum[0] - np.interp(stamp, actual.time, actual.momentum)
    assert reference > 0
    error = abs(impulse / reference - 1)
    print("native rupture", target.rupture, "comparison time", stamp,
          "native impulse", reference, "mini impulse", impulse, "relative error", error)
    assert error <= .05 and abs(actual.rupture - target.rupture) <= 2 * interval
