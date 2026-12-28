# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant starter/source/interfaces/inter3d1/i7sti3.F
# OpenCourant engine/source/interfaces/int07/i7for3.F
# OpenCourant qa-tests/miniqa/INTERF/INT_7/friction/data/FRICT41_0000.rad

"""Identical Starter and Engine files for three independent TYPE7 impact checks.

The FRICT41 reduction retains the small slider, large fixed shell, thickness,
density, elastic constants, automatic gap and stiffness and 0.2 friction.
The original uses unsupported /CLOAD and /TH cards. Oblique initial velocity
drives sliding here, with elastic material for rigid translation and without
the independent third-shell rigid-wall experiment. BOULE1V4 needs /IMPVEL
and nested /GRNOD/GRNOD groups outside the reader's supported subset.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from examples.m9_contact import grid
from miniexp import STATUS_OK, Solver, SolverConfig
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


def _deck(case: str) -> tuple[str, str]:
    f, i = _floats, _ints
    sliding = case != "two-block"
    oblique = case == "oblique"
    blank = " " * 10
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "projectile", i(1, 1), "/PART/2", "target", i(2 if oblique else 1, 1),
        "/MAT/LAW1/1", "steel", f(8000), f(210e9, .3),
    ]
    if oblique:
        # 10 mm steel cubes strike a fully backed 1 mm steel sheet.
        # A 2 mm offset keeps each of the 16 impact nodes inside a distinct
        # shell and away from the native four-triangle fan's center/diagonals.
        axis = .01 * (np.arange(4) - 1.5)
        projectile, bricks = grid(axis + .002, axis, .0011 + .01 * np.arange(3))
        plate, quads = grid(.01 * np.arange(-3, 4), .01 * np.arange(-2, 3), [0.])
        rows.extend([
            "/PROP/SOLID/1", "solid", i(1, 2), f(1.5, .06), "", "",
            "/PROP/TYPE1/2", "shell", i(1, 2, 0, 0), f(.01, .01, .01, 0, 0),
            i(1) + blank + f(.001, 5/6) + blank + i(0, 1), "/NODE",
        ])
        rows.extend(i(n) + f(*p) for n, p in enumerate(np.vstack([projectile, plate]), 1))
        rows.append("/BRICK/1")
        rows.extend(i(n, *(c + 1)) for n, c in enumerate(bricks, 1))
        rows.append("/SHELL/2")
        rows.extend(i(n, *(c + len(projectile) + 1)) for n, c in enumerate(quads, len(bricks) + 1))
        stop, cfl = 8e-5, .1
    elif sliding:
        rows.extend([
            "/PROP/TYPE1/1", "shell", i(1, 2, 0, 0), f(.01, .01, .01, 0, 0),
            i(1) + blank + f(.0045, 5/6) + blank + i(0, 1), "/NODE",
            i(1) + f(0, 0, .005), i(2) + f(.05, 0, .005),
            i(3) + f(.05, .05, .005), i(4) + f(0, .05, .005),
            # Move the fixed plane 1 m in-plane so no projection crosses
            # OpenCourant's fan diagonals during the oblique rebound.
            i(5) + f(-9, 10, 0), i(6) + f(11, 10, 0),
            i(7) + f(11, -10, 0), i(8) + f(-9, -10, 0),
            "/SHELL/1", i(1, 1, 2, 3, 4), "/SHELL/2", i(2, 5, 6, 7, 8),
        ])
        stop, cfl = 1e-4, .1
    else:
        # Identical guided cubes with an extra 1 mm clearance over the 10 mm gap.
        rows.extend(["/PROP/SOLID/1", "solid", i(1, 2), f(1.5, .06), "", "", "/NODE"])
        corners = ((0, 0), (.1, 0), (.1, .1), (0, .1))
        for level, z in enumerate((-.1, 0, .011, .111)):
            rows.extend(i(4 * level + j) + f(x, y, z) for j, (x, y) in enumerate(corners, 1))
        rows.extend([
            "/BRICK/2", i(1, *range(1, 9)), "/BRICK/1", i(2, *range(9, 17)),
            "/GRNOD/PART/1", "upper", i(1), "/GRNOD/PART/2", "lower", i(2),
            "/GRNOD/PART/3", "both", i(1, 2), "/BCS/1", "guide", "   110 000" + i(0, 3),
            "/GRNOD/NODE/5", "lower face", i(9, 10, 11, 12),
            "/SURF/SEG/6", "upper face", i(1, 5, 6, 7, 8),
            "/INIVEL/TRA/1", "down", f(0, 0, -2) + i(1),
            "/INIVEL/TRA/2", "up", f(0, 0, 2) + i(2),
        ])
        stop, cfl = .0016, .1
    if sliding:
        rows.extend([
            "/GRNOD/PART/2", "fixed", i(2), "/BCS/1", "clamp", "   111 111" + i(0, 2),
            "/GRNOD/PART/5", "slider", i(1), "/SURF/PART/6", "plate", i(2),
            "/INIVEL/TRA/1", "oblique impact", f(10, 0, -10) + i(5),
        ])
    rows.extend([
        "/INTER/TYPE7/2", "contact", i(5, 6, int(not sliding), 0, 0) + blank + i(0, 0, 0, 0),
        f(0, 0, 0), f(0, 0, 0, 0) + i(0, 0),
        f(0, .2, 0, 0, 0) if sliding else f(1e7, 0, .01, 0, 0),
        i(0) + 2 * blank + i(0) + f(0, 0, 0),
        i(0, 0) + f(0) + i(0, 0, 0) + f(0) + i(0), "/END",
    ])
    engine = ["/RUN/xpull/1", f(stop), "/TFILE", f(stop / 200),
              "/ANIM/DT", f(0, (.02 if oblique else .095) * stop), "/DT", f(cfl, 0), "/PRINT/1", "/END"]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n"


@dataclass(frozen=True)
class _Reference:
    folder: Path
    case: str
    cycles: int
    time: np.ndarray
    kinetic: np.ndarray
    internal: np.ndarray
    mass: float
    momentum: np.ndarray
    friction: float
    hourglass: float
    frame_time: float
    frame_com: np.ndarray


@pytest.fixture(scope="module", params=[
    "FRICT41-reduced", "two-block", pytest.param("oblique", marks=pytest.mark.slow),
])
def native_contact(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> _Reference:
    case = request.param
    folder = tmp_path_factory.mktemp("native_type7") / "xpull"
    history, vtk, cycles = _native(folder, *_deck(case))
    rows = list(csv.DictReader(history.decode("latin1").splitlines()))
    time = np.array([float(r["time"]) for r in rows])
    kinetic = np.array([float(r["KINETIC ENERGY"]) for r in rows])
    internal = np.array([float(r["INTERNAL ENERGY"]) for r in rows])
    elastic = np.array([float(r["ELASTIC CONTACT ENERGY"]) for r in rows])
    momentum = np.array([[float(row[axis + "-MOMENTUM"]) for axis in "XYZ"] for row in rows])
    friction = float(rows[-1]["FRICTIONAL CONTACT ENERGY"])
    hourglass = float(rows[-1]["HOURGLASS ENERGY"])
    stamp = float(vtk.split("TIME 1 1 double\n")[1].split()[0])
    n = {"FRICT41-reduced": 8, "two-block": 16, "oblique": 83}[case]
    raw = vtk.split(f"POINTS {n} float\n")[1].split("CELLS")[0]
    points = np.fromstring(raw, sep=" ").reshape(n, 3)
    if case == "oblique":
        # Native output renumbers points. Average over equal-mass bricks
        # so a shared interior node contributes once per incident cell.
        cells = vtk.split("CELLS ")[1].split("CELL_TYPES")[0].splitlines()[1:]
        bricks = np.array([list(map(int, s.split()[1:])) for s in cells if s.startswith("8 ")])
        assert bricks.shape == (18, 8)
        frame_com = points[bricks].mean(axis=(0, 1))
        assert internal.max() > .01 * kinetic[0] and elastic[-1] == 0
        assert 0 < momentum[-1, 0] < momentum[0, 0] and momentum[0, 2] < 0
    else:
        frame_com = (points[:4] if case == "FRICT41-reduced" else points[8:]).mean(axis=0)
    assert cycles > 0 and len(time) > 100 and np.all(np.diff(time) > 0)
    assert elastic.max() > .3 * kinetic[0] > 0
    assert time[elastic > 0][-1] < stamp < time[-1]
    if case != "two-block":
        assert friction > 0 and momentum[-1, 2] > 0
    else:
        assert friction == 0
    return _Reference(folder, case, cycles, time, kinetic, internal, float(rows[0]["MASS"]),
                      momentum, friction, hourglass, stamp, frame_com)


class _Trajectory:
    def __init__(self) -> None:
        self.times: list[float] = []
        self.points: list[np.ndarray] = []

    def write_frame(self, time: float, points: np.ndarray, **kwargs) -> None:
        self.times.append(time)
        self.points.append(points[:48].copy())

    def finalize(self, history):
        return None, None


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_type7(native_contact: _Reference, device: str, precision: str) -> None:
    ref = native_contact
    sliding = ref.case != "two-block"
    samples = _Trajectory() if ref.case == "oblique" else None
    model = load_rad(ref.folder / "xpull_0000.rad", ref.folder / "xpull_0001.rad")
    config = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False, energy_log_every=1)
    run = Solver(model, config).run(output_sink=samples)
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    assert run.mass.sum() == pytest.approx(ref.mass, rel=1e-6)
    assert .95 * run.final_time < ref.time[-1] <= run.final_time

    # Compare the transient, including compression and rebound. Stored
    # velocities are at t - dt_old/2, while the native TH clock reports t.
    records = run.energy_history.records
    half = np.array([r.time - .5 * r.dt for r in records])
    common = ref.time <= half[-1]
    ke = np.interp(ref.time[common], half, [r.kinetic_energy for r in records])
    ke_err = np.max(np.abs(ke - ref.kinetic[common])) / ref.kinetic[0]
    # The bodies have separated by the last native animation.
    # The projectile COM translates uniformly there, even with elastic ringing.
    body, gap = {"FRICT41-reduced": (slice(0, 4), .0045), "two-block": (slice(8, 16), .01),
                 "oblique": (slice(0, 48), .001)}[ref.case]
    mass = run.mass[body]
    v = np.average(run.v[body], axis=0, weights=mass)
    assert v[2] > 0 and run.x[body, 2].min() > gap
    x = np.average(run.x[body], axis=0, weights=mass) - (run.final_time - ref.frame_time) * v
    free_travel = ref.frame_time * (10 if sliding else 2)
    position_err = np.linalg.norm(x - ref.frame_com) / free_travel
    # Native TH reports positive dissipation. The solver records signed
    # work on the nodes, using mean velocity over the contact impulse.
    work = -records[-1].contact_friction_work
    details = (f"OC/mini cycles {ref.cycles}/{run.cycles}, max |dKE|/KE0 {ke_err:.5%}, "
               f"COM error/free travel {position_err:.5%}, friction J {ref.friction:.7g}/{work:.7g}")
    if samples is not None:
        # A fully backed plate has zero momentum. Integrate the native TH
        # projectile momentum to recover its trajectory between animations.
        native_mass = ref.momentum[0, 0] / 10.  # /INIVEL/TRA, m/s
        assert mass.sum() == pytest.approx(native_mass, rel=1e-6)
        dt = np.diff(ref.time)[:, None]
        dx = .5 * (ref.momentum[:-1] + ref.momentum[1:]) * dt / native_mass
        native = np.vstack([np.zeros(3), np.cumsum(dx, axis=0)])
        assert len(samples.times) >= 40 and samples.times[0] == ref.time[0] == 0
        com = np.average(samples.points, axis=1, weights=mass)
        aligned = np.array([np.interp(ref.time, samples.times, a) for a in (com - com[0]).T]).T
        traj_err = np.max(np.abs(aligned - native), axis=0) / free_travel
        times = [r.time for r in records]
        internal = np.interp(ref.time, times, [r.internal_energy for r in records])
        delta_ie = np.max(np.abs(internal - ref.internal))
        ie_err = delta_ie / ref.kinetic[0]
        peak_err = delta_ie / ref.internal.max()
        # After separation, KE + IE + HG + friction leaves normal damping
        # unaccounted for in both sums. Compare this residual independently
        # of mini's balance, which includes signed normal contact work.
        oc_sum = ref.kinetic[-1] + ref.internal[-1] + ref.hourglass + ref.friction
        # Elastic ringing continues after friction has stopped. Match the
        # final TH sample on the staggered KE and integer-time IE/HG clocks.
        assert common[-1]
        hg = np.interp(ref.time[-1], times, [r.hourglass_energy for r in records])
        dissipation = -np.interp(ref.time[-1], times, [r.contact_friction_work for r in records])
        mini_sum = ke[-1] + internal[-1] + hg + dissipation
        residual_err = abs(mini_sum - oc_sum) / ref.kinetic[0]
        balance = np.max(np.abs([r.energy_balance_ratio - 1 for r in records]))
        details += (f", max |dIE|/KE0 {ie_err:.5%}, max |dIE|/peak IE {peak_err:.5%}, "
                    f"peak IE J {ref.internal.max():.7g}/{internal.max():.7g}, "
                    f"max COM X/Z error/free travel {traj_err[0]:.5%}/{traj_err[2]:.5%}, "
                    f"residual difference/KE0 {residual_err:.5%}, max balance drift {balance:.5%}")
        assert np.all(np.diff(com[:, 0]) > 0) and com[:, 2].min() < com[0, 2] < com[-1, 2]
        assert np.max(traj_err) < .003 and position_err < .003, details
        assert ke_err < .005 and ie_err < .005 and peak_err < .06, details
        assert internal.max() == pytest.approx(ref.internal.max(), rel=.05), details
        assert work == pytest.approx(ref.friction, rel=.005), details
        assert residual_err < .002 and balance < .0002, details
    print(f"[TYPE7 {device} {precision}] {details}")
    assert position_err < .01, details
    assert ke_err < .01, details
    if sliding:
        momentum = (run.mass[:, None] * run.v).sum(axis=0)
        np.testing.assert_allclose(momentum, ref.momentum[-1], atol=1e-4, rtol=.02)
        assert work == pytest.approx(ref.friction, rel=.02), details
    else:
        assert work == 0
