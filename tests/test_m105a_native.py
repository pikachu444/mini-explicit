# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Identical guided, two-body impacts for TYPE24 and TYPE25.

OpenCourant starter/source/interfaces/int24/hm_read_inter_type24.F,
starter/source/interfaces/int25/hm_read_inter_type25.F,
engine/source/interfaces/int24/i24for3.F:2021-2077 and
engine/source/interfaces/int25/i25for3.F:1776-1828.
The guides supply no axial impulse. Recover block momentum and force from the
native animations independently of the penalty law or reported elastic energy.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pytest

from examples.m9_contact import grid
from miniexp import STATUS_OK, Solver, SolverConfig
from miniexp.io.rad import load_rad
from m10_replay import ReplaySolver
from test_m7_native import ROOT, _floats, _ints, _native

pytestmark = pytest.mark.native
CASES = ("TYPE24-hex8", "TYPE24-tet4", "TYPE25-hex8", "TYPE25-tet4")
NONMATCHING = ("TYPE24-nonmatching", "TYPE25-nonmatching")
SLIDING = ("TYPE24-sliding", "TYPE25-sliding")
FORMULATIONS = {"TYPE24": "offset_surface_linear", "TYPE25": "interpolated_gap_linear"}
H, CLEARANCE, SPEED = .05, .0001, 1.
SLIDE_SPEED, MU = 2., .15
RHO, YOUNG, NU = 8000., 210e9, .3
STOP, FRAME = .00022, 1.e-6


@dataclass(frozen=True)
class _Geometry:
    points: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    top: np.ndarray
    bottom: np.ndarray


def _geometry(case: str) -> _Geometry:
    """Shift the contact patches off edges and fan diagonals on both grids."""
    assert case in CASES + NONMATCHING + SLIDING
    axis = np.arange(3) * H
    z = [-H - CLEARANCE / 2, -CLEARANCE / 2]
    lower, lo = grid(axis, axis, z)
    if case in NONMATCHING:
        fine = np.arange(5) * H / 2
        upper, hi = grid(fine, fine, z)
        upper += [.007, .011, H + CLEARANCE]
    else:
        upper, hi = lower + [.01, .015, H + CLEARANCE], lo
    hi = hi + len(lower)
    top, bottom = lo[:, 4:], hi[:, :4]
    if case.endswith("tet4"):
        # Six equal-volume tetrahedra per cell sharing its 0-6 body diagonal.
        tets = [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6],
                [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]
        tris = [[0, 1, 2], [0, 2, 3]]
        lo, hi = lo[:, tets].reshape(-1, 4), hi[:, tets].reshape(-1, 4)
        top, bottom = top[:, tris].reshape(-1, 3), bottom[:, tris].reshape(-1, 3)
    return _Geometry(np.vstack([lower, upper]), lo, hi, top, bottom[:, ::-1])


def _deck(case: str, *, mode: int = 0) -> tuple[str, str]:
    f, i, b = _floats, _ints, " " * 10
    mesh = _geometry(case)
    vx, mu = (SLIDE_SPEED, MU) if case in SLIDING else (0., 0.)
    guide = "   010 000" if vx else "   110 000"
    card = case.split("-")[0]
    assert mode in (0, 1)
    scale = -.1 if mode == 1 else .1
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "upper", i(1, 1), "/PART/2", "lower", i(1, 1),
        "/MAT/LAW1/1", "steel", f(RHO), f(YOUNG, NU),
        "/PROP/SOLID/1", "solid", i(1, 2, 0, 0, 0, 0, 1000), f(1.5, .06), "", "",
        "/NODE", *(i(n) + f(*p) for n, p in enumerate(mesh.points, 1)),
    ]
    keyword = "/TETRA4" if case.endswith("tet4") else "/BRICK"
    for part, cells in ((2, mesh.lower), (1, mesh.upper)):
        rows.append(f"{keyword}/{part}")
        start = 1 if part == 2 else 1 + len(mesh.lower)
        rows.extend(i(n, *(c + 1)) for n, c in enumerate(cells, start))
    rows.extend([
        "/GRNOD/PART/1", "upper", i(1), "/GRNOD/PART/2", "lower", i(2),
        "/GRNOD/PART/3", "both", i(1, 2), "/BCS/1", "guide", guide + i(0, 3),
        "/INIVEL/TRA/1", "down", f(-vx, 0, -SPEED) + i(1),
        "/INIVEL/TRA/2", "up", f(vx, 0, SPEED) + i(2),
        "/SURF/SEG/5", "bottom of upper", *(i(n, *(c + 1)) for n, c in enumerate(mesh.bottom, 1)),
        "/SURF/SEG/6", "top of lower", *(i(n, *(c + 1)) for n, c in enumerate(mesh.top, 1)),
        f"/INTER/{card}/1", "impact",
        i(5, 6, mode) + 2*b + i(0) + b + i(1000) + b + i(0)
        if card == "TYPE24" else i(5, 6, mode, 0, 0, 0) + b + i(1000, 1000, 0),
        i(0) + 2*b + i(1000) + f(0, 0, 0) if card == "TYPE24" else i(0) + b + f(0, 0, 0, 0),
        f(0, 0) + i(0, 0) + f(0, 0),
        f(scale, mu) + 2*b + f(0, 0) if card == "TYPE24" else f(scale, mu, 0, 0, 0),
        3*b + i(0) + f(.05) + 2*b + f(0) if card == "TYPE24" else 2*b + i(1, 0) + f(.05) + i(0) + b + f(0),
        i(0, 0) + f(0) + b + i(0) + f(0) + b + i(0), "/END",
    ])
    engine = ["/RUN/xpull/1", f(STOP), "/TFILE", f(.2e-6), "/ANIM/DT", f(0, FRAME),
              "/DT", f(.075, 0), "/PRINT/1", "/END"]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n"


def _animations(folder: Path, vtk: str, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read uncompressed animation coordinates and check against the converter.

    Find the coordinate record by its full known initial payload. Never assume
    native node ordering. The last frame's VTK IDs give the permutation.
    """
    files = sorted(folder.glob("xpullA*"), key=lambda p: int(p.name.split("A")[-1]))
    ids = np.fromstring(vtk.split("SCALARS NODE_ID int 1\nLOOKUP_TABLE default\n")[1],
                        sep=" ", count=len(points), dtype=int) - 1
    np.testing.assert_array_equal(np.sort(ids), np.arange(len(points)))
    first = files[0].read_bytes()
    payload = points[ids].astype(">f4").tobytes()
    offset = first.index(payload)
    assert first.count(payload) == 1
    times, xyz = [], []
    for path in files:
        frame = path.read_bytes()
        assert frame[:4] == first[:4] and frame[8:13] == b"Time=" and len(frame) == len(first)
        times.append(np.frombuffer(frame, ">f4", count=1, offset=4)[0])
        xyz.append(np.frombuffer(frame, ">f4", count=points.size, offset=offset).reshape(-1, 3))
    t, x = np.array(times, float), np.array(xyz, float)
    stamp = float(vtk.split("TIME 1 1 double\n")[1].split()[0])
    final = np.fromstring(vtk.split(f"POINTS {len(points)} float\n")[1], sep=" ", count=points.size)
    assert t[-1] == pytest.approx(stamp, rel=5.e-6)
    np.testing.assert_allclose(x[-1].ravel(), final, rtol=5.e-6)
    assert np.all(np.diff(t) > 0) and t[0] == 0 and t[-1] > .99 * STOP
    x = x[:, np.argsort(ids)]
    np.testing.assert_allclose(x[:, :, :2] - points[None, :, :2], 0., atol=1.e-8)
    return t, x[:, :, 2]


def _penetration_matrix(case: str) -> np.ndarray:
    """Vertical gap operator for both directed sets, independent of contact code.

    All x and y coordinates are guided, so the barycentric stencils are
    constant. The centroid fan uses a quarter share for each quad vertex.
    """
    mesh = _geometry(case)
    xyz = mesh.points
    rows = []
    for sign, secondary, main in ((1, mesh.bottom, mesh.top), (-1, mesh.top, mesh.bottom)):
        start = len(rows)
        for node in np.unique(secondary):
            for face in main:
                if len(face) == 4:
                    basis = np.vstack([np.full(4, .25), np.eye(4)])
                    spans = [basis[[0, j + 1, (j + 1) % 4 + 1]] for j in range(4)]
                else:
                    spans = [np.eye(3)]
                for weights in spans:
                    tri = np.column_stack([weights @ xyz[face, :2], np.ones(3)])
                    bary = np.linalg.solve(tri.T, np.r_[xyz[node, :2], 1.])
                    if np.min(bary) > 0:
                        row = np.zeros(len(xyz))
                        row[face], row[node] = sign * (bary @ weights), -sign
                        rows.append(row)
        assert len(rows) - start == (16 if case in NONMATCHING and sign == 1 else 4)
    operator = np.stack(rows)
    np.testing.assert_allclose(operator @ xyz[:, 2], -CLEARANCE)
    return operator


@dataclass(frozen=True)
class _Reference:
    folder: Path
    case: str
    time: np.ndarray
    kinetic: np.ndarray
    internal: np.ndarray
    force: np.ndarray
    onset: float
    penetration: float
    velocity: float
    impulse: float
    cycles: int
    seconds: float


def _run_deck(folder: Path, case: str) -> tuple[list[dict[str, str]], str, int]:
    """Check the effective interface and native build for every common deck."""
    # Starter warning 1589 says the not-yet-written Engine file cannot be
    # checked for /DT1/BRICK. There is no such override on these decks.
    warnings = (1589,) if case.endswith("tet4") else ()
    history, vtk, cycles = _native(folder, *_deck(case), starter_warnings=warnings)
    starter = (folder / "xpull_0000.out").read_text(errors="replace")
    engine = (folder / "xpull_0001.out").read_text(errors="replace")
    assert "Double Precision Version" in engine and "DE-ACTIVATED FROM INTERFACE" not in engine
    assert re.search(r"CONTACT TYPES .*\s2\s*$", starter, re.M)
    assert float(re.search(r"STIFFNESS FACTOR[. ]+(\S+)", starter)[1]) == pytest.approx(.1)
    return list(csv.DictReader(history.decode("latin1").splitlines())), vtk, cycles


def collect_reference(folder: Path, case: str) -> _Reference:
    """Run one double-precision native Starter/Engine pair and read both clocks."""
    start = perf_counter()
    rows, vtk, cycles = _run_deck(folder, case)

    def column(name: str) -> np.ndarray:
        return np.array([float(row[name]) for row in rows])

    t, ke, ie = column("time"), column("KINETIC ENERGY"), column("INTERNAL ENERGY")
    elastic = column("ELASTIC CONTACT ENERGY")
    active = t[elastic > 0]
    assert t[0] == 0 and np.all(np.diff(t) > 0) and 0 < active[0] < active[-1] < .8 * STOP
    assert not np.any(column("FRICTIONAL CONTACT ENERGY"))
    assert np.max(np.abs(column("Z-MOMENTUM"))) < 1.e-8
    mass = RHO * 4 * H**3
    assert column("MASS")[0] == pytest.approx(2 * mass)
    assert ke[0] == pytest.approx(mass * SPEED**2)
    mesh = _geometry(case)
    clock, z = _animations(folder, vtk, mesh.points)
    penetration = np.maximum(z @ _penetration_matrix(case).T, 0.)
    assert penetration.max() > 0 and not np.any(penetration[-1])
    # Each body has equal-volume cells. Repeat shared nodes in the average,
    # exactly as in the lumped mass. Use both COM paths to cancel net drift.
    com = .5 * (z[:, mesh.upper].mean(axis=(1, 2)) - z[:, mesh.lower].mean(axis=(1, 2)))
    # Native coordinates have binary32 noise. Differentiate a local quadratic
    # on the actual (nonuniform) animation clock. The half-window of 4 us is
    # small compared with the compression time. No smoothing of mini's peak.
    forces = np.zeros_like(clock)
    for j in range(4, len(clock) - 4):
        window = slice(j - 4, j + 5)
        tau = (clock[window] - clock[j]) / FRAME
        forces[j] = 2 * mass * np.polyfit(tau, com[window] - com[j], 2)[0] / FRAME**2
    # The last fifth is free flight. Regression removes animation rounding.
    free = clock > .8 * STOP
    velocity = np.polyfit(clock[free], com[free], 1)[0]
    impulse = mass * (velocity + SPEED)
    assert velocity > 0 and forces.max() > 0
    integrated = np.sum(.5 * (forces[1:] + forces[:-1]) * np.diff(clock))
    assert integrated == pytest.approx(impulse, rel=.005)
    return _Reference(folder, case, t, ke, ie, np.interp(t, clock, forces), active[0],
                      penetration.max(), velocity, impulse, cycles, perf_counter() - start)


def compare_reference(ref: _Reference, device: str, precision: str) -> dict[str, float | np.ndarray]:
    model = load_rad(ref.folder / "xpull_0000.rad", ref.folder / "xpull_0001.rad")
    assert len(model.contacts) == 1 and model.contacts[0].formulation == FORMULATIONS[ref.case.split("-")[0]]
    start = perf_counter()
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    upper = np.unique(_geometry(ref.case).upper)
    samples = []

    def observe(time: float, x: np.ndarray, f: np.ndarray) -> None:
        samples.append((time, x[:, 2].copy(), f[upper, 2].sum()))

    run = solver.replay(observe, x=solver.x, f=solver.contact_normal_force)
    assert run.reached_t_end and run.status_code == STATUS_OK and not run.contact_deactivations
    assert run.final_time == pytest.approx(STOP)
    times, z, forces = map(np.asarray, zip(*samples))
    penetration = np.maximum(z @ _penetration_matrix(ref.case).T, 0.)
    assert penetration.max() > 0 and not np.any(penetration[-1]) and forces[-1] == 0.
    onset = times[forces > 0][0]
    impulse = np.sum(.5 * (forces[1:] + forces[:-1]) * np.diff(times))
    velocity = np.average(run.v[upper, 2], weights=run.mass[upper])
    assert velocity > 0 and impulse == pytest.approx(run.mass[upper].sum() * (SPEED + velocity), rel=.001)
    # Step 4b KE is staggered at t-dt_old/2. Internal work, forces and
    # coordinates use integer t. Interpolate each only on its common interval.
    records = run.energy_history.records
    half = np.array([r.time - .5 * r.dt for r in records])
    valid = ref.time <= half[-1]
    t, e0 = ref.time[valid], ref.kinetic[0]
    ke = np.interp(t, half, [r.kinetic_energy for r in records])
    ie = np.interp(t, times, [r.internal_energy for r in records])
    metrics = dict(
        onset_error=abs(onset / ref.onset - 1),
        impulse_error=abs(impulse / ref.impulse - 1),
        peak_error=abs(forces.max() / ref.force.max() - 1),
        ke_error=np.max(np.abs(ke - ref.kinetic[valid])) / e0,
        ie_error=np.max(np.abs(ie - ref.internal[valid])) / e0,
        velocity_error=abs(velocity / ref.velocity - 1),
        penetration_error=abs(penetration.max() - ref.penetration) / H,
        native_onset=ref.onset, mini_onset=onset, native_impulse=ref.impulse, mini_impulse=impulse,
        native_peak=ref.force.max(), mini_peak=forces.max(), native_velocity=ref.velocity,
        mini_velocity=velocity, native_penetration=ref.penetration, mini_penetration=penetration.max(),
        native_cycles=ref.cycles, mini_cycles=run.cycles, native_seconds=ref.seconds,
        mini_seconds=perf_counter() - start,
    )
    print(f"[{ref.case} {device} {precision}] " + " ".join(f"{k}={v:.8g}" for k, v in metrics.items()))
    return dict(time=t, native_force=ref.force[valid], mini_force=np.interp(t, times, forces),
                native_ke=ref.kinetic[valid], mini_ke=ke, native_ie=ref.internal[valid], mini_ie=ie, **metrics)


@pytest.fixture(scope="module")
def native_tools() -> None:
    if not all((ROOT / "exec" / f"{name}_win64.exe").is_file()
               for name in ("starter", "engine", "th_to_csv", "anim_to_vtk")):
        pytest.skip("OpenCourant solver or output converter unavailable")


@pytest.fixture(scope="module", params=CASES + NONMATCHING)
def native_symmetric(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, native_tools: None,
) -> _Reference:
    return collect_reference(tmp_path_factory.mktemp("native_symmetric") / "xpull", request.param)


@pytest.fixture(scope="module", params=SLIDING)
def native_sliding(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory, native_tools: None,
) -> tuple[Path, str, float]:
    folder = tmp_path_factory.mktemp("native_sliding") / "xpull"
    rows, _, _ = _run_deck(folder, request.param)
    assert float(rows[0]["KINETIC ENERGY"]) == pytest.approx(RHO * 4 * H**3 * (SPEED**2 + SLIDE_SPEED**2))
    # Compare cumulative dissipation after separation on both clocks.
    work = float(rows[-1]["FRICTIONAL CONTACT ENERGY"])
    assert work > 0 and float(rows[-1]["time"]) > .99 * STOP
    assert all(float(row["ELASTIC CONTACT ENERGY"]) == 0. and float(row["FRICTIONAL CONTACT ENERGY"]) == work
               for row in rows if float(row["time"]) > .8 * STOP)
    return folder, request.param, work


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_sliding(
    native_sliding: tuple[Path, str, float], device: str, precision: str,
) -> None:
    """Sustained slip only. Native incremental friction can also store tangential force."""
    folder, case, native = native_sliding
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    contact, = model.contacts
    assert contact.formulation == FORMULATIONS[case.split("-")[0]] and contact.friction_coeff == MU
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    run = solver.run()
    assert run.reached_t_end and run.status_code == STATUS_OK and not run.contact_deactivations
    assert run.final_time == pytest.approx(STOP)
    assert not np.any(solver.contact_normal_force.numpy())
    # Native TH reports positive dissipation. Mini accumulates signed work on the nodes.
    mini = -run.energy_history.records[-1].contact_friction_work
    print(f"[{case} {device} {precision}] native={native:.8g} mini={mini:.8g} err={abs(mini/native-1):.5%}")
    assert mini == pytest.approx(native, rel=.10)


def test_native_negative_mode_one(native_symmetric: _Reference, tmp_path: Path) -> None:
    """Resolve the hidden sign change in Starter without multiplying two stiffnesses.

    The engine product in int24/i24cor3.F:489-499 and int25/i25cor3.F:1013-1024
    alone cannot distinguish a prescribed global spring from a scale factor.
    Change just Istf and the factor sign, retaining all native history bytes.
    """
    ref = native_symmetric
    folder = tmp_path / "mode_one"
    warnings = (1589,) if ref.case.endswith("tet4") else ()
    history, _, cycles = _native(folder, *_deck(ref.case, mode=1), starter_warnings=warnings)
    starter = (folder / "xpull_0000.out").read_text(errors="replace")
    assert re.search(r"STIFFNESS FORMULATION[. ]+1\s*$", starter, re.M)
    assert float(re.search(r"STIFFNESS FACTOR[. ]+(\S+)", starter)[1]) == pytest.approx(.1)
    assert cycles == ref.cycles and history == (ref.folder / "xpullT01.csv").read_bytes()
    spec, = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad").contacts
    assert spec.stiffness_mode == 1 and spec.stiffness is None and spec.stiffness_scale == pytest.approx(.1)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_symmetric(native_symmetric: _Reference, device: str, precision: str) -> None:
    q = compare_reference(native_symmetric, device, precision)
    for name, limit in (("onset", .03), ("impulse", .05), ("peak", .10), ("ke", .05),
                        ("ie", .05), ("velocity", .05), ("penetration", .02)):
        assert q[name + "_error"] <= limit, name
