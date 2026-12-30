# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Identical crossed-shell impact, sliding and shell erosion decks.

OpenCourant hm_cfg_files/config/CFG/radioss2024/INTER/inter_type11.cfg:396-413,
starter/source/interfaces/int11/hm_read_inter_type11.F:336-342,566-569,
engine/source/interfaces/int11/i11for3.F:163-291,367-436,897-934,1324-1329,
engine/source/interfaces/interf/check_edge_state.F:129-146,200-221 and
engine/source/materials/fail/johnson_cook/fail_johnson_c.F:108-148.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

import numpy as np
import pytest

from miniexp import EdgeContact, STATUS_OK, SolverConfig
from miniexp.io.rad import load_rad
from m10_replay import ReplaySolver
from test_m7_native import ROOT, _floats, _ints, _native
from test_m105a_native import FRAME, _animations

pytestmark = pytest.mark.native
STOP = .00022
LIMITS = dict(onset=.05, separation=.05, impulse=.05, velocity=.05, peak=.15)
H, THICKNESS, CLEARANCE, SPEED = .05, .001, .0001, 1.
RHO, YOUNG, NU = 8000., 210e9, .3
MASS = RHO * 2 * H**2 * THICKNESS
SLIDE_SPEED, MU = 2., .15


def _points() -> np.ndarray:
    """Upper strip in x-z, lower in y-z. The two free lips cross at midspan."""
    xyz = []
    for sign in (1, -1):
        for row in range(3):
            z = sign * ((THICKNESS + CLEARANCE) / 2 + row * H)
            for u in (-H / 2, H / 2):
                xyz.append((u, 0., z) if sign == 1 else (0., u, z))
    return np.asarray(xyz)


def _deck(*, sliding: bool = False) -> tuple[str, str]:
    f, i, b = _floats, _ints, " " * 10
    if sliding:
        # Only the upper strip moves along x. Its momentum is thus the
        # entire model's x momentum, measured directly by the native T-file.
        guides = ["/BCS/1", "upper guide", "   010 000" + i(0, 1),
                  "/BCS/2", "lower guide", "   110 000" + i(0, 2)]
    else:
        guides = ["/GRNOD/PART/3", "both", i(1, 2), "/BCS/1", "guide", "   110 000" + i(0, 3)]
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "upper", i(1, 1), "/PART/2", "lower", i(1, 1),
        "/MAT/LAW1/1", "steel", f(RHO), f(YOUNG, NU),
        "/PROP/TYPE1/1", "shell", i(1, 2, 0, 0), f(.01, .01, .01, 0, 0),
        i(1) + b + f(THICKNESS, 5/6) + b + i(0, 1),
        "/NODE", *(i(n) + f(*p) for n, p in enumerate(_points(), 1)),
        "/SHELL/1", i(1, 1, 2, 4, 3), i(2, 3, 4, 6, 5),
        "/SHELL/2", i(3, 7, 8, 10, 9), i(4, 9, 10, 12, 11),
        "/GRNOD/PART/1", "upper", i(1), "/GRNOD/PART/2", "lower", i(2),
        *guides,
        "/INIVEL/TRA/1", "down", f(SLIDE_SPEED if sliding else 0, 0, -SPEED) + i(1),
        "/INIVEL/TRA/2", "up", f(0, 0, SPEED) + i(2),
        "/SURF/PART/5", "upper face set", i(1), "/SURF/PART/6", "lower face set", i(2),
        "/LINE/EDGE/7", "upper boundary", i(5), "/LINE/EDGE/8", "lower boundary", i(6),
        "/INTER/TYPE11/1", "impact", i(7, 8, 5, 0, 0) + b + i(1, 1000),
        f(0, 0, 0, 0) + i(1, 0), f(1, MU if sliding else 0, THICKNESS, 0, 0),
        3*b + i(1000) + f(.05, 1 if sliding else 0, 0), 9*b + i(0),
    ]
    engine = ["/RUN/xpull/1", f(STOP), "/TFILE", f(.2e-6), "/ANIM/DT", f(0, FRAME),
              "/DT", f(.05, 0), "/PRINT/1", "/END"]
    return "\n".join([*rows, "/END", ""]), "\n".join(engine) + "\n"


@dataclass(frozen=True)
class _Reference:
    folder: Path
    time: np.ndarray
    force: np.ndarray
    energy_time: np.ndarray
    energy: np.ndarray
    metrics: dict[str, float]
    boundary: set[tuple[int, int]]


def _native_boundary(vtk: str, surviving: tuple[int, ...] = (1, 2, 3, 4)) -> set[tuple[int, int]]:
    """Reconstruct the surviving free edges from native connectivity and erosion."""
    def column(name: str, count: int) -> np.ndarray:
        return np.fromstring(vtk.split(f"SCALARS {name} int 1\nLOOKUP_TABLE default\n")[1],
                             sep=" ", count=count, dtype=int)

    nodes = column("NODE_ID", 12) - 1
    np.testing.assert_array_equal(np.sort(nodes), np.arange(12))
    flags = column("EROSION_STATUS", 4)
    ids = column("ELEMENT_ID", 4)
    np.testing.assert_array_equal(np.sort(ids), [1, 2, 3, 4])
    np.testing.assert_array_equal(flags, np.isin(ids, surviving))
    if len(surviving) < 4:
        # Both post-rupture frames must still put the probe lip within the
        # old gap. A loss of contact due to rebound would not test Idel.
        points = np.fromstring(vtk.split("POINTS 12 float\n")[1], sep=" ", count=36).reshape(12, 3)
        z = points[np.isin(nodes, [8, 9]), 2]
        assert np.all((z > 0.) & (z < THICKNESS))
    cells = np.fromstring(vtk.split("CELLS 4 20\n")[1], sep=" ", count=20, dtype=int).reshape(4, 5)
    np.testing.assert_array_equal(cells[:, 0], 4)
    # /LINE/EDGE selects the *initial* boundary. A seam exposed by
    # erosion never enters the line. Remove only the failed parents' edges.
    quads = nodes[cells[:, 1:]]
    pairs = np.stack([quads, np.roll(quads, -1, axis=1)], axis=-1).reshape(-1, 2)
    edges, first, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_index=True, return_counts=True)
    assert np.count_nonzero(counts == 2) == 2
    return set(map(tuple, edges[(counts == 1) & (flags[first // 4] == 1)]))


def _integral(time: np.ndarray, force: np.ndarray) -> float:
    return float(np.sum(.5 * (force[1:] + force[:-1]) * np.diff(time)))


def collect_reference(folder: Path) -> _Reference:
    _, vtk, _ = _native(folder, *_deck())
    (folder / "last.vtk").write_text(vtk, encoding="ascii")
    return read_reference(folder)


def read_reference(folder: Path) -> _Reference:
    """Read a retained run for the verification figures without a second solve."""
    starter, engine = _deck()
    assert (folder / "xpull_0000.rad").read_text() == starter
    assert (folder / "xpull_0001.rad").read_text() == engine
    log = (folder / "xpull_0000.out").read_text(errors="replace")
    out = (folder / "xpull_0001.out").read_text(errors="replace")
    assert "NORMAL TERMINATION" in log and "NORMAL TERMINATION" in out
    assert "Double Precision Version" in out and "DE-ACTIVATED FROM INTERFACE" not in out
    assert re.search(r"STIFFNESS FORMULATION[. ]+5\s*$", log, re.M)
    assert float(re.search(r"STIFFNESS FACTOR[. ]+(\S+)", log)[1]) == 1.
    assert float(re.search(r"MINIMUM GAP[. ]+(\S+)", log)[1]) == THICKNESS
    rows = list(csv.DictReader((folder / "xpullT01.csv").read_text(encoding="latin1").splitlines()))

    def column(name: str) -> np.ndarray:
        return np.array([float(row[name]) for row in rows])

    th, elastic = column("time"), column("ELASTIC CONTACT ENERGY")
    assert np.all(np.diff(th) > 0) and th[-1] > .99 * STOP
    assert np.max(np.abs(column("Z-MOMENTUM"))) < 1.e-8
    np.testing.assert_allclose(column("MASS"), 2 * MASS)
    assert float(re.search(r"FRICTION FACTOR[. ]+(\S+)", log)[1]) == 0.
    assert not np.any(column("FRICTIONAL CONTACT ENERGY"))
    active = th[elastic > 0]
    assert 0 < active[0] < active[-1] < .8 * STOP
    vtk = (folder / "last.vtk").read_text()
    t, z = _animations(folder, vtk, _points())
    assert t[-1] > .99 * STOP
    # Two equal quads per strip. Count the middle row twice in each COM.
    upper = z[:, [0, 1, 2, 3, 2, 3, 4, 5]].mean(axis=1)
    lower = z[:, [6, 7, 8, 9, 8, 9, 10, 11]].mean(axis=1)
    com = .5 * (upper - lower)
    force = np.zeros_like(t)
    # Resolve binary32 animation quantization over a +/- 4 us window on
    # the actual native clock. Check the integral against free-flight momentum.
    for j in range(4, len(t) - 4):
        w = slice(j - 4, j + 5)
        force[j] = 2 * MASS * np.polyfit((t[w] - t[j]) / FRAME, com[w] - com[j], 2)[0] / FRAME**2
    free = t > .8 * STOP
    velocity = np.polyfit(t[free], com[free], 1)[0]
    impulse = MASS * (velocity + SPEED)
    assert velocity > 0 and _integral(t, force) == pytest.approx(impulse, rel=.005)
    return _Reference(folder, t, force, th, elastic, dict(
        onset=active[0], separation=active[-1], velocity=velocity, impulse=impulse, peak=force.max(),
    ), _native_boundary(vtk))


def compare_reference(ref: _Reference, device: str, precision: str) -> dict[str, float | np.ndarray]:
    model = load_rad(ref.folder / "xpull_0000.rad", ref.folder / "xpull_0001.rad")
    contact, = model.contacts
    assert isinstance(contact, EdgeContact)
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    state, = solver.contact_states
    conn = state.conn.numpy().copy()
    assert set(map(tuple, conn)) == ref.boundary
    samples = []

    def observe(time: float, force: np.ndarray, elastic: np.ndarray,
                active: np.ndarray) -> None:
        # Elastic LAW1, no erosion. The transition sequence must stay empty.
        assert np.all(active == 1)
        samples.append((time, force[:6, 2].sum(), elastic.item()))

    run = solver.replay(observe, force=solver.contact_normal_force, elastic=state.elastic_energy,
                        active=state.active)
    assert run.reached_t_end and run.status_code == STATUS_OK and not run.contact_deactivations
    assert run.final_time == pytest.approx(STOP)
    assert run.energy_history.records[-1].contact_friction_work == 0.
    t, force, elastic = np.asarray(samples).T
    active = t[elastic > 0]
    assert 0 < active[0] < active[-1] < .8 * STOP and force[-1] == 0.
    # Final velocities are staggered by dt_old/2. COM is in free flight,
    # so the stored velocity also describes the integer-time endpoint.
    velocity = np.average(run.v[:6, 2], weights=run.mass[:6])
    impulse = _integral(t, force)
    assert velocity > 0 and impulse == pytest.approx(MASS * (velocity + SPEED), rel=.001)
    mini = dict(onset=active[0], separation=active[-1], velocity=velocity,
                impulse=impulse, peak=force.max())
    metrics = {}
    for name, limit in LIMITS.items():
        native = ref.metrics[name]
        error = abs(mini[name] / native - 1)
        metrics["native_" + name] = native
        metrics["mini_" + name] = mini[name]
        metrics[name + "_error"] = error
        print(f"[TYPE11 {device} {precision}] {name} OC={native:.9g} mini={mini[name]:.9g} "
              f"raw error={error:.5%} limit={limit:.0%}")
    return dict(time=ref.time, native_force=ref.force, mini_force=np.interp(ref.time, t, force),
                energy_time=ref.energy_time, native_energy=ref.energy,
                mini_energy=np.interp(ref.energy_time, t, elastic), **metrics)


@pytest.fixture(scope="module")
def native_tools() -> None:
    if not all((ROOT / "exec" / f"{name}_win64.exe").is_file()
               for name in ("starter", "engine", "th_to_csv", "anim_to_vtk")):
        pytest.skip("OpenCourant solver or output converter unavailable")


@pytest.fixture(scope="module")
def native_edges(tmp_path_factory: pytest.TempPathFactory, native_tools: None) -> _Reference:
    return collect_reference(tmp_path_factory.mktemp("native_edges") / "xpull")


@pytest.fixture(scope="module")
def native_edge_sliding(tmp_path_factory: pytest.TempPathFactory, native_tools: None) -> tuple[Path, float, float]:
    folder = tmp_path_factory.mktemp("native_edge_sliding") / "xpull"
    history, vtk, _ = _native(folder, *_deck(sliding=True))
    starter = (folder / "xpull_0000.out").read_text(errors="replace")
    engine = (folder / "xpull_0001.out").read_text(errors="replace")
    assert "Double Precision Version" in engine and "DE-ACTIVATED FROM INTERFACE" not in engine
    assert "FRICTION FORMULATION: TOTAL (VISCOUS)" in starter
    assert float(re.search(r"FRICTION FACTOR[. ]+(\S+)", starter)[1]) == MU
    assert float(re.search(r"^ +CRITICAL DAMPING FACTOR[. ]+(\S+)", starter, re.M)[1]) == .05
    assert float(re.search(r"FRICTION CRITICAL DAMPING FACTOR[. ]+(\S+)", starter)[1]) == 1.
    _native_boundary(vtk)
    rows = list(csv.DictReader(history.decode("latin1").splitlines()))
    assert float(rows[-1]["time"]) > .99 * STOP
    assert float(rows[0]["X-MOMENTUM"]) == pytest.approx(MASS * SLIDE_SPEED)
    # I11FOR3:415-417,432-436 excludes normal damping from ECONVT.
    # Lines 908-934 accumulate only tangential power, exported at 1324-1329.
    work = float(rows[-1]["FRICTIONAL CONTACT ENERGY"])
    momentum_loss = MASS * SLIDE_SPEED - float(rows[-1]["X-MOMENTUM"])
    assert 0. < momentum_loss < MASS * SLIDE_SPEED and work > 0.
    assert any(float(row["ELASTIC CONTACT ENERGY"]) > 0. for row in rows)
    # Both clocks finish in free flight, when cumulative work and momentum
    # are constant despite the native T-file ending just before the stop.
    assert all(float(row["ELASTIC CONTACT ENERGY"]) == 0. and
               float(row["FRICTIONAL CONTACT ENERGY"]) == work and
               row["X-MOMENTUM"] == rows[-1]["X-MOMENTUM"] for row in rows[-10:])
    return folder, work, momentum_loss


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_edge_sliding(
    native_edge_sliding: tuple[Path, float, float], device: str, precision: str,
) -> None:
    folder, native_work, native_momentum_loss = native_edge_sliding
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    contact, = model.contacts
    assert isinstance(contact, EdgeContact) and contact.friction_form == "viscous"
    assert (contact.friction_coeff, contact.vis_n, contact.vis_t) == (MU, .05, 1.)
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                               allow_cpu_fallback=False, energy_log_every=1))
    samples = []

    def observe(time: float, normal: np.ndarray, friction: np.ndarray) -> None:
        drag = friction[:6].sum(axis=0)
        samples.append((time, normal[:6, 0].sum(), drag[0], np.linalg.norm(drag)))

    run = solver.replay(observe, normal=solver.contact_normal_force, friction=solver.contact_friction_force)
    assert run.reached_t_end and run.status_code == STATUS_OK and not run.contact_deactivations
    assert solver.contact_states[0].elastic_energy.numpy().item() == 0.
    work = -run.energy_history.records[-1].contact_friction_work
    momentum_loss = MASS * SLIDE_SPEED - np.dot(run.mass, run.v[:, 0])
    # The guided lower strip transmits a support reaction. A tilted normal
    # contributes to global x-momentum along with the signed friction force.
    time, normal_x, drag_x, magnitude = np.asarray(samples).T
    normal_impulse = _integral(time, normal_x)
    friction_impulse = _integral(time, magnitude)
    if precision == "float64":
        assert momentum_loss == pytest.approx(-_integral(time, drag_x) - normal_impulse, rel=1.e-10)
        assert friction_impulse > momentum_loss and normal_impulse > 0.
    print(f"Integrated friction magnitude={friction_impulse:.12g}, normal x-impulse={normal_impulse:+.12g}")
    print(f"[TYPE11 sliding {device} {precision}] work OC={native_work:.9g} mini={work:.9g} "
          f"error={abs(work / native_work - 1):.5%}, global x-momentum loss OC={native_momentum_loss:.9g} "
          f"mini={momentum_loss:.9g} error={abs(momentum_loss / native_momentum_loss - 1):.5%}")
    assert work == pytest.approx(native_work, rel=.10)
    assert momentum_loss == pytest.approx(native_momentum_loss, rel=LIMITS["impulse"])


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_edges(native_edges: _Reference, device: str, precision: str) -> None:
    q = compare_reference(native_edges, device, precision)
    for name, limit in LIMITS.items():
        assert q[name + "_error"] <= limit, name


def _erosion_deck() -> tuple[str, str]:
    """Pull both ends of a strip while a transverse probe loads the left edge."""
    f, i, b = _floats, _ints, " " * 10
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "strip", i(1, 1), "/PART/2", "probe", i(1, 1),
        "/MAT/LAW2/1", "steel", f(7800), f(200e9, .3), f(200e6, 1e9, 1), f(0, 1), "",
        "/FAIL/JOHNSON/1", f(.002, 0, 0, 0, 0), f(1) + i(1, 1), i(0),
        "/PROP/TYPE1/1", "shell", i(1, 2, 0, 0), f(.01, .01, .01, 0, 0),
        i(3) + b + f(.001, 5/6) + b + i(0, 1),
        "/NODE", *(i(n + 1) + f(.05 * (n // 2), .05 * (n % 2), 0.) for n in range(8)),
        i(9) + f(.025, -.025, .001025), i(10) + f(.025, .025, .001025),
        i(11) + f(.025, .025, .051025), i(12) + f(.025, -.025, .051025),
        "/SHELL/2", i(4, 9, 10, 11, 12),
        "/SHELL/1", i(1, 1, 3, 4, 2), i(2, 3, 5, 6, 4), i(3, 5, 7, 8, 6),
        "/GRNOD/NODE/1", "left", i(1, 2), "/GRNOD/NODE/2", "right", i(7, 8),
        "/GRNOD/NODE/3", "fixed", i(3, 4, 5, 6), "/GRNOD/NODE/4", "ends", i(1, 2, 7, 8),
        "/BCS/1", "clamp", "   111 111" + i(0, 3), "/BCS/2", "guide", "   011 111" + i(0, 4),
        "/INIVEL/TRA/1", "left", f(-100, 0, 0) + i(1),
        "/INIVEL/TRA/2", "right", f(50, 0, 0) + i(2),
        "/SURF/PART/5", "strip", i(1),
        "/GRNOD/PART/5", "probe", i(2), "/INIVEL/TRA/3", "approach", f(0, 0, -50) + i(5),
        "/SURF/PART/6", "probe", i(2),
        "/LINE/EDGE/7", "strip", i(5), "/LINE/EDGE/8", "probe", i(6),
        "/INTER/TYPE11/1", "erosion", i(8, 7, 5, 0, 0) + b + i(1, 2),
        f(0, 0, 0, 0) + i(1, 0), f(1, 0, .001, 0, 0),
        3*b + i(1000) + f(.05, 0, 0), 9*b + i(0), "/END",
    ]
    engine = ["/RUN/xpull/1", f(5.e-6), "/TFILE", f(1.e-8), "/ANIM/DT", f(0, 2.e-6),
              "/DT", f(.025, 0), "/PRINT/1", "/END"]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n"


@dataclass(frozen=True)
class _Erosion:
    folder: Path
    states: list[set[tuple[int, int]]]
    times: np.ndarray
    step: float


@pytest.fixture(scope="module")
def native_erosion(tmp_path_factory: pytest.TempPathFactory, native_tools: None) -> _Erosion:
    folder = tmp_path_factory.mktemp("native_erosion") / "xpull"
    history, last, cycles = _native(folder, *_erosion_deck())
    log = (folder / "xpull_0000.out").read_text(errors="replace")
    assert re.search(r"DELETION FLAG ON FAILURE OF MAIN ELEMENT .*SET TO +2\s*$", log, re.M)
    out = (folder / "xpull_0001.out").read_text(errors="replace")
    assert "Double Precision Version" in out and "DELETE SECONDARY LINE FROM INTERFACE" not in out
    # Record all three failed integration points on each end. /PRINT/1 puts
    # the cycle row immediately after the corresponding rupture message.
    assert re.findall(r"FAILURE \(JC\) OF SHELL ELEMENT +(\d+)", out) == ["1"] * 3 + ["3"] * 3
    events = re.findall(r"RUPTURE \(JOHNSON-COOK\) OF SHELL ELEMENT NUMBER +(\d+)\s+(\d+) +", out)
    assert [eid for eid, _ in events] == ["1", "3"]
    rows = list(csv.DictReader(history.decode("latin1").splitlines()))
    assert len(rows) == cycles
    indices = [int(cycle) for _, cycle in events]
    times = np.array([float(rows[j]["time"]) for j in indices])
    step = max(float(row["TIME STEP"]) for row in rows)
    # The T-file still contains the last spring energy on the rupture row.
    # The probe keeps approaching, yet no further impulse reaches it.
    j = indices[0]
    assert float(rows[j]["ELASTIC CONTACT ENERGY"]) > 0.
    assert all(float(row["ELASTIC CONTACT ENERGY"]) == 0. and
               row["Z-MOMENTUM"] == rows[-1]["Z-MOMENTUM"] for row in rows[j + 1:])

    # Three animations bracket both ruptures. The native converter exposes
    # connectivity and erosion status, not the internal line stiffness arrays.
    first, middle, _ = sorted(folder.glob("xpullA*"))
    converter = ROOT / "exec/anim_to_vtk_win64.exe"
    frames = [subprocess.check_output([str(converter), path.name], cwd=folder,
                                      text=True, timeout=30) for path in (first, middle)] + [last]
    clock = [float(vtk.split("TIME 1 1 double\n")[1].split()[0]) for vtk in frames]
    assert clock[0] == 0 < times[0] < clock[1] < times[1] < clock[2]

    states = [_native_boundary(vtk, live) for vtk, live in zip(frames, ((1, 2, 3, 4), (2, 3, 4), (2, 4)))]
    assert list(map(len, states)) == [12, 9, 6]
    return _Erosion(folder, states, times, step)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_edge_erosion(native_erosion: _Erosion, device: str, precision: str) -> None:
    ref = native_erosion
    model = load_rad(ref.folder / "xpull_0000.rad", ref.folder / "xpull_0001.rad")
    contact, = model.contacts
    assert isinstance(contact, EdgeContact) and contact.delete_segments_on_fail
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    edges, = solver.contact_states
    conn = edges.conn.numpy().copy()
    states, times = [], []
    previous_energy = 0.

    def observe(time: float, active: np.ndarray, force: np.ndarray,
                elastic: np.ndarray, x: np.ndarray) -> None:
        nonlocal previous_energy
        assert np.all((active == 0) | (active == 1))
        state = set(map(tuple, conn[active == 1]))
        if not states or states[-1] != state:
            if len(states) == 1:
                assert previous_energy > 0.
            states.append(state)
            times.append(time)
        if len(states) > 1:
            # The moving probe is still inside the original clearance.
            assert np.all((x[8:10, 2] > 0.) & (x[8:10, 2] < THICKNESS))
            assert not force.any() and elastic.item() == 0.
        previous_energy = elastic.item()

    run = solver.replay(observe, active=edges.active, force=solver.contact_normal_force,
                        elastic=edges.elastic_energy, x=solver.x)
    assert run.reached_t_end and run.status_code == STATUS_OK and not run.contact_deactivations
    assert states == ref.states
    print(f"[TYPE11 erosion {device} {precision}] active 12 -> 9 -> 6, "
          f"rupture us OC={ref.times * 1e6} mini={np.array(times[1:]) * 1e6}")
    # Neither solver interpolates the failure threshold within a step.
    np.testing.assert_allclose(times[1:], ref.times, atol=ref.step, rtol=0)
