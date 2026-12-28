# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant qa-tests/miniqa/CRASH/crashtriangles/data/TRITUBV4_0000.rad
# OpenCourant starter/source/interfaces/inter3d1/i7sti3.F
# OpenCourant engine/source/interfaces/intsort/inter7_candidate_pairs.F90
# OpenCourant engine/source/interfaces/int07/i7cor3.F
# OpenCourant engine/source/interfaces/int07/i7dst3.F
# OpenCourant engine/source/interfaces/int07/i7for3.F

"""A returned lip on a continuous curved shell strikes its own backed crown.

The two independently generated decks isolate normal self-contact. Only the
tip moves. The quad lip's two guided nodes have equal masses and symmetry.
This makes total y momentum a direct measure of mean tip velocity, including
in the native global time history, without adding unsupported output cards.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pytest

from miniexp import STATUS_OK, Solver, SolverConfig
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _floats, _ints, _native

QA = Path("C:/SourceCodes/OpenCourant/qa-tests/miniqa/CRASH/crashtriangles")
GAP, CLEARANCE, SPEED = .001, 4e-6, 10.
RHO, YOUNG, NU = 7800., 210e9, .29
WIDTH, HEIGHT = .008, .024
STFAC = .200000003
CASES = ("half-cylinder", "curved-quad")
pytestmark = pytest.mark.native


@pytest.mark.skipif(not QA.is_dir(), reason="OpenCourant crashtriangles checkout unavailable")
def test_tritubv4_provenance() -> None:
    """Read the CC BY-NC QA case in place. Never redistribute its mesh."""
    starter, engine = (QA / "data" / f"TRITUBV4_{n:04d}.rad" for n in (0, 1))
    raw = starter.read_text()
    controls = engine.read_text()
    assert "/SHFRA/V4" in raw and "/RWALL/PLANE/500" in raw and "/RWALL/PLANE/501" in raw
    assert {"/TFILE/4", "/MON/ON", "/ANIM/GZIP"}.issubset(controls.splitlines())
    with pytest.raises(ValueError, match="Unsupported starter keyword '/RANDOM'"):
        load_rad(starter, engine)

    def card(name: str) -> list[str]:
        lines = raw.splitlines()
        result = []
        for line in lines[lines.index(name) + 1:]:
            if line.startswith("/"):
                break
            if line.strip() and not line.startswith("#"):
                result.append(line)
        return result

    assert card("/GRNOD/PART/2")[1].strip() == card("/SURF/PART/3")[1].strip() == "1"
    assert card("/INTER/TYPE7/1")[1].split()[:2] == ["2", "3"]
    points = {int(n): (float(x), float(y), float(z))
              for n, x, y, z in (line.split() for line in card("/NODE"))}
    triangles = [tuple(map(int, line.split()[1:4])) for line in card("/SH3N/1")]
    edges = Counter(tuple(sorted((a, b))) for t in triangles for a, b in zip(t, t[1:] + t[:1]))
    assert len(points) == 498 and len(triangles) == 900
    assert Counter(edges.values()) == {1: 90, 2: 1305}
    xyz = np.array([points[n] for n in sorted(set().union(*triangles))])
    assert xyz.shape == (496, 3) and len(np.unique(xyz[:, :2], axis=0)) == 16
    assert len(np.unique(xyz[:, 2])) == 31 and xyz[:, 1].min() == 0
    np.testing.assert_allclose(np.linalg.norm(xyz[:, :2], axis=1), 2.5, atol=.001)
    np.testing.assert_allclose(np.ptp(xyz, axis=0)[[0, 2]], [5., 10.])
    wall = card("/RWALL/PLANE/500")
    mass, *v = map(float, wall[3].split())
    assert mass == 100 and v == [0, 0, -100]
    log0, log1 = ((QA / "reference" / f"TRITUBV4_{n:04d}.out").read_text(errors="replace")
                  for n in (0, 1))
    assert re.search(r"NUMELTG:.*\b900\s*$", log0, re.M)
    assert float(re.search(r"GAP MIN\s*=\s*(\S+)", log0)[1]) == pytest.approx(.1665)
    row = re.search(r"^\s*0\s+0\.000\s+.*?NODE\s+\d+\s+0\.0%\s+\S+\s+(\S+)", log1, re.M)
    assert float(row[1]) == .5 * mass * np.dot(v, v) == 500_000


def _deck(case: str) -> tuple[str, str]:
    """Freeze the load, section and sampling clocks before any comparison."""
    assert case in CASES
    tri = case == "half-cylinder"
    bays, arc = (9, np.pi) if tri else (7, 2 * np.pi / 3)
    theta = np.linspace(-arc / 2, arc / 2, bays + 1)
    # Translation puts the flat crown at y=0 in both precisions.
    points = [(.05 * np.sin(a), .05 * (np.cos(a) - np.cos(arc / (2 * bays))), z)
              for z in np.linspace(0, .08, 5) for a in theta]
    quads = [(n, n+1, n+bays+2, n+bays+1)
             for row in range(4) for j in range(bays) for n in [1 + row * (bays + 1) + j]]
    crown = 1 + 4 * (bays + 1) + bays // 2
    base = len(points) + 1
    tip_y = -(GAP + CLEARANCE)
    # starter/source/elements/sh3n/coque3n/c3inmas.F:1132-1145 weights
    # vertex masses by angle/pi. The mini tri3 lump is one third. Only
    # an equilateral moving element isolates TYPE7 from that difference.
    half_width = HEIGHT / np.sqrt(3) if tri else WIDTH / 2
    points.extend((x, tip_y - HEIGHT, .068) for x in (-half_width, half_width))
    quads.append((crown, crown+1, base+1, base))
    tip = len(points) + 1
    if tri:
        points.append((0., tip_y, .068))
        cells = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
        cells.append((base, base+1, tip))
    else:
        points.extend((x, tip_y, .068) for x in (-WIDTH/2, WIDTH/2))
        cells = [*quads, (base, base+1, tip+1, tip)]

    f, i, blank = _floats, _ints, " " * 10
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "returned lip", i(1, 1), "/MAT/LAW1/1", "steel", f(RHO), f(YOUNG, NU),
        "/PROP/TYPE1/1", "shell", i(1, 2, 1, 0), f(.01, .01, .01, 0, 0),
        # Rotations, transverse motion and bending are suppressed. Native
        # LAW1 switches multi-fiber quads to global integration (warning 1084).
        i(2 if tri else 1) + blank + f(GAP, 5/6) + blank + i(0, 1), "/NODE",
        *(i(n) + f(*p) for n, p in enumerate(points, 1)),
        "/SH3N/1" if tri else "/SHELL/1", *(i(n, *c) for n, c in enumerate(cells, 1)),
        "/GRNOD/NODE/4", "backing", *(i(*range(n, min(n+10, tip))) for n in range(1, tip, 10)),
        "/GRNOD/NODE/5", "tip", i(*range(tip, len(points)+1)),
        "/BCS/1", "backing", "   111 111" + i(0, 4),
        "/BCS/2", "guide", "   101 111" + i(0, 5),
        "/INIVEL/TRA/1", "impact", f(0, SPEED, 0) + i(5),
        "/GRNOD/PART/2", "all nodes", i(1), "/SURF/PART/3", "all faces", i(1),
        "/INTER/TYPE7/1", "self", i(2, 3, 0, 0, 0) + blank + i(0, 0, 0, 0),
        f(0, 0, 0), f(0, 0, 0, 0) + i(0, 0), f(STFAC, 0, 0, 0, 0),
        i(0) + 2 * blank + i(0) + f(0, 0, 0),
        i(0, 0) + f(0) + i(0, 0, 0) + f(0) + i(0), "/END",
    ]
    engine = ["/RUN/xpull/1", f(8e-6), "/TFILE", f(5e-9), "/ANIM/DT", f(0, 1e-7),
              "/DT", f(.005, 0), "/PRINT/1", "/END"]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n"


@dataclass(frozen=True)
class _Reference:
    folder: Path
    case: str
    time: np.ndarray
    kinetic: np.ndarray
    internal: np.ndarray
    velocity: np.ndarray
    displacement: np.ndarray
    onset: float
    mass: float
    balance: float
    cycles: int
    seconds: float


def _native_balance(
    t: np.ndarray, v: np.ndarray, u: np.ndarray, ke: np.ndarray, ie: np.ndarray,
    elastic: np.ndarray, mass: float, count: int,
) -> float:
    """Recover normal dissipation omitted from this build's TH contact channel."""
    # i7for3.F:970-980,1075-1100. In this frame +y closes the gap.
    m = mass / count
    k = .5 * STFAC * YOUNG * GAP
    d = GAP + CLEARANCE - u
    assert d.min() > 0
    ratio = np.minimum(d/GAP, 1.)
    storage = count * k * GAP**2 * (ratio - 1. - np.log(ratio))
    np.testing.assert_allclose(storage, elastic, atol=1e-5 * ke[0])
    c = .05 * np.sqrt(2 * m * k / ratio * np.where(v > 0., 1./ratio, 1.))
    c += .32 * m * np.maximum(v, 0.) / d
    power = count * c * v**2 * (d < GAP)
    dissipated = np.r_[0., np.cumsum(.5 * np.diff(t) * (power[:-1] + power[1:]))]
    return float(np.max(np.abs((ke + ie + elastic + dissipated) / ke[0] - 1)))


def collect_reference(folder: Path, case: str) -> _Reference:
    start = perf_counter()
    history, vtk, cycles = _native(folder, *_deck(case))
    seconds = perf_counter() - start
    starter = (folder / "xpull_0000.out").read_text(errors="replace")
    engine = (folder / "xpull_0001.out").read_text(errors="replace")
    assert float(re.search(r"GAP MIN\s*=\s*(\S+)", starter)[1]) == pytest.approx(GAP)
    assert "DE-ACTIVATED FROM INTERFACE" not in engine
    rows = list(csv.DictReader(history.decode("latin1").splitlines()))

    def column(name: str) -> np.ndarray:
        return np.array([float(row[name]) for row in rows])

    t, ke, ie = column("time"), column("KINETIC ENERGY"), column("INTERNAL ENERGY")
    momentum = column("Y-MOMENTUM")
    mass = momentum[0] / SPEED
    v = momentum / mass
    # The equality of kinetic energy and squared mean speed checks symmetry
    # independently of the constraint masks, including both quad tip nodes.
    np.testing.assert_allclose(ke, .5 * mass * v**2, atol=1e-6 * ke[0])
    assert np.max(np.abs(column("ROTATION ENERGY"))) == 0
    assert cycles > 0 and t[0] == 0 and 0 < np.diff(t).min() <= np.diff(t).max() < 2e-8
    u = np.r_[0., np.cumsum(.5 * np.diff(t) * (v[1:] + v[:-1]))]
    elastic = column("ELASTIC CONTACT ENERGY")
    active = t[elastic > 0]
    assert 0 < active[0] < active[-1] < t[-1]
    assert t[u > CLEARANCE][0] == pytest.approx(active[0], rel=.05)
    # Check integrated motion against the last animation, allowing for the
    # output converter's rounding and at most one step of extrapolation.
    stamp = float(vtk.split("TIME 1 1 double\n")[1].split()[0])
    raw = vtk.split("POINTS ")[1].split("\n", 1)[1].split("CELLS")[0]
    points = np.fromstring(raw, sep=" ").reshape(-1, 3)
    end = points[np.isclose(points[:, 2], .068) & (points[:, 1] > -.01), 1]
    assert len(end) == (1 if case == "half-cylinder" else 2)
    expected = np.interp(stamp, t, u) + max(0., stamp-t[-1]) * v[-1]
    np.testing.assert_allclose(end + GAP + CLEARANCE, expected, atol=2e-7)
    balance = _native_balance(t, v, u, ke, ie, elastic, mass, len(end))
    return _Reference(folder, case, t, ke, ie, v, u, active[0], mass, balance, cycles, seconds)


class _Lip:
    def __init__(self, solver: Solver, count: int) -> None:
        self.solver = solver
        self.count = count
        self.samples: list[tuple[float, float, float]] = []

    def write_frame(self, time: float, points: np.ndarray, **kwargs) -> None:
        tip = points[-self.count:, 1]
        assert np.ptp(tip) < 1.e-8
        reaction = -self.solver.contact_normal_force.numpy()[-self.count:, 1].sum()
        self.samples.append((time, tip.mean() + GAP + CLEARANCE, reaction))

    def finalize(self, history):
        return None, None


def compare_reference(ref: _Reference, device: str, precision: str) -> dict[str, np.ndarray | float]:
    model = load_rad(ref.folder / "xpull_0000.rad", ref.folder / "xpull_0001.rad")
    assert len(model.contacts) == 1 and model.contacts[0].self_contact
    tri = ref.case == "half-cylinder"
    count = 1 if tri else 2
    start = perf_counter()
    solver = Solver(model, SolverConfig(device=device, precision=precision,
                                        energy_log_every=1, allow_cpu_fallback=False))
    trace = _Lip(solver, count)
    run = solver.run(output_sink=trace)
    seconds = perf_counter() - start
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    assert run.mass[-count:].sum() == pytest.approx(ref.mass, rel=1e-6)
    times, u, reaction = np.array(trace.samples).T
    assert np.all(np.diff(times) > 0) and times[0] == 0 and times[-1] >= ref.time[-1]
    records = run.energy_history.records
    # The first nonzero work is logged *after* the loaded drift. Its
    # preceding configuration supplied the force (RESOL steps 4b and 7c).
    first_work = next(i for i, r in enumerate(records) if r.contact_normal_work != 0)
    onset = records[first_work - 1].time
    # Independently bracket closure from the tip position on the output
    # clock. The force must already be present at the first closed frame.
    first_closed = np.flatnonzero(u > CLEARANCE)[0]
    assert times[first_closed - 1] < onset <= times[first_closed]
    assert reaction[first_closed] > 0
    # Staggered translational KE is at t-dt_old/2. Work and IE are at t.
    half = np.array([r.time - .5 * r.dt for r in records])
    valid = ref.time <= half[-1]
    t = ref.time[valid]
    ke = np.interp(t, half, [r.kinetic_energy for r in records])
    ie = np.interp(t, [r.time for r in records], [r.internal_energy for r in records])
    native_ke, native_ie = ref.kinetic[valid], ref.internal[valid]
    native_u = ref.displacement[valid]
    mini_u = np.interp(t, times, u)

    # A flat fixed crown bounds all swept tip positions. Only y is free.
    # The 4 µm clearance is additional to GAP. Use a speed bound from the
    # measured energy, enlarged to cover the full output interval. Even a
    # missed tip crossing must cover at least this distance to the crown.
    for disp, clock, energy in ((u, times, ke), (native_u, t, native_ke)):
        assert energy.max() <= 1.05 * native_ke[0]
        assert CLEARANCE < disp.max() < GAP + CLEARANCE - 2 * SPEED * np.diff(clock).max()
    native_pg = np.maximum(0., native_u - CLEARANCE) / GAP
    mini_pg = np.maximum(0., mini_u - CLEARANCE) / GAP

    # Recover the native contact-only impulse by subtracting the supporting
    # lip's plane-stress membrane impulse from the measured momentum change.
    # The one-mode triangle has half the area of a rectangle. The small
    # strain approximation is bounded by the measured peak extension.
    assert max(abs(native_u)) / HEIGHT < .002
    area_factor = HEIGHT / np.sqrt(3) if tri else WIDTH
    k_lip = YOUNG * GAP * area_factor / (HEIGHT * (1-NU**2))
    native_impulse = ref.mass * (SPEED - ref.velocity[valid][-1]) - k_lip * np.sum(.5 * (native_u[1:] + native_u[:-1]) * np.diff(t))
    aligned_force = np.interp(t, times, reaction)
    mini_impulse = np.sum(.5 * (aligned_force[1:] + aligned_force[:-1]) * np.diff(t))
    assert native_impulse > 0 and mini_impulse > 0
    assert native_pg[-1] == mini_pg[-1] == 0
    # No external work, rotations or sliding. At release, both elastic
    # contact stores vanish. Native TH omits part of the normal damping
    # from CONTACT ENERGY, so compare the mechanical loss separately.
    e0 = native_ke[0]
    native_loss = 1 - (native_ke[-1] + native_ie[-1]) / e0
    loss = 1 - (ke[-1] + ie[-1]) / e0
    balance = max(abs(r.energy_balance_ratio - 1) for r in records)
    metrics = dict(native_onset=ref.onset, mini_onset=onset,
                   native_impulse=native_impulse, mini_impulse=mini_impulse,
                   onset_error=abs(onset/ref.onset-1), impulse_error=abs(mini_impulse/native_impulse-1),
                   ke_l2=np.linalg.norm(ke-native_ke)/np.linalg.norm(native_ke),
                   ie_l2=np.linalg.norm(ie-native_ie)/np.linalg.norm(native_ie),
                   native_loss=native_loss, mini_loss=loss, balance=balance, native_balance=ref.balance,
                   native_pg_max=native_pg.max(), mini_pg_max=mini_pg.max(),
                   native_seconds=ref.seconds, mini_seconds=seconds,
                   native_cycles=ref.cycles, mini_cycles=run.cycles)
    print(f"[TYPE7 self {ref.case} {device} {precision}] " +
          " ".join(f"{k}={value:.9g}" for k, value in metrics.items()))
    return dict(time=t, native_ke=native_ke, mini_ke=ke, native_ie=native_ie,
                mini_ie=ie, native_pg=native_pg, mini_pg=mini_pg, **metrics)


@pytest.fixture(scope="module", params=CASES)
def native_fold(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> _Reference:
    if not all((ROOT / "exec" / f"{name}_win64.exe").is_file()
               for name in ("starter", "engine", "th_to_csv", "anim_to_vtk")):
        pytest.skip("OpenCourant solver or output converter unavailable")
    return collect_reference(tmp_path_factory.mktemp("native_fold") / "xpull", request.param)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_fold(native_fold: _Reference, device: str, precision: str) -> None:
    q = compare_reference(native_fold, device, precision)
    for name in ("onset_error", "impulse_error", "ke_l2", "ie_l2"):
        assert q[name] <= .05, name
    assert max(q["native_pg_max"], q["mini_pg_max"]) <= .30
    assert abs(q["mini_loss"] - q["native_loss"]) <= .05
    assert max(q["balance"], q["native_balance"]) <= .03
