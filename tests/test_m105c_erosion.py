# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A transverse lip catches a newly exposed seam between two tearing flanges.

OpenCourant starter/source/interfaces/inter3d1/i25neigh.F:805-921,
starter/source/interfaces/inter3d1/i25sti_edg.F:101-136,
engine/source/interfaces/int25/i25edge_switch.F:75-180,
engine/source/interfaces/int25/i25cor3e.F:220-221,378-495,
engine/source/interfaces/int25/i25for3e.F:190-247,290-295,338-355,466-480,
engine/source/interfaces/int25/i25asse.F:378-413,451-491,
engine/source/engine/resol.F:3250,3855,4145,
engine/source/output/ecrit.F:190,215-225,
engine/source/output/th/hist2.F:309-318,
engine/source/interfaces/intsort/i25optcd_edg.F:118-140,186-192 and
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

from miniexp import STATUS_OK, SolverConfig
from miniexp.io.rad import load_rad
from m10_replay import ReplaySolver
from test_m7_native import ROOT, _floats, _ints, _native

STOP, GAP = 4.5e-6, .001
SEAM = (3, 4)
QUAD_MASS = 7800. * GAP * .05 * np.hypot(.05, .005)


def _deck() -> tuple[str, str]:
    """The clamped crest is interior until the first flange ruptures.

    In the projected overlap, both strips slope away from the closest point.
    The closest vertex is over 2.4 mm from the opposite face, outside the
    1 mm gap throughout. Only the two crossing edges can transmit load.
    """
    f, i, b = _floats, _ints, " " * 10
    units = "                  kg                   m                   s"
    xyz = [(x, y, -.1 * abs(x)) for x in (-.05, 0., .05) for y in (-.025, .025)]
    xyz.extend([(-.025, 0., .0012), (.025, 0., .0012), (.025, .05, .0062), (-.025, .05, .0062)])
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "flanges", i(1, 1), "/PART/2", "probe", i(1, 1),
        "/MAT/LAW2/1", "steel", f(7800), f(200e9, .3), f(200e6, 1e9, 1), f(0, 1), "",
        "/FAIL/JOHNSON/1", f(.002, 0, 0, 0, 0), f(1) + i(1, 1), i(0),
        "/PROP/TYPE1/1", "shell", i(1, 2, 0, 0), f(.01, .01, .01, 0, 0),
        i(3) + b + f(GAP, 5/6) + b + i(0, 1),
        "/NODE", *(i(n) + f(*p) for n, p in enumerate(xyz, 1)),
        "/SHELL/1", i(1, 1, 3, 4, 2), i(2, 3, 5, 6, 4),
        "/SHELL/2", i(3, 7, 8, 9, 10),
        "/GRNOD/NODE/1", "left", i(1, 2), "/GRNOD/NODE/2", "right", i(5, 6),
        "/GRNOD/NODE/3", "crest", i(*SEAM), "/GRNOD/NODE/4", "ends", i(1, 2, 5, 6),
        "/GRNOD/PART/5", "probe", i(2),
        "/BCS/1", "clamp", "   111 111" + i(0, 3), "/BCS/2", "guide", "   011 111" + i(0, 4),
        "/BCS/3", "probe guide", "   110 000" + i(0, 5),
        "/INIVEL/TRA/1", "left", f(-100, 0, 0) + i(1),
        "/INIVEL/TRA/2", "right", f(50, 0, 0) + i(2),
        "/INIVEL/TRA/3", "approach", f(0, 0, -100) + i(5),
        "/SURF/PART/5", "flanges", i(1), "/SURF/PART/6", "probe", i(2),
        "/INTER/TYPE25/1", "erosion", i(6, 5, 0, 0, 0, 0) + b + i(2, 1, 0),
        i(0) + b + f(0, 0, 0, 0), f(0, 0) + i(0, 0) + f(0, 0),
        f(1, 0, 0, 0, 0), 2*b + i(1, 0) + f(.05) + i(0) + b + f(0),
        i(0, 0) + f(0) + b + i(0) + f(0) + b + i(0), "/END",
    ]
    engine = ["/RUN/xpull/1", f(STOP), "/TFILE", f(1.e-9), "/ANIM/DT", f(0, .5e-6),
              "/DT", f(.00625, 0), "/PRINT/1", "/END"]
    return "\n".join(rows) + "\n", "\n".join(engine) + "\n"


@dataclass(frozen=True)
class _Boundary:
    active: frozenset[tuple[int, int]]
    free: frozenset[tuple[int, int]]


def _boundary(vtk: str) -> _Boundary:
    """Reconstruct incidence from the native mesh, never from mini's CSR."""
    def column(name: str, count: int) -> np.ndarray:
        return np.fromstring(vtk.split(f"SCALARS {name} int 1\nLOOKUP_TABLE default\n")[1],
                             sep=" ", count=count, dtype=int)

    nodes = column("NODE_ID", 10)
    np.testing.assert_array_equal(np.sort(nodes), np.arange(1, 11))
    status = column("EROSION_STATUS", 3)
    assert np.isin(status, [0, 1]).all()
    elements = column("ELEMENT_ID", 3)
    np.testing.assert_array_equal(np.sort(elements), [1, 2, 3])
    np.testing.assert_array_equal(np.sort(elements[status == 1]), np.arange(4 - status.sum(), 4))
    if status.sum() == 1:
        points = np.fromstring(vtk.split("POINTS 10 float\n")[1], sep=" ", count=30).reshape(10, 3)
        distance = points[np.isin(nodes, [7, 8]), 2]
        assert np.all((distance > 0.) & (distance < GAP))
    cells = np.fromstring(vtk.split("CELLS 3 15\n")[1], sep=" ", count=15, dtype=int).reshape(3, 5)
    np.testing.assert_array_equal(cells[:, 0], 4)
    quads = nodes[cells[status == 1, 1:]]
    pairs = np.stack([quads, np.roll(quads, -1, axis=1)], axis=-1).reshape(-1, 2)
    edges, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    return _Boundary(frozenset(map(tuple, edges)), frozenset(map(tuple, edges[counts == 1])))


@dataclass(frozen=True)
class _Reference:
    folder: Path
    states: list[_Boundary]
    brackets: np.ndarray
    max_step: float
    onset: float
    peak_potential: float
    impulse: float


@dataclass(frozen=True)
class _Pulse:
    onset: float
    peak_potential: float
    peak_force: float
    impulse: float
    dissipation: float


def _predict_pulse(time: np.ndarray, step: np.ndarray, rupture: int, *, native: bool) -> _Pulse:
    """Integrate the two approaching lip nodes on the recorded structural clock.

    The crest is clamped. Its nodal mass for damping is M/2 in OpenCourant
    (failed mass retained) and M/4 after mini's mass rebuild. Each probe
    node carries M/4. The two lip nodes move together over this short pulse.
    Only the clock and rupture index come from the run being checked.
    """
    speed = 100.
    k = 200.e9 * GAP / (4. if native else 2.)
    reduced_mass = QUAD_MASS / (6. if native else 8.)
    c = .05 * np.sqrt(2. * k * reduced_mass)
    inset_z = .5 * GAP * .005 / np.hypot(.05, .005) if native else 0.
    entry = (.0002 + inset_z) / speed
    first = int(np.searchsorted(time, entry, side="right"))
    if native:
        # CAND_P removes the first penetrated sample. Native contact runs
        # before shell failure, so the last kick includes the rupture row.
        penetration = speed * step[first]
        first += 1
    else:
        penetration = speed * (time[first] - entry)
    stop = rupture + int(native)
    assert 0 < first < stop <= len(step)
    peak = potential = impulse = dissipation = 0.
    for n in range(first, stop):
        # I25ASSE doubles local nodal assembly. HIST2 books the spring
        # and viscous work once. DT12 spans successive half-step velocities.
        force = (2. if native else 1.) * (k * penetration + c * speed)
        peak = max(peak, force)
        potential = max(potential, .5 * k * penetration**2)
        dissipation += c * speed**2 * step[n - 1]
        kick = force * .5 * (step[n - 1] + step[n])
        impulse += kick
        speed -= kick / (.5 * QUAD_MASS)
        penetration += speed * step[n]
    return _Pulse(time[first], potential, peak, impulse, dissipation)


def _read_reference(folder: Path, history: bytes, last: str, cycles: int) -> _Reference:
    starter = (folder / "xpull_0000.out").read_text(errors="replace")
    engine = (folder / "xpull_0001.out").read_text(errors="replace")
    assert "Double Precision Version" in engine and "DE-ACTIVATED FROM INTERFACE" not in engine
    assert re.search(r"NUMBER OF SPMD DOMAINS +1\s*$", engine, re.M)
    assert re.search(r"CONTACT TYPES .*\s2\s*$", starter, re.M)
    assert re.search(r"EDGE FLAG[. ]+1\s*$", starter, re.M)
    assert re.search(r"DELETION FLAG ON FAILURE OF MAIN ELEMENT .*: +2\s*$", starter, re.M)
    # Starter reports input mode 0 as 1000. Verify the effective factors
    # that enter the independent pulse before reading its outcome.
    for field, value in (("STIFFNESS FORMULATION", 1000), ("STIFFNESS FACTOR", 1.),
                         ("GAP SCALE FACTOR", 1.), ("FRICTION FACTOR", 0.),
                         ("CRITICAL DAMPING FACTOR", .05)):
        assert float(re.search(rf"^ +{field}[. ]+(\S+)", starter, re.M)[1]) == value
    assert re.findall(r"FAILURE \(JC\) OF SHELL ELEMENT +(\d+)", engine) == ["1"] * 3 + ["2"] * 3
    events = re.findall(r"RUPTURE \(JOHNSON-COOK\) OF SHELL ELEMENT NUMBER +(\d+)\s+(\d+) +", engine)
    assert [eid for eid, _ in events] == ["1", "2"]
    rows = list(csv.DictReader(history.decode("latin1").splitlines()))
    assert len(rows) == cycles
    t, step, elastic, momentum, viscous, interface, mass = (
        np.array([float(row[name]) for row in rows])
        for name in ("time", "TIME STEP", "ELASTIC CONTACT ENERGY", "Z-MOMENTUM",
                     "FRICTIONAL CONTACT ENERGY", "CONTACT ENERGY", "MASS")
    )
    np.testing.assert_allclose(mass, 3. * QUAD_MASS, rtol=1.e-6)
    assert momentum[0] == pytest.approx(-100. * QUAD_MASS)
    assert np.all(np.diff(t) > 0) and STOP - step.max() <= t[-1] <= STOP
    i, j = (int(cycle) for _, cycle in events)
    # Native contact still acts on the rupture row before shell failure. The
    # guided flanges carry no z momentum, so the probe's subsequent free
    # flight can be checked independently of the contact energy channel.
    assert not np.any(elastic[:i + 1]) and np.all(momentum[:i + 1] == momentum[0])
    assert np.any(elastic[i + 1:j] > 0) and elastic[j] > 0 and momentum[j] > momentum[0]
    assert not np.any(elastic[j + 1:]) and np.all(momentum[j + 1:] == momentum[-1])
    # HIST2 exports ECONTV under the frictional label, including normal
    # dashpot work. Only the elastic interface energy vanishes after rupture.
    np.testing.assert_allclose(interface, elastic + viscous, rtol=2.e-6)
    assert viscous[j] > 0. and np.all(viscous[j:] == viscous[j])

    # I25COR3E moves the main edge inward, including a z component given
    # by the shallow fold. Bound that component using the maximum possible
    # outward end displacement before rupture. The first penetrated sample
    # sets CAND_P, so only the *following* cycle stores elastic energy.
    first = np.flatnonzero(elastic > 0)[0]
    for span in (.05, .05 + 50. * t[j]):
        inset_z = .5 * GAP * .005 / np.hypot(span, .005)
        assert np.searchsorted(t, (.0002 + inset_z) / 100.) == first - 1
    # Equal raw E*t springs in series, halved once in I25FOR3E. Its
    # reported potential does not include I25ASSE's second nodal scatter.
    native_k = 200.e9 * GAP / 4.
    assert elastic[first] == pytest.approx(.5 * native_k * (100. * step[first - 1])**2, rel=1.e-6)
    predicted = _predict_pulse(t, step, j, native=True)
    assert t[first] == predicted.onset
    assert elastic.max() == pytest.approx(predicted.peak_potential, rel=.001)
    assert viscous[-1] == pytest.approx(predicted.dissipation, rel=.001)
    # ECRIT centers velocity with half a kick. Use the two free-flight
    # plateaus, whose CSV rounding contributes up to 1e-6 N s in total.
    impulse = momentum[-1] - momentum[0]
    assert impulse == pytest.approx(predicted.impulse, abs=1.e-6)

    # The converter exports EROSION_STATUS and connectivity, not LEDGE.
    # Check every frame against the element IDs and the Engine's event clock.
    frames = sorted(folder.glob("xpullA*"))
    states = []
    for path in frames:
        vtk = last if path == frames[-1] else subprocess.check_output(
            [str(ROOT / "exec/anim_to_vtk_win64.exe"), path.name], cwd=folder, text=True, timeout=30,
        )
        time = float(vtk.split("TIME 1 1 double\n")[1].split()[0])
        state = _boundary(vtk)
        if not states or state != states[-1]:
            states.append(state)
        assert len(states) == 1 + np.count_nonzero(t[[i, j]] <= time)
    assert [(len(s.active), len(s.free)) for s in states] == [(11, 10), (8, 8), (4, 4)]
    assert [int(SEAM in s.active) * 2 - int(SEAM in s.free) for s in states] == [2, 1, 0]
    print(f"[OC TYPE25 erosion] {cycles} cycles, rupture us={t[[i, j]] * 1e6}, "
          f"peak spring={elastic.max():.9g} J, load begins at {t[first] * 1e6:.9g} us, "
          f"impulse={impulse:.9g} N s, residual viscous energy={viscous[-1]:.9g} J")
    brackets = np.column_stack((t[[i - 1, j - 1]], t[[i, j]]))
    return _Reference(folder, states, brackets, float(step.max()), t[first], elastic.max(), impulse)


@pytest.fixture(scope="module")
def native_erosion(tmp_path_factory: pytest.TempPathFactory) -> _Reference:
    if not all((ROOT / "exec" / f"{name}_win64.exe").is_file()
               for name in ("starter", "engine", "th_to_csv", "anim_to_vtk")):
        pytest.skip("OpenCourant solver or output converter unavailable")
    folder = tmp_path_factory.mktemp("native_type25_erosion") / "xpull"
    return _read_reference(folder, *_native(folder, *_deck()))


@dataclass(frozen=True)
class _Trace:
    states: list[_Boundary]
    time: np.ndarray
    parents: np.ndarray
    force: np.ndarray
    distance: np.ndarray
    elastic: np.ndarray

    @property
    def brackets(self) -> np.ndarray:
        before = np.flatnonzero(np.diff(self.parents))
        return np.column_stack((self.time[before], self.time[before + 1]))

    @property
    def impulse(self) -> float:
        return float(np.sum(.5 * (self.force[1:] + self.force[:-1]) * np.diff(self.time)))


def simulate(folder: Path, device: str = "cpu", precision: str = "float64") -> _Trace:
    """Replay device-side force and topology snapshots in batches."""
    paths = (folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    assert tuple(p.read_text(encoding="ascii") for p in paths) == _deck()
    model = load_rad(*paths)
    spec, = model.contacts
    assert spec.edge_mode == 1 and spec.delete_segments_on_fail
    assert (spec.stiffness_mode, spec.stiffness_scale, spec.vis_n, spec.friction_coeff) == (0, 1., .05, 0.)
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    contact, = solver.contact_states
    edges = contact.edges
    conn = np.sort(model.node_ids[edges.conn.numpy()], axis=1)
    states: list[_Boundary] = []
    samples = []
    # All three quads have the same area. Mini removes failed element mass,
    # whereas OpenCourant retains it. Only the probe has nonzero z momentum.
    order = np.argsort(model.node_ids)
    np.testing.assert_array_equal(model.node_ids[order], np.arange(1, 11))

    def observe(time: float, active: np.ndarray, free: np.ndarray, force: np.ndarray,
                elastic: np.ndarray, x: np.ndarray, mass: np.ndarray) -> None:
        assert np.isin(active, [0, 1]).all() and np.isin(free, [0, 1]).all()
        state = _Boundary(frozenset(map(tuple, conn[active == 1])), frozenset(map(tuple, conn[free == 1])))
        if not states or state != states[-1]:
            states.append(state)
        assert state.free <= state.active
        parents = 2 * int(SEAM in state.active) - int(SEAM in state.free)
        assert mass.sum() == pytest.approx((parents + 1) * QUAD_MASS)
        z = x[order[6:8], 2]
        assert np.all(z > 0)
        force = force[order]
        reaction = float(force[6:8, 2].sum())
        assert not force[[0, 1, 4, 5, 8, 9]].any()
        if parents != 1:
            assert not force.any() and elastic.item() == 0.
            if not parents:
                # A separating probe would not expose a stale seam.
                assert np.all(z < GAP)
        elif z.mean() < GAP:
            assert reaction > 0 and elastic.item() > 0.
            np.testing.assert_allclose(force[2:4, 2], -reaction / 2, rtol=1.e-5)
            np.testing.assert_allclose(force[6:8, 2], reaction / 2, rtol=1.e-5)
        samples.append((time, parents, reaction, z.mean(), elastic.item()))

    run = solver.replay(observe, active=edges.edge_active, free=edges.edge_free,
                        force=solver.contact_normal_force, elastic=contact.elastic_energy,
                        x=solver.x, mass=solver.mass)
    assert run.reached_t_end and run.status_code == STATUS_OK and not run.contact_deactivations
    assert run.final_time == pytest.approx(STOP)
    assert [(len(s.active), len(s.free)) for s in states] == [(11, 10), (8, 8), (4, 4)]
    trace = _Trace(states, *map(np.asarray, zip(*samples)))
    assert np.array_equal(np.unique(trace.parents), [0, 1, 2])
    assert np.count_nonzero(np.diff(trace.parents)) == 2
    assert trace.force.max() > 0 and trace.force[np.flatnonzero(trace.parents == 0)[0] - 1] > 0
    assert np.max(1. - trace.distance / GAP) <= .30
    # In the unified mode-0 law, the live parent supplies half of E*t.
    # Keep the force and potential zero after death even as distance falls.
    p = np.maximum(GAP - trace.distance.astype(float), 0.) * (trace.parents == 1)
    tol = 1.e-10 if precision == "float64" else 1.e-5
    np.testing.assert_allclose(trace.elastic, .5 * (200.e9 * GAP / 2.) * p**2,
                               atol=tol * 200.e9 * GAP**3, rtol=0.)
    predicted = _predict_pulse(trace.time, np.diff(trace.time),
                               int(np.flatnonzero(trace.parents == 0)[0]), native=False)
    assert trace.time[trace.force > 0][0] == predicted.onset
    assert trace.elastic.max() == pytest.approx(predicted.peak_potential, rel=.001)
    assert trace.force.max() == pytest.approx(predicted.peak_force, rel=.001)
    assert trace.impulse == pytest.approx(predicted.impulse, rel=.001)
    probe = order[6:]
    momentum_change = np.dot(run.mass[probe], run.v[probe, 2].astype(float) + 100.)
    assert trace.impulse == pytest.approx(momentum_change, rel=.001)
    print(f"[TYPE25 erosion {device} {precision}] rupture us={trace.brackets[:, 1] * 1e6}, "
          f"onset={trace.time[trace.force > 0][0] * 1e6:.9g} us, "
          f"peak={trace.force.max():.9g} N, spring={trace.elastic.max():.9g} J, "
          f"impulse={trace.impulse:.9g} N s, "
          "active 11 -> 8 -> 4, free 10 -> 8 -> 4, dead-edge force 0 N")
    return trace


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_rupture_exposes_loaded_seam(tmp_path: Path, device: str, precision: str) -> None:
    for n, text in enumerate(_deck()):
        (tmp_path / f"xpull_{n:04d}.rad").write_text(text, encoding="ascii")
    trace = simulate(tmp_path, device, precision)
    # The moving probe reaches a 1 mm gap after 0.2 mm of free flight.
    onset = np.flatnonzero(trace.force > 0)[0]
    assert trace.time[onset - 1] <= 2.e-6 <= trace.time[onset]


@pytest.mark.native
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native_rupture_exposes_loaded_seam(native_erosion: _Reference, device: str, precision: str) -> None:
    ref = native_erosion
    trace = simulate(ref.folder, device, precision)
    assert trace.states == ref.states
    # Preserve the maximum native timestep tolerance. The second rupture
    # differs by more than two local native steps, but both event brackets
    # must overlap even where the contact pulse cuts the timestep.
    np.testing.assert_allclose(trace.brackets[:, 1], ref.brackets[:, 1], atol=ref.max_step, rtol=0.)
    assert np.all(np.maximum(trace.brackets[:, 0], ref.brackets[:, 0])
                  <= np.minimum(trace.brackets[:, 1], ref.brackets[:, 1]))
    # Keep the unshifted differences visible alongside the independent
    # pulse gates. The native inset, preload removal and assembly differ.
    for name, mini, native in (("onset", trace.time[trace.force > 0][0], ref.onset),
                               ("peak potential", trace.elastic.max(), ref.peak_potential),
                               ("impulse", trace.impulse, ref.impulse)):
        print(f"[TYPE25 erosion RECORD] {name} mini={mini:.9g} OC={native:.9g} "
              f"raw error={abs(mini / native - 1.):.6%}")
