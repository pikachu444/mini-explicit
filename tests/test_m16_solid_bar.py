# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Multielement tetrahedra and prisms, common decks and independent checks.

OpenCourant engine/source/output/th/thnod.F reports staggered velocities.
OpenCourant starter/source/elements/solid/solide10/s10mass3.F defines the
corner/midside weights used for the free bar's kinetic invariants.
OpenCourant starter/source/elements/thickshell/solide6c/s6mass3.F distributes
prism mass equally for the default PTG.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import cache
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pytest

from m10_replay import ReplaySolver
from m16_solid_bar import Bar, HALF_WIDTH, RHO, SPEED, YOUNG, bar_deck, bar_mesh
from miniexp import STATUS_OK, Model, Solver, SolverConfig
from miniexp.io.rad import load_rad
from test_m7_native import ROOT, _native


ELEMENTS = ("tet10", "penta6")


@pytest.fixture(scope="module", params=[Bar(e, w) for e in ELEMENTS for w in (False, True)], ids=str)
def decks(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> tuple[Bar, Path]:
    case = request.param
    base = tmp_path_factory.mktemp(str(case))
    for split in (True, False):
        folder = base / ("joint" if split else "full")
        folder.mkdir()
        for k, card in enumerate(bar_deck(case, split=split)):
            (folder / f"xpull_{k:04d}.rad").write_text(card, encoding="ascii")
    return case, base


def _load(folder: Path) -> Model:
    return load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")


@pytest.mark.parametrize("element", [*ELEMENTS, "hex8"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_extreme_mass_units(tmp_path: Path, device: str, precision: str, element: str) -> None:
    """A stress around 1e21 fg/(m s²) is finite, but its float32 square overflows."""
    if element == "hex8":
        deck = (
            "/BEGIN\nsolid\n2024 0\nkg m s\nkg m s\n"
            "/PART/1\nsolid\n1 1\n/PROP/SOLID/1\nsolid\n24 2 0 0 0 0 1000\n"
            "/MAT/LAW1/1\nelastic\n1000\n1.e9 0\n/NODE\n"
            "1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n"
            "5 0 0 1\n6 1 0 1\n7 1 1 1\n8 0 1 1\n"
            "/BRICK/1\n1 1 2 3 4 5 6 7 8\n/END\n"
        )
    else:
        deck, _ = bar_deck(Bar(element, False))
    path = tmp_path / "units.rad"
    lines = deck.splitlines()
    work = lines.index("/BEGIN") + 4
    results = []
    for unit, factor in (("kg", 1.), ("fg", 1.e18)):
        lines[work] = lines[work].replace("kg", unit)
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
        model = load_rad(path)
        assert model.materials[1].E == pytest.approx(YOUNG*factor)
        solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
        velocity = np.zeros_like(model.nodes)
        velocity[:, 0] = model.nodes[:, 0]
        solver.v.assign(velocity.astype(precision))
        solver.dt_min_buf.fill_(1.e20)
        solver._launch_internal_forces(1.e-6, .8)
        assert solver.status_buf.numpy()[0] == STATUS_OK
        dt = solver.dt_min_buf.numpy()[0]
        assert 0. < dt < 1.e20
        stress = np.concatenate([b.stress.numpy() for _, b in solver.block_states])
        results.append((float(dt), stress.astype(float)/factor, solver.f.numpy().astype(float)/factor,
                        solver.energy_buf.numpy()/factor))
    tol = 1.e-4 if precision == "float32" else 1.e-9
    for reference, converted in zip(*results, strict=True):
        np.testing.assert_allclose(converted, reference, atol=tol*np.max(np.abs(reference)), rtol=0.)


@pytest.mark.host
def test_conforming_bar(decks: tuple[Bar, Path]) -> None:
    case, base = decks
    model = _load(base / "joint")
    xyz, conn = bar_mesh(case)
    np.testing.assert_array_equal(model.nodes, xyz)
    left, right = model.element_meshes
    assert left.elem_type == right.elem_type == case.element
    np.testing.assert_array_equal(np.vstack((left.conn, right.conn)), conn)
    shared = np.intersect1d(left.conn, right.conn)
    assert len(shared) == (9 if case.element == "tet10" else 5)
    np.testing.assert_array_equal(shared, np.flatnonzero(xyz[:, 0] == .5))


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("gradient", [0, 1], ids=["tension", "shear"])
@pytest.mark.parametrize("skew", [False, True], ids=["regular", "skew"])
@pytest.mark.parametrize("element", ELEMENTS)
def test_affine_patch(tmp_path: Path, device: str, precision: str, gradient: int, skew: bool,
                      element: str) -> None:
    for k, card in enumerate(bar_deck(Bar(element, False), skew=skew)):
        (tmp_path / f"xpull_{k:04d}.rad").write_text(card, encoding="ascii")
    model = _load(tmp_path)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    # Prescribe v = L x at the end of the step, without a preceding solve.
    v = np.zeros_like(model.nodes)
    v[:, 0] = model.nodes[:, gradient]
    solver.v.assign(v.astype(precision))
    step = 1.e-6
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(step, .4)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    assert 0. < solver.dt_min_buf.numpy()[0] < 1.e20
    stress = np.concatenate([b.stress.numpy() for _, b in solver.block_states])
    assert stress.shape == (12*4 if element == "tet10" else 8, 3, 3)
    # nu=0 gives lambda=0, shear modulus E/2.
    expected = np.zeros((3, 3))
    expected[0, gradient] += .5
    expected[gradient, 0] += .5
    # x_mid = (I - dt L/2) x. Thus L_mid = L/(1-dt/2) for uniaxial
    # extension, while L_mid = L in simple shear because L squared vanishes.
    if gradient == 0:
        expected /= 1. - .5*step
    tol = 1.e-9 if precision == "float64" else 1.e-4
    assert np.max(abs(stress/(YOUNG*step) - expected)) <= tol*np.max(expected)
    force = solver.f.numpy().astype(float)
    x = model.nodes
    interior = np.all((x > 0.) & (x < [1., .5, .5]), axis=1)
    assert np.count_nonzero(interior) == (3 if element == "tet10" else 1)
    scale = YOUNG*step*.5**2*np.max(expected)
    assert np.max(np.linalg.norm(force[interior], axis=1)) <= tol*scale
    assert np.linalg.norm(force.sum(axis=0)) <= tol*scale
    assert np.linalg.norm(np.cross(x, force).sum(axis=0)) <= tol*scale
    if gradient == 0:
        assert -force[x[:, 0] == 1., 0].sum() == pytest.approx(scale, rel=tol)
    # Virtual work includes edge and corner nodes on all lateral faces.
    assert -np.sum(force*v) == pytest.approx(scale, rel=tol)


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("skew", [False, True], ids=["regular", "skew"])
@pytest.mark.parametrize("element", ELEMENTS)
def test_independent_interface_forces(tmp_path: Path, device: str, precision: str,
                                      skew: bool, element: str) -> None:
    """Cut the patch before assembly so opposite nodal tractions cannot cancel."""
    for k, card in enumerate(bar_deck(Bar(element, False), skew=skew)):
        (tmp_path / f"xpull_{k:04d}.rad").write_text(card, encoding="ascii")
    patch = _load(tmp_path)
    left, right = patch.element_meshes
    interface = np.intersect1d(left.conn, right.conn)
    assert len(interface) == (9 if element == "tet10" else 5)
    step = 1.e-6
    tractions = []
    for mesh in (left, right):
        ids, local = np.unique(mesh.conn.ravel(), return_inverse=True)
        half = Model()
        half.add_material(patch.materials[1])
        half.add_property(patch.properties[1])
        half.add_part(patch.parts[mesh.part_id])
        half.add_nodes(patch.nodes[ids], node_ids=patch.node_ids[ids])
        half.add_elements(element, mesh.part_id, local.reshape(mesh.conn.shape))
        solver = Solver(half, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
        v = np.zeros_like(half.nodes)
        v[:, 0] = half.nodes[:, 0]
        solver.v.assign(v.astype(precision))
        solver.dt_min_buf.fill_(1.e20)
        solver._launch_internal_forces(step, .4)
        assert solver.status_buf.numpy()[0] == STATUS_OK
        tractions.append(solver.f.numpy()[np.searchsorted(ids, interface)].astype(float))

    # With uniaxial stress, n_x dA is the yz projection even on the skew cut.
    # Linear triangle corners carry A/3. Quadratic triangles place all of
    # that load on the three edge midpoints, with zero corner force.
    yz = patch.nodes[interface, 1:]
    center = np.count_nonzero(yz == .25, axis=1)
    weights = np.where(center == 2, 1./3., 1./6.)
    if element == "tet10":
        weights[center == 0] = 0.
    assert weights.sum() == pytest.approx(1.)
    resultant = YOUNG*step*.5**2 / (1. - .5*step)
    expected = np.zeros_like(tractions[0])
    expected[:, 0] = resultant*weights
    for actual, sign in zip(tractions, (-1., 1.), strict=True):
        assert actual[:, 0].sum() == pytest.approx(sign*resultant, rel=.03)
        assert np.linalg.norm(actual-sign*expected, axis=1).sum() <= .03*resultant
    mismatch = np.linalg.norm(tractions[0]+tractions[1], axis=1).sum()/resultant
    print(element, skew, device, precision, "cut forces", [t[:, 0].sum() for t in tractions],
          "relative imbalance", mismatch)
    assert mismatch <= .03


@dataclass
class History:
    time: np.ndarray
    signal: np.ndarray
    internal: np.ndarray


def _metrics(case: Bar, history: History, end: float) -> np.ndarray:
    t, y = history.time, history.signal
    assert t[0] == 0. and t[-1] >= end and np.all(np.diff(t) > 0.)
    if not case.wave:
        return np.array([np.interp(end, t, y), np.interp(end, t, history.internal)])
    # The left pulse reflects at x=0 and first reaches the gauge at .8125 ms.
    # Use a common window entirely before that or the far-end reflection.
    keep = t < end
    clock = np.r_[t[keep], end]
    speed = np.r_[y[keep], np.interp(end, t, y)]
    j = speed.argmax()
    assert 0 < j < len(clock)-1
    # Interpolate the peak in local time to avoid dt quantization of arrival.
    near = slice(j-1, j+2)
    a, b, c = np.polyfit(clock[near] - clock[j], speed[near], 2)
    assert a < 0.
    arrival = clock[j] - b/(2*a)
    assert clock[j-1] <= arrival <= clock[j+1]
    impedance = RHO*SPEED / case.cells**2
    return np.array([arrival, c-b*b/(4*a), impedance*np.trapezoid(speed**2, clock)])


def _invariants(case: Bar) -> tuple[float, float, float]:
    n = case.cells
    mass = RHO/n**2
    if case.wave:
        # Uniform axial sampling integrates both cosine harmonics exactly.
        return mass, mass*HALF_WIDTH, .5*mass*.75*HALF_WIDTH
    xyz, conn = bar_mesh(case)
    weights = np.array([1/32]*4 + [7/48]*6) if case.element == "tet10" else np.full(6, 1/6)
    return mass, mass*.5, .5*mass*np.mean(xyz[conn, 0]**2 @ weights)


@cache
def _mini(case: Bar, folder: Path, device: str, precision: str) -> History:
    model = _load(folder)
    wave = case.wave
    gauge = np.flatnonzero(model.nodes[:, 0] == (.75 if wave else 1.))
    request, = model.node_histories
    np.testing.assert_array_equal(request.node_indices, gauge)
    assert request.fields == (("velocity_x",) if wave else ("displacement_x",))
    # Replay gathers the same section in batches instead of repeating /TH output.
    model.node_histories.clear()
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              allow_cpu_fallback=False, energy_log_every=1))
    mass, momentum, kinetic = _invariants(case)
    tol = 1.e-10 if precision == "float64" else 1.e-5
    assert solver.mass.numpy().sum() == pytest.approx(mass, rel=tol)
    initial = np.array([momentum, 0., 0.])
    assert np.linalg.norm(solver.compute_linear_momentum()-initial) <= tol*momentum
    values = []

    def observe(t: float, v: np.ndarray) -> None:
        values.append(v[gauge, 0].mean(dtype=float))

    result = solver.replay(observe, v=solver.v)
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert np.linalg.norm(solver.compute_linear_momentum()-initial) <= tol*momentum
    records = result.energy_history.records
    assert records[0].kinetic_energy == pytest.approx(kinetic, rel=tol)
    assert max(abs(r.total_energy/kinetic - 1.) for r in records) <= .01
    assert all(r.hourglass_energy == r.external_work == 0. for r in records)
    t = np.array([r.time for r in records])
    dt = np.array([r.dt for r in records])
    assert np.all(np.isfinite(dt)) and np.all(dt[1:] > 0.) and t[-1] == case.stop
    # Velocity belongs to the stored half-step. Integration of the same drift
    # increments avoids subtracting nearly equal coordinates in float32.
    if wave:
        t -= .5*dt
        signal = np.array(values)
    else:
        signal = np.cumsum(dt*values)
    history = History(t, signal, np.array([r.internal_energy for r in records]))
    print(case, folder.name, device, precision, "dt", min(dt[1:-1]), "peak drift",
          max(abs(r.total_energy/kinetic - 1.) for r in records),
          "metrics", _metrics(case, history, _window(case)), flush=True)
    return history


def _window(case: Bar) -> float:
    return .0007 if case.wave else 1.1e-5


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_shared_face(decks: tuple[Bar, Path], device: str, precision: str) -> None:
    case, base = decks

    def metrics(name: str, dev: str, prec: str) -> np.ndarray:
        return _metrics(case, _mini(case, base / name, dev, prec), _window(case))

    joint = metrics("joint", device, precision)
    assert np.all(joint > 0.)
    np.testing.assert_allclose(joint, metrics("full", device, precision), rtol=.03)
    if case.wave:
        np.testing.assert_allclose(joint, [.5/SPEED, .5, .5*_invariants(case)[2]], rtol=.05)
    if device != "cpu":
        np.testing.assert_allclose(joint, metrics("joint", "cpu", precision), rtol=.002)
    if precision != "float64":
        np.testing.assert_allclose(joint, metrics("joint", device, "float64"), rtol=.01)


@pytest.fixture(scope="module")
def reference(decks: tuple[Bar, Path]) -> History:
    case, base = decks
    for exe in ("starter", "engine", "anim_to_vtk", "th_to_csv"):
        if not (ROOT / "exec" / f"{exe}_win64.exe").is_file():
            pytest.skip(f"OpenCourant {exe} unavailable")
    folder = base / "native"
    cards = [(base / "joint" / f"xpull_{k:04d}.rad").read_text("ascii") for k in (0, 1)]
    raw, _, cycles = _native(folder, *cards, prewrite_engine=True)
    log = (folder / "xpull_0000.out").read_text(errors="replace")
    if case.element == "tet10":
        assert re.search(r"ITET10 .*? +1000\s*$", log, re.M)
        part_flags = r" +1 +2 +0 +1 +0 +0 +0\b"
    else:
        # initia.F:3542 writes IHBE=15 for every six-node review row.
        # The actual property drives forint.F:717 (JHBE=24, ISOLNOD=6).
        assert re.search(r"SOLID FORMULATION FLAG[. ]+= +24\s*$", log, re.M)
        part_flags = r" +15 +2 +0 +2 +0 +0 +0\b"
    header = r"Isolid +Ismstr +Icpre +Iframe +IHKT +Itetra4 +Itetra10.*\n"
    assert len(re.findall(header + part_flags, log)) == 2
    data = np.loadtxt(BytesIO(raw), delimiter=",", skiprows=1)
    assert np.isfinite(data).all() and cycles >= len(data)
    names = next(csv.reader([raw.splitlines()[0].decode("ascii")]))
    xyz, _ = bar_mesh(case)
    ids = np.flatnonzero(xyz[:, 0] == (.75 if case.wave else 1.))+1
    assert data.shape[1] == 24 + len(ids)
    assert [int(name.split()[1]) for name in names[24:]] == list(ids)
    mass, momentum, kinetic = _invariants(case)
    # Native TH files expose single-precision channels with seven digits.
    np.testing.assert_allclose(data[:, 6], mass, rtol=1.e-6)
    np.testing.assert_allclose(data[:, 3:6], np.tile([momentum, 0., 0.], (len(data), 1)),
                               rtol=0., atol=momentum*1.e-6)
    assert data[0, 2] == pytest.approx(kinetic, rel=1.e-6)
    assert np.max(np.abs((data[:, 1]+data[:, 2])/kinetic-1.)) <= .01
    assert np.all(data[:, [9, 12]] == 0.)
    # Added mass is the difference of two floating-point mass totals.
    assert np.max(abs(data[:, 17])) <= mass*1.e-10
    t, dt = data[:, 0], data[:, 7]
    assert np.all(dt > 0.)
    if case.wave:
        t = t - .5*np.r_[0., dt[:-1]]
    native = History(t, data[:, 24:].mean(axis=1), data[:, 1])
    print(case, "native", cycles, dt.min(), _metrics(case, native, _window(case)), flush=True)
    return native


@pytest.mark.native
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_native_bar(decks: tuple[Bar, Path], reference: History, device: str, precision: str) -> None:
    case, base = decks
    end = _window(case)
    mini = _mini(case, base / "joint", device, precision)
    np.testing.assert_allclose(_metrics(case, mini, end), _metrics(case, reference, end),
                               rtol=.05 if case.wave else .03)
