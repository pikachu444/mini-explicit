# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed thin-wall crush. See OpenCourant engine/source/interfaces/int07/i7for3.F
and engine/source/interfaces/intsort/inter7_candidate_pairs.F90.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pytest

from examples.m10_tube import LENGTH, THICKNESS, square_tube, tube_deck
from miniexp import Solver, SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from m10_native_tube import collect_native_tube, compare_tube
from m10_replay import ReplaySolver
from test_m7_native import ROOT
from tube_metrics import _certify_separation, _geometry, compare_force, synchronized_impulse


def _early_impact(device: str, precision: str, triangles: bool) -> np.ndarray:
    side = 6
    model = square_tube(side, triangles=triangles)
    model.output.t_end = 8e-6
    model.output.dt_vtk = None
    conn = model.build_element_blocks()[0].conn
    edges = np.stack((conn, np.roll(conn, -1, axis=1)), axis=-1).reshape(-1, 2)
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert (counts == 1).sum() == 8 * side and counts.max() == 2
    assert model.num_nodes == 4 * side * (3 * side + 1)
    assert len(np.unique(model.nodes, axis=0)) == model.num_nodes
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    run = solver.run()
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    assert run.rwall_impulses[1][0][2] > 0.
    assert run.x[:, 2].min() >= -np.finfo(precision).eps * LENGTH
    assert run.energy_history.records[-1].internal_energy > 0.
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    return np.array([run.rwall_impulses[1][0][2], run.energy_history.records[-1].internal_energy])


@pytest.fixture(scope="module", params=[False, True], ids=["shell4", "tri3"])
def early_response(request: pytest.FixtureRequest) -> tuple[bool, dict[str, np.ndarray]]:
    return request.param, {prec: _early_impact("cpu", prec, request.param) for prec in ("float32", "float64")}


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_closed_tube_impact(
    device: str, precision: str, early_response: tuple[bool, dict[str, np.ndarray]],
) -> None:
    """Compare pre-buckling wall impulse and internal energy across devices."""
    triangles, cpu = early_response
    values = cpu[precision] if device == "cpu" else _early_impact(device, precision, triangles)
    np.testing.assert_allclose(values, cpu[precision], rtol=.002)
    np.testing.assert_allclose(values, cpu["float64"], rtol=.01)


@pytest.mark.host
def test_swept_crossing_detector() -> None:
    quad = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
    crossing = np.stack((quad - [0., 0., 1.], quad + [0., 0., 1.]))[None]
    with pytest.raises(AssertionError, match="could not be separated"):
        _certify_separation(crossing)
    _certify_separation(crossing + [1.01, 0., 0.])


def test_tube_geometry_diagnostics() -> None:
    """The independent broad phase must include a crossing between clear frames."""
    quad = THICKNESS * np.array([[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.]])
    face = np.arange(4, dtype=np.int32)[None]
    start = np.vstack((quad, [0., 0., 2 * THICKNESS]))
    end = np.vstack((quad, [0., 0., .75 * THICKNESS]))
    np.testing.assert_allclose(_geometry([start, end], face), [0., .25], atol=1e-15)
    with pytest.raises(AssertionError, match="could not be separated"):
        _geometry([start, start * [1., 1., -1.]], face)


@dataclass
class _CrushFrames:
    solver: Solver
    side: int
    time: list[float] = field(default_factory=list)
    impulse: list[float] = field(default_factory=list)
    stroke: list[float] = field(default_factory=list)
    compression: list[float] = field(default_factory=list)
    batch: list[np.ndarray] = field(default_factory=list)
    fold_history: list[np.ndarray] = field(default_factory=list)

    def _flush(self) -> None:
        values = _geometry(self.batch, self.solver.element_blocks[0].conn)
        self.compression.extend(values[1:])
        self.batch = self.batch[-1:]

    def observe(self, time: float, points: np.ndarray, reaction: np.ndarray) -> None:
        points = points.astype(np.float64, copy=False)
        self.time.append(time)
        self.impulse.append(reaction[0, 2])
        self.stroke.append(LENGTH - points[-4 * self.side:, 2].mean())
        centers = points.reshape(-1, 4 * self.side, 3)[:, self.side // 2::self.side, 2]
        reverse = np.diff(centers, axis=0) < 0.
        self.fold_history.append((reverse & ~np.vstack((np.zeros((1, 4), bool), reverse[:-1]))).sum(axis=0))
        self.batch.append(points)
        if len(self.batch) == 33:
            self._flush()


@pytest.mark.host
def test_variable_step_impulse_clock() -> None:
    # Steps of 2, 4 and 6 s. Momentum samples at 1, 4 and 9 s
    # represent an initial impulse of 5 N s and a constant force of 3 N.
    np.testing.assert_allclose(synchronized_impulse(
        np.array([0., 2., 6., 12.]), np.array([0., 8., 17., 32.])), [0., 11., 23., 32.])


def crush(device: str = "cpu", precision: str = "float64") -> dict[str, np.ndarray]:
    side = 10
    with TemporaryDirectory(prefix="tube-") as folder:
        paths = [Path(folder) / f"xpull_{n:04d}.rad" for n in range(2)]
        for path, card in zip(paths, tube_deck(), strict=True):
            path.write_text(card, encoding="ascii")
        model = load_rad(*paths)
    assert model.num_nodes == 1240 and len(model.build_element_blocks()[0].conn) == 1200
    assert model.point_masses[0].masses.sum() == pytest.approx(16.)
    assert model.output.t_end == .00275 and model.output.cfl == .8
    solver = ReplaySolver(model, SolverConfig(
        device=device, precision=precision, allow_cpu_fallback=False, energy_log_every=1,
    ))
    frames = _CrushFrames(solver, side)
    start = perf_counter()
    run = solver.replay(frames.observe, points=solver.x, reaction=solver.rwall_states[0].normal_impulse)
    if len(frames.batch) > 1:
        frames._flush()
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    assert len(frames.time) == run.cycles + 1 == len(run.energy_history.records)
    records = run.energy_history.records
    assert all(r.time == t for r, t in zip(records, frames.time))
    clock = np.linspace(0., model.output.t_end, 276)
    impulse = synchronized_impulse(np.asarray(frames.time), np.asarray(frames.impulse))
    force = np.diff(np.interp(clock, frames.time, impulse)) / np.diff(clock)
    stroke = np.interp(clock, frames.time, frames.stroke)
    assert np.all(np.diff(stroke) > 0.) and stroke[-1] >= .09
    overlap = np.diff(np.clip(stroke, .018, .09))
    ea = np.dot(force, overlap)
    compression = np.asarray(frames.compression)
    contact = compression > 0.
    assert contact.any()
    order = np.argsort(compression[contact])
    duration = np.cumsum(np.diff(frames.time)[contact][order])
    p95 = compression[contact][order][np.searchsorted(duration, .95 * duration[-1])]
    balance = np.array([r.energy_balance_ratio for r in records])
    hg = np.array([r.hourglass_energy for r in records])
    ie = np.array([r.internal_energy for r in records])
    ke = np.array([r.kinetic_energy for r in records])
    error = np.abs(balance - 1.).max()
    folds = np.array(frames.fold_history)
    print(f"{device} {precision} {run.cycles} cycles in {perf_counter()-start:.3f} s, "
          f"peak {force.max():.6f} N, mean {ea/.072:.6f} N, EA {ea:.6f} J, "
          f"end stroke {stroke[-1]*1e3:.6f} mm, contact {duration[-1]*1e6:.6f} us, "
          f"p/g {compression.max():.8f}, p95 {p95:.8f}, HG/IE {abs(hg[-1]/ie[-1]):.8%}, "
          f"balance error {error:.8%}, folds {folds[-1]}")
    assert np.isfinite(np.stack((ke, ie, hg, balance))).all()
    assert records[-1].contact_normal_work != 0.
    assert np.any(contact & (np.asarray(frames.time[1:]) >= .002))
    assert compression.max() <= .35 and p95 <= .20
    assert abs(hg[-1] / ie[-1]) <= .05 and error <= .03
    assert np.median(folds[-1]) >= 2
    assert (np.median(folds, axis=1) == 1).any()
    return dict(time=np.asarray(frames.time), stroke=stroke, force=force, balance=balance,
                hg=hg, ke=ke, ie=ie, compression=compression, folds=folds,
                travel=np.asarray(frames.stroke), impulse=impulse, staggered=np.asarray(frames.impulse))


@pytest.fixture(scope="module")
def tube_results(tmp_path_factory: pytest.TempPathFactory):
    """One integration per backend, shared by the internal and native gates."""
    folder = tmp_path_factory.mktemp("tube-results")
    results = {}

    def run(device: str, precision: str) -> dict[str, np.ndarray]:
        key = (device, precision)
        if key not in results:
            q = crush(*key)
            np.savez(folder / f"{device.split(':')[0]}-{precision}.npz", **q)
            results[key] = q
        return results[key]

    return run


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_square_tube_crush(device: str, precision: str, tube_results) -> None:
    q = tube_results(device, precision)
    references = [("cpu", precision)]
    if precision == "float32":
        references.extend((ref_device, "float64") for ref_device in dict.fromkeys(("cpu", device)))
    for ref_device, ref_precision in references:
        ref = tube_results(ref_device, ref_precision)
        limit = .02 if precision == ref_precision else .05
        # Same topology, material and stroke interval as the native comparison.
        ea = q["force"] @ np.diff(np.clip(q["stroke"], .018, .09))
        ref_ea = ref["force"] @ np.diff(np.clip(ref["stroke"], .018, .09))
        error = compare_force(q, ref)
        print(f"{device} {precision} vs {ref_device} {ref_precision} curve L2 {error:.6%}")
        assert error <= limit
        assert q["force"].max() == pytest.approx(ref["force"].max(), rel=limit)
        assert ea == pytest.approx(ref_ea, rel=limit)  # mean force is EA / 72 mm
        assert np.max(np.abs(q["folds"][-1] - ref["folds"][-1])) <= 1


@pytest.fixture(scope="module")
def native_tube(tmp_path_factory: pytest.TempPathFactory) -> dict[str, np.ndarray]:
    if not all((ROOT / "exec" / f"{name}_win64.exe").is_file()
               for name in ("starter", "engine", "th_to_csv", "anim_to_vtk")):
        pytest.skip("OpenCourant solver or output converter unavailable")
    return collect_native_tube(tmp_path_factory.mktemp("native-tube") / "xpull")


@pytest.mark.slow
@pytest.mark.native
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_native_square_tube(device: str, precision: str, tube_results, native_tube) -> None:
    """Enforce the complete native qualification on the common stroke."""
    case = tube_results(device, precision)
    errors = compare_tube(native_tube, case)
    assert np.isfinite(list(errors.values())).all()
    assert errors["mean"] <= .10 and errors["ea"] <= .10 and errors["folds"] <= 1
    assert errors["peak"] <= .15
    assert case["force"].argmax() == native_tube["force"].argmax() == 0
    for q in (case, native_tube):
        assert not np.any(q["compression"][q["time"][1:] <= 1.e-5])
    assert errors["l2"] <= .15
    early = [dict(stroke=q["stroke"][:101], force=q["force"][:100]) for q in (case, native_tube)]
    assert compare_force(*early) <= .15
    fourth = [q["time"][np.flatnonzero((q["folds"] >= 4).all(axis=1))[0]]
              for q in (case, native_tube)]
    assert abs(fourth[0] - fourth[1]) <= 8 * 10.e-6  # eight force bins


@pytest.mark.slow
@pytest.mark.native
@pytest.mark.parametrize("exponent", [.5, 1.])
def test_matched_tube_impact(tmp_path: Path, exponent: float) -> None:
    """Matched 80 ns, primary full stroke and a linear-hardening impact control."""
    from m10_tube_trace import STEP, _qualify, matched_trace

    if not all((ROOT / "exec" / f"{name}_win64.exe").is_file()
               for name in ("starter", "engine", "th_to_csv", "anim_to_vtk")):
        pytest.skip("OpenCourant solver or output converter unavailable")
    # One extra drift centers the 250 us impulse on the short run.
    case, ref = matched_trace(tmp_path, exponent, .00275 if exponent == .5 else 3126 * STEP)
    if exponent == .5:
        assert _qualify(case, ref)
    precontact = []
    edges = np.arange(0, 3126, 125)
    for q in (case, ref):
        assert not q["contact"][:3126].any()
        assert q["epmax"][2] == 0. and q["epmin"][3] > 0.
        precontact.append(dict(force=np.diff(q["impulse"][edges]) / 1.e-5, stroke=q["travel"][edges]))
    assert compare_force(*precontact) <= .15
    impact = [dict(force=q["force"][:5], stroke=q["stroke"][:6]) for q in precontact]
    assert compare_force(*impact) <= .15
    assert impact[0]["force"].max() == pytest.approx(impact[1]["force"].max(), rel=.15)
    # Compare every step through 50 us, including the initial elastic rise.
    for field in ("impulse", "ie", "sy", "epmin", "epmax"):
        values, reference = case[field][1:626], ref[field][1:626]
        assert np.linalg.norm(values - reference) <= .15 * np.linalg.norm(reference), field
    assert np.max(np.abs(case["z"][:626] - ref["z"][:626])) < 1.e-6
    assert np.max(np.abs(case["v"][1:626] - ref["v"][1:626])) < .4
