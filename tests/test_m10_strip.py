# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CGS-9-derived quasi-static buckling and unloading. No official reference table.

Direct exclusion follows OpenCourant engine/source/interfaces/intsort/
inter7_candidate_pairs.F90. The geometry observer is independent of its BVH,
projection, force law and candidate selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from examples.m10_strip import END_TIME, GAP, MESHES, PEAK_LOAD, curved_strip
from miniexp import Solver, SolverConfig, STATUS_OK
from m10_replay import ReplaySolver

pytestmark = pytest.mark.slow


class _Frames:
    def __init__(self) -> None:
        self.x: list[np.ndarray] = []
        self.net: list[float] = []
        self.velocity: list[np.ndarray] = []
        self.contact: list[np.ndarray] = []

    def observe(self, time: float, points: np.ndarray, force: np.ndarray,
                velocity: np.ndarray, contact: np.ndarray) -> None:
        self.x.append(points.astype(np.float64, copy=False))
        self.net.append(float(force[:, 2].sum()))
        self.velocity.append(velocity[:, 2].astype(np.float64))
        self.contact.append(contact)


def test_replay_matches_every_step() -> None:
    """Compare a full batch and a partial tail to the ordinary CPU output path."""
    model = curved_strip(MESHES[0])
    model.output.max_cycles = ReplaySolver.batch_size + 3
    config = SolverConfig(device="cpu", precision="float64", energy_log_every=1)
    reference = Solver(model, config)
    expected, observed = _Frames(), _Frames()

    class Sink:
        def write_frame(self, time, points, point_data, **kwargs):
            expected.observe(time, points, reference.f.numpy()[:2], point_data["velocity"][:2],
                             reference.contact_normal_force.numpy().copy())

        def finalize(self, history):
            return None, None

    original = reference.run(Sink())
    solver = ReplaySolver(model, config)
    replay = solver.replay(observed.observe, points=solver.x, force=solver.f[:2],
                           velocity=solver.v[:2], contact=solver.contact_normal_force)
    assert original.cycles == replay.cycles == model.output.max_cycles
    for field in ("x", "velocity", "net", "contact"):
        np.testing.assert_array_equal(getattr(observed, field), getattr(expected, field))
    for a, b in zip(original.energy_history.records, replay.energy_history.records, strict=True):
        np.testing.assert_array_equal(list(vars(a).values()), list(vars(b).values()))


@dataclass
class StripTrace:
    time: np.ndarray
    stroke: np.ndarray
    force: np.ndarray
    compression: np.ndarray
    onset: float
    impulse: float
    bow: float
    peak_work: float
    ke_ratio: float
    hg_ratio: float
    balance: float


def _clearance(line: np.ndarray, n: int, spread: np.ndarray) -> np.ndarray:
    """Certify separation throughout every drift of the extruded strip.

    The initial polyline is simple by construction. A first planar crossing
    requires a vertex to touch a nonincident segment. Bound the approach of
    every such pair by twice the largest vertex motion over the drift. Each
    constant-y section interpolates the two rails, so allow twice the maximum
    rail mismatch as well, even for pairs pruned at GAP. Check *all*
    pairs, pruning only via their independent whole-trajectory bounding boxes.
    """
    lo, hi = line.min(axis=0), line.max(axis=0)
    a = np.minimum(lo[:-1], lo[1:])
    b = np.maximum(hi[:-1], hi[1:])
    i, j = np.where(np.all((hi[:, None] >= a - GAP) & (lo[:, None] <= b + GAP), axis=2))
    valid = (i != j) & (i != j + 1)
    i, j = i[valid], j[valid]
    d = np.full(len(line), GAP)
    for start in range(0, len(i), 32):
        nodes, segs = i[start:start+32], j[start:start+32]
        e = line[:, segs+1] - line[:, segs]
        r = line[:, nodes] - line[:, segs]
        u = np.einsum("tij,tij->ti", r, e) / np.einsum("tij,tij->ti", e, e)
        dist = np.linalg.norm(r - np.clip(u, 0., 1.)[:, :, None] * e, axis=2)
        # The lips have two incident segments each. No other material should
        # enter the interaction range, even on the finest mesh.
        lips = np.isin(nodes, [n, len(lo)-1-n])
        far = np.abs(nodes - segs) > n
        assert np.all(dist[:, ~(lips & far)] >= GAP)
        d = np.minimum(d, dist.min(axis=1))
    drift = np.linalg.norm(np.diff(line, axis=0), axis=2).max(axis=1)
    assert np.all(d[:-1] > 2 * (drift + np.maximum(spread[:-1], spread[1:])))
    return d


def simulate_strip(n: int, device: str = "cpu", precision: str = "float64",
                   duration: float = END_TIME) -> StripTrace:
    model = curved_strip(n, duration)
    solver = ReplaySolver(model, SolverConfig(
        device=device, precision=precision, allow_cpu_fallback=False, energy_log_every=1,
    ))
    # Verify the actual device exclusions against connectivity independently.
    surface, = (state.surface for state in solver.contact_states)
    conn = surface.conn.numpy()
    offsets = surface.excluded_csr_indptr.numpy()
    facets = surface.excluded_csr_indices.numpy()
    for node in range(model.num_nodes):
        incident = np.flatnonzero((conn == node).any(axis=1))
        np.testing.assert_array_equal(np.sort(facets[offsets[node]:offsets[node+1]]), incident)

    frames = _Frames()
    run = solver.replay(frames.observe, points=solver.x, force=solver.f[:2],
                        velocity=solver.v[:2], contact=solver.contact_normal_force)
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    records = run.energy_history.records
    assert len(frames.x) == len(records) == run.cycles + 1
    time = np.array([r.time for r in records])
    x = np.asarray(frames.x)
    net = np.asarray(frames.net)
    fn = np.asarray(frames.contact)
    assert all(np.isfinite(a).all() for a in (time, x, net, fn))
    # The width coordinate is fixed. Floating-point force assembly can
    # separate the two projected rails slightly, especially on CUDA.
    np.testing.assert_array_equal(x[:, :, 1], np.broadcast_to(x[0, :, 1], x.shape[:2]))
    left, right = x[:, ::2, ::2], x[:, 1::2, ::2]
    spread = np.linalg.norm(left - right, axis=2).max(axis=1)
    line = .5 * (left + right)
    d = np.minimum(_clearance(left, n, spread), _clearance(right, n, spread))
    stroke = line[0, 0, 1] - line[:, 0, 1]
    curve = model.curves[1]
    force = PEAK_LOAD * np.interp(time, curve.x, curve.y)
    # Only the four lip nodes can carry normal force. Both sides act on
    # one another along z, with no contribution from local facets.
    lips = np.array([2*n, 2*n+1, -2*n-2, -2*n-1])
    np.testing.assert_array_equal(np.delete(fn, lips, axis=1), 0.)
    contact = fn[:, lips, 2].astype(float)
    tol = 1.e-10 if precision == "float64" else 1.e-5
    assert np.max(np.abs(fn[:, lips].astype(float).sum(axis=1))) <= tol * PEAK_LOAD
    active = np.flatnonzero(d < GAP)
    assert len(active) > 1 and active[0] > 0 and active[-1] < len(d) - 1
    np.testing.assert_array_equal(np.any(contact != 0., axis=1), d < GAP)
    # Continuous contact through peak load and into unloading. No closure
    # during the low-load tails, including after final separation.
    assert np.all(d[force >= .65 * PEAK_LOAD] < GAP)
    assert np.all(d[force <= .40 * PEAK_LOAD] == GAP)
    onset = stroke[active[0]]
    bow = -line[:, :n+1, 0].min()
    assert bow > -line[0, :n+1, 0].min() and stroke[-1] < onset < stroke.max()
    compression = 1 - d / GAP
    ie = np.array([r.internal_energy for r in records])
    ke = np.array([r.kinetic_energy for r in records])
    hg = np.array([r.hourglass_energy for r in records])
    work = np.array([r.external_work for r in records])
    residual = np.array([r.total_energy - r.contact_normal_work for r in records])
    assert np.isfinite([ke, ie, hg, work, residual]).all() and work.max() > 0.
    bearing = force >= .20 * PEAK_LOAD
    assert np.all(ie[bearing] > 0.)
    ke_ratio = np.max(ke[bearing] / ie[bearing])
    # Compare simultaneous energies, with a roundoff floor at zero strain.
    hg_ratio = np.max(np.abs(hg) / np.maximum(np.abs(ie), np.finfo(precision).eps * work.max()))
    balance = np.max(np.abs(residual)) / work.max()
    # KE trails by half a step while external work uses dt * v_new.
    # Starting from rest, normalize the O(dt) residual by peak input work.
    assert 0 < compression.max() and np.max(compression + 2*spread/GAP) <= .30
    assert hg_ratio <= .05
    assert ke_ratio <= .05 and balance <= .01

    # Net force includes both the applied load and the shell reaction.
    # Compare every staggered kick, without assuming a final half kick.
    dt = np.diff(time)
    kick = .5 * (dt + np.r_[0., dt[:-1]])
    momentum = np.asarray(frames.velocity) @ run.mass[:2]
    integrated = np.cumsum(net[:-1] * kick)
    assert np.max(np.abs(integrated - momentum[1:])) <= tol * np.max(np.abs(momentum))
    impulse = contact[:-1, :2].sum(axis=1) @ kick
    assert impulse > 0.
    print(f"{device} {precision} {line.shape[1]-1} quads, {run.cycles} cycles, "
          f"onset {time[active[0]]*1e6:.6f} us / {onset*1e3:.8f} mm, "
          f"peak stroke {stroke.max()*1e3:.6f} mm, bow {bow*1e3:.6f} mm, "
          f"contact impulse {impulse:.9g} N s, peak work {work.max():.9g} J, "
          f"p/g {compression.max():.8f}, KE/IE {ke_ratio:.6%}, HG/IE {hg_ratio:.5g}, "
          f"balance {balance:.6%}")
    return StripTrace(time, stroke, force, compression, onset, impulse, bow,
                      work.max(), ke_ratio, hg_ratio, balance)


def _curve_error(case: StripTrace, fine: StripTrace) -> np.ndarray:
    """Compare force at first passage of each common travel on each branch."""
    def branch(trace: StripTrace, loading: bool) -> tuple[np.ndarray, np.ndarray]:
        peak = int(trace.stroke.argmax())
        idx = slice(0, peak+1) if loading else slice(None, peak-1, -1)
        return trace.stroke[idx], trace.force[idx]

    def sample(x: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
        # A small local reversal can cross one station more than once.
        # Interpolate on the actual bracketing step, never sort the history.
        j = np.searchsorted(np.maximum.accumulate(x), grid)
        i = np.maximum(j-1, 0)
        w = np.divide(grid-x[i], x[j]-x[i], out=np.zeros_like(grid), where=j > 0)
        return y[i] + w * (y[j]-y[i])

    terms = []
    for loading in (True, False):
        x, y = branch(case, loading)
        u, v = branch(fine, loading)
        common = np.linspace(max(x[0], u[0]), min(x[-1], u[-1]), 101)
        assert common[-1] > common[0]
        ref = sample(u, v, common)
        err = sample(x, y, common) - ref
        square = np.array([err**2, ref**2])
        terms.append(.5 * (square[:, 1:] + square[:, :-1]) @ np.diff(common))
    load, unload = terms
    errors = np.array([np.sqrt(a/b) for a, b in (load, unload, load+unload)])
    print(f"Force L2 loading {errors[0]:.6%}, unloading {errors[1]:.6%}, combined {errors[2]:.6%}")
    return errors


@pytest.fixture(scope="module")
def baseline() -> list[StripTrace]:
    return [simulate_strip(n) for n in MESHES]


def _refinement(traces: list[StripTrace]) -> None:
    fine = traces[-1]
    for trace in traces[:-1]:
        assert trace.onset == pytest.approx(fine.onset, rel=.05)
        assert np.all(_curve_error(trace, fine) <= .10)


def test_strip_refinement(baseline: list[StripTrace]) -> None:
    _refinement(baseline)


@pytest.fixture(scope="module", params=["float64", "float32"])
def cpu_strip(request: pytest.FixtureRequest, baseline: list[StripTrace]) -> tuple[str, list[StripTrace]]:
    precision = request.param
    return precision, baseline if precision == "float64" else [simulate_strip(n, "cpu", precision) for n in MESHES]


def test_strip_replay(baseline: list[StripTrace], cpu_strip: tuple[str, list[StripTrace]], device: str) -> None:
    precision, cpu = cpu_strip
    traces = cpu if device == "cpu" else [simulate_strip(n, device, precision) for n in MESHES]
    _refinement(traces)
    for trace, host, ref in zip(traces, cpu, baseline, strict=True):
        for field in ("onset", "impulse", "bow", "peak_work"):
            assert getattr(trace, field) == pytest.approx(getattr(host, field), rel=.02)
            assert getattr(trace, field) == pytest.approx(getattr(ref, field), rel=.05)
        assert np.all(_curve_error(trace, ref) <= .10)
