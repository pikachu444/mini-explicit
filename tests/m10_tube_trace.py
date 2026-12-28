# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed-tube clock control and integration-point observations.

OpenCourant engine/source/input/freform.F, engine/source/engine/resol.F,
engine/source/output/th/thcoq.F, engine/source/output/ecrit.F.
"""

from __future__ import annotations

import argparse
import csv
from io import BytesIO
from pathlib import Path
import re

import numpy as np

from examples.m10_tube import tube_deck
from miniexp import Solver, SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from m10_native_tube import _bin, _integral
from test_m7_native import _floats, _ints, _native
from tube_metrics import compare_force, synchronized_impulse

STEP = 8.e-8


def _cards(exponent: float, stop: float) -> tuple[str, str]:
    starter, engine = tube_deck()
    starter = starter.replace(_floats(250e6, 450e6, .5), _floats(250e6, 450e6, exponent))
    return starter, engine.replace(_floats(.00275), _floats(stop))


def native_trace(folder: Path, exponent: float, stop: float, step: float) -> dict[str, np.ndarray]:
    """The extra Starter requests only select output. No mass scaling."""
    starter, engine = _cards(exponent, stop)
    nodes = sorted(set(range(1, 41)) | set(range(1201, 1241)) | set(range(6, 1241, 10)))
    requests = ["/TH/SHELL/1", "firstrow", "SY_1      EMIN      EMAX      F2", _ints(1, 0),
                "/TH/NODE/2", "rings", "DZ        VZ", *(_ints(i, 0) for i in nodes)]
    starter = starter.replace("/END", "\n".join([*requests, "/END"]))
    engine = engine.replace(_floats(0, 1.e-8), _floats(0, .0005))
    engine = engine.replace("/END", "/DTIX\n" + _floats(step, step) + "\n/END")
    history, _, _ = _native(folder, starter, engine, starter_warnings=(312,), timeout=360)
    listing = (folder / "xpull_0001.out").read_text(errors="replace")
    for label in ("INITIAL TIME STEP", "MAXIMUM TIME STEP"):
        assert float(re.search(rf"^ +{label}[. ]+(\S+)", listing, re.M)[1]) == step
    assert "DE-ACTIVATED FROM INTERFACE" not in listing
    report = (folder / "xpull_0000.out").read_text(errors="replace")
    mass = float(re.search(r"TOTAL MASS AND MASS CENTER\s+-+\s+MASS\s+X\s+Y\s+Z\s+(\S+)", report)[1])
    header = next(csv.reader([history.split(b"\n", 1)[0].decode("latin1")]))
    assert len(header) == 24 + 2*len(nodes) + 4
    for i, nid in enumerate(nodes):
        assert header[24+2*i].split()[:2] == ["rings", str(nid)]
    data = np.loadtxt(BytesIO(history), delimiter=",", skiprows=1)
    assert np.isfinite(data).all()
    assert not np.any(data[:, header.index("ADDED MASS")])
    assert np.all(data[:, header.index("TIME STEP")] == step)
    t = data[:, 0]
    impulse = data[:, header.index("Z-MOMENTUM")] + 40. * mass
    impulse[0] = 0.
    # THCOQ writes in channel ID order. SY_1 averages the four raw
    # stresses in the single layer. EMIN and EMAX are fiber extrema.
    f2, emin, emax, sy = data[:, -4:].T
    assert np.all(emin >= 0.) and np.all(emax >= emin)
    assert f2[1] < sy[1] < 0.
    dz, vz = data[:, 24:-4:2], data[:, 25:-4:2]
    centers = dz[:, np.searchsorted(nodes, np.arange(6, 1241, 10))].reshape(-1, 31, 4)
    z = dz[:, :40].mean(axis=1)
    return dict(time=t, impulse=impulse, sy=sy, epmin=emin, epmax=emax, resultant=f2,
                z=z, v=_drift_velocity(z, step), raw_v=vz[:, :40].mean(axis=1),
                travel=-dz[:, -40:].mean(axis=1), ie=data[:, header.index("INTERNAL ENERGY")],
                contact=data[:, header.index("ELASTIC CONTACT ENERGY")] > 0.,
                centers=centers + .006*np.arange(31)[None, :, None])


def _drift_velocity(z: np.ndarray, step: float) -> np.ndarray:
    """Compare completed drifts, with zero at the initially constrained ring.

    OpenCourant engine/source/output/th/thnod.F:129–145 copies V verbatim.
    constraints/general/rwall/rgwall.F:289–313 can overwrite it before TH,
    even when the preceding drift was nonzero. Only global impulse uses
    the centered ECRIT clock. Use the exact DTIX interval, not rounded CSV dt.
    """
    return np.diff(z, axis=0, prepend=z[:1]) / step


class _TraceSolver(Solver):
    """CPU debug observer. No new solver-side transfers or persisted state."""

    def _write_vtk_snapshot(self, sink, frame_idx, time):
        b = self.block_states[0][1]
        z = self.x.numpy()[:, 2]
        ep = b.state.numpy()[:4, 0]
        sink.rows.append((time, self.rwall_states[0].get_reaction_impulses()[0][2],
                          b.stress.numpy()[:4, 1, 1].mean(), ep.min(), ep.max(),
                          z[:40].mean(), self.v.numpy()[:40, 2].mean(), .18-z[-40:].mean(),
                          np.any(self.contact_normal_force.numpy())))
        sink.centers.append(z.reshape(31, 40)[:, 5::10].copy())


class _Trace:
    def __init__(self):
        self.rows = []
        self.centers = []

    def finalize(self, history):
        return None, None


def mini_trace(folder: Path, exponent: float, stop: float, step: float) -> dict[str, np.ndarray]:
    paths = [folder / f"xpull_{i:04d}.rad" for i in range(2)]
    for path, text in zip(paths, _cards(exponent, stop), strict=True):
        path.write_text(text, encoding="ascii")
    model = load_rad(*paths)
    model.output.dt_init = model.output.dt_max = step
    solver = _TraceSolver(model, SolverConfig(device="cpu", precision="float64", energy_log_every=1))
    sink = _Trace()
    result = solver.run(sink)
    assert result.status_code == STATUS_OK and result.reached_t_end and not result.contact_deactivations
    assert result.cycles == round(stop / step) == len(sink.rows)-1
    t, impulse, sy, emin, emax, z, v, travel, contact = np.asarray(sink.rows).T
    return dict(time=t, impulse=synchronized_impulse(t, impulse), sy=sy, epmin=emin, epmax=emax,
                z=z, v=_drift_velocity(z, step), raw_v=v, travel=travel, contact=contact > 0.,
                centers=np.asarray(sink.centers), ie=np.array([r.internal_energy for r in result.energy_history.records]))


def matched_trace(folder: Path, exponent: float, stop: float, *, refine: bool = False) -> tuple[dict, dict]:
    step = STEP / 2 if refine else STEP
    # TH precedes the drift. A stop exactly on a grid point can omit
    # that row (also at 250.08 us). Request the row inside the final
    # interval and verify the entire measured clock before comparing.
    native = native_trace(folder / "native", exponent, stop + .5 * step, step)
    mini = mini_trace(folder, exponent, stop, step)
    count = round(stop / step)
    for name, q in (("native", native), ("mini", mini)):
        np.testing.assert_allclose(q["time"], np.arange(count+1)*step, rtol=0., atol=5.e-10)
        np.savez(folder / f"{name}.npz", **q)
        print(name, "time, wall impulse, front z and v, shell 1 sy, ep bounds, IE")
        for i in (1, 2, 3, 5, 10, 50, *(round(t / step) for t in (10.e-6, 20.e-6, 50.e-6))):
            print(i, *(q[k][i] for k in ("time", "impulse", "z", "v", "sy", "epmin", "epmax", "ie")))
        if stop == .00275:
            q.update(_bin(q["time"], q["impulse"], q["travel"], stop))
            backwards = np.diff(q["centers"], axis=1) < 0.
            folds = (backwards & ~np.pad(backwards[:, :-1], ((0, 0), (1, 0), (0, 0)))).sum(axis=1)
            print("peak, mean, EA, onset, fold times", q["force"].max(), _integral(q)/.072,
                  _integral(q), q["time"][np.flatnonzero(q["contact"])[0]],
                  [q["time"][np.flatnonzero((folds >= i).all(axis=1))[0]]
                   for i in range(1, folds.min(axis=1).max()+1)])
    return mini, native


def _qualify(case: dict, ref: dict) -> bool:
    """Apply the full physical limits separately from regression envelopes."""
    peak = abs(case["force"].max() / ref["force"].max() - 1.)
    ea = abs(_integral(case) / _integral(ref) - 1.)
    l2 = compare_force(case, ref)
    print(f"Peak {peak:.6%}, mean and EA {ea:.6%}, full curve L2 {l2:.6%}")
    for bins in (5, 25, 50, 100, 150, 200):
        sections = [dict(force=q["force"][:bins], stroke=q["stroke"][:bins+1]) for q in (case, ref)]
        print(f"Through {bins*10} us, curve L2 {compare_force(*sections):.6%}")
    return peak <= .15 and ea <= .10 and l2 <= .15


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New output directory, or pytest base for --free")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--exponent", type=float, choices=(.5, 1.), help="Run a full matched-step control")
    mode.add_argument("--free", action="store_true", help="Check saved free-step results on the native clock")
    parser.add_argument("--refine", action="store_true", help="Halve the matched step from 80 ns to 40 ns")
    args = parser.parse_args()
    if args.free:
        if args.refine:
            parser.error("--refine requires --exponent")
        native_path, = args.folder.glob("native-tube*/xpull/native.npz")
        with np.load(native_path) as data:
            reference = dict(data)
        passed = True
        for device in ("cpu", "cuda"):
            for precision in ("float32", "float64"):
                path, = args.folder.glob(f"tube-results*/{device}-{precision}.npz")
                print(path.name)
                with np.load(path) as data:
                    run = _bin(data["time"], data["impulse"], data["travel"], reference["time"][-1])
                passed &= _qualify(run, reference)
    else:
        args.folder.mkdir(parents=True)
        passed = _qualify(*matched_trace(args.folder, args.exponent, .00275, refine=args.refine))
    if not passed:
        raise SystemExit("BLOCK. The full native force comparison is outside the qualification limits.")
