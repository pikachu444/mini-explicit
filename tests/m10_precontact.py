# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Inspect the first two rings and first row of the 80 ns tube in SI units.

OpenCourant starter/source/output/th/hm_read_thgrou.F, engine/source/output/th/
thnod.F and thcoq.F, engine/source/materials/mat_share/mulawc.F90.
"""

from __future__ import annotations

import argparse
import csv
from io import BytesIO
from pathlib import Path
import re

import numpy as np

from examples.m10_tube import THICKNESS
from m10_tube_trace import STEP, _cards, _drift_velocity, _Trace, _TraceSolver
from miniexp import SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from test_m7_native import _floats, _ints, _native
from tube_metrics import synchronized_impulse

STOP = 3126 * STEP  # One extra drift for centering wall impulse at 250 µs.
GROUPS = (
    ("NODE", "rings", "DX DY DZ VZ VRX VRY VRZ", 80),
    ("SHELL", "forces", "F1 F2 F12 Q1 Q2 M1 M2 M12", 40),
    ("SHELL", "plastic", "THIC EMIN EMAX SY_1", 40),
)


def native_fields(folder: Path) -> dict[str, np.ndarray]:
    starter, engine = _cards(.5, STOP)
    requests = []
    for i, (kind, title, names, count) in enumerate(GROUPS, 1):
        requests.extend([f"/TH/{kind}/{i}", title, "".join(f"{k:<10}" for k in names.split()),
                         *(_ints(j, 0) for j in range(1, count+1))])
    starter = starter.replace("/END", "\n".join([*requests, "/END"]))
    engine = engine.replace(_floats(0, 1.e-8), _floats(0, .0005))
    engine = engine.replace("/END", "/DTIX\n" + _floats(STEP, STEP) + "\n/END")
    history, _, _ = _native(folder, starter, engine, starter_warnings=(312,), timeout=360)
    report = (folder / "xpull_0000.out").read_text(errors="replace")
    mass = float(re.search(r"TOTAL MASS AND MASS CENTER\s+-+\s+MASS\s+X\s+Y\s+Z\s+(\S+)", report)[1])
    header = next(csv.reader([history.split(b"\n", 1)[0].decode("latin1")]))
    data = np.loadtxt(BytesIO(history), delimiter=",", skiprows=1)
    assert np.isfinite(data).all() and np.all(data[:, header.index("TIME STEP")] == STEP)
    assert not np.any(data[:, [header.index("ADDED MASS"), header.index("ELASTIC CONTACT ENERGY")]])
    impulse = data[:, header.index("Z-MOMENTUM")] + 40. * mass
    impulse[0] = 0.
    result = dict(time=data[:, 0], impulse=impulse, ie=data[:, header.index("INTERNAL ENERGY")])
    offset = 24
    for _, title, names, count in GROUPS:
        width = len(names.split())
        end = offset + count*width
        # Native partitioning reorders shell output even on a single thread.
        labels = [column.split() for column in header[offset:end]]
        assert all(label[0] == title for label in labels)
        ids = np.array([int(label[1]) for label in labels]).reshape(count, width)
        order = np.argsort(ids[:, 0])
        assert np.all(ids[order] == np.arange(1, count+1)[:, None])
        columns = data[:, offset:end].reshape(len(data), count, width)[:, order]
        result.update(zip(names.split(), columns.transpose(2, 0, 1), strict=True))
        offset = end
    assert offset == len(header)
    return result


class _FrontRow(_TraceSolver):
    """Observe CPU arrays only in the test sink, following the TH channel order."""

    def _write_vtk_snapshot(self, sink, frame_idx, time):
        b = self.block_states[0][1]
        sig = b.stress.numpy()[:160].reshape(40, 4, 3, 3)
        ep = b.state.numpy()[:160, 0].reshape(40, 4)
        section = sig[:, :, [0, 1, 0, 1, 0], [0, 1, 1, 2, 2]]
        # FOR(4:5) stores yz, xz. Native forces and moments are divided by
        # t and t² respectively. Dm is absent from the raw SY_1 average.
        forces = np.einsum("ijk,j->ik", section, self.weights)
        forces[:, :3] += b.viscous.numpy()[:40]
        forces[:, 3:] *= np.sqrt(self.model.properties[1].ashear)
        moments = np.einsum("ijk,j->ik", section[:, :, :3], self.moment_weights)
        nodes = np.column_stack((self.x.numpy()[:80] - self.model.nodes[:80],
                                 self.v.numpy()[:80, 2], self.omega.numpy()[:80]))
        plastic = np.column_stack((np.full(40, self.model.properties[1].thickness),
                                   ep.min(axis=1), ep.max(axis=1), sig[:, :, 1, 1].mean(axis=1)))
        assert not np.any(self.contact_normal_force.numpy())
        sink.rows.append((time, self.rwall_states[0].get_reaction_impulses()[0][2],
                          nodes, np.column_stack((forces, moments)), plastic))


def mini_fields(folder: Path) -> dict[str, np.ndarray]:
    paths = [folder / f"xpull_{i:04d}.rad" for i in range(2)]
    for path, text in zip(paths, _cards(.5, STOP), strict=True):
        path.write_text(text, encoding="ascii")
    model = load_rad(*paths)
    model.output.dt_init = model.output.dt_max = STEP
    solver = _FrontRow(model, SolverConfig(device="cpu", precision="float64", energy_log_every=1))
    section = model.properties[1]
    solver.weights = section.section_points()[:, 1] / THICKNESS
    solver.moment_weights = section.moment_weights() / THICKNESS**2
    sink = _Trace()
    run = solver.run(sink)
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    time, impulse, *groups = map(np.asarray, zip(*sink.rows, strict=True))
    result = dict(time=time, impulse=synchronized_impulse(time, impulse),
                  ie=np.array([rec.internal_energy for rec in run.energy_history.records]))
    for (_, _, names, _), group in zip(GROUPS, groups, strict=True):
        result.update(zip(names.split(), group.transpose(2, 0, 1), strict=True))
    return result


def compare(folder: Path) -> None:
    folder.mkdir(parents=True)
    mini, native = mini_fields(folder), native_fields(folder / "native")
    for name, fields in (("mini", mini), ("native", native)):
        np.testing.assert_allclose(fields["time"][:3126], np.arange(3126)*STEP, atol=5.e-11, rtol=0.)
        assert np.all(fields["THIC"] == THICKNESS)
        fields["drift"] = _drift_velocity(fields["DZ"], STEP)
        np.savez(folder / f"{name}.npz", **fields)
    print("µs, solver, ring z (µm), drift (m/s), J (N s), IE (J), shell 1 F2 Qxz Qyz (MPa), "
          "M2 (N), SY_1 (MPa), EMIN, EMAX")
    for us in range(50, 251, 25):
        for name, q in (("mini", mini), ("native", native)):
            columns = [q["DZ"][:, :40].mean(axis=1)*1.e6, q["drift"][:, :40].mean(axis=1),
                       q["impulse"], q["ie"], *(q[k][:, 0]*1.e-6 for k in ("F2", "Q2", "Q1")),
                       q["M2"][:, 0]*THICKNESS**2, q["SY_1"][:, 0]*1.e-6, q["EMIN"][:, 0], q["EMAX"][:, 0]]
            print(us, name, *(f"{np.interp(us*1.e-6, q['time'], col):.7g}" for col in columns))
    print("10 µs window end, peak absolute ring and nodal differences, node ID and time (µs)")
    for end in range(625, 3126, 125):
        for key in ("DZ", "drift"):
            rows = np.s_[end-124:end+1, :40]
            delta = mini[key][rows] - native[key][rows]
            i, j = np.unravel_index(np.abs(delta).argmax(), delta.shape)
            print(end*.08, key, abs(delta.mean(axis=1)).max(), abs(delta[i, j]), j+1, (end-124+i)*.08)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
