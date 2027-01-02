# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Paired SI elastic plates and rods driven by a 100 N ramp."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
import re
import shutil

import numpy as np
import pytest

from miniexp import Model, Solver, SolverConfig, STATUS_OK
from miniexp.io.dyna import load_k
from miniexp.io.rad import load_rad
from m19_native import ROOT, _run


DECKS = Path(__file__).resolve().parents[1] / "examples" / "m20"
SI = ("kg", "m", "s")


def _pair(name: str) -> tuple[Model, Model]:
    return (load_rad(DECKS / f"{name}_0000.rad"),
            load_k(DECKS / f"{name}.k", in_units=SI))


@pytest.mark.host
@pytest.mark.parametrize("name", ("plate", "rod"))
def test_elastic_load_input(name: str) -> None:
    rad, key = _pair(name)
    assert rad.units == key.units == SI
    assert rad.output == key.output
    np.testing.assert_array_equal(rad.nodes, key.nodes)
    np.testing.assert_array_equal(rad.node_ids, key.node_ids)
    assert rad.parts == key.parts
    for collection in ("materials", "properties"):
        left, right = getattr(rad, collection)[1], getattr(key, collection)[1]
        assert left == replace(right, name=left.name)
    a, = rad.element_meshes
    b, = key.element_meshes
    assert a.elem_type == b.elem_type
    np.testing.assert_array_equal(a.conn, b.conn)
    np.testing.assert_array_equal(a.elem_ids, b.elem_ids)
    load, = key.loads
    ref, = rad.loads
    assert (load.fx, load.fy, load.fz, load.curve_id) == (ref.fx, 0., 0., 7)
    np.testing.assert_array_equal(load.node_indices, ref.node_indices)
    np.testing.assert_array_equal(key.curves[7].x, rad.curves[7].x)
    np.testing.assert_array_equal(key.curves[7].y, rad.curves[7].y)
    assert load.fx * len(load.node_indices) * key.curves[7].y[-1] == 100.


def _trace(model: Model, config: SolverConfig) -> dict[str, np.ndarray]:
    solver = Solver(model, config)
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert result.final_time == .003
    nodes = sorted(result.node_history, key=lambda s: (s.time, s.node_id))
    assert len(nodes) >= 2 * len(model.loads[0].node_indices) * 3
    trace = {"node clock": np.array([(s.time, s.node_id) for s in nodes]),
             "mass": result.mass,
             "reaction": np.array([s.reaction[0] for s in nodes]),
             "displacement": np.array([s.displacement[0] for s in nodes])}
    np.testing.assert_allclose(result.mass.sum(), 2.5, rtol=1e-6)
    if solver.has_rotational_dofs:
        trace["rotational inertia"] = solver.rot_mass.numpy()
        assert np.all(trace["rotational inertia"] > 0.)
    for field in ("time", "kinetic_energy", "internal_energy", "hourglass_energy", "external_work"):
        trace[field] = np.array([getattr(s, field) for s in result.energy_history.records])
    for field in ("displacement", "reaction", "internal_energy", "external_work"):
        assert np.any(trace[field]), field
    return trace


@pytest.mark.parametrize("name", ("plate", "rod"))
@pytest.mark.parametrize("precision", ("float32", "float64"))
def test_elastic_load_response(name: str, precision: str, device: str) -> None:
    config = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    rad, key = (_trace(model, config) for model in _pair(name))
    assert rad.keys() == key.keys()
    for field, ref in rad.items():
        assert np.isfinite(ref).all() and np.isfinite(key[field]).all()
        tol = 1e-5 if precision == "float32" else 1e-10
        limit = 0. if field in ("node clock", "time") else tol * np.max(np.abs(ref))
        np.testing.assert_allclose(key[field], ref, atol=limit, rtol=0, err_msg=field)


@pytest.mark.host
@pytest.mark.parametrize("name, original, bad", [
    ("plate", "1,2,0.8333333333333334,2", "1,16,0.8333333333333334,2"),
    ("plate", "1,2,0.8333333333333334,2", "1,2,0.8333333333333334,2,0,1"),
    ("plate", "1,2,0.8333333333333334,2", "1,2,,2"),
    ("plate", "1,2,0.8333333333333334,2", "1,2,0,2"),
    ("plate", "1,2,0.8333333333333334,2", "1,2,1,2"),
    ("plate", "0.01,0.01,0.01,0.01", "0.01,0.01,0.02,0.01"),
    ("plate", "1,1,1,2,5,4", "1,1,1,2,5,5"),
    ("plate", "2,1,7,0.5,0", "2,1,7,0.5,1"),
    ("rod", "1,3", "1,1"),
    ("rod", "0.0025,0,0", "0.0025,0,1"),
    ("rod", "1,1,1,2", "1,1,1,2,3"),
    ("rod", "2,1,2,3", "1,1,2,3"),
    ("rod", "3,1,7,1,0", "3,4,7,1,0"),
    ("rod", "3,1,7,1,0", "3,1,99,1,0"),
    ("rod", "3,1,7,1,0", "99,1,7,1,0"),
])
def test_extension_failure_locations(tmp_path: Path, name: str, original: str, bad: str) -> None:
    lines = (DECKS / f"{name}.k").read_text(encoding="ascii").splitlines()
    index = lines.index(original)
    lines[index] = bad
    path = tmp_path / "unsupported.k"
    path.write_text("\n".join(lines), encoding="ascii")
    with pytest.raises(ValueError, match=rf"unsupported\.k:{index + 1}:"):
        load_k(path, in_units=SI)


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.parametrize("name", ("plate", "rod"))
@pytest.mark.skipif(not all((ROOT / "exec" / f"{p}_win64.exe").is_file()
                            for p in ("starter", "engine", "th_to_csv")),
                    reason="OpenCourant native programs unavailable")
def test_native_elastic_load(tmp_path: Path, name: str) -> None:
    """Compare the same .rad in OpenCourant and CPU float64 mini-explicit."""
    for program, suffix in (("starter", "0000"), ("engine", "0001")):
        deck = DECKS / f"{name}_{suffix}.rad"
        shutil.copyfile(deck, tmp_path / deck.name)
        _run(tmp_path, program, "-i", deck.name)
        log = (tmp_path / deck.with_suffix(".out").name).read_text(errors="replace")
        # OpenCourant reduces elastic LAW1 shells to global integration.
        if name == "plate" and program == "starter":
            assert re.findall(r"^WARNING ID\s*:\s*(\d+)", log, re.M) == ["1084"]
            assert "SWITCHED TO GLOBAL INTEGRATION" in log and "TERMINATION WITH WARNING" in log
        else:
            assert "NORMAL TERMINATION" in log
    _run(tmp_path, "th_to_csv", name + "T01")
    with (tmp_path / f"{name}T01.csv").open(encoding="ascii") as stream:
        header, *rows = csv.reader(stream)
    values = np.asarray(rows, dtype=float)
    t = values[:, header.index("time")]
    assert len(t) > 8 and np.all(np.diff(t) > 0) and np.isfinite(values).all()
    assert t[0] == 0. and .00275 <= t[-1] <= .003
    n = 2 if name == "plate" else 1
    assert sum(s.startswith("fixed ") for s in header) == n
    assert sum(s.startswith("tip ") for s in header) == n
    dx = values[:, [s.startswith("tip ") for s in header]].mean(axis=1)
    support = values[:, [s.startswith("fixed ") for s in header]].sum(axis=1)
    # As in M12, REACX is cumulative impulse through the upcoming kick.
    ti = t + values[:, header.index("TIME STEP")]
    impulse = np.interp(t, np.r_[0., ti], np.r_[0., support])
    model = load_rad(DECKS / f"{name}_0000.rad")
    result = Solver(model, SolverConfig(device="cpu", precision="float64")).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    np.testing.assert_allclose(values[:, header.index("MASS")], result.mass.sum(), rtol=1.e-6)
    records = result.energy_history.records
    clock = np.array([r.time for r in records])
    half = clock - .5 * np.array([r.dt for r in records])
    samples = sorted(result.node_history, key=lambda s: (s.time, s.node_id))
    assert len(model.loads[0].node_indices) == n
    assert len(samples) == 2 * n * len(records)
    tip = np.array([s.displacement[0] for s in samples]).reshape(-1, 2*n).sum(axis=1) / n
    fixed = np.array([s.impulse[0] for s in samples]).reshape(-1, 2*n).sum(axis=1)

    def error(ref: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
        assert np.isfinite(y).all() and np.all(np.diff(x) > 0.)
        common = (t >= x[0]) & (t <= x[-1])
        assert common.sum() > 8 and np.max(np.abs(ref[common])) > 0.
        return np.max(np.abs(ref[common] - np.interp(t[common], x, y))) / np.max(np.abs(ref[common]))

    peak = error(dx, clock, tip)
    print(name, "DX", peak, "support impulse", error(impulse, clock, fixed),
          "IE", error(values[:, header.index("INTERNAL ENERGY")], clock,
                      np.array([r.internal_energy for r in records])),
          "KE", error(values[:, header.index("KINETIC ENERGY")], half,
                      np.array([r.kinetic_energy for r in records])))
    assert peak < .05
