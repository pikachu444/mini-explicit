# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Diagnostic M12 tension variants with single-curve plasticity and deletion."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from miniexp import Model, Solver, SolverConfig, STATUS_OK
from miniexp.io.dyna import load_k
from miniexp.io.rad import load_rad


_BASE = Path(__file__).resolve().parents[1] / "examples/m12_tension/impvel"
_SI = ("kg", "m", "s")
_MAT = """*MAT_024
1,1000,1e9,0,0,0,{fail},0
0,0,7,0,0
0,0,0,0,0,0,0,0
0,0,0,0,0,0,0,0
*DEFINE_CURVE
7
0,20000
0.0001,21000
0.01,21000
"""
_LAW = """/MAT/LAW36/1
tabulated
1000
1e9 0 0 0 0
1 0 0 0 0 0
0 1 0 0 0
7
1
0
/FUNCT/7
hardening
0 20000
0.0001 21000
0.01 21000
"""


def _keyword(fail: float) -> str:
    original = (_BASE / "xpull.k").read_text(encoding="ascii")
    return (original[:original.index("*MAT_001")] + _MAT.format(fail=fail)
            + original[original.index("*CONTROL_HOURGLASS"):])


def _pair(folder: Path, fail: float) -> tuple[Model, Model]:
    starter = (_BASE / "xpull_0000.rad").read_text(encoding="ascii")
    body = starter[:starter.index("/MAT/LAW1")] + _LAW
    if fail:
        body += f"/FAIL/JOHNSON/1\n{fail} 0 0 0 0\n1 0 1 0 0 0\n1\n"
    body += starter[starter.index("/PROP/SOLID"):]
    keyword = _keyword(fail)
    if fail:
        # Deletion and prescribed-motion reactions are incompatible in the IR.
        # Launch the end face instead and observe unconstrained displacement.
        body = (body[:body.index("/FUNCT/1\n")] + "/INIVEL/TRA/1\nlaunch\n1 0 0 2\n"
                + body[body.index("/TH/NODE/2"):].replace("REACX", ""))
        keyword = (keyword[:keyword.index("*DEFINE_CURVE\n1\n")] + "*INITIAL_VELOCITY\n2\n1,0,0\n"
                   + keyword[keyword.index("*CONTROL_TERMINATION"):].replace("NODE_SET\n1\n2", "NODE_SET\n2"))
    rad, key = folder / "bar.rad", folder / "bar.k"
    rad.write_text(body, encoding="ascii")
    key.write_text(keyword, encoding="ascii")
    return load_rad(rad, _BASE / "xpull_0001.rad"), load_k(key, in_units=_SI)


@pytest.mark.host
def test_deletion_with_prescribed_motion_rejected(tmp_path: Path) -> None:
    path = tmp_path / "motion.k"
    text = _keyword(.0001)
    line = text.splitlines().index("*BOUNDARY_PRESCRIBED_MOTION_SET") + 2
    path.write_text(text, encoding="ascii")
    with pytest.raises(ValueError, match=rf"motion\.k:{line}: .*material failure"):
        load_k(path, in_units=_SI)


@pytest.mark.host
@pytest.mark.parametrize("fail", (0., .0001))
def test_single_curve_mapping(tmp_path: Path, fail: float) -> None:
    rad, key = _pair(tmp_path, fail)
    a, b = rad.materials[1], key.materials[1]
    assert type(a) is type(b)
    assert (a.E, a.nu, a.rho, a.rate_mode) == (b.E, b.nu, b.rho, b.rate_mode)
    assert rad.failures == key.failures
    if fail:
        assert key.failures[1].D1 == fail
    (ra, xa, ya), = a.curves
    (rb, xb, yb), = b.curves
    assert ra == rb == 0
    np.testing.assert_array_equal(xa, xb)
    np.testing.assert_array_equal(ya, yb)


@pytest.mark.host
@pytest.mark.parametrize(("old", "new"), [
    ("1,1000,1e9,0,0,0,0.0,0", "1,1000,1e9,0,0,0,-1,0"),
    ("1,1000,1e9,0,0,0,0.0,0", "1,1000,1e9,0,0,0,1e-50,0"),
    ("1,1000,1e9,0,0,0,0.0,0", "1,1000,1e9,0,0,0,0,1"),
    ("0,0,7,0,0", "1,0,7,0,0"),
    ("0,0,7,0,0", "0,0,77,0,0"),
    ("0,0,7,0,0", "0,0,7,1,0"),
    ("0,0,7,0,0", "0,0,7,0,1"),
    ("0,0,0,0,0,0,0,0", "0,0.1,0,0,0,0,0,0"),
    ("0,20000", "0.00001,20000"),
    ("0.0001,21000", "0.0001,0"),
    ("0.01,21000", "0.01,20999"),
    ("0.01,21000", "0.00010000000001,21000"),
    ("*MAT_024", "*MAT_RIGID"),
    ("*MAT_024", "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE"),
])
def test_invalid_options_at_source(tmp_path: Path, old: str, new: str) -> None:
    # Keep the near-coincident strain knot test inside the input field width.
    text = _keyword(0.).replace("*KEYWORD", "*KEYWORD long=y", 1)
    lineno = text.splitlines().index(old) + 1
    path = tmp_path / "invalid.k"
    path.write_text(text.replace(old, new, 1), encoding="ascii")
    with pytest.raises(ValueError, match=rf"invalid\.k:{lineno}:") as error:
        load_k(path, in_units=_SI)
    if new == "0.00010000000001,21000":
        assert "float32" in str(error.value)


@pytest.mark.slow
@pytest.mark.parametrize("precision", ("float32", "float64"))
@pytest.mark.parametrize("fail", (0., .0001))
def test_plastic_tension(tmp_path: Path, device: str, precision: str, fail: float) -> None:
    config = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    rad, key = (Solver(m, config).run() for m in _pair(tmp_path, fail))
    for result in (rad, key):
        assert result.status_code == STATUS_OK and result.reached_t_end
        assert result.final_time == .02
        assert result.node_history and any(s.displacement[0] for s in result.node_history)
        if not fail:
            assert any(s.reaction[0] for s in result.node_history)
        assert any(e.internal_energy > 0 for e in result.energy_history.records)
        assert bool(np.any(result.cell_fields["active"] == 0)) == bool(fail)
    np.testing.assert_array_equal(key.cell_fields["active"], rad.cell_fields["active"])
    tol = 1e-5 if precision == "float32" else 1e-10
    for left, right, names in (
        (rad.energy_history.records, key.energy_history.records,
         ("kinetic_energy", "internal_energy", "hourglass_energy", "external_work")),
        (rad.node_history, key.node_history, ("displacement", "reaction")),
    ):
        assert [(s.cycle, s.time, getattr(s, "node_id", None)) for s in left] == [
            (s.cycle, s.time, getattr(s, "node_id", None)) for s in right]
        for name in names:
            ref, actual = (np.asarray([getattr(s, name) for s in records]) for records in (left, right))
            assert np.isfinite(ref).all() and np.isfinite(actual).all()
            assert np.max(np.abs(actual - ref)) <= tol * np.max(np.abs(ref)), name
