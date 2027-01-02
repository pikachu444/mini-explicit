# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two HEX8 diagnostics. TYPE2 Spotflag 5 is a common-model comparator only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m10_replay import ReplaySolver
from miniexp import Model, SolverConfig, STATUS_OK
from miniexp.io.dyna import load_k
from miniexp.io.rad import load_rad


_SI = ("kg", "m", "s")
_BODY = """*SET_NODE_LIST
3
9,10,11,12,13,14,15,16
*CONSTRAINED_NODAL_RIGID_BODY
7,0,3,0,0,0,0"""
_TIE = """*SET_NODE_LIST
3
9,10,11,12
*CONTACT_TIED_NODES_TO_SURFACE
3,6,4,0,0,0,0,0
0,0,0,0,0,0,0,1e20
1,1,0,0,1,1,1,1
*SET_SEGMENT
6
5,6,7,8"""


def _nodes(separator: str) -> str:
    # The upper solid spans half the width, testing corner, edge and center weights.
    rows = []
    for z, w in [(-1, 1), (0, 1), (0, .5), (1, .5)]:
        for x, y in ((0, 0), (w, 0), (w, w), (0, w)):
            rows.append(separator.join(map(str, (len(rows) + 1, x, y, z))))
    return "\n".join(rows)


def _key(constraint: str) -> str:
    return f"""*KEYWORD
{constraint}
*NODE
{_nodes(",")}
*ELEMENT_SOLID
1,1,1,2,3,4,5,6,7,8
2,2,9,10,11,12,13,14,15,16
*PART
solid
1,1,1
*PART
upper
2,1,1
*MAT_001
1,1000,1e9,0
*SECTION_SOLID
1,1
*CONTROL_HOURGLASS
2,0.05
*SET_NODE_LIST
1
1,2,3,4
*BOUNDARY_SPC_SET
1,0,1,1,1,0,0,0
*SET_NODE_LIST
2
5,13
*LOAD_NODE_SET
2,3,7,1,0
*DEFINE_CURVE
7
0,0
0.0005,100
0.004,100
*CONTROL_TERMINATION
0.002
*CONTROL_TIMESTEP
0,0.2
*END
"""


def _pair(tmp_path: Path, rigid: bool) -> tuple[Model, Model]:
    key = tmp_path / "pair.k"
    key.write_text(_key(_BODY if rigid else _TIE), encoding="ascii")
    starter = tmp_path / "pair_0000.rad"
    extra_node = "\n17 0.25 0.25 0.5" if rigid else ""
    constraint = """9 10 11 12 13 14 15 16
/RBODY/7
tool
17 0 0 0 0 3 0 0 0
0 0 0
0 0 0
0 0 0""" if rigid else """9 10 11 12
/SURF/SEG/6
main
1 5 6 7 8
/INTER/TYPE2/1
joint
3 6 0 5 0 0 0 0 0"""
    starter.write_text(f"""/BEGIN
pair
2024 0
kg m s
kg m s
/PART/1
solid
1 1
/PART/2
upper
1 1
/MAT/LAW1/1
elastic
1000
1e9 0
/PROP/SOLID/1
solid
1 2
/NODE
{_nodes(" ")}{extra_node}
/BRICK/1
1 1 2 3 4 5 6 7 8
/BRICK/2
2 9 10 11 12 13 14 15 16
/GRNOD/NODE/1
support
1 2 3 4
/BCS/1
support
   111 000         0         1
/GRNOD/NODE/2
loads
5 13
/FUNCT/7
force
0 0
0.0005 100
0.004 100
/CLOAD/1
vertical
7 Z 0 0 2 0 1 1
/GRNOD/NODE/3
group
{constraint}
/END
""", encoding="ascii")
    engine = tmp_path / "pair_0001.rad"
    engine.write_text("/RUN/pair/1\n0.002\n/DT\n0.2 0\n/END\n", encoding="ascii")
    return load_rad(starter, engine), load_k(key, in_units=_SI)


@pytest.mark.host
@pytest.mark.parametrize("rigid", [True, False])
def test_constraint_geometry(tmp_path: Path, rigid: bool) -> None:
    rad, key = _pair(tmp_path, rigid)
    assert rad.units == key.units == _SI and rad.output == key.output
    np.testing.assert_array_equal(rad.node_ids, key.node_ids)
    np.testing.assert_array_equal(rad.nodes, key.nodes)
    for left_mesh, right_mesh in zip(rad.element_meshes, key.element_meshes, strict=True):
        np.testing.assert_array_equal(left_mesh.conn, right_mesh.conn)
    if rigid:
        left, right = rad.rigid_bodies[0], key.rigid_bodies[0]
        assert left.body_id == right.body_id == 7
        assert left.reference == right.reference == 16
        np.testing.assert_array_equal(left.node_indices, right.node_indices)
    else:
        left, right = rad.build_tied_mapping(), key.build_tied_mapping()
        for field in ("secondary", "main", "weights", "offsets", "parent_local"):
            np.testing.assert_array_equal(getattr(left, field), getattr(right, field))
        np.testing.assert_array_equal(right.weights[2], [.25] * 4)
        assert right.penalty_stiffness is None and not right.rotational


def _trace(model: Model, precision: str, device: str) -> dict[str, np.ndarray]:
    config = SolverConfig(device=device, precision=precision, energy_log_every=1, allow_cpu_fallback=False)
    solver = ReplaySolver(model, config)
    frames = []

    def observe(time: float, x: np.ndarray, f: np.ndarray) -> None:
        # At Step 4b no loads act at the fixed supports. Their reaction is -f.
        frames.append((time, x[12, 2] - 1., -f[:4, 2].sum()))

    result = solver.replay(observe, x=solver.x, f=solver.f)
    assert result.status_code == STATUS_OK and result.reached_t_end and result.final_time == .002
    time, displacement, reaction = np.asarray(frames).T
    assert np.any(displacement) and np.any(reaction)
    trace = dict(clock=time, displacement=displacement, reaction=reaction, mass=result.mass)
    if model.rigid_bodies:
        trace["inertia"] = solver.rigid.inertia.numpy().copy()
        assert result.mass[-1] == 0.
        np.testing.assert_allclose(solver.rigid.mass.numpy(), [250.], rtol=1e-10)
    for field in ("time", "kinetic_energy", "internal_energy", "hourglass_energy", "external_work"):
        trace[field] = np.array([getattr(r, field) for r in result.energy_history.records])
    assert np.any(trace["external_work"]) and np.any(trace["kinetic_energy"])
    return trace


@pytest.mark.parametrize("rigid", [True, False])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_constraint_history(tmp_path: Path, rigid: bool, precision: str, device: str) -> None:
    rad, key = (_trace(model, precision, device) for model in _pair(tmp_path, rigid))
    tol = 1e-5 if precision == "float32" else 1e-10
    for field, expected in rad.items():
        assert np.isfinite(expected).all() and np.isfinite(key[field]).all()
        limit = 0. if field in ("clock", "time") else tol * np.max(np.abs(expected))
        np.testing.assert_allclose(key[field], expected, atol=limit, rtol=0., err_msg=field)


@pytest.mark.host
@pytest.mark.parametrize("constraint,reason", [
    (_BODY.replace("7,0,3,0", "7,0,3,9"), "PNODE"),
    (_BODY.replace("7,0,3", "7,0,99"), "node set"),
    (_BODY.replace("7,0,3", "1,0,3"), "already used"),
    (_BODY.replace(",15,16", ",15"), "complete hex8"),
    (_BODY + "\n*BOUNDARY_SPC_NODE\n9,0,1", "dependent"),
    (_BODY + "\n*INITIAL_VELOCITY\n3\n1,0,0", "rigid reference"),
    (_BODY + "\n*BOUNDARY_PRESCRIBED_MOTION_SET\n3,1,0,7,1,0", "dependent"),
    (_BODY + "\n*RIGIDWALL_PLANAR\n3\n0,0,0,0,0,1", "walls"),
    (_BODY + "\n*LOAD_NODE_POINT\n17,3,7,1,0", "unknown node"),
    (_BODY + "\n*CONSTRAINED_NODAL_RIGID_BODY\n8,0,3,0,0,0,0", "overlap"),
    (_TIE.replace("3,6,4", "3,6,2"), "SSTYPE"),
    (_TIE.replace("3,6,4", "3,8,4"), "segment set"),
    (_TIE.replace("1e20", "0.001"), "permanent"),
    (_TIE.replace("1,1,0,0", "1,1,0,1"), "SST"),
    (_TIE.replace("1,1,0,0,1,1,1,1\n", ""), "3 rows"),
    (_TIE.replace("*SET_SEGMENT", "0\n*SET_SEGMENT"), "3 rows"),
    (_TIE.replace("5,6,7,8", "5,6,7,99"), "unknown node"),
    (_TIE.replace("9,10,11,12", "13,14,15,16"), "zero-offset"),
    (_TIE + "\n5,6,7,8", "nonrepeated"),
    (_TIE + "\n*CONSTRAINED_NODAL_RIGID_BODY\n7,0,3,0,0,0,0", "combined"),
])
def test_constraint_rejections(tmp_path: Path, constraint: str, reason: str) -> None:
    path = tmp_path / "bad.k"
    path.write_text(_key(constraint), encoding="ascii")
    with pytest.raises(ValueError, match=rf"bad\.k:\d+:.*{reason}"):
        load_k(path, in_units=_SI)


@pytest.mark.host
@pytest.mark.parametrize("segments,line", [("5,6,8,7", 11), ("1,2,3,4\n5,6,8,7", 12)])
def test_crossed_quad_reports_segment_row(tmp_path: Path, segments: str, line: int) -> None:
    path = tmp_path / "crossed.k"
    path.write_text(_key(_TIE.replace("5,6,7,8", segments)), encoding="ascii")
    with pytest.raises(ValueError, match=rf"crossed\.k:{line}:.*parallelograms"):
        load_k(path, in_units=_SI)


@pytest.mark.host
@pytest.mark.parametrize("segments,line", [("5,6,7,8", 11), ("1,2,3,4\n5,6,7,8", 12)])
def test_skew_quad_reports_segment_row(tmp_path: Path, segments: str, line: int) -> None:
    path = tmp_path / "skew.k"
    deck = _key(_TIE.replace("5,6,7,8", segments)).replace("7,1,1,0", "7,1.1,1,0")
    path.write_text(deck, encoding="ascii")
    with pytest.raises(ValueError, match=rf"skew\.k:{line}:.*parallelograms"):
        load_k(path, in_units=_SI)


@pytest.mark.host
def test_rigid_and_deformable_elements_require_distinct_meshes(tmp_path: Path) -> None:
    path = tmp_path / "mixed.k"
    path.write_text(_key(_BODY).replace("2,2,9,10", "2,1,9,10"), encoding="ascii")
    with pytest.raises(ValueError, match=r"mixed\.k:6:.*separate rigid and deformable meshes"):
        load_k(path, in_units=_SI)


@pytest.mark.host
@pytest.mark.parametrize("constraint", [_BODY, _TIE])
def test_no_deletion_with_constraints(tmp_path: Path, constraint: str) -> None:
    path = tmp_path / "failure.k"
    material = """*MAT_024
1,1000,1e9,0,0,0,0.01,0
0,0,4
*DEFINE_CURVE
4
0,1e6
1,1e6"""
    path.write_text(_key(constraint).replace("*MAT_001\n1,1000,1e9,0", material), encoding="ascii")
    with pytest.raises(ValueError, match=r"failure\.k:\d+:.*deletion"):
        load_k(path, in_units=_SI)
