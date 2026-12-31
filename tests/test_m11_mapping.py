# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Geometry and reader regressions for solid translational ties."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from miniexp.io.rad import load_rad
from miniexp.model import (
    ContactSurfaceSpec, EdgeContact, ElasticMaterial, JohnsonCookMaterial, Model, Part, PenaltyContact,
    SolidProperty, TiedContact, build_tied_mapping,
)

pytestmark = pytest.mark.host


def _read(tmp_path: Path, row: str, *, length: str = "m", face: str = "5 6 7 8") -> Model:
    path = tmp_path / "tie.rad"
    path.write_text(f"""/BEGIN
tie
2024 0
kg {length} s
kg m s
/PART/1
solid
1 1
/MAT/LAW1/1
elastic
1000
1e9 0
/PROP/SOLID/1
solid
1 2
/NODE
1 0 0 -1
2 1 0 -1
3 1 1 -1
4 0 1 -1
5 0 0 0
6 1 0 0
7 1 1 0
8 0 1 0
19 0 0 0
20 .5 0 0
21 .5 .5 0
22 0 .5 0
23 0 0 1
24 .5 0 1
25 .5 .5 1
26 0 .5 1
/BRICK/1
1 1 2 3 4 5 6 7 8
2 19 20 21 22 23 24 25 26
/GRNOD/NODE/3
secondary
19 20 21 22
/SURF/SEG/7
main
1 {face}
/INTER/TYPE2/9
tie
{row}
/END
""", encoding="utf-8")
    return load_rad(path)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("length,scale", [("mm", .001), ("m", 1.)])
def test_reader_projection(tmp_path: Path, fixed: bool, length: str, scale: float) -> None:
    row = ("".join(f"{v:10d}" for v in [3, 7, 0, 5, 0, 2, 0, 0]) + f"{.2:20.12e}"
           if fixed else "3 7")
    model = _read(tmp_path, row, length=length)
    assert model.ties[0].interface_id == 9
    assert model.ties[0].dsearch == pytest.approx(.2 * scale if fixed else 0.)
    mapping = build_tied_mapping(model)
    np.testing.assert_array_equal(model.node_ids[mapping.secondary], [19, 20, 21, 22])
    np.testing.assert_array_equal(mapping.main, [[4, 5, 6, 7]] * 4)
    np.testing.assert_array_equal(mapping.st, [[-1, -1], [0, -1], [0, 0], [-1, 0]])
    np.testing.assert_allclose(mapping.weights, [[1, 0, 0, 0], [.5, .5, 0, 0], [.25]*4, [.5, 0, 0, .5]])
    assert np.all(mapping.facet_ids == 1) and np.all(mapping.parent_local == 0)
    np.testing.assert_allclose(mapping.search_lengths, (.2 if fixed else 1.) * scale)


@pytest.mark.parametrize("row", [
    "3 7 1", "3 7 0 1", "3 7 0 26", "3 7 0 0 1", "3 7 0 0 0 1", "3 7 0 0 0 0 1",
    "3 7 0 0 0 0 0 1", "3 7 0 0 0 0 0 0 -1", "3 7\n1", "0 7", "3 9", "4 7",
])
def test_reader_rejects_unverified_options(tmp_path: Path, row: str) -> None:
    with pytest.raises(ValueError, match="TYPE2"):
        _read(tmp_path, row)


@pytest.mark.parametrize("face", ["6 7 8 5", "7 6 5 8", "5 8 7 6"])
def test_perimeter_and_initial_motion(tmp_path: Path, face: str) -> None:
    model = _read(tmp_path, "3 7", face=face)
    for i, (x, y, _) in enumerate(model.nodes):
        model.add_inivel([i], vx=-y, vy=x, vz=2.)
    mapping = build_tied_mapping(model)
    np.testing.assert_allclose(
        np.einsum("ij,ijk->ik", mapping.weights, model.nodes[mapping.main]),
        model.nodes[mapping.secondary], atol=1.e-14,
    )
    np.testing.assert_array_equal(mapping.weights, mapping.mass_weights)
    model.add_inivel([8], vx=1.)
    with pytest.raises(ValueError, match="initial velocity"):
        model.validate()


def _tet_patch() -> Model:
    model = Model()
    model.add_material(ElasticMaterial(1, "elastic", 1., E=1.))
    model.add_property(SolidProperty(1))
    model.add_part(Part(1, "assembled", 1, 1))
    model.add_nodes([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, -1],
        [.5, .5, 0], [.75, .25, 0], [.75, .75, 0], [.5, .5, 1],
    ], node_ids=[99, 8, 4, 3, 2, 102, 121, 177, 183])
    model.add_elements("tet4", 1, [[0, 2, 1, 4], [0, 3, 2, 4], [5, 6, 7, 8]])
    model.add_tie(TiedContact([5, 6, 7], ContactSurfaceSpec(segments=[[0, 1, 2], [0, 2, 3]])))
    return model


def test_triangles_share_diagonal_and_preserve_parent_and_force() -> None:
    model = _tet_patch()
    for order in ([[0, 1, 2], [0, 2, 3]], [[0, 2, 3], [0, 1, 2]]):
        model.ties.clear()
        model.add_tie(TiedContact([5, 6, 7], ContactSurfaceSpec(segments=order)))
        mapping = build_tied_mapping(model)
        assert np.all(mapping.main[:, 3] == -1) and np.all(mapping.weights[:, 3] == 0.)
        assert mapping.parent_local[1] == 0
        assert np.all(mapping.weights >= 0.)
        np.testing.assert_allclose(mapping.weights.sum(axis=1), 1.)
        for node, conn, weights in zip(mapping.secondary, mapping.main, mapping.weights):
            np.testing.assert_allclose(weights[:3] @ model.nodes[conn[:3]], model.nodes[node], atol=1.e-14)
        # A unit force at the midpoint must always split between the same global nodes.
        force = np.zeros(model.num_nodes)
        np.add.at(force, mapping.main[0, :3], mapping.weights[0, :3])
        np.testing.assert_allclose(force, [.5, 0, .5, 0, 0, 0, 0, 0, 0], atol=1.e-14)


@pytest.mark.parametrize("starts,expected", [
    ([10, 11, 13, 14], [1, 1, 2, 1, 1, 2, 3, 3, 4]),
    ([14, 13, 11, 10], [4, 3, 3, 2, 1, 1, 2, 1, 1]),
    ([11, 13, 10, 14], [3, 1, 1, 2, 1, 1, 2, 2, 4]),
])
def test_shared_corner_retains_native_owner(starts: list[int], expected: list[int]) -> None:
    """OpenCourant 20261011 Starter /IOFLAG 5, nearest segment in a matching 2x2 patch.

    With equal distance and equal max(abs(S), abs(T)), i2dst3.F keeps the first
    facet. Its zero-weight corners still determine symmetric pair exclusions.
    """
    model = Model()
    model.add_material(ElasticMaterial(1, "elastic", 1000., E=1.e9, nu=0.))
    model.add_property(SolidProperty(1))
    for pid in (1, 2):
        model.add_part(Part(pid, "cell", 1, 1))
        nodes = model.add_nodes([
            [.005*x, .005*y, .01*(z+pid-2)] for z in range(2) for y in range(3) for x in range(3)
        ])
        cells = nodes[np.array([0, 1, 3, 4])[:, None] + [0, 1, 4, 3, 9, 10, 13, 12]]
        model.add_elements("hex8", pid, cells)
    main = np.array(starts)[:, None] - 1 + [0, 1, 4, 3]
    model.add_tie(TiedContact(nodes[:9], ContactSurfaceSpec(segments=main)))
    mapping = model.build_tied_mapping()
    np.testing.assert_array_equal(mapping.facet_ids, expected)
    np.testing.assert_array_equal(mapping.main, main[np.array(expected) - 1])
    np.testing.assert_array_equal(np.count_nonzero(mapping.weights, axis=1), 1)


def test_role_swap_and_constraint_graph(tmp_path: Path) -> None:
    model = _read(tmp_path, "3 7")
    reverse = TiedContact([4], ContactSurfaceSpec(segments=[[8, 9, 10, 11]]))
    model.add_tie(reverse)
    with pytest.raises(ValueError, match="chains or cycles"):
        model.validate()
    model.ties.pop(0)
    np.testing.assert_array_equal(build_tied_mapping(model).weights, [[1., 0., 0., 0.]])
    model.add_tie(reverse)
    with pytest.raises(ValueError, match="Duplicate tied"):
        model.validate()


@pytest.mark.parametrize("distance", [-1., np.nan, np.inf, 1.e300, 1.e-300, True])
def test_search_length_failures(tmp_path: Path, distance: float) -> None:
    model = _read(tmp_path, "3 7")
    tie = model.ties.pop()
    with pytest.raises(ValueError, match="dsearch"):
        model.add_tie(TiedContact(tie.secondary_nodes, tie.main, distance))
        model.validate()


@pytest.mark.parametrize("face", ["5 6 8 7", "5 6 7 1", "5 6 7 19"])
def test_crossed_or_unowned(tmp_path: Path, face: str) -> None:
    with pytest.raises(ValueError, match="main"):
        _read(tmp_path, "3 7", face=face)


def test_distorted_quad_has_no_native_affine_inverse(tmp_path: Path) -> None:
    model = _read(tmp_path, "3 7")
    model._nodes[0][6, 0] = 1.1
    with pytest.raises(ValueError, match="parallelograms"):
        model.validate()


def test_coincident_independent_facets_are_ambiguous(tmp_path: Path) -> None:
    model = _read(tmp_path, "3 7")
    ids = model.add_nodes(model.nodes[:8])
    model.add_elements("hex8", 1, [ids])
    model.ties[0] = TiedContact([10], ContactSurfaceSpec(segments=[[4, 5, 6, 7], ids[4:]]))
    with pytest.raises(ValueError, match="Ambiguous"):
        model.validate()


def test_implicit_material_deletion_is_rejected() -> None:
    model = _tet_patch()
    model.materials[1] = JohnsonCookMaterial(1, "plastic", 1., E=100., A=1., eps_max=.01)
    with pytest.raises(ValueError, match="deletion"):
        model.validate()


@pytest.mark.parametrize("case,reason", [
    ("dependent", "Boundary condition"), ("motion", "boundary condition"),
    ("wall", "Rigid wall"), ("global wall", "Rigid wall"), ("offset", "zero-offset"),
    ("outside", "zero-offset"), ("inverted", "positive signed volume"),
    ("overlap", "overlaps"), ("missing", "out of bounds"),
    ("type7", "symmetric penalty"), ("type11", "symmetric penalty"),
])
def test_invalid_incidence_or_constraints(case: str, reason: str) -> None:
    model = _tet_patch()
    if case == "dependent":
        model.add_bc([6], fix_y=True)
    elif case == "motion":
        model.add_bc([2], fix_x=True)
        model.add_inivel(range(9), vx=1.)
    elif case in ("wall", "global wall"):
        model.add_rwall((0., 0., 0.), (0., 0., 1.), node_indices=[5] if case == "wall" else None)
    elif case == "offset":
        model._nodes[0][5, 2] = 1.e-9
    elif case == "outside":
        model._nodes[0][6, 0] = 1.01
    elif case == "inverted":
        model._nodes[0][8, 2] = -1.
    elif case == "overlap":
        model._nodes[0][8, 2] = -1.
        model.element_meshes[0].conn[2] = [5, 7, 6, 8]
    elif case == "missing":
        model.ties[0] = TiedContact([5], ContactSurfaceSpec(segments=[[0, 1, 9]]))
    elif case == "type7":
        model.add_contact(PenaltyContact(model.ties[0].main, slave_nodes=[5]))
    elif case == "type11":
        model.add_contact(EdgeContact(model.ties[0].main, self_contact=True))
    with pytest.raises(ValueError, match=reason):
        build_tied_mapping(model)
