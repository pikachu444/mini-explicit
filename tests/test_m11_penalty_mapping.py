# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""TYPE2 Spotflag 25 input, initial stiffness and support boundaries."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from miniexp import TiePenalty
from miniexp.contact.tied import check_tied_geometry
from miniexp.io.rad import load_rad
from miniexp.model import ContactSurfaceSpec, ElasticMaterial, JohnsonCookMaterial, Part, PenaltyContact
from miniexp.precision import get_precision
from test_m11_mapping import _read, _tet_patch
from test_m11_shell_mapping import _patch as _shell_patch

pytestmark = pytest.mark.host


@pytest.mark.parametrize("width", ["0", "1.25e-7"])
def test_penalty_reader_checks_reference_edge(tmp_path: Path, width: str) -> None:
    _read(tmp_path, "3 7 0 25")
    path = tmp_path / "tie.rad"
    deck = path.read_text(encoding="utf-8").replace("20 .5 0 0", f"20 {width} 0 0")
    path.write_text(deck, encoding="utf-8")
    if width == "0":
        with pytest.raises(ValueError, match="zero-length hex8 edge"):
            load_rad(path)
    else:
        model = load_rad(path)
        assert model.nodes[9, 0] - model.nodes[8, 0] == float(width)


@pytest.mark.parametrize("spot", [0, 25])
@pytest.mark.parametrize("base", [0, 8], ids=["main", "secondary"])
@pytest.mark.parametrize("edge", [
    (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
])
def test_tied_incident_hex8_reference_edges(
    tmp_path: Path, spot: int, base: int, edge: tuple[int, int],
) -> None:
    # Distinct cells may touch at coincident points. Within either parent
    # an edge can vanish while the center volume is still positive.
    model = _read(tmp_path, f"3 7 0 {spot}")
    i, j = edge
    model._nodes[0][base + j] = model._nodes[0][base + i]
    with pytest.raises(ValueError, match="zero-length hex8 edge"):
        model.build_tied_mapping()


@pytest.mark.parametrize("row", ["", "\n0 0 0", "\n" + " " * 60 + "         2"])
def test_blank_penalty_defaults_and_velocity_jump(tmp_path: Path, row: str) -> None:
    model = _read(tmp_path, "3 7 0 25" + row)
    model.add_inivel([8, 9, 10, 11], vz=.1)
    model.validate()
    mapping = model.build_tied_mapping()
    # A single main brick shares 1/8 m³ per corner. The smaller brick shares 1/32.
    expected = 1.e9 / 6. * (np.cbrt(.25) + np.cbrt(.0625))
    np.testing.assert_allclose(mapping.penalty_stiffness, [expected] * 4, rtol=1.e-14)
    np.testing.assert_array_equal(mapping.penalty_viscosity, [.05] * 4)
    assert mapping.penalty_stiffness.dtype == mapping.penalty_viscosity.dtype == np.float64
    assert mapping.mass_weights is None


def test_multiple_penalty_cards_preserve_row_order(tmp_path: Path) -> None:
    model = _read(tmp_path, "3 7 0 25")
    tie, = model.ties
    model.ties[:] = [
        replace(tie, secondary_nodes=[10], penalty=TiePenalty(2., .1, 4)),
        replace(tie, secondary_nodes=[8, 9], interface_id=10, penalty=TiePenalty(1., .2, 1)),
    ]
    model.validate()
    mapping = model.build_tied_mapping()
    np.testing.assert_array_equal(mapping.secondary, [10, 8, 9])
    main, secondary = 1.e9 / 3. * np.cbrt([.25, .0625])
    np.testing.assert_allclose(mapping.penalty_stiffness, [2. * secondary, main, main], rtol=1.e-14)
    np.testing.assert_array_equal(mapping.penalty_viscosity, [.1, .2, .2])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("node", [8, 11], ids=["shared-corner", "shared-edge"])
@pytest.mark.parametrize("modulus", [1.e9, 2.e9])
def test_penalty_requires_unique_facet(tmp_path: Path, reverse: bool, node: int, modulus: float) -> None:
    model = _read(tmp_path, "3 7 0 25")
    model.add_material(ElasticMaterial(2, "neighbor", 1000., E=modulus, nu=0.))
    model.add_part(Part(2, "neighbor", 2, 1))
    a, b, c, d = model.add_nodes([[-1, 0, -1], [-1, 1, -1], [-1, 0, 0], [-1, 1, 0]])
    model.add_elements("hex8", 2, [[a, 0, 3, b, c, 4, 7, d]])
    faces = [[4, 5, 6, 7], [c, 4, 7, d]]
    main = ContactSurfaceSpec(segments=faces[::-1] if reverse else faces)
    tie = replace(model.ties[0], secondary_nodes=[node], main=main)
    # A kinematic tie depends only on the nonzero weights. A penalty tie
    # also uses the other corners for stiffness, damping and moment balance.
    model.ties[0] = replace(tie, penalty=None)
    kin = model.build_tied_mapping()
    np.testing.assert_array_equal(kin.main[0, kin.weights[0] > 0], [4] if node == 8 else [4, 7])
    model.ties[0] = tie
    with pytest.raises(ValueError, match="Ambiguous.*penalty"):
        model.build_tied_mapping()


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("collapsed", [True, False])
def test_penalty_checks_actual_packed_edge(tmp_path: Path, axis: int, collapsed: bool) -> None:
    model = _read(tmp_path, "3 7 0 25")
    xyz = model._nodes[0]
    xyz[:8, 0] += 1.00000005
    xyz[8:] = [
        [1.49999999, .25, 0], [1.50000004 if collapsed else 1.50000007, .25, 0],
        [1.75, .75, 0], [1.25, .75, 0],
        [1.25, .25, .5], [1.75, .25, .5], [1.75, .75, .5], [1.25, .75, .5],
    ]
    xyz[:] = np.roll(xyz, axis, axis=1)
    model.ties[0] = replace(model.ties[0], secondary_nodes=[8 if collapsed else 9])
    mapping = model.build_tied_mapping()
    blocks = model.build_element_blocks()
    check_tied_geometry(mapping, blocks, xyz, xyz, get_precision("float64"))
    packed = xyz.astype(np.float32)
    if collapsed:
        np.testing.assert_array_equal(packed[8], packed[9])
        with pytest.raises(ValueError, match="edge collapsed"):
            check_tied_geometry(mapping, blocks, packed, xyz, get_precision("float32"))
    else:
        assert packed[8, axis] < packed[9, axis]
        check_tied_geometry(mapping, blocks, packed, xyz, get_precision("float32"))


@pytest.mark.parametrize("mode", range(1, 6))
@pytest.mark.parametrize("fixed", [True, False])
def test_penalty_options_and_scaling(tmp_path: Path, mode: int, fixed: bool) -> None:
    row = f"{2.:20.12e}{.15:20.12e}{'':20}{mode:10d}" if fixed else f"2 .15 {mode}"
    model = _read(tmp_path, "3 7 0 25 0 2 0 0 3\n" + row, length="mm")
    mapping = model.build_tied_mapping()
    main, secondary = 1.e9 / 3. * np.cbrt([.25, .0625])
    expected = [main, (main + secondary) / 2., main, secondary, main * secondary / (main + secondary)]
    np.testing.assert_allclose(mapping.penalty_stiffness, 2. * expected[mode - 1], rtol=1.e-14)
    np.testing.assert_array_equal(mapping.penalty_viscosity, [.15] * 4)
    np.testing.assert_allclose(mapping.search_lengths, .003)


@pytest.mark.parametrize("row", [
    "-1 .05 2", "1 -1 2", "1 .05 -1", "1 .05 6", "1 .05 1.5", "1 .05 2 0",
    "1 .05 2\n0", "1 NaN", "1e-999 0", "1e308 0", f"{1.:20.12e}{.05:20.12e}{1:10d}{'':10}{2:10d}",
])
def test_invalid_penalty_card(tmp_path: Path, row: str) -> None:
    with pytest.raises(ValueError):
        _read(tmp_path, "3 7 0 25\n" + row)


@pytest.mark.parametrize("key,value", [
    ("stiffness_scale", True), ("stiffness_scale", np.inf), ("stiffness_scale", 0.),
    ("stiffness_scale", 10**500),
    ("damping_ratio", np.nan), ("damping_ratio", False), ("damping_ratio", -1.),
    ("stiffness_mode", True), ("stiffness_mode", 2.), ("stiffness_mode", 0),
])
def test_invalid_penalty_ir(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        TiePenalty(**{key: value})


@pytest.mark.parametrize("case,reason", [
    ("main", "boundary"), ("secondary", "boundary"), ("wall", "wall"), ("contact", "contact"),
    ("mixed", "kinematic"), ("tet", "hex8"), ("shell", "hex8"), ("offset", "zero-offset"),
    ("invalid", "TiePenalty"), ("bulk", "bulk modulus"), ("failure", "deletion"),
])
def test_penalty_restrictions(tmp_path: Path, case: str, reason: str) -> None:
    model = _read(tmp_path, "3 7 0 25")
    tie, = model.ties
    if case in ("main", "secondary"):
        model.add_bc([4 if case == "main" else 8], fix_y=True)
    elif case == "wall":
        model.add_rwall((0., 0., -2.), (0., 0., 1.), node_indices=[1])
    elif case == "contact":
        model.add_contact(PenaltyContact(tie.main, slave_nodes=[1]))
    elif case == "mixed":
        model.ties[:] = [replace(tie, secondary_nodes=[8]), replace(tie, secondary_nodes=[9], penalty=None)]
    elif case in ("tet", "shell"):
        model = _tet_patch() if case == "tet" else _shell_patch(0.)
        model.ties[0] = replace(model.ties[0], penalty=TiePenalty())
    elif case == "offset":
        model._nodes[0][8, 2] = 1.e-8
    elif case == "bulk":
        model.materials[1].E = np.nan
    elif case == "failure":
        model.materials[1] = JohnsonCookMaterial(1, "plastic", 1., E=100., A=1., eps_max=.01)
    with pytest.raises(ValueError, match=reason):
        if case == "invalid":
            replace(tie, penalty=True)
        model.build_tied_mapping()
