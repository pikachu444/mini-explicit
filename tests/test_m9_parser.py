# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""TYPE7, surfaces, groups and unit conversion through the public reader.

OpenCourant qa-tests/miniqa/INTERF/INT_7/friction/data/FRICT41_0000.rad:192
and small_boule/data/BOULE1V4_0000.rad:409 supply the six-card field layouts.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from miniexp.io.rad import load_rad
from miniexp.model import Model

pytestmark = pytest.mark.host

_MESH = """/MAT/LAW1/1
steel
7800
2e11 .3
/PROP/TYPE1/2
shell
1 2 1
0 0 0
3 0 .01 0 0 1
/PART/10
main
2 1
/PART/20
secondary
2 1
/NODE
11 0 0 0
12 1 0 0
13 1 1 0
14 0 1 0
21 0 0 .1
22 1 0 .1
23 1 1 .1
24 0 1 .1
/SHELL/10
100 11 12 13 14
/SHELL/20
200 21 22 23 24"""

_GROUPS = """/GRNOD/PART/5
slave
20
/SURF/PART/6
master
10"""


def _read(
    tmp_path: Path, cards: str, work: str = "kg m s", source: str = "kg m s", *, mesh: str = _MESH,
) -> Model:
    path = tmp_path / "type7.rad"
    path.write_text(f"/BEGIN\ncase\n2026 0\n{source}\n{work}\n{cards}\n{mesh}\n/END\n", encoding="utf-8")
    return load_rad(path)


def _row(*values: int | str | float, width: int = 10) -> str:
    return "".join(f"{v:>{width}}" for v in values)


def _qa_cards(fric: float) -> list[str]:
    return [
        _row(5, 6, 0, 0, 0, "", 0, 0, 0, 0),
        _row(0, 0, 0, width=20),
        _row(0, 0, 0, 0, width=20) + _row(0, 0),
        _row(0, fric, 0, 0, 0, width=20),
        _row("000", "", "", 0) + _row(0, 0, 0, width=20),
        _row(0, 0) + _row(0, width=20) + _row(0, 0, 0) + _row(0, width=20) + _row(0),
    ]


def _interface(rows: list[str], groups: str = _GROUPS) -> str:
    return "\n".join(["/INTER/TYPE7/2", "interface", *rows, groups])


@pytest.mark.parametrize("fric", [0.2, 0.0])
def test_native_six_card_defaults(tmp_path: Path, fric: float) -> None:
    c, = _read(tmp_path, _interface(_qa_cards(fric))).contacts
    np.testing.assert_array_equal(c.slave_nodes, [4, 5, 6, 7])
    np.testing.assert_array_equal(c.surface.part_ids, [10])
    assert c.stiffness is None and c.stiffness_scale == 1 and c.gap_min == 0
    assert c.t_start == 0 and c.t_stop == math.inf
    assert c.penalty_law == "hyperbolic_gap" and c.friction_form == "viscous"
    assert c.interface_id == 2
    assert not c.self_contact
    assert (c.vis_n, c.vis_t, c.friction_coeff) == (0.05, 1 if fric else 0, fric)
    assert not c.delete_segments_on_fail and c.initial_penetration == "allow"


@pytest.mark.parametrize("istf", [0, 1])
@pytest.mark.parametrize("iform", [1, 2])
def test_type7_conversion_and_options(tmp_path: Path, istf: int, iform: int) -> None:
    rows = _qa_cards(0.25)
    rows[0] = _row(5, 6, istf, "", "", "", "", 2)
    rows[3] = _row(125, 0.25, 0.01, 0.005, 0.08, width=20)
    rows[4] = _row("", "", "", 1000) + _row(0.08, 0.45, width=20)
    rows[5] = _row("", "", "", "", iform)
    c, = _read(tmp_path, _interface(rows), work="g mm ms").contacts
    # 1 kg/s² = 1e-3 g/ms². The automatic multiplier has no units.
    assert c.stiffness == (0.125 if istf else None)
    assert c.stiffness_scale == (1 if istf else 125)
    assert (c.gap_min, c.t_start, c.t_stop) == (10, 5, 80)
    assert (c.vis_n, c.vis_t, c.friction_coeff) == (0.08, 0 if iform == 2 else 0.45, 0.25)
    assert c.friction_form == ("incremental" if iform == 2 else "viscous")
    assert c.delete_segments_on_fail and c.initial_penetration == "allow"


def test_contact_free_rows_and_blank_defaults(tmp_path: Path) -> None:
    rows = ["5 6 1 0 0 0 0 2", "", "", "0 .3 .1", "0 1000 0.08 0.2 0", "0 0 0 2"]
    c, = _read(tmp_path, _interface(rows)).contacts
    assert c.stiffness == 1 and c.delete_segments_on_fail
    assert (c.vis_n, c.vis_t, c.friction_form) == (0.08, 0., "incremental")
    default, = _read(tmp_path, _interface(["5 6"])).contacts
    assert default.stiffness is None and default.t_stop == math.inf


def test_explicit_visf_without_friction(tmp_path: Path) -> None:
    rows = _qa_cards(0.)
    rows[4] = "0 0 0 10 0"
    c, = _read(tmp_path, _interface(rows)).contacts
    assert c.vis_t == 10 and c.friction_coeff == 0


@pytest.mark.parametrize(("source", "work", "params", "field"), [
    ("kg mm s", "kg m s", "1 0 1e-322", "gap_min"),
    ("kg m ms", "kg m s", "1 0 .1 1e-322", "t_start"),
    ("kg m s", "kg m ms", "1 0 .1 0 1e306", "t_stop"),
    ("kg m s", "kg m ms", "1 0 .1 0 1e307", "t_stop"),
    ("kg m s", "kg m ms", "1e-322 0 .1", "stiffness"),
    ("kg m ms", "kg m s", "1e306 0 .1", "stiffness"),
])
def test_contact_unit_range(tmp_path: Path, source: str, work: str, params: str, field: str) -> None:
    with pytest.raises(ValueError, match=rf"/INTER/TYPE7/2.*{field}.*unit conversion"):
        _read(tmp_path, _interface(["5 6 1", "", "", params]), work, source)


def test_unlimited_stop_survives_unit_conversion(tmp_path: Path) -> None:
    c, = _read(tmp_path, _interface(["5 6"]), "kg m ms").contacts
    assert c.t_stop == math.inf


@pytest.mark.parametrize("mode", ["PART", "PART/EXT", "PART/ALL"])
def test_part_selection(tmp_path: Path, mode: str) -> None:
    groups = _GROUPS.replace("/SURF/PART/", f"/SURF/{mode}/")
    c, = _read(tmp_path, _interface(["5 6"], groups)).contacts
    np.testing.assert_array_equal(c.surface.part_ids, [10])
    assert c.surface.include_interior == (mode == "PART/ALL")


def test_group_and_segment_references(tmp_path: Path) -> None:
    groups = """/GRNOD/SURF/5
selected nodes
7 10 7
/SURF/SEG/10
overlapping node selection
1 21 22 23
/GRNOD/SURF/9
opposite nodes
8
/SURF/GRSHEL/7
shell group
44
/GRSHEL/SHEL/44
selected shells
200
/SURF/SEG/8
triangles
1 11 12 13
2 11 13 14 14
/SURF/SEG/6
quad
1 11 12 13 14
/INTER/TYPE7/3
shells
9 7
/INTER/TYPE7/4
triangles
5 8"""
    quad, shells, tri = _read(tmp_path, _interface(["5 6"], groups)).contacts
    np.testing.assert_array_equal(quad.slave_nodes, np.arange(4, 8))
    np.testing.assert_array_equal(shells.slave_nodes, np.arange(4))
    np.testing.assert_array_equal(quad.surface.segments, [[0, 1, 2, 3]])
    np.testing.assert_array_equal(shells.surface.shell_ids, [200])
    np.testing.assert_array_equal(tri.surface.segments, [[0, 1, 2, -1], [0, 2, 3, -1]])


def test_same_shell_surface_group_selects_self_contact(tmp_path: Path) -> None:
    groups = "/GRNOD/SURF/5\nslave\n6\n/SURF/PART/6\nmaster\n10"
    c, = _read(tmp_path, _interface(["5 6"], groups)).contacts
    assert c.self_contact
    np.testing.assert_array_equal(c.slave_nodes, np.arange(4))


def _read_hex_contact(tmp_path: Path, bricks: list[str], groups: str) -> Model:
    path = tmp_path / "self.rad"
    xyz = [(x, y, .05 * layer) for layer in range(len(bricks) + 1)
           for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    path.write_text("\n".join([
        "/BEGIN", "self", "2026 0", "kg m s", "kg m s",
        "/MAT/LAW1/1", "elastic", "8", "8e4 .25",
        "/PROP/TYPE14/1", "solid", "24 2", "1.5 .06", "/PART/1", "thin hex", "1 1",
        "/NODE", *(f"{i} {x} {y} {z}" for i, (x, y, z) in enumerate(xyz, 1)),
        "/BRICK/1", *bricks, groups, "/INTER/TYPE7/4", "self", "2 3 1",
        "", "", "100 0 .1", "/END", "",
    ]), encoding="utf-8")
    return load_rad(path)


def test_reject_same_part_hex_contact(tmp_path: Path) -> None:
    groups = "/GRNOD/PART/2\nslave\n1\n/SURF/PART/EXT/3\nmaster\n1"
    with pytest.raises(ValueError, match="Self-contact requires tri3 or shell4"):
        _read_hex_contact(tmp_path, ["1 1 2 3 4 5 6 7 8"], groups)


@pytest.mark.parametrize("reverse", [False, True])
def test_reject_slave_on_either_parent_of_explicit_shared_face(tmp_path: Path, reverse: bool) -> None:
    bricks = ["1 1 2 3 4 5 6 7 8", "2 5 6 7 8 9 10 11 12"]
    groups = "/GRNOD/NODE/2\nslave\n1\n/SURF/SEG/3\nshared face\n1 5 6 7 8"
    with pytest.raises(ValueError, match="Contact 4.*slave nodes overlap"):
        _read_hex_contact(tmp_path, bricks[::-1] if reverse else bricks, groups)


@pytest.mark.parametrize(("card", "value", "name"), [
    (0, "5 6 2", "Istf"), (0, "5 6 0 1", "Ithe"), (0, "5 6 0 0 1", "Igap"),
    (0, "5 6 0 0 0 1", "Iedge"), (0, "5 6 0 0 0 0 1", "Ibag"),
    (0, "5 6 0 0 0 0 0 1", "Idel"), (0, "5 6 0 0 0 0 0 0 3", "Icurv"),
    (0, "5 6 0 0 0 0 0 0 0 2", "Iadm"),
    (1, "1", "Fscale_gap"), (1, "0 1", "Gap_max"), (1, "0 0 .5", "Fpenmax"),
    (1, _row("", "", "", "", "", "", "", "", 1), "Itied"),
    (1, _row("", "", "", "", "", "", "", "", "", 1), "Ists"),
    (2, "1", "Stmin"), (2, "0 1", "Stmax"), (2, "0 0 .4", "mesh_size"),
    (2, "0 0 0 1e-6", "Dtmin"), (2, "0 0 0 0 2", "Irem_gap"),
    (2, "0 0 0 0 0 1", "Irem_i2"),
    (4, "100", "IBC"), (4, "0 5", "Inacti"), (4, "0 0 0 0 .25", "Bumult"),
    (4, _row("000", 1000), "blank column"),
    (5, "1", "Ifric"), (5, "0 1", "Ifiltr"), (5, "0 0 10", "Xfreq"),
    (5, "0 0 0 3", "Iform"), (5, "0 0 0 0 1", "sens_ID"),
    (5, "0 0 0 0 0 1", "fct_IDF"), (5, "0 0 0 0 0 0 3", "AscaleF"),
    (5, "0 0 0 0 0 0 0 1", "fric_ID"),
])
def test_unsupported_contact_options(tmp_path: Path, card: int, value: str, name: str) -> None:
    rows = _qa_cards(0.2)
    rows[card] = value
    with pytest.raises(ValueError, match=name):
        _read(tmp_path, _interface(rows))


@pytest.mark.parametrize("cards", [
    "/INTER/TYPE24/1", "/INTER/TYPE25/1", "/INTER/TYPE2/1",
    "/SURF/PLANE/1", "/SURF/PART/ALL/1\nmissing members",
    "/SURF/SEG/1\ns\n1 11 12 99", "/SURF/SEG/1\ns\n1 11 12 12",
    "/SURF/GRSHEL/1\ns\n1", "/GRSHEL/SHEL/1\ng\n999",
    "/GRNOD/SURF/1\ng\n999", "/SURF/PART/1\ns\n-10",
    "/SURF/PART/1\ns\n10\n/SURF/SEG/1\ns\n1 11 12 13",
    _interface(["5 6"]) + "\n/INTER/TYPE7/2\nduplicate\n5 6",
    _interface(["5 8"]), _interface(["7 6"]), _interface(["0 6"]),
    _interface(["5 6", "", "", "1 .2 .1 .5 .4"]),
    _interface(["5 6", "", "", "1 -.2"]), _interface(["5 6", "", "", "-1"]),
    _interface(["5 6", "", "", "1 .2 -.1"]), _interface(["5 6", "", "", "", "0 0 -.5"]),
    _interface(["5 6", "", "", "", "", "0 0 0 1 0 0 0 0 1"]),
    _interface(_qa_cards(0.2) + ["1"]),
])
def test_invalid_interfaces_and_references(tmp_path: Path, cards: str) -> None:
    with pytest.raises(ValueError):
        _read(tmp_path, cards)
