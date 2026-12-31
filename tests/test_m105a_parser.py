# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""End-to-end symmetric contact cards and dimensional invariants.

OpenCourant hm_cfg_files/config/CFG/radioss2023/INTER/inter_type24.cfg:597–620,
hm_cfg_files/config/CFG/radioss2026/INTER/inter_type25.cfg:627–649 and
starter/source/interfaces/interf1/definter.F:233–311,331–338.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from miniexp.model import extract_surface
from test_m9_parser import _read, _row

pytestmark = pytest.mark.host

_SURFACES = """/SURF/PART/EXT/6
main
10
/SURF/SEG/7
secondary
1 21 22 23 24"""


def _cards(number: int, rows: list[str], groups: str = _SURFACES) -> str:
    return "\n".join([f"/INTER/TYPE{number}/2", "linear", *rows, groups])


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("selection", ["single", "same_id", "double", "group"])
def test_default_selection(tmp_path: Path, number: int, selection: str) -> None:
    groups = _SURFACES + "\n/GRNOD/SURF/5\nsecondary nodes\n7"
    ids = {"single": ["6"], "same_id": ["6 6"], "double": ["7 6"], "group": ["0 6", "5"]}
    cards = _cards(number, ids[selection], groups)
    if selection == "same_id":
        with pytest.warns(UserWarning, match="identical surface IDs"):
            c, = _read(tmp_path, cards).contacts
    else:
        c, = _read(tmp_path, cards).contacts
    assert c.formulation == ("offset_surface_linear" if number == 24 else "interpolated_gap_linear")
    assert c.requires_vertex_normals == (number == 24)
    assert c.symmetric and c.interface_id == 2
    assert c.self_contact == (selection in ("single", "same_id"))
    assert c.penalty_law == "linear" and c.stiffness_mode == 0
    assert c.stiffness is None and c.stiffness_scale == c.gap_scale == 1
    assert c.vis_n == .05 and c.friction_coeff == c.stiffness_min == c.t_start == 0
    assert c.gap_max_main == c.gap_max_secondary == c.stiffness_max == c.t_stop == math.inf
    assert not c.delete_segments_on_fail
    np.testing.assert_array_equal(c.surface.part_ids, [10])
    np.testing.assert_array_equal(c.slave_nodes, np.arange(4) + (0 if c.self_contact else 4))
    if selection == "double":
        np.testing.assert_array_equal(c.secondary_surface.segments, [[4, 5, 6, 7]])
    else:
        assert c.secondary_surface is None


@pytest.mark.parametrize("number,rows", [
    (24, ["7 6 0 1 1000 0", "0 1000 135 .01 .005", "0 0 1000 1000", ".25 .2 .005 .08",
          "0 1000 0 0", "0 0 1 0 0 0"]),
    (25, ["7 6 0 0 1 1 0 1000 0", "0 1 .4 .01 .005", "0 0 1000 1", ".25 .2 0 .005 .08",
          "0 1 0 0 1000 0", "0 0 1 0 0 0"]),
])
def test_explicit_defaults_in_free_format(tmp_path: Path, number: int, rows: list[str]) -> None:
    c, = _read(tmp_path, _cards(number, rows)).contacts
    assert c.vis_n == .05 and not c.delete_segments_on_fail
    assert (c.gap_max_secondary, c.gap_max_main, c.gap_scale) == (.01, .005, 1)
    assert (c.stiffness_scale, c.friction_coeff, c.t_start, c.t_stop) == (.25, .2, .005, .08)


def _full_rows(number: int, mode: int, delete: int) -> list[str]:
    # All six 100-column cards, including reserved fields and explicit defaults.
    limits = _row(0, 0, width=20) if number == 24 and mode < 2 else _row(125, 250, width=20)
    factor = -.25 if mode == 1 else .25
    times = _row(.005, .08, width=20)
    friction = _row(0, 0, "", 1, "", 0, "", 0, "", 0)
    if number == 24:
        return [
            _row(7, 6, mode, "", "", 1, "", delete, "", 0),
            _row(0, "", "", 1000) + _row(135, .004, .003, width=20),
            limits + _row(1000, 1000) + _row(0, 0, width=20),
            _row(factor, .2, "", width=20) + times,
            _row("000", "", "", 1000) + _row(.08, "", 0, width=20),
            friction,
        ]
    return [
        _row(7, 6, mode, 0, 1, 1, "", delete, 1000, 0),
        _row(0, "") + _row(.8, .4, .004, .003, width=20),
        limits + _row(1000, 1) + _row(135, 0, width=20),
        _row(factor, .2, 0, width=20) + times,
        _row("000", "", 1, 1000) + _row(.08, width=20) + _row(1000, "", "", 0),
        friction,
    ]


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("delete", [0, 2, 1000])
@pytest.mark.parametrize("mode", range(6))
def test_fixed_fields(tmp_path: Path, number: int, mode: int, delete: int) -> None:
    rows = _full_rows(number, mode, delete)
    c, = _read(tmp_path, _cards(number, rows)).contacts
    assert (c.stiffness_mode, c.stiffness_scale, c.vis_n, c.friction_coeff) == (mode, .25, .08, .2)
    assert (c.gap_max_secondary, c.gap_max_main) == (.004, .003)
    assert c.gap_scale == (1 if number == 24 else .8)
    limits = (0, math.inf) if number == 24 and mode < 2 else (125, 250)
    assert (c.stiffness_min, c.stiffness_max) == limits
    assert (c.t_start, c.t_stop) == (.005, .08)
    assert c.delete_segments_on_fail == (delete == 2)


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("mode", [1, 5])
@pytest.mark.parametrize("work,length,time,stiffness", [
    ("kg m s", 1, 1, 1), ("kg mm ms", 1000, 1000, 1.e-6),
    ("Mg mm s", 1000, 1, 1.e-3), ("g mm ms", 1000, 1000, 1.e-3),
])
def test_symmetric_contact_dimensions(
    tmp_path: Path, number: int, mode: int, work: str, length: int, time: int, stiffness: float,
) -> None:
    cards = _cards(number, _full_rows(number, mode, 0))
    si = _read(tmp_path, cards)
    scaled = _read(tmp_path, cards, work=work)
    a, b = si.contacts[0], scaled.contacts[0]
    assert a.stiffness_scale == b.stiffness_scale and a.gap_scale == b.gap_scale
    assert a.friction_coeff == b.friction_coeff and a.vis_n == b.vis_n
    for attr, factor in (
        ("gap_max_secondary", length), ("gap_max_main", length), ("t_start", time), ("t_stop", time),
        ("stiffness_min", stiffness), ("stiffness_max", stiffness),
    ):
        assert getattr(b, attr) == pytest.approx(factor * getattr(a, attr))
    for field in ("surface", "secondary_surface"):
        ref = extract_surface(si, getattr(a, field), contact=a)
        other = extract_surface(scaled, getattr(b, field), contact=b)
        np.testing.assert_allclose(other.half_thickness, length * ref.half_thickness)
        np.testing.assert_allclose(other.stiffness, stiffness * ref.stiffness)


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("rows", [
    ["0 0"], ["0 0", "5"], ["0 6"], ["7 6", "5"], ["7 0", "5"], ["7 -6"],
    ["7 9"], ["9 6"], ["0 6", "9"], ["7 6", "-1"], ["7 6", "", "100 10"],
    ["7 6 1"], ["7 6 1", "", "", ".1"],
    ["7 6", "", "", "-1"], ["7 6", "", "", "1 -.2"], ["7 6", "", "", "", "", "", "1"],
    ["7 6", "", "", "", "", _row(0, 0, "", 0, 7)],
    ["7 6", "", "", "", "", "0 0 0 0 0 0 1"],
    *([f"7 6 {mode}"] for mode in (-1, 6, 7, 8, 9, 10, 15, 1000)),
])
def test_invalid_cards(tmp_path: Path, number: int, rows: list[str]) -> None:
    with pytest.raises(ValueError):
        _read(tmp_path, _cards(number, rows))


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("card,row,field", [
    (0, _row(7, 6, 0, "", "", 2), "Irem_i2"),
    (0, _row(7, 6, 0, "", "", 3), "Irem_i2"),
    (0, _row(7, 6, 0, "", "", "", "", -1), "Idel"),
    (0, _row(7, 6, 0, "", "", "", "", 1), "Idel"),
    (0, _row(7, 6, 0, "", "", "", "", 0, "", 1), "IPSTIF"),
    (2, "0 0 1", "Igap0"), (2, "0 0 0 0 0 1", "STFAC_MDT"),
    (4, _row("100"), "IBC"), (4, _row(0, "", "", 5), "Inacti"),
    (5, "1", "Ifric"), (5, "0 1", "Ifiltr"), (5, "0 0 2", "Xfreq"),
    (5, "0 0 0 2", "sens_ID"), (5, "0 0 0 0 1", "DTSTIF"), (5, "0 0 0 0 0 1", "fric_ID"),
])
def test_common_rejections(tmp_path: Path, number: int, card: int, row: str, field: str) -> None:
    rows = ["7 6"] + [""] * 5
    rows[card] = row
    with pytest.raises(ValueError, match=field):
        _read(tmp_path, _cards(number, rows))


@pytest.mark.parametrize("number,card,row,field", [
    (24, 0, _row(7, 6, 0, 1), "blank column"),
    (24, 1, "0 1", "Iedge"), (24, 2, "0 0 0 1", "Ipen0"),
    (24, 2, "0 0 0 0 1", "Ipen_max"), (24, 4, "0 0 .1 1", "Tpressfit"),
    (25, 0, "7 6 0 1", "Ithe"), (25, 0, "7 6 0 0 0 0 0 2", "Iedge"),
    (25, 0, "7 6 0 0 0 0 0 11", "Iedge"),
    *((25, 0, f"7 6 0 0 {gap}", "Igap") for gap in (-1, 2, 3, 5, 1000)),
    (25, 1, "0 1 .3", "mesh_size"), (25, 2, "0 0 0 2", "Ishape"),
    (25, 3, "1 .1 2", "Tpressfit"), (25, 4, "0 -1", "IVIS2"),
    (25, 4, "0 5", "IVIS2"), (25, 4, "0 0 0 0 1", "Ithick"),
    (25, 4, "0 0 0 0 0 1", "Pmax"),
])
def test_layout_specific_rejections(tmp_path: Path, number: int, card: int, row: str, field: str) -> None:
    rows = ["7 6"] + [""] * 5
    rows[card] = row
    with pytest.raises(ValueError, match=field):
        _read(tmp_path, _cards(number, rows))


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("limits,field", [("125 0", "Stmin"), ("0 250", "Stmax")])
def test_type24_automatic_stiffness_bounds(tmp_path: Path, mode: int, limits: str, field: str) -> None:
    rows = [f"7 6 {mode}", "", limits, "-1" if mode else "1"]
    with pytest.raises(ValueError, match=field):
        _read(tmp_path, _cards(24, rows))
    contact, = _read(tmp_path, _cards(25, rows)).contacts
    assert (contact.stiffness_min, contact.stiffness_max) == (
        (125, math.inf) if field == "Stmin" else (0, 250)
    )


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("flags", ["0 1", "1 0", " 1 ", "  1", "010", "002"])
@pytest.mark.parametrize("width", [10, 100])
def test_fixed_ibc_switches(tmp_path: Path, number: int, flags: str, width: int) -> None:
    rows = ["7 6", "", "", "", (" " * 7 + flags).ljust(width)]
    with pytest.raises(ValueError, match="IBC"):
        _read(tmp_path, _cards(number, rows))


_INDENTS = (0, 1, 7, 8, 9, 10, 11, 20, 28, 38)


@pytest.mark.parametrize("number,row,field", [
    (24, "0 5", "Inacti"), (24, "1 0", "IBC"),
    (25, "0 5", "IVIS2"), (25, "0 0 5", "Inacti"), (25, "1 0", "IBC"),
])
@pytest.mark.parametrize("indent", _INDENTS)
def test_indentation_cannot_shift_unsupported_switches(
    tmp_path: Path, number: int, row: str, field: str, indent: int,
) -> None:
    with pytest.raises(ValueError, match=field):
        _read(tmp_path, _cards(number, ["7 6", "", "", "", " " * indent + row]))


@pytest.mark.parametrize("number,row", [(24, "0 0 .125"), (25, "0 0 0 .125")])
@pytest.mark.parametrize("indent", _INDENTS)
def test_indented_free_damping(tmp_path: Path, number: int, row: str, indent: int) -> None:
    rows = ["7 6", "", "", "", " " * indent + row]
    contact, = _read(tmp_path, _cards(number, rows)).contacts
    assert contact.vis_n == .125


@pytest.mark.parametrize("number", [24, 25])
def test_sparse_positional_damping(tmp_path: Path, number: int) -> None:
    # A lone decimal cannot stand for a free-format IBC integer.
    rows = ["7 6", "", "", "", " " * 40 + _row(.125, width=20)]
    contact, = _read(tmp_path, _cards(number, rows)).contacts
    assert contact.vis_n == .125


@pytest.mark.parametrize("number,indent,row", [
    (24, 38, "0 5"), (25, 28, "1 0"), (24, 38, "0 1"), (25, 38, "0 1"),
])
def test_blank_ibc_column_cannot_hide_conflicts(
    tmp_path: Path, number: int, indent: int, row: str,
) -> None:
    with pytest.raises(ValueError, match="Ambiguous fixed/free IBC"):
        _read(tmp_path, _cards(number, ["7 6", "", "", "", " " * indent + row]))


def test_ibc_fixed_free_agreement(tmp_path: Path) -> None:
    # A blank Y switch is valid when both interpretations give all defaults.
    rows = ["7 6", "", "", "", "       0 0"]
    contact, = _read(tmp_path, _cards(25, rows)).contacts
    assert contact.vis_n == .05
    # A positional IVIS2=1 would instead decode as Inacti=1 in free format.
    rows[4] += _row("", 1)
    with pytest.raises(ValueError, match="Ambiguous fixed/free IBC"):
        _read(tmp_path, _cards(25, rows))


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("card,row", [
    (1, _row(0, "", "", 0, "", 0) + _row("nan", width=20)),
    (2, "0 inf"), (3, "-inf"), (3, "NaN"), (3, "-1e400"), (3, "-1 NaN"),
    (4, _row("000", "", "", 0) + _row("inf", width=20)), (5, "0 0 nan"),
])
def test_nonfinite_contact_fields(tmp_path: Path, number: int, card: int, row: str) -> None:
    rows = ["7 6 1", "", "", "-1", "", ""]
    rows[card] = row
    with pytest.raises(ValueError, match="Non-finite"):
        _read(tmp_path, _cards(number, rows))


def test_zero_series_stiffness() -> None:
    import warp as wp

    from miniexp.contact._symmetric_kernels import _pair_stiffness

    # Probe the Warp function on the host. A zero lower bound would conceal
    # a NaN in the harmonic combination on implementations using fmax.
    d = wp.float64
    for a, b in ((0., 0.), (0., 1.), (1., 0.)):
        assert float(_pair_stiffness(d(a), d(b), 5, d(-1.), d(1.), d(0.))) == 0.


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("rows,group", [
    (["0 6", "5"], "/GRNOD/NODE/5\noverlap\n11 21"),
    (["8 6"], "/SURF/PART/EXT/8\noverlap\n10 20"),
    (["8 6"], "/SURF/PART/ALL/8\ninterior\n20"),
    (["7 6"], "/INTER/TYPE7/2\nduplicate\n5 6"),
    (["7 6"], "/SURF/SEG/8\nduplicate\n1 11 12 13 14\n2 14 13 12 11"),
])
def test_invalid_selections(tmp_path: Path, number: int, rows: list[str], group: str) -> None:
    with pytest.raises(ValueError):
        _read(tmp_path, _cards(number, rows, _SURFACES + "\n" + group))


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("elem", ["TETRA4", "BRICK"])
def test_solid_exterior_and_node_group(tmp_path: Path, number: int, elem: str) -> None:
    nodes = [(x, y, z) for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    if elem == "TETRA4":
        nodes = [nodes[i] for i in (0, 1, 3, 4)]
    n = len(nodes)
    mesh = ["/MAT/LAW1/1", "elastic", "8", "8e4 .25",
            "/PROP/TYPE14/1", "solid", "24 2", "1.5 .06", "/NODE"]
    for layer in range(2):
        mesh.extend(f"{layer*n+i} {x} {y} {z+2*layer}" for i, (x, y, z) in enumerate(nodes, 1))
    for part in (1, 2):
        indices = " ".join(str((part-1)*n+i) for i in range(1, n+1))
        mesh.extend([f"/PART/{part}", "block", "1 1", f"/{elem}/{part}", f"{part} {indices}"])
    groups = "/SURF/PART/EXT/6\nlower\n1\n/SURF/PART/EXT/7\nupper\n2\n/GRNOD/PART/5\nupper nodes\n2"
    for rows in (["7 6"], ["0 6", "5"], ["6"]):
        model = _read(tmp_path, _cards(number, rows, groups), mesh="\n".join(mesh))
        c, = model.contacts
        np.testing.assert_array_equal(c.slave_nodes, np.arange(n) + (0 if c.self_contact else n))
        surface = extract_surface(model, c.surface, contact=c)
        assert len(surface.conn) == (6 if n == 8 else 4)
        np.testing.assert_array_equal(surface.gap, 0.)
    with pytest.raises(ValueError, match="deletion"):
        _read(tmp_path, _cards(number, _full_rows(number, 2, 2), groups), mesh="\n".join(mesh))


@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("card,row,source,work,field", [
    (1, _row(0, "", "", 0, "", 0) + _row("1e-322", width=20), "kg mm s", "kg m s", "gap_max_secondary"),
    (2, "1e-322", "kg m s", "kg m ms", "stiffness_min"),
    (2, "0 1e306", "kg m ms", "kg m s", "stiffness_max"),
])
def test_unit_range(
    tmp_path: Path, number: int, card: int, row: str, source: str, work: str, field: str,
) -> None:
    rows = ["7 6 2", "", ""]
    rows[card] = row
    with pytest.raises(ValueError, match=rf"/INTER/TYPE{number}/2.*{field}.*unit conversion"):
        _read(tmp_path, _cards(number, rows), work, source)
