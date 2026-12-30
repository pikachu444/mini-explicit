# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shell-line membership, independent edge cards and unsupported symmetric edge modes.

OpenCourant hm_cfg_files/config/CFG/radioss2024/INTER/inter_type11.cfg:396-413,
starter/source/interfaces/int11/hm_read_inter_type11.F:297-414 and
starter/source/interfaces/interf1/definter.F:157-181,300-302,331-338.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from miniexp.model import ContactSurfaceSpec, EdgeContact, PenaltyContact, resolve_edges
from test_m9_parser import _MESH, _read, _row

pytestmark = pytest.mark.host

_SURFACES = """/SURF/PART/EXT/6
main
10
/SURF/PART/7
secondary
20"""
_LINES = """/LINE/EDGE/7
main line
6
/LINE/EDGE/6
secondary line
7
""" + _SURFACES


def _cards(*rows: str, groups: str = _LINES) -> str:
    return "\n".join(["/INTER/TYPE11/42", "crossed edges", *rows, groups])


@pytest.mark.parametrize("ids", ["6", "6 0", "6 6", "6 0 5 0 1000 1 1000"])
def test_self_line_and_defaults(tmp_path: Path, ids: str) -> None:
    c, = _read(tmp_path, _cards(ids)).contacts
    assert isinstance(c, EdgeContact) and c.self_contact and c.secondary_surface is None
    assert c.interface_id == 42 and not c.symmetric and not c.delete_segments_on_fail
    np.testing.assert_array_equal(c.surface.part_ids, [20])
    assert c.stiffness_mode == 5 and c.stiffness is None and c.stiffness_scale == 1
    assert c.gap_min == c.dt_min == c.stiffness_min == c.t_start == 0
    assert c.stiffness_max == c.t_stop == math.inf
    assert (c.friction_form, c.friction_coeff, c.vis_n, c.vis_t) == ("viscous", 0, .05, 0)


@pytest.mark.parametrize("mode", [1, 5])
@pytest.mark.parametrize("form", [1, 2])
@pytest.mark.parametrize("work,length,time,stiffness", [
    ("kg m s", 1, 1, 1), ("Mg mm s", 1000, 1, 1.e-3), ("t mm s", 1000, 1, 1.e-3),
    ("kg mm ms", 1000, 1000, 1.e-6), ("g mm ms", 1000, 1000, 1.e-3),
])
def test_fixed_fields_and_dimensions(
    tmp_path: Path, mode: int, form: int, work: str, length: int, time: int, stiffness: float,
) -> None:
    lower, upper = (0, 0) if mode == 1 else (100, 500)
    cards = _cards(
        _row(6, 7, mode, 0, 0, "", 1, 2),
        _row(lower, upper, .4, .0001, width=20) + _row(form, 0),
        _row(250, .3, .02, .1, .2, width=20),
        _row("000", "", "", 1000) + _row(.125, .25, .2, width=20),
        _row(*([""] * 9), 0),
    )
    si, = _read(tmp_path, cards).contacts
    identity, = _read(tmp_path, cards, source=work, work=work).contacts
    c, = _read(tmp_path, cards, work=work).contacts
    assert not c.self_contact and c.delete_segments_on_fail
    np.testing.assert_array_equal(c.secondary_surface.part_ids, [20])
    np.testing.assert_array_equal(c.surface.part_ids, [10])
    for field, factor in (
        ("stiffness_min", stiffness), ("stiffness_max", stiffness), ("dt_min", time),
        ("gap_min", length), ("t_start", time), ("t_stop", time),
    ):
        assert getattr(identity, field) == getattr(si, field)
        assert getattr(c, field) == pytest.approx(factor * getattr(si, field))
    assert (si.gap_min, si.dt_min, si.t_start, si.t_stop) == (.02, .0001, .1, .2)
    assert (si.stiffness_min, si.stiffness_max) == (lower, upper or math.inf)
    assert c.stiffness_mode == mode and c.stiffness_scale == (1 if mode == 1 else 250)
    assert c.stiffness == (pytest.approx(stiffness * 250) if mode == 1 else None)
    assert c.friction_form == ("incremental" if form == 2 else "viscous")
    assert (c.friction_coeff, c.vis_n, c.vis_t) == (.3, .125, .25)


def test_constant_stiffness_defaults_and_limits(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="Istf=1 resets"):
        c, = _read(tmp_path, _cards("6 7 1", "100 500"), work="g mm ms").contacts
    assert c.stiffness == pytest.approx(.001)
    assert (c.stiffness_min, c.stiffness_max) == (0, math.inf)


def test_line_contact_unit_roundtrip(tmp_path: Path) -> None:
    """Re-encode the parsed working values in free format and convert back to SI."""
    cards = _cards("6 7 1 0 0 0 2", "0 0 0 .0001 2", "250 .3 .02 .1 .2")
    si = _read(tmp_path, cards)
    converted, = _read(tmp_path, cards, work="g mm ms").contacts
    back = _read(tmp_path, _cards(
        f"6 7 {converted.stiffness_mode} 0 0 0 2", f"0 0 0 {converted.dt_min} 2",
        f"{converted.stiffness} {converted.friction_coeff} {converted.gap_min} "
        f"{converted.t_start} {converted.t_stop}",
    ), source="g mm ms")
    original, restored = si.contacts[0], back.contacts[0]
    for field in ("dt_min", "stiffness", "gap_min", "t_start", "t_stop", "friction_coeff"):
        assert getattr(restored, field) == pytest.approx(getattr(original, field))
    before, after = resolve_edges(si, original), resolve_edges(back, restored)
    np.testing.assert_array_equal(before.conn, after.conn)
    np.testing.assert_array_equal(before.side, after.side)
    np.testing.assert_allclose(before.gap, after.gap)
    np.testing.assert_allclose(before.stiffness, after.stiffness)


@pytest.mark.parametrize("form", [0, 1, 2])
def test_free_cards_with_shell_groups(tmp_path: Path, form: int) -> None:
    groups = _LINES.replace("/SURF/PART/7\nsecondary\n20",
                            "/SURF/GRSHEL/7\nsecondary\n3\n/GRSHEL/SHEL/3\nmembers\n200")
    c, = _read(tmp_path, _cards("6 7 0 0 0 0 2", f"0 0 0 0 {form}", ".2 .3 .05",
                                "0 0 .125", "0", groups=groups)).contacts
    np.testing.assert_array_equal(c.secondary_surface.shell_ids, [200])
    assert c.delete_segments_on_fail and c.stiffness_scale == .2 and c.gap_min == .05
    assert c.vis_n == .125 and c.vis_t == (0 if form == 2 else 1)


def test_multiple_line_members_and_interface_order(tmp_path: Path) -> None:
    groups = "/LINE/EDGE/6\ncombined\n" + _row(6, 7) + "\n" + _SURFACES
    body = "/INTER/TYPE25/9\nsurface\n7 6\n" + _cards("6", groups=groups)
    model = _read(tmp_path, body)
    assert model.contact_interface_ids() == (9, 42)
    np.testing.assert_array_equal(model.contacts[1].surface.part_ids, [10, 20])


@pytest.mark.parametrize("card,row,field", [
    (0, "0 7", "line_IDs"), (0, "6 -1", "line_IDm"), (0, "6 7 0 1", "Ithe"),
    *((0, f"6 7 {mode}", "Istf") for mode in (-1, 2, 3, 4, 6, 1000)),
    *((0, f"6 7 0 0 {gap}", "Igap") for gap in (-1, 1, 2, 3, 4)),
    *((0, f"6 7 0 0 0 {value}", "Irem_gap") for value in (-1, 2, 3, 1000)),
    *((0, f"6 7 0 0 0 0 {value}", "Idel") for value in (-2, -1, 1, 3, 4)),
    (0, _row(6, 7, "", "", "", 1), "blank column"),
    (1, "0 0 .3", "Percent_mesh_size"), (1, "0 0 0 0 3", "Iform"),
    (1, "0 0 0 0 0 12", "sens_ID"), (3, "0 5", "Inacti"), (3, "1", "IBC"),
    (3, "       0 1", "IBC"), (3, "0 0 0 0 .5", "Bumult"),
    (4, "1", "fric_ID"), (4, _row(*([""] * 9), 13), "fric_ID"),
    (1, "2 1", "stiffness limits"), (1, "-1", "Negative"), (1, "0 0 0 -1", "Negative"),
    (2, "-1", "Negative"), (2, "1 -.3", "Negative"), (2, "1 0 -.1", "GAPmin"),
    (2, "1 0 0 .5 .5", "time window"), (2, "1 0 NaN", "Non-finite"),
    (3, "0 0 -.1", "Negative"), (3, "0 0 0 -.1", "Negative"),
])
def test_type11_rejections(tmp_path: Path, card: int, row: str, field: str) -> None:
    rows = ["6 7", "", "", "", ""]
    rows[card] = row
    with pytest.raises(ValueError, match=field):
        _read(tmp_path, _cards(*rows))


@pytest.mark.parametrize("cards", [
    "/INTER/TYPE19/42\ncombined\n6 7", "/LINE/SEG/6\nexplicit\n1 11 12",
    "/LINE/EDGE/6\nempty", "/LINE/EDGE/6\nnegative\n-7", "/LINE/EDGE/6\nunknown\n7",
    _cards("6 7", groups=_LINES.replace("main line\n6", "main line\n0 6")),
    _cards("6 7", groups=_LINES.replace("main line\n6", "main line\n" + _row(6, 0))),
    _cards("6 9"), _cards("9 7"), _cards("6 7", "", "", "", "", "1"),
    _cards("6 7") + "\n/INTER/TYPE25/42\nduplicate\n7 6",
    _cards("6 7") + "\n/LINE/EDGE/6\nduplicate\n7",
    _cards("6 7", groups=_LINES.replace("PART/EXT", "PART/ALL")),
    _cards("6 7 1", groups=_LINES.replace("PART/7\nsecondary\n20", "SEG/7\ns\n1 21 22 23")),
    _cards("6 7", groups=_LINES.replace("PART/7\nsecondary\n20", "SEG/7\ns\n1 21 23 22 24")),
    _cards("6 7", groups=_LINES.replace("main line\n6", "main line\n999")),
])
def test_line_and_interface_errors(tmp_path: Path, cards: str) -> None:
    with pytest.raises(ValueError):
        _read(tmp_path, cards)


def test_explicit_attached_perimeter(tmp_path: Path) -> None:
    groups = _LINES.replace(
        "PART/7\nsecondary\n20", "SEG/7\nreversed shell\n1 21 24 23 22",
    )
    cards = _cards("6 7", groups=groups)
    model = _read(tmp_path, cards)
    edges = resolve_edges(model, model.contacts[0])
    assert len(edges.conn) == 8 and edges.active.all()
    np.testing.assert_array_equal(edges.conn[4:], [[4, 5], [4, 7], [5, 6], [6, 7]])
    with pytest.raises(ValueError, match="shell parents"):
        _read(tmp_path, cards.replace("21 24 23 22", "21 24 23"))


_WITH_TRUSS = _MESH + "\n/PROP/TYPE2/3\ntruss\n.1\n/PART/30\nbar\n3 1\n/TRUSS/30\n300 11 12"


@pytest.mark.parametrize("idel", [0, 2])
def test_unselected_truss_on_contact_edge(tmp_path: Path, idel: int) -> None:
    cards = _cards(f"6 7 0 0 0 0 {idel}")
    with pytest.raises(ValueError, match="1D element"):
        _read(tmp_path, cards, mesh=_WITH_TRUSS)
    _read(tmp_path, cards, mesh=_WITH_TRUSS.replace("300 11 12", "300 11 13"))


@pytest.mark.parametrize("referenced", [False, True])
def test_mixed_shell_truss_fails_before_line_extraction(tmp_path: Path, referenced: bool) -> None:
    groups = _LINES.replace("main\n10", "main\n10 30")
    with pytest.raises(ValueError, match="shell parts"):
        _read(tmp_path, _cards("6 7", groups=groups) if referenced else groups, mesh=_WITH_TRUSS)


@pytest.mark.parametrize("source,work,limits,field", [
    ("kg m ms", "kg m s", "0 0 0 1e-322", "dt_min"),
    ("kg m ms", "kg m s", "1e306", "stiffness_min"),
    ("kg m s", "kg m ms", "0 1e-322", "stiffness_max"),
])
def test_non_representable_converted_limits(
    tmp_path: Path, source: str, work: str, limits: str, field: str,
) -> None:
    with pytest.raises(ValueError, match=rf"/INTER/TYPE11/42.*{field}.*unit conversion"):
        _read(tmp_path, _cards("6 7", limits), source=source, work=work)


@pytest.mark.parametrize("mesh,reason", [
    (_MESH.replace("12 1 0 0", "12 0 0 0"), "zero-length edge"),
    (_MESH.replace("/SHELL/10", "31 1 -1 0\n32 0 -1 0\n33 1 0 1\n34 0 0 1\n/SHELL/10")
          .replace("100 11 12 13 14", "100 11 12 13 14\n101 12 11 32 31\n102 11 12 33 34"),
     "Non-manifold shell edge"),
])
def test_invalid_initial_edge_geometry(tmp_path: Path, mesh: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _read(tmp_path, _cards("6 7"), mesh=mesh)


def test_penalty_contact_rejects_active_edges() -> None:
    with pytest.raises(ValueError, match="edge_contact"):
        PenaltyContact(surface=ContactSurfaceSpec(part_ids=[10]), symmetric=True,
                       formulation="interpolated_gap_linear", penalty_law="linear",
                       self_contact=True, edge_contact=True)


@pytest.mark.parametrize("flag", [0, 1000])
@pytest.mark.parametrize("secondary", [0, 7])
def test_inactive_symmetric_edge_flags(tmp_path: Path, flag: int, secondary: int) -> None:
    ids = _row(6, secondary, "", "", "", "", "", 2, flag)
    c, = _read(tmp_path, f"/INTER/TYPE25/9\nfree\n{ids}\n{_SURFACES}").contacts
    assert c.symmetric and c.self_contact == (secondary == 0)
    assert c.delete_segments_on_fail and not c.edge_contact


@pytest.mark.parametrize("body", [
    *(f"TYPE25/1\nedge\n7 6 0 0 0 0 0 {flag}" for flag in (-1, 1, 2, 5, 11, 13, 22, 23)),
    "TYPE25/1\nedge\n0 6 0 0 0 0 0 1\n5\n/GRNOD/PART/5\ngroup\n20",
    "TYPE24/1\nedge\n7 6\n0 1",
])
def test_unsupported_edge_modes(tmp_path: Path, body: str) -> None:
    with pytest.raises(ValueError, match="Iedge"):
        _read(tmp_path, f"/INTER/{body}\n{_SURFACES}")
