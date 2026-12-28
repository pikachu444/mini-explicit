# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""TYPE7 shell self-contact selection, explicit defaults and unit invariance.

OpenCourant starter/source/interfaces/int07/hm_read_inter_type07.F and
starter/source/interfaces/interf1/definter.F define the explicit defaults.
engine/source/interfaces/intsort/inter7_candidate_pairs.F90 skips incident nodes.
"""

from pathlib import Path

import numpy as np
import pytest

from miniexp.model import extract_surface
from test_m9_parser import _MESH, _interface, _qa_cards, _read, _row

pytestmark = pytest.mark.host

_SAME_PART = "/GRNOD/PART/5\nsecondary\n10\n/SURF/PART/6\nmain\n10"
_TRI_MESH = _MESH.replace("/SHELL/10\n100 11 12 13 14", "/SH3N/10\n100 11 12 13\n101 11 13 14")


def test_admas_per_node_and_work_units(tmp_path: Path) -> None:
    cards = "/ADMAS/0/1\nrear\n0.4 5\n/GRNOD/NODE/5\nrear nodes\n11 13"
    point, = _read(tmp_path, cards, work="g mm ms").point_masses
    np.testing.assert_array_equal(point.node_indices, [0, 2])
    np.testing.assert_array_equal(point.masses, [400., 400.])


@pytest.mark.parametrize("cards, error", [
    ("/ADMAS/1/1\ntotal\n16 5", "Unsupported starter keyword"),
    ("/ADMAS/0/1/9\nrear\n.4 5", "Expected /ADMAS/0"),
    ("/ADMAS/0/1\nrear\n.4 5 1", "ADMAS"),
    ("/ADMAS/0/1\nrear\n.4 5\n.4 6", "Expected /ADMAS/0"),
    ("/ADMAS/0/1\nrear\n-1 5", "Positive mass"),
    ("/ADMAS/0/1\nrear\n1 0", "Positive mass"),
    ("/ADMAS/0/1\nrear\n1 5", "undefined node group"),
    ("/ADMAS/0/1\nrear\n1 5\n/ADMAS/0/1\nrear\n1 5", "Duplicate /ADMAS"),
])
def test_invalid_admas(tmp_path: Path, cards: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        _read(tmp_path, cards)


@pytest.mark.parametrize("mesh", [_MESH, _TRI_MESH], ids=["shell4", "tri3"])
@pytest.mark.parametrize("idel", [0, 2, 1000])
@pytest.mark.parametrize("irem_gap,irem_i2,default", [(0, 0, 0), (1, 3, 1000)])
def test_same_part_type7_defaults(
    tmp_path: Path, mesh: str, idel: int, irem_gap: int, irem_i2: int, default: int,
) -> None:
    rows = _qa_cards(.2)
    rows[0] = _row(5, 6, 0, 0, default, "", 0, idel)
    rows[2] = _row(0, 0, 0, 0, width=20) + _row(irem_gap, irem_i2)
    rows[4] = _row(0, "", "", default)
    c, = _read(tmp_path, _interface(rows, _SAME_PART), mesh=mesh).contacts
    assert c.self_contact and c.delete_segments_on_fail == (idel == 2)
    assert c.gap_min == 0 and c.initial_penetration == "allow"
    np.testing.assert_array_equal(c.slave_nodes, np.arange(4))


@pytest.mark.parametrize("main", [
    "/SURF/SEG/6\nquad\n1 11 12 13 14",
    "/SURF/GRSHEL/6\nquad\n8\n/GRSHEL/SHEL/8\nmain\n100",
])
def test_partial_overlap_preserves_all_secondary_nodes(tmp_path: Path, main: str) -> None:
    groups = f"/GRNOD/NODE/5\npartial\n11 21 24\n{main}"
    c, = _read(tmp_path, _interface(["5 6"], groups)).contacts
    assert c.self_contact
    np.testing.assert_array_equal(c.slave_nodes, [0, 4, 7])


@pytest.mark.parametrize("istf", [0, 1])
@pytest.mark.parametrize("work,time_factor", [("g mm ms", 1000), ("t mm s", 1)])
def test_self_contact_work_units(tmp_path: Path, istf: int, work: str, time_factor: int) -> None:
    cards = _interface([f"5 6 {istf}", "", "", "1.25 .2 .015 .001 .02"], _SAME_PART)
    si = _read(tmp_path, cards)
    scaled = _read(tmp_path, cards, work=work)
    c, d = si.contacts[0], scaled.contacts[0]
    assert c.self_contact and d.self_contact
    assert c.friction_coeff == d.friction_coeff == .2
    np.testing.assert_allclose([d.t_start, d.t_stop], np.array([c.t_start, c.t_stop]) * time_factor)
    a, b = extract_surface(si, c.surface, contact=c), extract_surface(scaled, d.surface, contact=d)
    np.testing.assert_array_equal(a.conn, b.conn)
    np.testing.assert_allclose(b.gap, 1000 * a.gap)
    # g/ms² and t/s² both equal 1000 kg/s². Automatic and absolute
    # stiffness therefore transform identically, independent of gap.
    np.testing.assert_allclose(b.stiffness, .001 * a.stiffness)


@pytest.mark.parametrize("card,row,field", [
    *((0, f"5 6 0 0 {igap}", "Igap") for igap in (1, 2, 3, -1)),
    *((0, f"5 6 0 0 0 0 0 {idel}", "Idel") for idel in (1, -1, -2, 3)),
    (0, "5 6 1000", "Istf"), (0, "5 6 0 0 0 1", "Iedge"),
    (1, "1", "Fscale_gap"), (1, "0 .1", "Gap_max"),
    (2, "0 0 0 0 2", "Irem_gap"), (2, "0 0 0 0 1 1", "Irem_i2"),
    (3, "1 0 -.5", "gap"), (4, "0 1", "Inacti"),
    (5, "0 0 0 3", "Iform"), (5, "1", "Ifric"),
])
def test_unsupported_self_contact_cards(tmp_path: Path, card: int, row: str, field: str) -> None:
    rows = _qa_cards(.2)
    rows[card] = row
    with pytest.raises(ValueError, match=field):
        _read(tmp_path, _interface(rows, _SAME_PART))


@pytest.mark.parametrize("rows,error", [
    ("1 11 12 13 14\n2 14 13 12 11", "Duplicate contact segment"),
    ("1 11 12 13 11", "distinct"),
])
def test_reject_ambiguous_explicit_self_facets(tmp_path: Path, rows: str, error: str) -> None:
    groups = f"/GRNOD/PART/5\nsecondary\n10\n/SURF/SEG/6\nmain\n{rows}"
    with pytest.raises(ValueError, match=error):
        _read(tmp_path, _interface(["5 6"], groups))


def test_reject_same_part_tetrahedron(tmp_path: Path) -> None:
    mesh = """/MAT/LAW1/1
elastic
7800
2e11 .3
/PROP/TYPE14/1
solid
24 2
1.5 .06
/PART/10
tetrahedron
1 1
/NODE
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
/TETRA4/10
1 1 2 3 4"""
    with pytest.raises(ValueError, match="Self-contact requires tri3 or shell4"):
        _read(tmp_path, _interface(["5 6"], _SAME_PART), mesh=mesh)
