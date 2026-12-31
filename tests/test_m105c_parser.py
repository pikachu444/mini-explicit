# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""TYPE25 shell boundary selection and dimensional checks through the public reader.

OpenCourant starter/source/interfaces/int25/hm_read_inter_type25.F:397–415,523–553
and starter/source/interfaces/inter3d1/i25neigh.F:805–921.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from miniexp.model import ContactSurfaceSpec, PenaltyContact, extract_surface
from test_m9_parser import _MESH, _read, _row
from test_m105a_parser import _cards, _full_rows

pytestmark = pytest.mark.host


@pytest.mark.parametrize("flag", [0, 1, 1000])
@pytest.mark.parametrize("delete", [0, 2, 1000])
@pytest.mark.parametrize("secondary", [0, 7])
def test_edge_selection(tmp_path: Path, flag: int, delete: int, secondary: int) -> None:
    rows = [f"6 {secondary} 0 0 0 0 {delete} {flag}"]
    c, = _read(tmp_path, _cards(25, rows)).contacts
    assert c.edge_mode == (1 if flag == 1 else 0)
    assert c.symmetric and c.self_contact == (secondary == 0)
    assert c.delete_segments_on_fail == (delete == 2)
    assert not c.edge_contact  # No independent line interface.


def test_same_surface_id(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="identical surface IDs"):
        c, = _read(tmp_path, _cards(25, ["6 6 0 0 0 0 2 1"])).contacts
    assert c.self_contact and c.secondary_surface is None and c.edge_mode == 1


@pytest.mark.parametrize("source,work,length,time,stiffness", [
    ("kg m s", "kg m s", 1, 1, 1),
    ("Mg mm s", "Mg mm s", 1, 1, 1),
    ("kg m s", "kg mm ms", 1000, 1000, 1.e-6),
    ("kg m s", "Mg mm s", 1000, 1, 1.e-3),
    ("g mm ms", "kg m s", .001, .001, 1000),
])
def test_active_edge_dimensions(
    tmp_path: Path, source: str, work: str, length: float, time: float, stiffness: float,
) -> None:
    rows = _full_rows(25, 5, 2)
    rows[0] = _row(7, 6, 5, 0, 1, 1, "", 2, 1, 0)
    model = _read(tmp_path, _cards(25, rows), work, source)
    c, = model.contacts
    assert c.edge_mode == 1 and c.delete_segments_on_fail
    assert (c.gap_scale, c.stiffness_scale, c.vis_n, c.friction_coeff) == (.8, .25, .08, .2)
    np.testing.assert_allclose([c.t_start, c.t_stop], np.array([.005, .08]) * time)
    np.testing.assert_allclose([c.stiffness_min, c.stiffness_max], np.array([125, 250]) * stiffness)
    np.testing.assert_allclose([c.gap_max_secondary, c.gap_max_main], np.array([.004, .003]) * length)
    for surface in (c.surface, c.secondary_surface):
        data = extract_surface(model, surface, contact=c)
        np.testing.assert_allclose(data.half_thickness, .005 * length)
        np.testing.assert_allclose(data.stiffness, .25 * 2.e11 * .01 * stiffness)


@pytest.mark.parametrize("number,rows,reason", [
    *((25, [f"7 6 0 0 0 0 0 {i}"], "Iedge") for i in (-1, 2, 11, 13, 22, 1001)),
    (24, ["7 6", "0 1"], "Iedge"),
    (19, ["7 6"], "TYPE19"),
    (25, ["7 6 0 0 0 0 0 1", "", "0 0 0 0 90"], "Edge_angle"),
    (25, ["0 6 0 0 0 0 0 1", "5"], "Iedge=1 with grnd_IDs"),
])
def test_unsupported_edge_cards(tmp_path: Path, number: int, rows: list[str], reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        _read(tmp_path, _cards(number, rows))


@pytest.mark.parametrize("bad", [-1, 2, 1000, True, 1., "1", None])
def test_normalized_edge_mode(bad: object) -> None:
    c = PenaltyContact(surface=ContactSurfaceSpec(), symmetric=True, penalty_law="linear",
                       formulation="interpolated_gap_linear", self_contact=True, edge_mode=1)
    with pytest.raises(ValueError, match="edge_mode"):
        replace(c, edge_mode=bad)


def test_edge_mode_requires_symmetric_surface_contact() -> None:
    surface = ContactSurfaceSpec()
    with pytest.raises(ValueError, match="edge_mode"):
        PenaltyContact(surface=surface, slave_nodes=[0], edge_mode=1)
    with pytest.raises(ValueError, match="edge_mode"):
        PenaltyContact(surface=surface, symmetric=True, penalty_law="linear",
                       formulation="offset_surface_linear", self_contact=True, edge_mode=1)
    with pytest.raises(ValueError, match="edge_mode"):
        PenaltyContact(surface=surface, symmetric=True, penalty_law="linear",
                       formulation="interpolated_gap_linear", slave_nodes=[0], edge_mode=1)


def test_selected_shell_group_requires_complete_nodal_producers(tmp_path: Path) -> None:
    groups = "/SURF/GRSHEL/6\nselected\n3\n/GRSHEL/SHEL/3\nmembers\n100"
    cards = _cards(25, ["6 0 0 0 0 0 2 1"], groups)
    c, = _read(tmp_path, cards).contacts
    np.testing.assert_array_equal(c.surface.shell_ids, [100])
    # A missing neighbor contributes to native nodal thickness and stiffness.
    mesh = _MESH.replace("/SHELL/10", "31 1 -1 0\n32 0 -1 0\n/SHELL/10").replace(
        "100 11 12 13 14", "100 11 12 13 14\n101 12 11 32 31",
    )
    with pytest.raises(ValueError, match="unselected incident shell"):
        _read(tmp_path, cards, mesh=mesh)


@pytest.mark.parametrize("ids", ["6 0", "7 6", "6 7"])
def test_nonmanifold_shell_seam_rejected_at_load(tmp_path: Path, ids: str) -> None:
    mesh = _MESH.replace(
        "/SHELL/10", "31 1 -1 0\n32 0 -1 0\n33 1 0 1\n34 0 0 1\n/SHELL/10",
    ).replace("100 11 12 13 14", "100 11 12 13 14\n101 12 11 32 31\n102 11 12 33 34")
    with pytest.raises(ValueError, match="Non-manifold shell edge"):
        _read(tmp_path, _cards(25, [f"{ids} 0 0 0 0 2 1"]), mesh=mesh)
