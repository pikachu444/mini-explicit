# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shell-to-shell transfer in the reference frame, including finite normal gaps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m11_bending_deck import bending_deck
from miniexp.io.rad import load_rad
from miniexp.model import (
    ContactSurfaceSpec, ElasticMaterial, Model, Part, PenaltyContact, ShellProperty,
    SolidProperty, TiedContact,
)

pytestmark = pytest.mark.host


def _patch(gap: float, distance: float = .25, *, reverse: bool = False) -> Model:
    model = Model()
    model.add_material(ElasticMaterial(1, "elastic", 2700., E=70.e9, nu=0.))
    model.add_property(ShellProperty(1, thickness=.01))
    model.add_part(Part(1, "shell", 1, 1))
    model.add_nodes([
        [0., -1., 0.], [1., -1., 0.], [1., 1., 0.], [0., 1., 0.],
        [1., -1., gap], [2., -1., gap], [2., 0., gap], [1., 0., gap],
    ])
    model.add_elements("shell4", 1, [[0, 1, 2, 3], [4, 5, 6, 7]])
    face = [3, 2, 1, 0] if reverse else [0, 1, 2, 3]
    model.add_tie(TiedContact([4, 7], ContactSurfaceSpec(segments=[face]), dsearch=distance))
    return model


@pytest.mark.parametrize("gap", [-.125, 0., .125])
@pytest.mark.parametrize("reverse", [False, True])
def test_normal_offset_is_global_and_objective(gap: float, reverse: bool) -> None:
    model = _patch(gap, reverse=reverse)
    q, _ = np.linalg.qr([[1., 0., -1.], [1., 1., 0.], [1., -1., 1.]])
    model._nodes[0][:] = model.nodes @ q.T + [3., 4., -1.]
    omega = np.array([.1, .2, .3])
    for i, x in enumerate(model.nodes):
        v = np.cross(omega, x)
        model.add_inivel([i], vx=v[0], vy=v[1], vz=v[2], wx=omega[0], wy=omega[1], wz=omega[2])
    model.validate()
    mapping = model.build_tied_mapping()
    assert mapping.rotational
    np.testing.assert_allclose(mapping.offsets, np.tile(gap*q[:, 2], (2, 1)), atol=1.e-14)
    base = np.einsum("ij,ijk->ik", mapping.weights, model.nodes[mapping.main])
    np.testing.assert_allclose(base + mapping.offsets, mapping.initial_position, atol=1.e-14)
    np.testing.assert_allclose(mapping.weights[1], [0., .5, .5, 0.], atol=1.e-14)


@pytest.mark.parametrize("distance", [0., .125, .1])
def test_gap_requires_strictly_larger_explicit_search(distance: float) -> None:
    with pytest.raises(ValueError, match="projection|dsearch"):
        _patch(.125, distance).validate()


def test_equal_search_and_gap_stays_rejected_after_rotation() -> None:
    model = _patch(.125, .125)
    angle = np.deg2rad(15.)
    c, s = np.cos(angle), np.sin(angle)
    model._nodes[0][:] = model.nodes @ np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
    with pytest.raises(ValueError, match="dsearch"):
        model.validate()


def test_default_zero_offset_shell() -> None:
    mapping = _patch(0., 0.).build_tied_mapping()
    assert mapping.rotational
    np.testing.assert_array_equal(mapping.offsets, 0.)


@pytest.mark.parametrize("corner", [(1.5, -.5), (1.4, -.6), (1., .5), (.75, .5)])
def test_incident_shell_requires_positive_corner_jacobians(corner: tuple[float, float]) -> None:
    model = _patch(.125)
    model._nodes[0][6, :2] = corner
    with pytest.raises(ValueError, match="shell corner"):
        model.validate()


def test_incident_trapezoid_is_allowed() -> None:
    model = _patch(.125)
    model._nodes[0][6, :2] = (1.5, 0.)
    model.validate()
    mapping = model.build_tied_mapping()
    np.testing.assert_array_equal(mapping.shell_cells, [[0, 1, 2, 3], [4, 5, 6, 7]])
    assert mapping.shell_cells.dtype == np.int32


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("top", [1., -.01], ids=["edge", "corner"])
@pytest.mark.parametrize("right", [.99, .8], ids=["near", "far"])
def test_extrapolated_owner_is_never_replaced_by_a_farther_face(
    reverse: bool, top: float, right: float,
) -> None:
    model = _patch(.125)
    other = model.add_nodes([[0., -1., .1], [right, -1., .1], [right, top, .1], [0., top, .1]])
    model.add_elements("shell4", 1, [other])
    faces = [[0, 1, 2, 3], list(other)]
    model.ties.clear()
    model.add_tie(TiedContact([7], ContactSurfaceSpec(segments=faces[::-1] if reverse else faces), .25))
    # The closer edge has distance hypot(.01, .025) < .125, but its
    # projected natural coordinate is 2/.99 - 1, outside the face.
    if right == .99:
        with pytest.raises(ValueError, match="extrapolat"):
            model.validate()
    else:
        mapping = model.build_tied_mapping()
        np.testing.assert_array_equal(mapping.main, [[0, 1, 2, 3]])
        np.testing.assert_array_equal(mapping.offsets, [[0., 0., .125]])


@pytest.mark.parametrize("gap", [0., .002])
def test_cantilever_starter_membership(tmp_path: Path, gap: float) -> None:
    """Shell joint, OpenCourant 20261011 Starter nearest-segment table."""
    starter, _ = bending_deck(gap)
    deck = tmp_path / "shell.rad"
    deck.write_text(starter, encoding="ascii")
    mapping = load_rad(deck).build_tied_mapping()
    assert mapping.rotational
    np.testing.assert_array_equal(mapping.secondary + 1, np.arange(19, 24))
    np.testing.assert_array_equal(mapping.facet_ids, [1, 1, 1, 2, 2])
    np.testing.assert_array_equal(mapping.main + 1, [[13, 16, 17, 14]]*3 + [[14, 17, 18, 15]]*2)
    np.testing.assert_allclose(mapping.st, [[1, -1], [1, 0], [1, 1], [1, 0], [1, 1]], atol=1.e-14)
    np.testing.assert_array_equal(mapping.offsets, np.tile([0., 0., gap], (5, 1)))


@pytest.mark.parametrize("case,reason", [
    ("rate", "velocity"), ("arm", "velocity"), ("bc", "Boundary condition"),
    ("penalty", "penalty"), ("outside", "projection"), ("mixed", "mixed|solid"),
    ("double", "parent"),
])
def test_shell_preflight_rejects_incompatible_inputs(case: str, reason: str) -> None:
    model = _patch(.125)
    if case == "rate":
        model.add_inivel([7], wz=1.)
    elif case == "arm":
        model.add_inivel(range(8), wy=1.)
    elif case == "bc":
        model.add_bc([4], fix_rz=True)
    elif case == "penalty":
        model.add_contact(PenaltyContact(
            surface=model.ties[0].main, symmetric=True, formulation="interpolated_gap_linear",
            penalty_law="linear", self_contact=True,
        ))
    elif case == "outside":
        model._nodes[0][7, 0] += .01
    elif case == "mixed":
        model.add_property(SolidProperty(2))
        model.add_part(Part(2, "solid", 1, 2))
        model.add_elements("tet4", 2, [[0, 1, 2, 4]])
    elif case == "double":
        model.add_elements("shell4", 1, [[0, 1, 2, 3]])
    with pytest.raises(ValueError, match=reason):
        model.build_tied_mapping()
