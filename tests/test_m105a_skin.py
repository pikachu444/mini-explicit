# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exterior skin, ownership and membership probes.

OpenCourant starter/source/interfaces/inter3d1/remn_self24.F:112–163,207–275,
engine/source/interfaces/intsort/i24sto.F:224–239 and
engine/source/interfaces/intsort/i25sto.F:161–176.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from miniexp.model import (
    ContactSurfaceSpec, ElasticMaterial, Model, Part, PenaltyContact, ShellProperty, SolidProperty,
    extract_surface,
)
from miniexp.model.contact import (
    _solid_volume, contact_directions, i24s1s2, i25s1s2, secondary_geometry, secondary_stiffness,
)

pytestmark = pytest.mark.host

_SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]


def _stack(family: str, levels: tuple[int, ...] = (1, -1)) -> Model:
    """One common base and one separately selectable positive-volume cell per level."""
    m = Model()
    m.add_material(ElasticMaterial(1, "elastic", 1., E=90., nu=.25))
    m.add_property(SolidProperty(1))
    base = _SQUARE if family == "hex8" else _SQUARE[:3]
    m.add_nodes([(x, y, 0) for x, y in base])
    for part, z in enumerate(levels, 1):
        start = m.num_nodes
        if family == "hex8":
            m.add_nodes([(x, y, z) for x, y in base])
            conn = np.r_[np.arange(4), start + np.arange(4)]
            if z < 0:
                conn = np.roll(conn, 4)
        else:
            m.add_nodes([(0, 0, z)])
            conn = [0, 1, 2, start] if z > 0 else [0, 2, 1, start]
        m.add_part(Part(part, "cell", 1, 1))
        m.add_elements(family, part, [conn])
    return m


def _contact(**options) -> PenaltyContact:
    defaults = dict(surface=ContactSurfaceSpec(), symmetric=True, formulation="type24",
                    penalty_law="linear", self_contact=True)
    return PenaltyContact(**(defaults | options))


@pytest.mark.parametrize("alias,semantic", [
    ("type7", "reference_gap"), ("type24", "offset_surface_linear"), ("type25", "interpolated_gap_linear"),
])
def test_legacy_constructor_normalizes_formulation(alias: str, semantic: str) -> None:
    for spelling in (alias, semantic):
        if alias == "type7":
            spec = PenaltyContact(surface=ContactSurfaceSpec(), slave_nodes=[1], formulation=spelling)
        else:
            spec = _contact(formulation=spelling)
        assert spec.formulation == semantic
        assert spec.requires_vertex_normals == (alias == "type24")


def test_multipart_stiffness_materializes_coordinates_once(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _stack("hex8")
    spec = _contact(stiffness_mode=2)
    spec.validate(model)
    blocks = model.build_element_blocks()
    nodes = Model.nodes
    reads = 0

    def coordinates(m: Model) -> np.ndarray:
        nonlocal reads
        reads += 1
        return nodes.fget(m)

    monkeypatch.setattr(Model, "nodes", property(coordinates))
    stiffness = secondary_stiffness(model, spec, blocks)
    assert reads == 1
    # The common square receives one eighth of each unit cell, the ends one eighth total.
    np.testing.assert_allclose(stiffness, 60. * np.cbrt([.5] * 4 + [.25] * 8))


@pytest.mark.parametrize("formulation", ["type24", "type25"])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_deleting_shell_with_live_incident_tet(formulation: str, mode: int) -> None:
    model = Model()
    model.add_property(ShellProperty(1, thickness=.125, n_ipts=2))
    for pid, z, young in ((1, 0., 128.), (2, 63 / 1024, 384.)):
        model.add_material(ElasticMaterial(pid, "plate", 8. * pid, E=young, nu=.25))
        model.add_part(Part(pid, "plate", pid, 1))
        nodes = model.add_nodes([(2*x - 1, 2*y - 1, z) for x, y in _SQUARE])
        model.add_elements("shell4", pid, [nodes if pid == 1 else nodes[::-1]])
    model.add_property(SolidProperty(2))
    model.add_part(Part(3, "live tet", 1, 2))
    extra = model.add_nodes(model.nodes[4] + np.eye(3))
    model.add_elements("tet4", 3, [[4, *extra]])
    spec = _contact(surface=ContactSurfaceSpec(part_ids=[1]), self_contact=False,
                    secondary_surface=ContactSurfaceSpec(part_ids=[2]), formulation=formulation,
                    stiffness_mode=mode)
    spec.validate(model)
    with pytest.raises(ValueError, match="deletion supports only single-parent shells"):
        replace(spec, delete_segments_on_fail=True).validate(model)


def test_membership_filters_including_multiple_and_empty_memberships() -> None:
    for flags in product([False, True], repeat=4):
        m1, m2, s1, s2 = flags
        main = {i for i, bit in enumerate((m1, m2)) if bit}
        secondary = {i for i, bit in enumerate((s1, s2)) if bit}
        assert i24s1s2(*flags) == main.isdisjoint(secondary)
        assert i25s1s2(*flags) == any(a != b for a in main for b in secondary)
    assert not i24s1s2(True, True, True, False)
    assert i25s1s2(True, True, True, False)


@pytest.mark.parametrize("family, count", [("hex8", 6), ("tet4", 4)])
@pytest.mark.parametrize("formulation", ["type24", "type25"])
def test_selected_boundary_and_exact_parent_exclusions(family: str, count: int, formulation: str) -> None:
    m = _stack(family)
    blocks = m.build_element_blocks()
    c = _contact(formulation=formulation)
    c.validate(m)
    surface = extract_surface(m, c.surface, blocks=blocks, contact=c)
    assert len(surface.conn) == 2 * (count - 1)
    assert np.all(surface.gap == 0.)
    assert np.all(surface.depth > 0.)
    if family == "tet4":
        # Check the native eight-slot Jacobian independently of the algebraic
        # ratio used by the IR, including the internal orientation convention.
        points = np.stack([m.nodes[blocks[b].conn[e]] for b, e in zip(surface.parent_block, surface.parent_local)])
        native_volume = np.abs(_solid_volume(points[:, [0, 0, 1, 1, 3, 2, 2, 3]]))
        np.testing.assert_allclose(surface.stiffness, 60. * surface.area**2 / native_volume)
        np.testing.assert_allclose(surface.depth * surface.area, 1. / 6.)
    else:
        np.testing.assert_allclose(surface.stiffness, 60. * surface.area / surface.depth)
    base = np.arange(4 if family == "hex8" else 3)
    assert all(set(face[face >= 0]) != set(base) for face in surface.conn)
    offsets, segments = surface.exclusion_csr(blocks, m.num_nodes)
    assert offsets.dtype == np.int64 and segments.dtype == np.int32
    for node in range(m.num_nodes):
        expected = [s for s, (b, e) in enumerate(zip(surface.parent_block, surface.parent_local))
                    if node in blocks[b].conn[e]]
        np.testing.assert_array_equal(segments[offsets[node]:offsets[node + 1]], expected)
    one = extract_surface(m, ContactSurfaceSpec(part_ids=[1]), contact=c)
    assert len(one.conn) == count
    assert any(set(face[face >= 0]) == set(base) for face in one.conn)
    np.testing.assert_array_equal(c.slave_nodes, np.arange(m.num_nodes))
    assert len(contact_directions(m, c, blocks)) == 1


@pytest.mark.parametrize("family", ["hex8", "tet4"])
def test_reject_nonmanifold_and_same_winding_even_with_positive_volume(family: str) -> None:
    with pytest.raises(ValueError, match="winding"):
        extract_surface(_stack(family, (1, 2)), ContactSurfaceSpec())
    with pytest.raises(ValueError, match="Non-manifold"):
        extract_surface(_stack(family, (1, 2, -1)), ContactSurfaceSpec())
    inverted = _stack(family, (1,))
    conn = inverted.element_meshes[0].conn
    if family == "hex8":
        conn[:] = np.roll(conn, 4, axis=1)
    else:
        conn[:, [0, 1]] = conn[:, [1, 0]]
    with pytest.raises(ValueError, match="positive signed"):
        extract_surface(inverted, ContactSurfaceSpec())


def test_collapse_detected_before_cancelling_degenerate_interior() -> None:
    m = _stack("hex8")
    # Both center Jacobians remain positive with the common square pinched
    # into a line. Testing only exterior faces misses the collapsed interface.
    m.add_nodes([(2, 0, 0), (3, 0, 0)])
    for mesh in m.element_meshes:
        mesh.conn[mesh.conn == 2] = 12
        mesh.conn[mesh.conn == 3] = 13
    with pytest.raises(ValueError, match="zero or nonfinite area"):
        extract_surface(m, ContactSurfaceSpec())


def test_explicit_solid_orientation_and_parent_ambiguity() -> None:
    m = _stack("hex8")
    c = _contact()
    top = [4, 5, 6, 7]
    auto = extract_surface(m, c.surface, contact=c)
    assert top in auto.conn.tolist()
    reverse = ContactSurfaceSpec(segments=[top[::-1]])
    explicit = extract_surface(m, reverse, contact=c)
    assert explicit.conn.tolist() == [top[::-1]]
    with pytest.raises(ValueError, match="Duplicate"):
        ContactSurfaceSpec(segments=[top, top[::-1]])
    with pytest.raises(ValueError, match="parent perimeter"):
        extract_surface(m, ContactSurfaceSpec(segments=[[4, 5, 7, 6]]), contact=c)
    with pytest.raises(ValueError, match="Ambiguous parent"):
        extract_surface(m, ContactSurfaceSpec(segments=[[0, 1, 2, 3]]), contact=replace(c, stiffness=5.))


def test_disjoint_directions_and_single_group_ownership() -> None:
    m = _stack("hex8", (1,))
    main = ContactSurfaceSpec(segments=[[4, 5, 6, 7]])
    second = ContactSurfaceSpec(segments=[[3, 2, 1, 0]])
    c = _contact(surface=main, self_contact=False, secondary_surface=second,
                 gap_max_main=.3, gap_max_secondary=.4)
    blocks = m.build_element_blocks()
    first, reverse = contact_directions(m, c, blocks)
    assert first.surface is main and reverse.surface is second
    assert reverse.gap_max_main == .3 and reverse.gap_max_secondary == .4
    np.testing.assert_array_equal(first.slave_nodes, np.arange(4))
    np.testing.assert_array_equal(reverse.slave_nodes, np.arange(4, 8))
    group = replace(first, secondary_surface=None, slave_nodes=[0])
    assert len(contact_directions(m, group, blocks)) == 1
    data = secondary_geometry(m, group, blocks)
    assert len(data.conn) == 3 and np.all(np.any(data.conn == 0, axis=1))
    with pytest.raises(ValueError, match="overlap"):
        replace(group, slave_nodes=[4]).validate(m)
    with pytest.raises(ValueError, match="overlap"):
        replace(group, secondary_surface=ContactSurfaceSpec(segments=[[0, 1, 5, 4]]),
                slave_nodes=[]).validate(m)


def test_group_needing_secondary_stiffness_and_incompatible_parents() -> None:
    m = _stack("hex8", (1,))
    m.add_nodes([(x, y, 2) for x, y in _SQUARE])
    c = _contact(surface=ContactSurfaceSpec(part_ids=[1]), slave_nodes=[8], self_contact=False)
    c.validate(m)
    with pytest.raises(ValueError, match="incident surface"):
        replace(c, stiffness_mode=2).validate(m)
    with pytest.raises(ValueError, match="single-parent shells"):
        replace(c, delete_segments_on_fail=True).validate(m)
    with pytest.raises(ValueError, match="exterior faces"):
        replace(c, surface=ContactSurfaceSpec(include_interior=True)).validate(m)
    m.add_property(ShellProperty(2, thickness=.01))
    m.add_part(Part(2, "shell", 1, 2))
    m.add_elements("shell4", 2, [[8, 9, 10, 11]])
    # Separate homogeneous sides can have different geometry. A single
    # mixed skin would require both one- and two-sided facets.
    c.validate(m)
    with pytest.raises(ValueError, match="solid-shell"):
        _contact().validate(m)


@pytest.mark.parametrize("options", [
    dict(formulation="type7"), dict(formulation="unknown"), dict(symmetric=False),
    dict(stiffness_mode=6), dict(stiffness_mode=2.5), dict(stiffness_max=.001, stiffness_min=.01),
    dict(stiffness=1., stiffness_mode=2), dict(stiffness=1., stiffness_max=2.),
    dict(penalty_law="hyperbolic_gap"), dict(gap_scale=2.), dict(gap_max_main=0.),
    dict(gap_min=.1), dict(vis_t=.2), dict(friction_form="incremental"),
    dict(secondary_surface=ContactSurfaceSpec()), dict(self_contact=False),
])
def test_invalid_symmetric_options(options: dict) -> None:
    with pytest.raises(ValueError):
        _contact(**options)
