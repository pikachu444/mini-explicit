# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference surfaces, parent mappings, constitutive hooks and contact input checks."""

from __future__ import annotations

import numpy as np
import pytest

from miniexp.model import (
    BeamProperty, CompositeShellMaterial, ContactSurfaceSpec, CowperSymondsMaterial,
    ElasticMaterial, HillMaterial, HillTabMaterial, HyperelasticMaterial,
    JohnsonCookMaterial, Material, Model, Part, PenaltyContact, ShellProperty,
    SolidProperty, SpringBeamProperty, SpringProperty, TabulatedFoamMaterial,
    TabulatedPlasticMaterial, TrussProperty, ViscoelasticMaterial,
    ZerilliArmstrongMaterial, extract_surface,
)

pytestmark = pytest.mark.host


def _solids() -> Model:
    m = Model()
    m.add_nodes([[x, y, z] for x in range(3) for y, z in [(0, 0), (1, 0), (1, 1), (0, 1)]])
    m.add_property(SolidProperty(1))
    for i, material in enumerate((ElasticMaterial(1, "left", 1., 90., .25),
                                  JohnsonCookMaterial(2, "right", 1., 180., .25, 10.))):
        m.add_material(material)
        m.add_part(Part(i + 1, "block", i + 1, 1))
        m.add_elements("hex8", i + 1, [np.arange(8) + 4 * i])
    return m


def test_solid_boundary_cancels_across_blocks_and_maintains_outward_winding() -> None:
    m = _solids()
    contact = PenaltyContact(ContactSurfaceSpec(), [0], stiffness_scale=.2)
    blocks = m.build_element_blocks()
    s = extract_surface(m, contact.surface, blocks=blocks, contact=contact)
    assert len(s.conn) == 10
    np.testing.assert_array_equal(s.parent_block, [0] * 5 + [1] * 5)
    np.testing.assert_array_equal(s.parent_local, 0)
    np.testing.assert_allclose(s.stiffness, [6.] * 5 + [12.] * 5)
    np.testing.assert_allclose(s.area, 1.)
    np.testing.assert_allclose(s.gap, .1)
    centers = np.array([m.nodes[b.conn[0]].mean(axis=0) for b in blocks])
    for face, parent in zip(s.conn, s.parent_block):
        x = m.nodes[face]
        normal = np.cross(x[2] - x[0], x[3] - x[1])
        assert np.dot(normal, x.mean(axis=0) - centers[parent]) > 0
    assert len(extract_surface(m, ContactSurfaceSpec(part_ids=[2])).conn) == 6
    assert len(extract_surface(m, ContactSurfaceSpec(include_interior=True)).conn) == 12
    offsets, indices = s.node_to_segments(m.num_nodes)
    for i in range(m.num_nodes):
        np.testing.assert_array_equal(indices[offsets[i]:offsets[i+1]], np.where(s.conn == i)[0])


def test_tet_faces_volume_and_parent_local_indices() -> None:
    m = Model()
    m.add_nodes(np.array([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., 0, 1], [0., 0, -1]]) + 1e9)
    m.add_property(SolidProperty(1))
    m.add_material(ElasticMaterial(1, "solid", 1., E=90., nu=.25))
    m.add_part(Part(1, "pair", 1, 1))
    m.add_elements("tet4", 1, [[0, 1, 2, 3], [0, 2, 1, 4]])
    spec = ContactSurfaceSpec()
    s = extract_surface(m, spec, contact=PenaltyContact(spec, [0]))
    assert len(s.conn) == 6
    np.testing.assert_array_equal(s.parent_local, [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(s.conn[:, 3], -1)
    np.testing.assert_allclose(s.stiffness, .5 * 60. * s.area**2 * 6.)
    np.testing.assert_array_equal(s.node_indices, np.arange(5))


def test_interior_faces_have_only_one_force_owner_or_reject_ambiguity() -> None:
    m = _solids()
    spec = ContactSurfaceSpec(include_interior=True)
    s = extract_surface(m, spec, contact=PenaltyContact(spec, [0], stiffness=100.))
    assert len(s.conn) == 11
    with pytest.raises(ValueError, match="Ambiguous automatic stiffness"):
        extract_surface(m, spec, contact=PenaltyContact(spec, [0]))
    with pytest.raises(ValueError, match="Ambiguous parent"):
        extract_surface(m, spec, contact=PenaltyContact(spec, [0], stiffness=1., delete_segments_on_fail=True))
    m.materials[2].E = 90.
    assert len(extract_surface(m, spec, contact=PenaltyContact(spec, [0])).conn) == 11


def test_shell_coating_owns_automatic_stiffness() -> None:
    m = _solids()
    m.add_property(ShellProperty(3, thickness=.2))
    m.add_part(Part(3, "coating", 1, 3))
    m.add_elements("shell4", 3, [[0, 1, 2, 3]])
    for spec in (ContactSurfaceSpec(), ContactSurfaceSpec(segments=[[0, 1, 2, 3]])):
        s = extract_surface(m, spec, contact=PenaltyContact(spec, [4]))
        selected = np.all(np.sort(s.conn, axis=1) == [0, 1, 2, 3], axis=1)
        assert np.count_nonzero(selected) == 1
        assert s.stiffness[selected].item() == pytest.approx(9.)


def test_shell_characteristic_gap_and_auto_stiffness() -> None:
    m = _solids()
    m.add_nodes([[3., 0, 0], [4., 0, 0], [4., 1, 0], [3., 1, 0]])
    m.add_property(ShellProperty(3, thickness=.2))
    m.add_property(ShellProperty(4, thickness=.6))
    m.add_part(Part(3, "a", 1, 3))
    m.add_part(Part(4, "b", 1, 4))
    m.add_elements("tri3", 3, [[12, 13, 14]], elem_ids=[901])
    m.add_elements("tri3", 4, [[14, 15, 12]], elem_ids=[902])
    spec = ContactSurfaceSpec()
    s = extract_surface(m, spec, contact=PenaltyContact(spec, [0]))
    np.testing.assert_allclose(s.half_thickness[-2:], [.1, .3])
    np.testing.assert_allclose(s.stiffness[-2:], [9, 27])
    np.testing.assert_allclose(s.gap, .4)
    spec = ContactSurfaceSpec(shell_ids=[902])
    s = extract_surface(m, spec, contact=PenaltyContact(spec, [0]))
    np.testing.assert_allclose(s.gap, .5)
    np.testing.assert_array_equal(s.conn, [[14, 15, 12, -1]])
    spec = ContactSurfaceSpec(segments=[(12, 15, 14)])
    s = extract_surface(m, spec, contact=PenaltyContact(spec, [0], gap_min=.05, stiffness=123.))
    np.testing.assert_array_equal(s.conn, [[12, 15, 14, -1]])
    np.testing.assert_allclose(s.gap, .05)
    np.testing.assert_allclose(s.stiffness, 123.)
    assert s.parent_local[0] == 1
    with pytest.raises(ValueError, match="non-shell"):
        extract_surface(m, ContactSurfaceSpec(shell_ids=[903]))


def test_explicit_face_ownership_and_mixed_topology() -> None:
    m = _solids()
    spec = ContactSurfaceSpec(segments=[(3, 2, 1, 0), (8, 9, 10)])
    s = extract_surface(m, spec, contact=PenaltyContact(spec, [4], stiffness=5.))
    np.testing.assert_array_equal(s.conn, [[3, 2, 1, 0], [8, 9, 10, -1]])
    np.testing.assert_array_equal(s.parent_block, [0, -1])
    with pytest.raises(ValueError, match="explicit stiffness"):
        extract_surface(m, spec, contact=PenaltyContact(spec, [4]))
    spec = ContactSurfaceSpec(segments=[(4, 5, 6, 7)])
    with pytest.raises(ValueError, match="Ambiguous parent"):
        extract_surface(m, spec, contact=PenaltyContact(spec, [0], delete_segments_on_fail=True))


def test_contact_rejects_opposite_nodes_of_parent_only() -> None:
    m = _solids()
    spec = ContactSurfaceSpec(segments=[(0, 1, 2, 3)])
    # Node 4 belongs to the same hex even though it is absent from the selected face.
    with pytest.raises(ValueError, match="M10 self-contact"):
        PenaltyContact(spec, [4]).validate(m)
    PenaltyContact(spec, [8]).validate(m)


def test_duplicate_explicit_contact_interface_ids() -> None:
    m = _solids()
    spec = ContactSurfaceSpec(segments=[(0, 1, 2, 3)])
    for node in (8, 9):
        m.add_contact(PenaltyContact(spec, [node], interface_id=2))
    with pytest.raises(ValueError, match="Duplicate contact interface_id=2"):
        m.validate()


@pytest.mark.parametrize(("requested", "effective"), [
    ((2, None), (2, 3)),
    ((None, 1, None, 5), (6, 1, 3, 5)),
    ((2, None, 4, None), (2, 5, 4, 6)),
])
def test_contact_ids_reserve_explicit_numbers_without_mutating_inputs(
    requested: tuple[int | None, ...], effective: tuple[int, ...],
) -> None:
    m = _solids()
    spec = ContactSurfaceSpec(segments=[(0, 1, 2, 3)])
    for node, iid in enumerate(requested, 8):
        m.add_contact(PenaltyContact(spec, [node], interface_id=iid))
    m.validate()
    assert m.contact_interface_ids() == effective
    assert tuple(c.interface_id for c in m.contacts) == requested


def test_contact_damping_defaults() -> None:
    spec = ContactSurfaceSpec(segments=[(0, 1, 2, 3)])
    assert PenaltyContact(spec, [4]).vis_t == 0
    assert PenaltyContact(spec, [4], friction_coeff=.3).vis_t == 1
    assert PenaltyContact(spec, [4], friction_coeff=.3, friction_form="incremental").vis_t == 0
    assert PenaltyContact(spec, [4], vis_t=10).vis_t == 10


def test_line_sections_excluded_from_part_surface() -> None:
    m = _solids()
    m.add_property(TrussProperty(5, area=.1))
    m.add_part(Part(5, "wire", 1, 5))
    m.add_elements("truss", 5, [[0, 11]])
    assert len(extract_surface(m, ContactSurfaceSpec()).conn) == 10
    for prop in (BeamProperty(1), SpringProperty(1), SpringBeamProperty(1)):
        assert not prop.contact_surface_topology(next(iter(prop.supported_elem_types)))
        assert prop.contact_half_thickness() == 0.0
    with pytest.raises(ValueError, match="no segments"):
        extract_surface(m, ContactSurfaceSpec(part_ids=[5]))


def test_material_contact_moduli() -> None:
    for law in (ElasticMaterial, JohnsonCookMaterial, TabulatedPlasticMaterial,
                CowperSymondsMaterial, ZerilliArmstrongMaterial):
        mat = law(1, "iso", 1., E=90., nu=.25)
        assert mat.contact_young_modulus() == 90.
        assert mat.contact_bulk_modulus() == 60.
    assert HillMaterial(1, "hill", 1., 90., .25, 1., .01, .25).contact_young_modulus() == 90.
    curves = [(0., np.array([0., 1.]), np.array([1., 2.]))]
    assert HillTabMaterial(1, "table", 1., 90., .25, curves).contact_young_modulus() == 90.
    foam = TabulatedFoamMaterial(1, "foam", 1., E0=90., nu=.25, E_max=180.)
    assert foam.contact_bulk_modulus() == 60.
    visc = ViscoelasticMaterial(1, "prony", 1., 40., 20., [(10., .1)], [(20., .1)])
    assert visc.contact_bulk_modulus() == 60.
    assert visc.contact_young_modulus() == pytest.approx(9 * 60 * 30 / (3 * 60 + 30))
    rubber = HyperelasticMaterial.from_mooney_rivlin(1, 1., 2., 1., nu=.25)
    assert rubber.contact_bulk_modulus() == 10.
    rubber.bulk_modulus = 70.
    assert rubber.contact_bulk_modulus() == 70.
    ply = CompositeShellMaterial(1, "ply", 1., 120., 60., .2, *([1.] * 9))
    assert ply.contact_young_modulus() == pytest.approx(120. / .98)
    with pytest.raises(ValueError, match="explicit solid"):
        Material(1, "unknown", 1.).contact_bulk_modulus()


@pytest.mark.parametrize("options", [
    dict(penalty_law="unknown"), dict(friction_form="unknown"), dict(gap_min=np.nan),
    dict(t_start=1., t_stop=1.), dict(stiffness=1., stiffness_scale=2.), dict(stiffness=0.),
    dict(vis_n=-1.), dict(vis_t=np.inf), dict(friction_coeff=-.1), dict(initial_penetration="drop"),
    dict(delete_segments_on_fail=2), dict(interface_id=0), dict(interface_id=True),
])
def test_invalid_options(options: dict) -> None:
    with pytest.raises(ValueError):
        PenaltyContact(ContactSurfaceSpec(), [0], **options)


@pytest.mark.parametrize("segments", [
    [(0, 0, 1)], [(0, 1, 2, -2)], [(0, 1)], [(0, 1, True)], [(0, 1, 2**32)],
    [(0, 1, 2), (2, 1, 0)], [(0., 1., 2.)],
])
def test_invalid_segments(segments: list) -> None:
    with pytest.raises(ValueError):
        ContactSurfaceSpec(segments=segments)


def test_shared_selection_cannot_be_invalidated_by_mutation() -> None:
    original = np.array([[0, 1, 2, 3]], dtype=np.int32)
    spec = ContactSurfaceSpec(segments=original)
    original[0, 0] = -2
    assert spec.segments[0, 0] == 0
    with pytest.raises(ValueError, match="read-only"):
        spec.segments[0, 0] = -2
    contact = PenaltyContact(spec, [4])
    contact.slave_nodes = [2**32]
    with pytest.raises(ValueError, match="int32"):
        contact.validate(_solids())
