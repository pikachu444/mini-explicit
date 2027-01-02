# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""TYPE4 attachment validation, pair ownership and partial release."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from miniexp import ContactSurfaceSpec, PenaltyContact, SolverConfig, estimate_model_memory
from miniexp.model.contact import resolve_contact_directions
from test_m105a_physics import _probe
from test_m18_impact import GAP, K_PASS, _assembly


@pytest.mark.host
@pytest.mark.parametrize("ids", [(), (101, 101), (True,), (101.,), (-1,), (2**31,), (2**64,), ((101,),)])
def test_invalid_attachment_ids(ids: tuple) -> None:
    model, _, _ = _assembly()
    with pytest.raises(ValueError, match="spring_exclusion_ids"):
        replace(model.contacts[0], spring_exclusion_ids=ids)


@pytest.mark.host
@pytest.mark.parametrize("eid", [-1, 0, 2**31 - 1, 2**31])
def test_attachment_id_device_bounds(eid: int) -> None:
    model, _, _ = _assembly()
    ids = (eid, 102, 103, 104)
    model.element_meshes[-1].elem_ids = np.array(ids, dtype=np.int64)
    # Keep implicit solid IDs from overflowing when the last legal ID is used.
    for i, mesh in enumerate(model.element_meshes[:2]):
        mesh.elem_ids = np.array([i + 1], dtype=np.int64)
    model.contacts[0].spring_exclusion_ids = ids
    if 0 <= eid <= np.iinfo(np.int32).max:
        model.validate()
        assert estimate_model_memory(model, model.build_element_blocks()).contact_bytes > 0
    else:
        with pytest.raises(ValueError, match="spring_exclusion_ids"):
            model.validate()
        with pytest.raises(ValueError, match="spring_exclusion_ids"):
            estimate_model_memory(model, model.build_element_blocks())


@pytest.mark.host
@pytest.mark.parametrize("options", [
    dict(formulation="type24"), dict(friction_coeff=.1), dict(edge_mode=1),
    dict(stiffness_mode=2), dict(delete_segments_on_fail=True), dict(secondary_surface=None),
])
def test_unsupported_interface(options: dict) -> None:
    model, _, _ = _assembly()
    with pytest.raises(ValueError, match="Spring exclusions"):
        replace(model.contacts[0], **options)


@pytest.mark.host
@pytest.mark.parametrize("options", [
    dict(k=0.), dict(c=1.), dict(ileng=1), dict(delta_max=1.e30), dict(delta_min=-.5),
    dict(force_curve=(np.array([0., 1.]), np.array([0., 1.]))),
])
def test_unsupported_attachment(options: dict) -> None:
    model, _, _ = _assembly()
    model.properties[2] = replace(model.properties[2], **options)
    with pytest.raises(ValueError, match="Spring exclusions"):
        model.validate()


@pytest.mark.host
@pytest.mark.parametrize("fault,reason", [
    ("unknown", "explicit spring"), ("missing", "incident spring"), ("duplicate", "Duplicate spring"),
    ("same_side", "two selected surfaces"), ("shared", "distinct endpoints"),
])
def test_invalid_connections(fault: str, reason: str) -> None:
    model, _, _ = _assembly()
    spec, = model.contacts
    mesh = model.element_meshes[-1]
    if fault == "unknown":
        spec.spring_exclusion_ids = (999,)
    elif fault == "missing":
        spec.spring_exclusion_ids = (101,)
    elif fault == "duplicate":
        model.add_contact(replace(spec))
    elif fault == "same_side":
        mesh.conn[0, 1], mesh.conn[1, 0] = mesh.conn[1, 0], mesh.conn[0, 1]
    else:
        mesh.conn[0, 0] = mesh.conn[1, 0]
    with pytest.raises(ValueError, match=reason):
        model.validate()


@pytest.mark.host
@pytest.mark.parametrize("flip", [("surface",), ("secondary_surface",), ("surface", "secondary_surface")])
def test_inward_attachment_faces_are_rejected(flip: tuple[str, ...]) -> None:
    model, _, _ = _assembly()
    spec, = model.contacts
    for role in flip:
        face = getattr(spec, role).segments
        setattr(spec, role, ContactSurfaceSpec(segments=face[:, ::-1]))
    with pytest.raises(ValueError, match="outward solid face"):
        model.validate()
    with pytest.raises(ValueError, match="outward solid face"):
        estimate_model_memory(model, model.build_element_blocks())


@pytest.mark.host
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("selection", ["part", "winding", "triangle"])
@pytest.mark.parametrize("first", [False, True])
def test_second_interface_cannot_bypass_attachment(reverse: bool, selection: str, first: bool) -> None:
    model, _, fronts = _assembly()
    spec, = model.contacts
    side = int(reverse)
    face = (spec.surface, spec.secondary_surface)[side].segments[0]
    if selection == "part":
        surface = ContactSurfaceSpec(part_ids=[1 + side])
    elif selection == "winding":
        surface = ContactSurfaceSpec(segments=[face[::-1]])
    else:
        surface = ContactSurfaceSpec(segments=[face[:3]])
    model.add_contact(PenaltyContact(
        surface=surface, slave_nodes=fronts[1 - side, :1], stiffness=128., gap_min=GAP,
    ))
    if first:
        model.contacts.reverse()
    with pytest.raises(ValueError, match="overlaps a spring exclusion"):
        model.validate()
    with pytest.raises(ValueError, match="overlaps a spring exclusion"):
        estimate_model_memory(model, model.build_element_blocks())


@pytest.mark.host
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("side", [0, 1])
def test_triangle_omitting_partner_still_overlaps(first: bool, side: int) -> None:
    model, _, fronts = _assembly()
    # With this offset the attached slave lies inside the triangle formed by
    # the *other* three corners. A second interface would add 0.5 N at t=0.
    model._nodes[1 - side][:, :2] += .75
    spec, = model.contacts
    face = (spec.surface, spec.secondary_surface)[side].segments[0]
    assert face[0] == fronts[side, 0]
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=[face[1:]]), slave_nodes=fronts[1 - side, :1],
        stiffness=128., gap_min=2 * GAP, penalty_law="linear", vis_n=0.,
    ))
    if first:
        model.contacts.reverse()
    with pytest.raises(ValueError, match="overlaps a spring exclusion"):
        model.validate()
    with pytest.raises(ValueError, match="overlaps a spring exclusion"):
        estimate_model_memory(model, model.build_element_blocks())


@pytest.mark.host
def test_duplicate_attachment_alias_in_estimator() -> None:
    model, _, _ = _assembly()
    model.add_contact(replace(model.contacts[0], formulation="interpolated_gap_linear"))
    with pytest.raises(ValueError, match="Duplicate spring"):
        estimate_model_memory(model, model.build_element_blocks())


@pytest.mark.host
@pytest.mark.parametrize("shared_front", [False, True])
def test_independent_interface_remains_valid(shared_front: bool) -> None:
    model, bodies, fronts = _assembly()
    back = [np.setdiff1d(body, face) for body, face in zip(bodies, fronts)]
    surface = (model.contacts[0].surface if shared_front else
               ContactSurfaceSpec(segments=[back[0][[0, 2, 3, 1]]]))
    model.add_contact(PenaltyContact(
        surface=surface, slave_nodes=back[1] if shared_front else fronts[1], stiffness=128., gap_min=GAP,
    ))
    model.validate()
    assert estimate_model_memory(model, model.build_element_blocks()).contact_bytes > 0


@pytest.mark.host
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_attachment_plan(precision: str) -> None:
    model, _, fronts = _assembly()
    spec, = model.contacts
    spec.spring_exclusion_ids = (104, 103, 102, 101)
    model.element_meshes[-1].conn[1] = model.element_meshes[-1].conn[1, ::-1]
    blocks = model.build_element_blocks()
    directions = resolve_contact_directions(model, spec, blocks, model.nodes)
    assert len(directions) == 2
    for direction, nodes in zip(directions, fronts[::-1]):
        ptr, ids = direction.pair_exclusions
        block, owners = direction.spring_owners
        np.testing.assert_array_equal(np.diff(ptr)[nodes], 1)
        np.testing.assert_array_equal(ids, np.zeros(4))
        np.testing.assert_array_equal(blocks[block].elem_ids[owners[ptr[nodes]]], [101, 102, 103, 104])
        assert not direction.fully_excluded
    planned = estimate_model_memory(model, blocks, precision).contact_bytes
    model.element_meshes.pop()
    spec.spring_exclusion_ids = None
    baseline = estimate_model_memory(model, model.build_element_blocks(), precision).contact_bytes
    assert planned - baseline == 2 * (8 * (model.num_nodes + 1) + 4 * (4 + 4))


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_partial_release(device: str, precision: str) -> None:
    model, bodies, fronts = _assembly()
    solver = _probe(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    spring, = (state for handler, state in solver.block_states if handler.elem_type == "spring")
    # Challenge the candidate filter independently of the physical trajectory.
    # Every corner penetrates, and the swept pass sees a nonzero closing speed.
    x = solver.x.numpy().copy()
    x[bodies[1], 2] -= 2 * GAP
    solver.x.assign(x)
    v = np.zeros_like(x)
    v[bodies[1], 2] = -1.
    solver.v.assign(v)
    for step, broken in enumerate(([], [1], [1, 3], [0, 1, 2, 3])):
        live = np.ones(4, dtype=np.int32)
        live[broken] = 0
        spring.active.assign(live)
        solver.dt_min_buf.fill_(1.e4)
        solver.f.zero_()
        solver._launch_contacts(step + 1, 0., 0., 1., deleted=bool(broken))
        assert solver.status_buf.numpy()[0] == 0
        # An absolute stiffness applies once per traversal. The two passes
        # contribute equal reactions only at the released aligned corners.
        force = np.zeros_like(x)
        force[fronts[0, broken], 2] = -2 * K_PASS * GAP
        force[fronts[1, broken], 2] = 2 * K_PASS * GAP
        np.testing.assert_allclose(solver.contact_normal_force.numpy(), force, atol=1.e-10)
        np.testing.assert_allclose(solver.nodal_k_contact.numpy(), abs(force[:, 2]) / GAP, atol=1.e-10)
        assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(len(broken) * K_PASS * GAP**2)
        dt = solver.dt_min_buf.numpy().item()
        assert (0. < dt < 1.) if broken else dt == 1.e4
