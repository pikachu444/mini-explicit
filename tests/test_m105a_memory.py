# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Resident bytes for OpenCourant starter/source/interfaces/inter3d1/remn_self24.F ownership."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from examples.m105a_contact import two_blocks
from miniexp import ContactSurfaceSpec, Model, Solver, SolverConfig, estimate_model_memory
from miniexp.model.contact import (
    contact_directions, extract_surface, resolve_contact_directions, secondary_stiffness,
)


@pytest.mark.host
def test_setup_materializes_one_coordinate_snapshot_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    case = two_blocks(nonmatching=True)
    model = case.model
    blocks = model.build_element_blocks()
    spec = replace(model.contacts[0], stiffness_mode=2)
    group = replace(spec, secondary_surface=None, slave_nodes=case.fronts[1])
    model.contacts[:] = [spec, group]
    nodes = Model.nodes
    reads = 0

    def coordinates(m: Model) -> np.ndarray:
        nonlocal reads
        reads += 1
        return nodes.fget(m)

    monkeypatch.setattr(Model, "nodes", property(coordinates))
    extract_surface(model, spec.surface, blocks=blocks, contact=spec)
    assert reads == 1
    contact_directions(model, spec, blocks)
    assert reads == 2

    snapshot = model.nodes
    forward, reverse = resolve_contact_directions(model, spec, blocks, snapshot)
    assert forward.main is reverse.secondary and forward.secondary is reverse.main
    for direction in (forward, reverse):
        secondary_stiffness(model, direction.spec, blocks, coordinates=snapshot)
    assert reads == 3

    plan = estimate_model_memory(model, blocks)
    assert reads == 4
    assert estimate_model_memory(model, blocks) == plan
    assert reads == 5


@pytest.mark.host
@pytest.mark.parametrize("self_contact", [False, True])
def test_estimating_does_not_resolve_nodes_in_place(self_contact: bool) -> None:
    model = two_blocks(nonmatching=True).model
    if self_contact:
        model.contacts[0] = replace(model.contacts[0], surface=ContactSurfaceSpec(),
                                    secondary_surface=None, self_contact=True)
    spec, = model.contacts
    original = spec.slave_nodes
    assert not original.size
    blocks = model.build_element_blocks()
    plan = estimate_model_memory(model, blocks)
    assert estimate_model_memory(model, blocks) == plan
    assert spec.slave_nodes is original and not original.size


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("formulation", ["type24", "type25"])
@pytest.mark.parametrize("element", ["hex8", "tet4", "shell4", "tri3"])
@pytest.mark.parametrize("level", [1, 2, 3])
def test_signed_contact_storage(
    device: str, precision: str, formulation: str, element: str, level: int,
) -> None:
    from warp._src import context

    case = two_blocks(element, formulation, nonmatching=True)
    model = case.model
    spec = model.contacts.pop()
    if level == 1:
        spec = replace(spec, surface=ContactSurfaceSpec(), secondary_surface=None, self_contact=True)
    if level == 3:
        spec = replace(spec, secondary_surface=None, slave_nodes=case.fronts[1])
    spec.delete_segments_on_fail = element in ("tri3", "shell4")
    spec.t_start = model.output.t_end / 2
    model.add_contact(spec)
    # The planner also runs before Solver construction, when no device state exists.
    plan = estimate_model_memory(model, model.build_element_blocks(), precision)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    state, = solver.contact_states
    assert len(state.directions) == (2 if level == 2 else 1)
    arrays = [solver.nodal_k_contact, solver._contact_kc, solver._contact_horizon,
              solver.contact_normal_force, solver.contact_friction_force, solver._contact_v_start,
              solver._prior_n, solver._prior_t, solver._wall_bounds]
    cpu_delta = 0
    scratch = model.num_nodes * 24
    for obj in (state, *state.directions, *(d.surface for d in state.directions)):
        arrays.extend(a for a in vars(obj).values() if isinstance(a, wp.array))
    for direction in state.directions:
        surf = direction.surface
        arrays.extend(pairs for pairs, _ in surf.owners)
        if level == 3:
            assert direction.group_facets is not None
        if direction.group_facets is not None:
            group = direction.group_facets
            arrays.extend(a for a in vars(group).values() if isinstance(a, wp.array))
            arrays.extend(pairs for pairs, _ in group.owners)
            assert len(group.excluded_csr_indices) == np.count_nonzero(group.conn.numpy() >= 0)
            assert direction.opposition[0] is group.conn
        width = {"tet4": 4, "hex8": 8, "shell4": 4, "tri3": 3}[element]
        assert len(surf.excluded_csr_indices) == width * surf.count
        assert len(surf.excluded_csr_indptr) == model.num_nodes + 1
        if device == "cpu":
            cpu_delta += 4 * (2 * surf.count - 1)
        scratch = max(scratch, 52 * surf.count + 24)
        if precision == "float32":
            scratch = max(scratch, model.num_nodes * 32 + 8 * (len(direction.slave_nodes) + surf.count)
                          + direction.normals.capacity)
    assert plan.temp_init_bytes == scratch
    for a in arrays:
        assert a.capacity == a.numpy().nbytes
    assert len({a.ptr for a in arrays if a.capacity}) == sum(a.capacity > 0 for a in arrays)
    resident = sum(a.capacity for a in arrays)
    with wp.ScopedMemoryTracker("signed", print=False) as tracker:
        tracker.clear()
        trees = [wp.Bvh(d.surface.lower, d.surface.upper) for d in state.directions]
        for tree in trees:
            tree.rebuild()
        wp.synchronize_device(device)
        native = context.runtime.core.wp_alloc_tracker_get_current_bytes()
    print(f"{device} {element} {formulation} {precision} level={level} "
          f"arrays={resident} tree={native} plan={plan.contact_bytes} scratch={scratch}")
    assert native > 0
    assert resident + native + cpu_delta == plan.contact_bytes
