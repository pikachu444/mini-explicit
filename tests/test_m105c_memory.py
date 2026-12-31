# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure shell contact storage, including the native BVH and packing scratch."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
import weakref

import numpy as np
import pytest
import warp as wp

from examples.m9_contact import ironing
from examples.m105a_contact import two_blocks
from miniexp import ContactSurfaceSpec, Model, PenaltyContact, Solver, SolverConfig, estimate_model_memory
from test_m105b_deletion import _delete


def _measure(model: Model, device: str, precision: str, monkeypatch: pytest.MonkeyPatch) -> Solver:
    from warp._src import context

    # Plan before Solver validation fills in the derived secondary nodes.
    plan = estimate_model_memory(model, model.build_element_blocks(), precision)
    launches = []
    launch = wp.launch

    def measure_launch(kernel: Any, dim: Any, inputs: Any = (), **kwargs: Any) -> Any:
        if precision == "float32" and kernel.func.__module__.startswith("miniexp.contact."):
            # Record capacities without keeping the exact geometry alive
            # across launches. A later impulse buffer can reuse both the
            # Python ID and device address of a released coordinate upload.
            launches.append({id(a): (weakref.ref(a), a.capacity) for a in inputs
                             if isinstance(a, wp.array) and a.dtype in (wp.vec3d, wp.float64)})
        return launch(kernel, dim, inputs, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(wp, "launch", measure_launch)
        solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))

    state, = solver.contact_states
    directions = getattr(state, "directions", ())
    surfaces = [d.surface for d in directions] if directions else [state.surface]
    arrays = [solver.nodal_k_contact, solver._contact_kc, solver._contact_horizon,
              solver.contact_normal_force, solver.contact_friction_force, solver._contact_v_start,
              solver._prior_n, solver._prior_t, solver._wall_bounds]
    for obj in (state, *directions, *surfaces, state.edges):
        if obj is not None:
            arrays.extend(a for a in vars(obj).values() if isinstance(a, wp.array))
    for surf in surfaces:
        # Element activity is already charged to the block, only owner pairs are new.
        arrays.extend(pairs for pairs, _ in surf.owners)
    assert all(a.capacity == a.numpy().nbytes for a in arrays)
    resident = sum(a.capacity for a in {a.ptr: a for a in arrays}.values())
    permanent = {id(a): a for a in arrays}
    packing = max((sum(size for key, (ref, size) in call.items()
                       if key not in permanent or ref() is not permanent[key])
                   for call in launches), default=0)
    if precision == "float32":
        if directions:
            exact_fields = max(model.num_nodes + len(d.slave_nodes) + d.surface.count for d in directions)
        else:
            exact_fields = 2 * state.surface.count  # half thickness and stiffness
        assert packing == 24 * model.num_nodes + 8 * exact_fields

    # Warp 1.20.1 native/bvh.cu. Rebuild the same trees on the warmed
    # stream to isolate private LBVH storage from the radix-sort cache.
    with wp.ScopedMemoryTracker("shell contact", print=False) as tracker:
        tracker.clear()
        copies = [wp.Bvh(s.lower, s.upper) for s in surfaces]
        for tree in copies:
            tree.rebuild()
        wp.synchronize_device(device)
        native = context.runtime.core.wp_alloc_tracker_get_current_bytes()
        peak = context.runtime.core.wp_alloc_tracker_get_peak_bytes()
    assert native > 0
    rebuild = max(52 * s.count + 24 for s in surfaces)
    counters = 0
    if device == "cpu":
        # The device-neutral plan includes CUDA's private refit counters.
        counters = sum(4 * (2 * s.count - 1) for s in surfaces)
    else:
        assert peak - native == rebuild
    assert plan.contact_bytes - counters - native - resident == 0
    assert plan.temp_init_bytes == max(24 * model.num_nodes, packing, rebuild)
    return solver


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("element", ["shell4", "tri3"])
@pytest.mark.parametrize("self_contact", [False, True], ids=["pair", "self"])
@pytest.mark.parametrize("delete", [False, True], ids=["retain", "delete"])
@pytest.mark.parametrize("mu", [0., .2])
def test_shell_edge_storage(
    device: str, precision: str, element: str, self_contact: bool, delete: bool, mu: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = two_blocks(element, "type25", nonmatching=True).model
    spec = model.contacts.pop()
    if self_contact:
        spec = replace(spec, surface=ContactSurfaceSpec(), secondary_surface=None, self_contact=True)
    if not delete:
        # Make the packing scratch exceed the tree scratch in both mesh families.
        model.add_point_mass(model.add_nodes(np.zeros((64, 3))), 1.)
    model.add_contact(replace(spec, edge_mode=1, friction_coeff=mu, vis_t=None,
                              delete_segments_on_fail=delete, t_start=model.output.t_end / 2))
    solver = _measure(model, device, precision, monkeypatch)
    state, = solver.contact_states
    # Both sheets use all interior seams, including the triangle diagonals.
    edges = state.edges
    assert len(edges.conn) == (72 if element == "tri3" else 52)
    assert len(edges.parent_indices) == (120 if element == "tri3" else 80)
    assert len(state.partner) == len(state.traction) == (len(edges.conn) if mu else 0)


def test_sheet_storage_reused_after_bridge_deletion(device: str) -> None:
    """Breaking the fine sheet must preserve its initial integration population."""
    model = two_blocks("shell4", "type25", nonmatching=True).model
    model.contacts[0] = replace(model.contacts[0], edge_mode=1, delete_segments_on_fail=True)
    solver = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    solver.v.zero_()
    state, = solver.contact_states
    surf = state.surface
    initial = state.labels.numpy().copy(), state.sizes.numpy().copy()
    pointers = state.labels.ptr, state.sizes.ptr
    assert state.labels.capacity + state.sizes.capacity == 8 * surf.count
    roots, counts = initial
    np.testing.assert_array_equal(np.sort(counts[counts > 0]), [4, 16])
    np.testing.assert_array_equal(roots[:state.split], 0)
    np.testing.assert_array_equal(roots[state.split:], state.split)

    conn = surf.conn.numpy()
    centers = model.nodes[conn].mean(axis=1)
    live = (np.arange(surf.count) < state.split) | (np.abs(centers[:, 0]) > .005)
    assert np.count_nonzero(~live) == 8
    for cycle, nodes in enumerate(conn[~live], start=1):
        _delete(solver, sorted(nodes), cycle)
    np.testing.assert_array_equal(surf.seg_active.numpy(), live)
    assert (state.labels.ptr, state.sizes.ptr) == pointers
    np.testing.assert_array_equal(state.labels.numpy(), roots)
    np.testing.assert_array_equal(state.sizes.numpy(), counts)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("material", ["shell-solid", "solid-shell", "solid-solid"])
@pytest.mark.parametrize("mu", [0., .2])
def test_solid_facets_do_not_emit_edges(
    device: str, precision: str, material: str, mu: float, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if material == "solid-solid":
        model = two_blocks("hex8", "type25", coarse=True).model
    else:
        model = ironing("viscous")
    first, second = (2, 1) if material == "shell-solid" else (1, 2)
    model.contacts[:] = [PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[first]), secondary_surface=ContactSurfaceSpec(part_ids=[second]),
        symmetric=True, penalty_law="linear", formulation="type25", edge_mode=1, friction_coeff=mu,
    )]
    solver = _measure(model, device, precision, monkeypatch)
    state, = solver.contact_states
    if material == "solid-solid":
        assert state.edges is None
    else:
        # Only the 8 by 4 quadrilateral sheet contributes to the table.
        assert len(state.edges.conn) == 8 * 5 + 9 * 4
        assert len(state.edges.parent_indices) == 4 * 8 * 4
