# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check edge CSR, live fields, history, ownership and native tree allocations."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from m105b_helpers import config, crossed
from miniexp import Part, Solver, SolverConfig, estimate_model_memory


@pytest.mark.host
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_multiple_interfaces_share_nodal_storage_and_rebuild_scratch(precision: str) -> None:
    model = crossed()
    blocks = model.build_element_blocks()
    standalone = estimate_model_memory(model, blocks, precision)
    second = crossed(self_contact=True, delete_segments_on_fail=True)
    combined = estimate_model_memory(second, second.build_element_blocks(), precision)
    model.add_contact(second.contacts[0])
    both = estimate_model_memory(model, blocks, precision)
    shared = model.num_nodes * (3 + 9) * 8 + np.dtype(precision).itemsize
    assert both.contact_bytes == standalone.contact_bytes + combined.contact_bytes - shared
    assert both.temp_init_bytes == max(standalone.temp_init_bytes, combined.temp_init_bytes)


@pytest.mark.parametrize("self_contact", [False, True], ids=["pair", "self"])
@pytest.mark.parametrize("delete", [False, True], ids=["retain", "delete"])
@pytest.mark.parametrize("form", ["viscous", "incremental"])
@pytest.mark.parametrize("multiple", [False, True], ids=["single", "multi"])
def test_edge_storage(
    config: SolverConfig, self_contact: bool, delete: bool, form: str, multiple: bool,
) -> None:
    from warp._src import context

    model = crossed(self_contact=self_contact, delete_segments_on_fail=delete,
                    friction_form=form, friction_coeff=.2, t_start=.5)
    # An unselected neighbor is a second deletion parent on the lower rim.
    model.add_part(Part(3, "extension", 1, 1))
    i, j = model.add_nodes([(-.5, 0., -4.), (1.5, 0., -4.)])
    model.add_elements("shell4", 3, [[3, 2, j, i]])
    if multiple:
        model.add_contact(crossed(self_contact=not self_contact, delete_segments_on_fail=not delete).contacts[0])
    if not delete:
        # Make packing scratch dominate LBVH rebuild scratch in single precision.
        ids = model.add_nodes(np.zeros((16, 3)))
        model.add_point_mass(ids, 1.)
    plan = estimate_model_memory(model, model.build_element_blocks(), config.precision)
    solver = Solver(model, config)
    trees = solver.contact_states
    assert len(trees) == 1 + multiple
    for edge in trees:
        count = len(edge.conn)
        if edge.spec.delete_segments_on_fail:
            assert len(edge.parent_indices) == count + 1
        history = edge.spec.friction_coeff and edge.spec.friction_form == "incremental"
        assert len(edge.history_ids) == (count if history else 0)

    # Owners reference element activity buffers already in element storage.
    arrays = [solver.nodal_k_contact, solver._contact_kc, solver._contact_horizon,
              solver.contact_normal_force, solver.contact_friction_force, solver._contact_v_start,
              solver._prior_n, solver._prior_t, solver._wall_bounds]
    scratch = 24 * model.num_nodes
    if config.precision == "float32":
        scratch += 8 * max(len(edge.conn) for edge in trees)
    for obj in trees:
        arrays.extend(a for a in vars(obj).values() if isinstance(a, wp.array))
    for a in arrays:
        assert a.capacity == a.numpy().nbytes
    resident = sum(a.capacity for a in {a.ptr: a for a in arrays if a.capacity}.values())

    # Native allocations cannot be enumerated through Python array attributes.
    # Duplicate the trees in isolation and exercise their in-place rebuilds.
    with wp.ScopedMemoryTracker("edges", print=False) as tracker:
        tracker.clear()
        copies = [wp.Bvh(tree.lower, tree.upper) for tree in trees]
        for tree in copies:
            tree.rebuild()
        wp.synchronize_device(solver.device)
        native = context.runtime.core.wp_alloc_tracker_get_current_bytes()
        peak = context.runtime.core.wp_alloc_tracker_get_peak_bytes()
    sizes = [len(tree.lower) for tree in trees]
    rebuild = 52 * max(sizes) + 24
    if solver.device != "cpu":
        # In-place LBVH rebuilds reuse the stream's radix-sort cache created
        # during solver setup. All private tree buffers remain resident.
        assert peak - native == rebuild
    # Device-neutral planning reserves CUDA's additional int32 refit counters.
    counters = sum(4 * (2 * n - 1) for n in sizes) if solver.device == "cpu" else 0
    assert native > 0
    assert plan.contact_bytes - counters - native - resident == 0
    assert plan.temp_init_bytes == max(scratch, rebuild)
