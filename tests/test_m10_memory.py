# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure storage for OpenCourant engine/source/interfaces/intsort/inter7_candidate_pairs.F90 incidence."""

import numpy as np
import pytest
import warp as wp

from miniexp import (
    ContactSurfaceSpec, JohnsonCookMaterial, Model, OutputRequest, Part, PenaltyContact,
    ShellProperty, Solver, SolverConfig, estimate_model_memory,
)


def grid(nx: int, ny: int) -> Model:
    m = Model("self-contact allocation probe")
    x, y = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))
    ids = m.add_nodes(np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))).reshape(x.shape)
    conn = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1)
    m.add_material(JohnsonCookMaterial(1, "steel", 7800., E=210e9, A=250e6, B=450e6, n=.5))
    m.add_property(ShellProperty(1, thickness=.1, n_ipts=2))
    m.add_part(Part(1, "sheet", 1, 1))
    m.add_elements("shell4", 1, conn.reshape(-1, 4))
    m.add_contact(PenaltyContact(ContactSurfaceSpec(), ids.ravel(), self_contact=True,
                                 delete_segments_on_fail=True))
    m.output = OutputRequest(t_end=1.e-6)
    return m


def _measure(m: Model, device: str, precision: str) -> None:
    from warp._src import context

    # Scope the peak to solver setup. The CUDA pool high-water mark is
    # process-wide and would include previous parameterizations.
    with wp.ScopedMemoryTracker("setup", print=False) as tracker:
        tracker.clear()
        solver = Solver(m, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
        wp.synchronize_device(device)
        peak = context.runtime.core.wp_alloc_tracker_get_peak_bytes()
    plan = estimate_model_memory(m, solver.element_blocks, precision)
    f = np.dtype(precision).itemsize
    n = m.num_nodes
    assert solver.mass.dtype == solver.nodal_k_contact.dtype == wp.float64

    def size(*arrays: wp.array) -> int:
        # Warp 1.20.1 exposes allocated bytes as capacity. Compare each
        # allocation with its contiguous typed host view, including vec3.
        for a in arrays:
            assert a.capacity == a.numpy().nbytes
        return sum(a.capacity for a in arrays)

    total = size(solver.nodal_k_contact, solver._contact_kc, solver._contact_horizon,
                 solver.contact_normal_force, solver.contact_friction_force, solver._contact_v_start)
    assert solver.contact_normal_force.dtype == solver.contact_friction_force.dtype == wp.vec3d
    assert solver._contact_v_start.dtype == wp.vec3d
    assert total == n * (72 + 24) + f
    scratch = csr = tree_delta = 0
    for state in solver.contact_states:
        surf = state.surface
        count, slaves = surf.count, len(state.slave_nodes)
        topology = size(surf.excluded_csr_indptr, surf.excluded_csr_indices)
        assert topology == 8 * (n + 1) + 16 * count
        csr += topology
        assert size(surf.conn, surf.seg_active, surf.lower, surf.upper) == 44 * count
        assert size(surf.gap, surf.area, surf.half_thickness, surf.stiffness) == 4*f*count
        assert size(state.deactivations, state.slave_nodes) == 8 + 4*slaves
        assert size(state.initial_count, *(pair for pair, _ in surf.owners)) == 4*slaves + 8*count
        history = size(state.slot_seg_id, state.slot_side, state.slot_ft)
        assert history == (4*slaves*(8 + 3*f) if state.spec.friction_form == "incremental" else 0)
        total += topology + count*(52 + 4*f) + 8 + 8*slaves + history
        scratch = max(scratch, 52*count + 24)
        tree_delta += 4 * (2*count - 1) if device == "cpu" else 0
    # Isolate private tree allocations, which are absent from the Python
    # surface fields. CPU omits CUDA's int32 refit counter on each tree node.
    # The human-readable tracker report rounds large allocations to KiB.
    with wp.ScopedMemoryTracker("self", print=False) as tracker:
        tracker.clear()
        trees = [wp.Bvh(s.surface.lower, s.surface.upper) for s in solver.contact_states]
        for tree in trees:
            tree.rebuild()
        wp.synchronize_device(device)
        native = context.runtime.core.wp_alloc_tracker_get_current_bytes()
    print(f"{device} {precision} N={n} CSR={csr} arrays={total} tree={native} "
          f"resident={total+native} plan={plan.contact_bytes} scratch={plan.temp_init_bytes} setup_peak={peak}")
    assert peak >= total + native
    assert native > 0 and total + native + tree_delta == plan.contact_bytes
    assert plan.temp_init_bytes == max(24*n, scratch)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_multiple_self_contact_surfaces(device: str, precision: str) -> None:
    m = grid(5, 4)
    m.add_contact(PenaltyContact(ContactSurfaceSpec(shell_ids=[1, 2, 3]), [0, 1, 2],
                                 self_contact=True, delete_segments_on_fail=True,
                                 friction_coeff=.2, friction_form="incremental"))
    _measure(m, device, precision)


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("ny", [100, 1000], ids=["10k", "100k"])
def test_self_contact_allocation(device: str, precision: str, ny: int) -> None:
    _measure(grid(100, ny), device, precision)
