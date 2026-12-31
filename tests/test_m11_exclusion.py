# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""TYPE24/25 tied-pair filtering, including reverse queries and zero-weight corners."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from miniexp import (
    ContactSurfaceSpec, Model, OutputRequest, PenaltyContact, Solver, SolverConfig, estimate_model_memory,
)
from miniexp.model.contact import resolve_contact_directions
from test_m9_parser import _read
from test_m105a_parser import _cards
from test_m105a_physics import _brick, _probe, _solid
from test_m11_mapping import _read as _read_tie


@pytest.mark.host
@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("irem", [0, 1])
def test_irem_defaults(tmp_path: Path, number: int, irem: int) -> None:
    ids = f"7 6 0 {irem}" if number == 24 else f"7 6 0 0 0 {irem}"
    spec, = _read(tmp_path, _cards(number, [ids])).contacts
    assert spec.exclude_tied_pairs is True
    spec.exclude_tied_pairs = False
    with pytest.raises(ValueError, match="exclude_tied_pairs"):
        spec._validate_options()


@pytest.mark.host
@pytest.mark.parametrize("number", [24, 25])
@pytest.mark.parametrize("irem", [0, 1])
def test_reader_combines_tie_and_symmetric_contact(tmp_path: Path, number: int, irem: int) -> None:
    ids = f"8 7 0 {irem}" if number == 24 else f"8 7 0 0 0 {irem} 0 1"
    model = _read_tie(tmp_path, f"3 7\n/SURF/SEG/8\nupper\n1 22 21 20 19\n/INTER/TYPE{number}/8\ncontact\n{ids}")
    spec, = model.contacts
    directions = resolve_contact_directions(model, spec, model.build_element_blocks(), model.nodes)
    assert len(directions) == 2
    for direction in directions:
        ptr, ids = direction.pair_exclusions
        for n in direction.spec.slave_nodes:
            np.testing.assert_array_equal(ids[ptr[n]:ptr[n + 1]], [0])


def _interface(number: int, count: int, swap: bool, edge: int) -> Model:
    from miniexp.model import TiedContact

    model = _solid()
    lower = _brick(model, -1., 0.)
    upper = _brick(model, 0., 1.)
    main = ContactSurfaceSpec(segments=[lower[4:]])
    other = ContactSurfaceSpec(segments=[upper[:4][::-1]])
    if count:
        model.add_tie(TiedContact(upper[:count], main))
    if swap:
        main, other = other, main
    model.add_contact(PenaltyContact(
        surface=main, secondary_surface=other, symmetric=True,
        formulation=f"type{number}", penalty_law="linear", stiffness=128.,
        edge_mode=edge, friction_coeff=.25, vis_n=0.,
    ))
    return model


@pytest.mark.host
@pytest.mark.parametrize("number,edge", [(24, 0), (25, 0), (25, 1)])
@pytest.mark.parametrize("swap", [False, True])
def test_tied_pair_membership(number: int, edge: int, swap: bool) -> None:
    model = _interface(number, 1, swap, edge)
    spec, = model.contacts
    directions = resolve_contact_directions(model, spec, model.build_element_blocks(), model.nodes)
    assert len(directions) == 2
    for direction in directions:
        ptr, ids = direction.pair_exclusions
        removed = {int(n) for n in direction.spec.slave_nodes if 0 in ids[ptr[n]:ptr[n + 1]]}
        # Node 8 is exactly over node 4, but all four corners are connected.
        assert removed == ({8} if 8 in direction.spec.slave_nodes else {4, 5, 6, 7})


@pytest.mark.host
def test_unverified_dependent_penalty_rejected() -> None:
    model = _interface(25, 1, False, 1)
    model.contacts[0].surface = ContactSurfaceSpec(segments=[[0, 3, 2, 1]])
    with pytest.raises(ValueError, match="dependent tied node"):
        model.contacts[0].validate(model)


@pytest.mark.parametrize("number,edge", [(24, 0), (25, 0), (25, 1)])
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("swap", [False, True])
def test_no_double_contact_or_swept_limit(
    device: str, precision: str, number: int, edge: int, swap: bool,
) -> None:
    cfg = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    for count in (0, 1, 4):
        model = _interface(number, count, swap, edge)
        solver = _probe(model, cfg)
        # Challenge the filter independently of drift restoration. The tied
        # corners would carry load and the relative speed limits the swept dt
        # if either direction forgets the exclusions.
        x = solver.x.numpy().copy()
        x[8:, 2] -= 1. / 128.
        solver.x.assign(x)
        v = np.zeros_like(x)
        v[8:, 2] = -1.
        solver.v.assign(v)
        solver.dt_min_buf.fill_(1.e4)
        solver._launch_contacts(1, 0., 0., 1.)
        assert solver.status_buf.numpy()[0] == 0
        state, = solver.contact_states
        if count:
            # Subtract each standalone plan to isolate the new combined CSR.
            def planned(m: Model) -> int:
                return estimate_model_memory(m, m.build_element_blocks(), precision).contact_bytes

            only_tie = _interface(number, count, swap, edge)
            only_tie.contacts.clear()
            extra = planned(model) - planned(only_tie) - planned(_interface(number, 0, swap, edge))
            assert extra == sum(d.pair_ptr.capacity + d.pair_ids.capacity for d in state.directions)
        force = solver.contact_normal_force.numpy()
        if count == 4:
            for array in (force, solver.contact_friction_force.numpy(), solver.nodal_k_contact.numpy(),
                          solver._contact_kc.numpy(), state.elastic_energy.numpy()):
                np.testing.assert_array_equal(array, 0.)
            assert solver.dt_min_buf.numpy().item() == 1.e4
        else:
            assert solver.dt_min_buf.numpy().item() < 1.
            assert np.all(force[8 + count:12, 2] > 0.)
            if count:
                np.testing.assert_array_equal(force[8], 0.)
        if edge:
            assert state.edges is None  # no shell rim or friction slots on solid skins


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("number,edge", [(24, 0), (25, 1)])
def test_excluded_window_preserves_tied_motion(device: str, precision: str, number: int, edge: int) -> None:
    cfg = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    dt = 1. / 1024.
    results = []
    for with_window in (False, True):
        model = _interface(number, 4, False, edge)
        model.add_load([8], fz=-16.)
        model.output = OutputRequest(t_end=8 * dt, dt_max=dt)
        if with_window:
            normal = estimate_model_memory(model, model.build_element_blocks(), precision)
            model.contacts[0].t_start = 2.25 * dt
            model.contacts[0].t_stop = 6.75 * dt
        else:
            model.contacts.clear()
        solver = Solver(model, cfg)
        if with_window:
            assert solver._contact_events == []
            assert solver._prior_n is solver.contact_normal_force
            assert solver._prior_t is solver.contact_friction_force
            assert solver.resource_plan.estimate.contact_bytes == normal.contact_bytes
        result = solver.run()
        assert result.reached_t_end and result.cycles == 8
        results.append(result)
    baseline, combined = results
    assert baseline.v[8, 2] < 0.
    tol = 1.e-5 if precision == "float32" else 1.e-10
    np.testing.assert_allclose(combined.v, baseline.v, rtol=tol, atol=tol * abs(baseline.v[8, 2]))
    np.testing.assert_allclose(combined.x, baseline.x, rtol=0., atol=tol)


@pytest.mark.parametrize("number,edge", [(24, 0), (25, 1)])
@pytest.mark.parametrize("swap", [False, True])
def test_partially_excluded_interface_keeps_window(device: str, number: int, edge: int, swap: bool) -> None:
    dt = 1. / 1024.
    model = _interface(number, 1, swap, edge)
    model.output = OutputRequest(t_end=8 * dt, dt_max=dt)
    normal = estimate_model_memory(model, model.build_element_blocks(), "float64")
    model.contacts[0].t_start = 2.25 * dt
    model.contacts[0].t_stop = 6.75 * dt
    solver = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    assert solver._contact_events == [2.25 * dt, 6.75 * dt]
    extra = solver.resource_plan.estimate.contact_bytes - normal.contact_bytes
    assert extra == solver._prior_n.capacity + solver._prior_t.capacity == 48 * model.num_nodes
    result = solver.run()
    assert result.reached_t_end and result.cycles == 10
