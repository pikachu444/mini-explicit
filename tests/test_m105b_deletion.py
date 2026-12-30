# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Physical edge lifetime through the solver's actual deletion/reassembly path.

OpenCourant engine/source/interfaces/interf/check_edge_state.F
and engine/source/interfaces/int11/i11for3.F:246-353,1463-1504.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from miniexp.model.edge_contact import EMPTY_EDGE_HISTORY, resolve_edges
from m105b_helpers import config, crossed, launch, tol
from miniexp import (
    ContactSurfaceSpec, Model, Part, ShellProperty, Solver, SolverConfig, STATUS_OK,
)


def _delete(solver: Solver, nodes: list[int], cycle: int) -> None:
    """Inject one parent failure just before the normal contact launch."""
    matches = 0
    for _, state in solver.block_states:
        hit = np.all(np.sort(state.block.conn, axis=1) == nodes, axis=1)
        matches += int(hit.sum())
        if hit.any():
            active = state.active.numpy().copy()
            active[hit] = 0
            state.active.assign(active)
    assert matches == 1
    status = solver.status_buf.numpy().copy()
    status[2] = 1
    solver.status_buf.assign(status)
    dt = .015625
    launch(solver, cycle, dt, dt)
    # The pre-reassembly pass must neither advance history nor apply a kick.
    np.testing.assert_array_equal(solver.f.numpy(), 0.)
    assert solver._check_status_or_raise(cycle, cycle * dt, dt, dt, dt12=dt) == STATUS_OK


def _assert_unloaded(solver: Solver) -> None:
    for array in (solver.contact_normal_force, solver.contact_friction_force, solver.f,
                  solver.nodal_k_contact, solver.contact_states[0].elastic_energy):
        np.testing.assert_array_equal(array.numpy(), 0.)


@pytest.mark.parametrize("secondary", [False, True])
@pytest.mark.parametrize("self_contact", [False, True])
def test_line_deletion_clears_both_sides_of_history(
    config: SolverConfig, secondary: bool, self_contact: bool,
) -> None:
    model = crossed(delete_segments_on_fail=True, friction_coeff=.25, friction_form="incremental",
                    self_contact=self_contact)
    model.add_inivel([4, 5, 6, 7], vx=1.)
    solver = Solver(model, config)
    state = solver.contact_states[0]
    launch(solver)
    launch(solver, 1, .015625)
    assert np.count_nonzero(state.history_ids.numpy() != EMPTY_EDGE_HISTORY) == 1 + self_contact
    assert np.linalg.norm(state.history_force.numpy()) > 0.
    lost = [4, 5, 6, 7] if secondary else [0, 1, 2, 3]
    _delete(solver, lost, 2)
    np.testing.assert_array_equal(solver.mass.numpy()[lost], 0.)
    np.testing.assert_array_equal(state.active.numpy(), ~np.isin(state.conn.numpy()[:, 0], lost))
    np.testing.assert_array_equal(state.history_ids.numpy(), EMPTY_EDGE_HISTORY)
    np.testing.assert_array_equal(state.history_force.numpy(), 0.)
    assert np.isfinite(state.lower.numpy()).all() and np.isfinite(state.upper.numpy()).all()
    _assert_unloaded(solver)
    launch(solver, 3, .015625, .015625)
    _assert_unloaded(solver)


@pytest.mark.parametrize("self_contact", [False, True])
def test_deleting_one_partner_preserves_the_other_shear(config: SolverConfig, self_contact: bool) -> None:
    model = crossed(delete_segments_on_fail=True, friction_coeff=.25, friction_form="incremental",
                    self_contact=self_contact)
    model.add_elements("shell4", 1, [model.add_nodes(model.nodes[:4] + [0., -1., 0.])])
    model.add_inivel([4, 5, 6, 7], vx=.125)
    solver = Solver(model, config)
    state = solver.contact_states[0]
    launch(solver)
    launch(solver, 1, .015625)
    assert np.count_nonzero(state.history_ids.numpy() != EMPTY_EDGE_HISTORY) == 2 * (1 + self_contact)
    shear = solver.contact_friction_force.numpy()[8:].copy()
    assert np.linalg.norm(shear) > 0.
    solver.v.zero_()
    _delete(solver, [0, 1, 2, 3], 2)
    np.testing.assert_array_equal(solver.f.numpy()[:4], 0.)
    np.testing.assert_allclose(solver.contact_friction_force.numpy()[8:], shear, rtol=tol(config))
    ids = state.history_ids.numpy()
    valid = ids != EMPTY_EDGE_HISTORY
    assert valid.sum() == 1 + self_contact
    active = state.active.numpy()
    assert np.all(active[ids[valid]] == 1) and np.all(active[valid.any(axis=1)] == 1)
    np.testing.assert_array_equal(state.history_force.numpy()[~valid], 0.)


@pytest.mark.host
@pytest.mark.parametrize("thickness,expected_k", [(.0625, 16.), (.125, 48.), (.25, 96.)])
def test_unselected_shell_contributes_reference_properties(thickness: float, expected_k: float) -> None:
    # I11COQ chooses the thickest sheet containing both nodes. At equal
    # thickness the neighbor's higher modulus wins, even outside the line.
    model = crossed(gap_min=0.)
    model.add_property(ShellProperty(2, thickness=thickness, n_ipts=2))
    model.add_part(Part(3, "neighbor", 2, 2))
    model.add_nodes([(-.5, 2., -2.), (1.5, 2., -2.)])
    model.add_elements("shell4", 3, [[1, 0, 8, 9]])
    edges = resolve_edges(model, model.contacts[0])
    ridge, = np.flatnonzero(np.all(edges.conn == [0, 1], axis=1))
    assert edges.stiffness[ridge] == expected_k
    np.testing.assert_allclose(2. * edges.gap, (7. * .125 + max(.125, thickness)) / 8.)


@pytest.mark.parametrize("selected", [False, True])
def test_line_loses_shared_edge_on_first_parent_deletion(config: SolverConfig, selected: bool) -> None:
    # The ridge is a boundary of part 1. Both shells support it physically,
    # even if the second one does not participate in either line selection.
    model = crossed(delete_segments_on_fail=True, friction_coeff=.25, friction_form="incremental")
    model.add_part(Part(3, "fold", 1, 1))
    model.add_nodes([(-.5, 2., -2.), (1.5, 2., -2.)])
    model.add_elements("shell4", 3, [[1, 0, 8, 9]])
    if selected:
        model.contacts[0] = replace(model.contacts[0], secondary_surface=ContactSurfaceSpec(part_ids=[2, 3]))
    model.add_inivel([4, 5, 6, 7], vx=.5)
    solver = Solver(model, config)
    state = solver.contact_states[0]
    ridge, = np.flatnonzero(np.all(state.conn.numpy() == [0, 1], axis=1))
    assert np.diff(state.parent_indptr.numpy())[ridge] == 2
    launch(solver)
    launch(solver, 1, .015625)
    assert np.linalg.norm(state.history_force.numpy()) > 0.
    _delete(solver, [0, 1, 8, 9], 2)
    assert (solver.mass.numpy()[:2] > 0.).all()
    assert state.active.numpy()[ridge] == 0
    np.testing.assert_array_equal(state.history_ids.numpy(), EMPTY_EDGE_HISTORY)
    np.testing.assert_array_equal(state.history_force.numpy(), 0.)
    _assert_unloaded(solver)


@pytest.mark.parametrize("diagonal", [False, True])
def test_only_perimeter_incidence_counts_as_a_parent(config: SolverConfig, diagonal: bool) -> None:
    model = crossed(delete_segments_on_fail=True, friction_coeff=.25, friction_form="incremental")
    model.add_part(Part(3, "neighbor", 1, 1))
    if diagonal:
        # Nodes 0 and 1 are opposite corners of this unselected quad.
        model.add_nodes([(.5, 1., 0.), (.5, -1., 0.)])
        face = [0, 8, 1, 9]
    else:
        model.add_nodes([(-1.5, 0., 0.), (-1.5, 1., 0.), (-.5, 1., 0.)])
        face = [0, 8, 9, 10]
    model.add_elements("shell4", 3, [face])
    model.add_inivel([4, 5, 6, 7], vx=.125)
    solver = Solver(model, config)
    state = solver.contact_states[0]
    ridge, = np.flatnonzero(np.all(state.conn.numpy() == [0, 1], axis=1))
    assert np.diff(state.parent_indptr.numpy())[ridge] == 1
    launch(solver)
    launch(solver, 1, .015625)
    force = solver.contact_normal_force.numpy().copy()
    shear = solver.contact_friction_force.numpy().copy()
    assert force[5, 2] > 0. and shear[5, 0] < 0.
    solver.v.zero_()
    _delete(solver, sorted(face), 2)
    assert state.active.numpy()[ridge] == 1
    np.testing.assert_allclose(solver.contact_normal_force.numpy(), force, rtol=tol(config))
    np.testing.assert_allclose(solver.contact_friction_force.numpy(), shear, rtol=tol(config))


@pytest.mark.parametrize("reason", ["singular", "distance", "stiffness"])
def test_secondary_cutoff_is_permanent_and_reported(config: SolverConfig, reason: str) -> None:
    dt_min = {"singular": 0., "distance": .002, "stiffness": 1.}[reason]
    model = crossed(interface_id=91, dt_min=dt_min)
    if reason == "singular":
        # One valid partner and one beyond p=.9g, with a well-defined normal.
        # Reject the whole secondary before scattering either reaction.
        nodes = model.add_nodes(model.nodes[:4] + [0., -1., .09375 - .0078125])
        model.add_elements("shell4", 1, [nodes])
    elif reason == "distance":
        model.add_inivel([4, 5, 6, 7], vz=-32.)
    solver = Solver(model, config)
    launch(solver)
    state = solver.contact_states[0]
    count, index = state.deactivations.numpy()
    assert count == 1 and state.active.numpy()[index] == 0
    np.testing.assert_array_equal(state.conn.numpy()[index], [4, 5])
    _assert_unloaded(solver)
    launch(solver, 1, .015625)
    _assert_unloaded(solver)
    with pytest.warns(RuntimeWarning):
        event, = solver._collect_contact_deactivations()
    assert (event.interface_id, event.count, event.edge_node_ids) == (91, 1, (5, 6))


@pytest.mark.parametrize("reason", ["singular", "distance", "stiffness"])
def test_cutoff_checks_both_candidates_at_shared_corner(config: SolverConfig, reason: str) -> None:
    # Both 45 and 47 reach the same point on 01. Skipping either spring
    # during the probe would let it apply a spurious impulse at first contact.
    dt_min = {"singular": 0., "distance": .002, "stiffness": 1.}[reason]
    model = crossed(dt_min=dt_min, distance=.0078125 if reason == "singular" else .09375)
    if reason == "distance":
        model.add_inivel([4, 5, 6, 7], vz=-32.)
    solver = Solver(model, config)
    x = solver.x.numpy().copy()
    x[4:, 1] += 1.5
    solver.x.assign(x)
    state = solver.contact_states[0]
    for cycle in range(2):
        launch(solver, cycle, .015625 if cycle else 0.)
        _assert_unloaded(solver)
        assert state.deactivations.numpy()[0] == 2
        np.testing.assert_array_equal(state.conn.numpy()[state.active.numpy() == 0], [[4, 5], [4, 7]])
        assert np.isin(state.active.numpy(), [0, 1]).all()


def test_self_cutoff_is_symmetric_under_node_permutation(config: SolverConfig) -> None:
    # A crosses B at x=0 and C at x=.75. Only B approaches fast enough
    # for the distance cutoff. Keeping A would leave a loaded A-C pair.
    source = crossed(self_contact=True, dt_min=.002)
    a, b = np.split(source.nodes, 2)
    panels = (a, b, b + [.75, 0., 0.])
    for order in permutations(range(3)):
        model = Model()
        model.output = source.output
        model.add_property(source.properties[1])
        for pid in (1, 2):
            model.add_material(source.materials[pid])
            model.add_part(source.parts[pid])
        expected = set()
        for panel in order:
            nodes = model.add_nodes(panels[panel])
            if panel in (0, 1):
                expected.add(tuple(nodes[:2]))
            model.add_elements("shell4", 1 if panel == 0 else 2, [nodes])
            if panel == 1:
                model.add_inivel(nodes, vz=-32.)
        model.add_contact(source.contacts[0])
        solver = Solver(model, config)
        launch(solver)
        state = solver.contact_states[0]
        removed = state.conn.numpy()[state.active.numpy() == 0]
        assert set(map(tuple, removed)) == expected
        assert state.deactivations.numpy()[0] == 2
        _assert_unloaded(solver)
