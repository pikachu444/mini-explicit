# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free-boundary promotion and removal in the solver deletion pass.

OpenCourant starter/source/interfaces/inter3d1/i25neigh.F:805-818,913-921
and engine/source/interfaces/int25/i25edge_switch.F:75-180.
"""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, PenaltyContact, ShellProperty,
    Solver, SolverConfig,
)
from miniexp.contact._shell_edges import ShellEdges
from miniexp.contact.surface import ContactFacets
from miniexp.model.contact import resolve_contact_directions
from miniexp.model.shell_edges import combine_shells, shell_edges
from miniexp.precision import get_precision
from m105b_helpers import config, crossed, launch, tol
from test_m105b_deletion import _assert_unloaded, _delete


def _fold(*, self_contact: bool = False, delete: bool = True) -> Model:
    """Only the shared crest can meet the upper strip at its current position."""
    model = crossed()
    model.contacts.clear()
    model.add_property(ShellProperty(2, thickness=.09375, n_ipts=2))
    model.add_part(Part(3, "flap", 2, 2))
    model.add_nodes([(-.5, 2., -2.), (1.5, 2., -2.)])
    model.add_elements("shell4", 3, [[1, 0, 8, 9]])
    model.add_inivel([4, 5, 6, 7], vx=.125)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1, 2, 3] if self_contact else [1, 3]),
        secondary_surface=None if self_contact else ContactSurfaceSpec(part_ids=[2]),
        self_contact=self_contact, symmetric=True, formulation="interpolated_gap_linear",
        edge_mode=1, penalty_law="linear", delete_segments_on_fail=delete, stiffness_mode=5,
        vis_n=0., friction_coeff=.25,
    ))
    return model


@pytest.mark.host
def test_nonmanifold_seam() -> None:
    model = _fold()
    apex = model.add_node(0., -1., -1.)
    model.add_elements("tri3", 1, [[0, 1, apex]])
    with pytest.raises(ValueError, match="Non-manifold shell edge"):
        model.validate()


@pytest.mark.host
def test_triangle_closes_to_first_vertex_and_quad_has_no_diagonal() -> None:
    model = _fold()
    apex = model.add_node(0., 3., -3.)
    model.add_elements("tri3", 3, [[9, 8, apex]])
    sides = resolve_contact_directions(model, model.contacts[0], model.build_element_blocks(), model.nodes)
    data = combine_shells(sides[0])
    table = shell_edges(data)
    assert table.conn.shape == (13, 2)
    assert table.parent_indptr.dtype == np.int64
    assert table.parent_indices.dtype == np.int32
    assert table.parent_indices.size == 15
    assert np.count_nonzero(np.diff(table.parent_indptr) == 2) == 2
    for face, row in enumerate(data.conn):
        nodes = row[row >= 0]
        for corner, node in enumerate(nodes):
            e = table.face_edges[face, corner]
            assert e >= 0
            np.testing.assert_array_equal(table.conn[e], sorted([node, nodes[(corner + 1) % len(nodes)]]))
            begin, end = table.parent_indptr[e:e + 2]
            assert face in table.parent_indices[begin:end]
        np.testing.assert_array_equal(table.face_edges[face, len(nodes):], -1)


def test_closed_skin_exposes_only_the_deleted_triangles_neighbors(config: SolverConfig) -> None:
    model = crossed()
    model.element_meshes.clear()
    model.add_elements("tri3", 1, [[0, 1, 2], [1, 0, 4], [2, 1, 4], [0, 2, 4]])
    spec = PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1]), symmetric=True, self_contact=True, edge_mode=1,
        penalty_law="linear", formulation="interpolated_gap_linear",
    )
    blocks = model.build_element_blocks()
    side, = resolve_contact_directions(model, spec, blocks, model.nodes)
    facets = ContactFacets(side.main, spec, blocks, (), get_precision(config.precision),
                           config.device, model.num_nodes)
    edges = ShellEdges(side.main, facets)
    assert len(edges.conn) == 6
    np.testing.assert_array_equal(edges.edge_active.numpy(), 1)
    np.testing.assert_array_equal(edges.edge_free.numpy(), 0)
    live = np.ones(4, dtype=np.int32)
    live[0] = 0
    facets.seg_active.assign(live)
    edges.refresh(facets)
    np.testing.assert_array_equal(edges.edge_active.numpy(), 1)
    np.testing.assert_array_equal(edges.edge_free.numpy(),
                                  np.isin(edges.conn.numpy(), side.main.conn[0, :3]).all(axis=1))
    facets.seg_active.zero_()
    edges.refresh(facets)
    for field in (edges.edge_active, edges.edge_free, edges.edge_gap, edges.edge_stiffness):
        np.testing.assert_array_equal(field.numpy(), 0)


@pytest.mark.parametrize("self_contact", [False, True])
@pytest.mark.parametrize("lose_flap", [False, True])
def test_free_boundary_switch(config: SolverConfig, self_contact: bool, lose_flap: bool) -> None:
    solver = Solver(_fold(self_contact=self_contact), config)
    state, = solver.contact_states
    edges = state.edges
    seam, = np.flatnonzero(np.all(edges.conn.numpy() == [0, 1], axis=1))
    lip, = np.flatnonzero(np.all(edges.conn.numpy() == [4, 5], axis=1))
    launch(solver)
    assert np.diff(edges.parent_indptr.numpy())[seam] == 2
    assert edges.edge_active.numpy()[seam] == 1
    assert edges.edge_free.numpy()[seam] == 0
    assert edges.edge_active.numpy().sum() == 11
    assert edges.edge_free.numpy().sum() == 10
    np.testing.assert_array_equal(state.partner.numpy(), -1)
    _assert_unloaded(solver)

    first, last = [0, 1, 8, 9], [0, 1, 2, 3]
    if not lose_flap:
        first, last = last, first
    _delete(solver, first, 1)
    thickness, modulus = (.125, 128.) if lose_flap else (.09375, 384.)
    raw = thickness * modulus
    assert edges.edge_active.numpy()[seam] == edges.edge_free.numpy()[seam] == 1
    assert edges.edge_gap.numpy()[seam] == thickness / 2
    assert edges.edge_stiffness.numpy()[seam] == raw
    assert edges.edge_free.numpy().sum() == 8
    np.testing.assert_array_equal(edges.edge_free.numpy(), edges.edge_active.numpy())
    # Both sides retain their own material. The paired law halves the series stiffness.
    penetration = .5 * (thickness + .125) - .09375
    expected = .5 * penetration / (1. / raw + 1. / (384. * .125))
    force = solver.contact_normal_force.numpy()
    np.testing.assert_allclose(force[4:8, 2].sum(), expected, rtol=tol(config))
    np.testing.assert_allclose(force[:2, 2].sum(), -expected, rtol=tol(config))
    np.testing.assert_allclose(state.elastic_energy.numpy(), .5 * expected * penetration, rtol=tol(config))
    row, other = sorted([lip, seam]) if self_contact else (lip, seam)
    partner = state.partner.numpy()
    assert np.count_nonzero(partner >= 0) == 1
    assert other in partner[row]
    assert np.linalg.norm(state.traction.numpy()[row]) > 0.

    _delete(solver, last, 2)
    assert edges.edge_active.numpy()[seam] == edges.edge_free.numpy()[seam] == 0
    assert edges.edge_gap.numpy()[seam] == edges.edge_stiffness.numpy()[seam] == 0.
    assert edges.edge_active.numpy().sum() == edges.edge_free.numpy().sum() == 4
    np.testing.assert_array_equal(state.partner.numpy(), -1)
    np.testing.assert_array_equal(state.traction.numpy(), 0.)
    np.testing.assert_array_equal(solver.mass.numpy()[:2], 0.)
    _assert_unloaded(solver)
    launch(solver, 3, .015625, .015625)
    _assert_unloaded(solver)


def test_without_deletion_the_interface_retains_its_initial_seams(config: SolverConfig) -> None:
    solver = Solver(_fold(delete=False), config)
    state, = solver.contact_states
    edges = state.edges
    arrays = (edges.edge_active, edges.edge_free, edges.edge_gap, edges.edge_stiffness)
    initial = [a.numpy().copy() for a in arrays]
    _delete(solver, [0, 1, 8, 9], 1)
    _assert_unloaded(solver)
    for array, before in zip(arrays, initial):
        np.testing.assert_array_equal(array.numpy(), before)


def test_retained_loaded_orphan_still_fails(config: SolverConfig) -> None:
    from test_m105c_partition import _couple

    solver = Solver(_couple(crossed()), config)
    with pytest.raises(RuntimeError, match="free zero-mass node"):
        _delete(solver, [0, 1, 2, 3], 1)


def _remote_deletion(case: str, single: bool) -> tuple[Model, np.ndarray, list[int]]:
    """Put two loaded spots on one sheet and keep the failed facet outside the gap."""
    model = Model()
    model.output = OutputRequest(t_end=2.)
    model.add_material(ElasticMaterial(1, "elastic", 8., E=128., nu=.25))
    model.add_property(ShellProperty(1, thickness=.125, n_ipts=2))
    for pid, name in enumerate(("lower", "upper"), start=1):
        model.add_part(Part(pid, name, 1, 1))

    def panel(pid: int, xs: list[float], ys: list[float], z: float) -> np.ndarray:
        nodes = model.add_nodes([(x, y, z) for y in ys for x in xs]).reshape(len(ys), len(xs))
        model.add_elements("shell4", pid, [
            [row[i], row[i + 1], above[i + 1], above[i]]
            for row, above in zip(nodes, nodes[1:]) for i in range(len(xs) - 1)
        ])
        return nodes

    if case == "end":
        lower = panel(1, [0., 1., 2., 3., 4., 5.], [0., 1.], 0.)
        upper = panel(2, [.5, 1.5], [.25, 1.5, 2.5, 3.5, 4.5], .125)
        lost = lower[:, -2:].ravel()
    else:
        # The two arms touch the bridge only at its near corners. Cutting
        # it makes physically separate strips below the spanning upper plate.
        left = panel(1, [0., 1.], [0., 1., 2.], 0.)
        right = panel(1, [2., 3.], [0., 1., 2.], 0.)
        a, b = model.add_nodes([(1., 3., 0.), (2., 3., 0.)])
        lost = [left[-1, 1], right[-1, 0], b, a]
        model.add_elements("shell4", 1, [lost])
        upper = panel(2, [-.5, 3.5], [.25, .75], .125)
        if case == "fold":
            # A high return connects both plates through the same bridge.
            # Two-surface contact requires disjoint sheets, so leave the roof open.
            c, d, e, f = model.add_nodes([(1., 3., 1.), (2., 3., 1.),
                                          (3.5, .25, 1.), (3.5, .75, 1.)])
            model.add_elements("shell4", 1, [[a, b, d, c]])
            model.add_elements("shell4", 2, [[upper[0, 1], e, f, upper[1, 1]]])
            if single:
                model.add_elements("shell4", 1, [[e, f, d, c]])
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1, 2] if single else [1]),
        secondary_surface=None if single else ContactSurfaceSpec(part_ids=[2]),
        symmetric=True, self_contact=single, formulation="type25", edge_mode=1,
        penalty_law="linear", stiffness=8., vis_n=0., delete_segments_on_fail=True,
    ))
    return model, upper.ravel(), sorted(lost)


@pytest.mark.parametrize("single", [False, True], ids=["pair", "self"])
@pytest.mark.parametrize("case", ["end", "bridge", "fold"])
def test_remote_deletion_preserves_contact_work(config: SolverConfig, case: str, single: bool) -> None:
    model, upper, lost = _remote_deletion(case, single)
    solver = Solver(model, config)
    state, = solver.contact_states
    labels, sizes = state.labels.numpy().copy(), state.sizes.numpy().copy()
    if case == "end":
        np.testing.assert_array_equal(np.sort(sizes[sizes > 0]), [4, 5])
    if single and case == "fold":
        assert np.count_nonzero(sizes) == 1
    # With a single folded sheet the two arms contribute half each and
    # the upper plate contributes half of one spring shared by both arms.
    peak = .375 if single and case == "fold" else .25
    xyz = model.nodes
    heights = np.linspace(.125, .09375, 33)

    def integrate(leg: np.ndarray) -> float:
        reactions = []
        for z in leg:
            xyz[upper, 2] = z
            solver.x.assign(xyz)
            launch(solver)
            force = solver.contact_normal_force.numpy()
            np.testing.assert_array_equal(force[lost], 0.)
            reactions.append(force[upper, 2].sum())
        samples = np.asarray(reactions)
        return float(.5 * (samples[1:] + samples[:-1]) @ np.diff(leg))

    loading = integrate(heights)
    before = solver.contact_normal_force.numpy().copy()
    assert before[upper, 2].sum() == pytest.approx(peak, rel=tol(config))
    # The contact must span two loaded regions, even for a single spring.
    if case != "end":
        for side in (xyz[:, 0] < 1.5, xyz[:, 0] > 1.5):
            assert before[side & (xyz[:, 2] == 0.), 2].sum() == pytest.approx(-.5 * peak, rel=tol(config))
    energy = state.elastic_energy.numpy().item()
    assert energy == pytest.approx(.5 * peak * (.125 - .09375), rel=tol(config))
    assert loading == pytest.approx(-energy, rel=tol(config))

    _delete(solver, lost, 1)
    assert np.count_nonzero(state.surface.seg_active.numpy() == 0) == 1
    np.testing.assert_array_equal(state.labels.numpy(), labels)
    np.testing.assert_array_equal(state.sizes.numpy(), sizes)
    np.testing.assert_allclose(solver.contact_normal_force.numpy(), before, atol=tol(config) * peak, rtol=0.)
    assert state.elastic_energy.numpy().item() == pytest.approx(energy, rel=tol(config))

    unloading = integrate(heights[::-1])
    assert abs(loading + unloading) < tol(config) * energy
    _assert_unloaded(solver)
