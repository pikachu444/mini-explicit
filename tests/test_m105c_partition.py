# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent geometric and work checks for the common shell potential."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from m105b_helpers import config, crossed, launch, tol
from miniexp import ContactSurfaceSpec, Model, Part, PenaltyContact, ShellProperty, Solver, SolverConfig
from miniexp.io.rad import load_rad
from miniexp.solver import (
    ENERGY_CONTACT_NORMAL, STATUS_CONTACT_EDGE, STATUS_CONTACT_NUMERICS, STATUS_CONTACT_OVERFLOW,
)
from test_m105b_physics import _five_crossings

G, H, K = .125, .09375, 8.


def _couple(model: Model, *, mu: float = 0., single: bool = False) -> Model:
    model.contacts.clear()
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1, 2] if single else [1]),
        secondary_surface=None if single else ContactSurfaceSpec(part_ids=[2]),
        symmetric=True, self_contact=single, formulation="interpolated_gap_linear",
        penalty_law="linear", stiffness=K, vis_n=0., friction_coeff=mu, edge_mode=1,
    ))
    return model


def _probe(length: float, mu: float = 0.) -> Model:
    # A triangle recedes sharply behind its tip. The projected tip moves
    # over a square, across either boundary and around its lower corner.
    model = crossed()
    model.element_meshes.clear()
    model._nodes[0][:] = [[0, 0, 0], [length, 0, 0], [length, length, 0], [0, length, 0]]
    model._nodes[1] = np.array([[0, 0, H], [.125, 0, H + 1.], [0, .125, H + 1.]])
    model.add_elements("shell4", 1, [[0, 1, 2, 3]])
    model.add_elements("tri3", 2, [[4, 5, 6]])
    model.add_inivel([4, 5, 6], vx=1.)
    return _couple(model, mu=mu)


@pytest.mark.parametrize("ratio", [.5, 1., 2., 4.])
def test_face_edge_vertex_loop(config: SolverConfig, ratio: float) -> None:
    model = _probe(ratio * G)
    solver = Solver(model, config)
    state, = solver.contact_states
    xyz = model.nodes
    # Asymmetric path. Split exactly at feature changes and integrate F.dx
    # by Gauss quadrature. Each individual leg must also recover -delta U.
    u = 1. / 32.
    path = u * np.array([[1, .5, 0], [0, .5, 0], [-1, .5, 0], [-1, 0, 0],
                         [-1, -.75, .25], [0, -.75, .25], [1, -.75, .25],
                         [1, 0, 0], [1, .5, 0]])

    def response(point: np.ndarray, dt: float) -> tuple[np.ndarray, float]:
        x = xyz.copy()
        x[4:] += point
        solver.x.assign(x)
        launch(solver, cycle=1, dt=dt)
        r = np.array([min(point[0], 0.), min(point[1], 0.), H + point[2]])
        d = np.linalg.norm(r)
        force = solver.contact_normal_force.numpy()
        value = force[4:].sum(axis=0)
        energy = state.elastic_energy.numpy().item()
        np.testing.assert_allclose(value, K * (G - d) * r / d, atol=tol(config) * K * G, rtol=0.)
        np.testing.assert_allclose(force.sum(axis=0), 0., atol=tol(config))
        np.testing.assert_allclose(np.cross(x, force).sum(axis=0), 0., atol=tol(config))
        assert energy == pytest.approx(.5 * K * (G - d)**2, abs=tol(config) * K * G**2)
        return value, energy

    points, weights = np.polynomial.legendre.leggauss(8)
    net = 0.
    previous = response(path[0], 0.)[1]
    for i, (a, b) in enumerate(zip(path, path[1:])):
        step = (b - a) / 2.
        dt = 2.**(-6 if i % 2 else -13)
        work = sum(w * (response(a + (1. + t) * step, dt)[0] @ step) for t, w in zip(points, weights))
        current = response(b, dt)[1]
        assert abs(work + current - previous) < tol(config) * K * (G - H)**2
        net += work
        previous = current
    print(f"{config.device} {config.precision} L/g={ratio} loop={net:.10g} J")
    assert abs(net) < tol(config) * K * (G - H)**2


@pytest.mark.parametrize("ratio", [.5, 1., 2., 4.])
def test_edge_refinement(config: SolverConfig, ratio: float) -> None:
    model = _couple(crossed())
    for side, panel in enumerate(model._nodes):
        panel[:, side] = .5 * ratio * G * np.array([-1., 1., 1., -1.])
    solver = Solver(model, config)
    x = model.nodes
    for p in (G / 8, G / 4):
        x[4:, 2] += G - p - x[4, 2]
        solver.x.assign(x)
        launch(solver)
        f = solver.contact_normal_force.numpy()
        np.testing.assert_allclose(f[4:6, 2] / p, .5 * K, rtol=tol(config))
        assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(.5 * K * p**2)


@pytest.mark.parametrize("angle,offset", [(60., 5.), (35., 0.), (0., 0.), (1.e-6, 0.)])
def test_translated_endpoint_drift(config: SolverConfig, angle: float, offset: float) -> None:
    # Repeated floating point x += dt*v, with a grazing endpoint and the
    # original 0.25 N reaction. No face or edge spring can switch on top.
    model = _couple(crossed())
    direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle)), 0.])
    panel = model._nodes[1]
    panel[:2] = [[0., 0., H], 2. * direction + [0., 0., H]]
    panel[2:] = panel[1::-1] + [0., 0., 2.]
    for panel in model._nodes:
        panel[:, :2] += offset
    solver = Solver(model, config)
    positions = solver.x.numpy().copy()
    drift = np.asarray([.0013, .00071, 0.], dtype=config.precision)
    reactions = []
    for i in range(65):
        solver.x.assign(positions)
        launch(solver, i, 1.e-3)
        reactions.append(solver.contact_normal_force.numpy()[4:].sum(axis=0))
        positions += drift
    np.testing.assert_allclose(reactions, np.tile([0., 0., .25], (65, 1)), atol=tol(config), rtol=0.)


def test_near_parallel_minimum(device: str) -> None:
    model = _couple(crossed())
    for points, panel, dz in [
        ([(4., 4., H), (3., 3., H)], model._nodes[1], 2.),
        ([(3. + 2.**-51, 3., 0.), (3.25, 3.25, 2.**-50)], model._nodes[0], -2.),
    ]:
        panel[:2] = points
        panel[2:] = panel[1::-1] + [0., 0., dz]
    solver = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    launch(solver)
    assert solver.contact_states[0].minimum_distance.numpy().item() == pytest.approx(H, abs=1.e-14)
    assert solver.contact_normal_force.numpy()[4:, 2].sum() == pytest.approx(.25, abs=1.e-13)


def test_slip_through_rim(config: SolverConfig) -> None:
    model = _probe(G, mu=.25)
    solver = Solver(model, config)
    x = model.nodes
    for v in (1.e-4, 0., -1.e-4, 0., 1.e-4):
        x[4:, 0] = model.nodes[4:, 0] + .03125
        x[4:, 1] = model.nodes[4:, 1] + v
        solver.x.assign(x)
        launch(solver, cycle=2, dt=.01)
        f = solver.contact_friction_force.numpy()
        p = G - np.hypot(H, min(v, 0.))
        np.testing.assert_allclose(f[4:].sum(axis=0), [-.25 * K * p, 0., 0.], atol=tol(config))
        np.testing.assert_allclose(f.sum(axis=0), 0., atol=tol(config))


def test_pair_history_does_not_clone_on_split(config: SolverConfig) -> None:
    model = _couple(crossed(), mu=.25)
    model.add_elements("shell4", 1, [model.add_nodes(model.nodes[:4] + [0., -.5, -.25])])
    model.add_inivel([4, 5, 6, 7], vx=1.)
    solver = Solver(model, config)
    state, = solver.contact_states
    x = model.nodes
    # Two independent contacts on the same secondary lip. The second
    # has a different preload and cannot inherit the first traction.
    for cycle, (z, count) in enumerate([(-.25, 1), (-.25, 1), (-.015625, 2), (-.25, 1)]):
        x[8:, 2] = x[:4, 2] + z
        solver.x.assign(x)
        launch(solver, cycle, .01)
        ids = state.partner.numpy()
        row, = np.flatnonzero((ids >= 0).any(axis=1))
        assert len(np.unique(ids[row][ids[row] >= 0])) == count
        occupied = ids >= 0
        np.testing.assert_allclose(np.sort(state.traction.numpy()[occupied, 0]),
                                   [-.0625, -.03125][:count], atol=tol(config))
        np.testing.assert_array_equal(state.traction.numpy()[~occupied], 0.)
    x[4:8, 2] += .25
    solver.x.assign(x)
    launch(solver, 4, .01)
    np.testing.assert_array_equal(state.partner.numpy(), -1)
    np.testing.assert_array_equal(state.traction.numpy(), 0.)


@pytest.mark.parametrize("single", [False, True])
def test_history_overflow(config: SolverConfig, single: bool) -> None:
    solver = Solver(_couple(_five_crossings(), mu=.25, single=single), config)
    solver._launch_contacts(2, .02, .01, 0.)
    assert solver.status_buf.numpy()[0] == STATUS_CONTACT_OVERFLOW
    with pytest.raises(RuntimeError, match="friction"):
        solver._check_status_or_raise(2, .02)


def test_swept_entry(config: SolverConfig) -> None:
    model = _couple(crossed(distance=.375))
    model.add_inivel([4, 5, 6, 7], vz=-2.)
    solver = Solver(model, config)
    launch(solver, horizon=1.)
    assert 0. < solver.dt_min_buf.numpy()[0] <= .375 / 4.
    assert solver._contact_kc.numpy()[:, 0].sum() == pytest.approx(2. * K)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)


def test_packing_cannot_lose_contact(device: str) -> None:
    with pytest.raises(ValueError, match="geometry changed in float32"):
        Solver(_couple(crossed(distance=G - 2.**-30)), SolverConfig(
            device=device, precision="float32", allow_cpu_fallback=False))


def test_shared_seam_belongs_to_one_zone(config: SolverConfig) -> None:
    model = _probe(.5)
    model.add_elements("shell4", 1, [[3, 0, *model.add_nodes([[-.5, 0., 0.], [-.5, .5, 0.]])]])
    solver = Solver(model, config)
    x = model.nodes
    # Both descriptions of the foot at x=0 must carry one spring in total.
    for u in (-.03125, -1.e-7, 0., 1.e-7, .03125):
        x[4:7] = model.nodes[4:7] + [u, .25, 0.]
        solver.x.assign(x)
        launch(solver)
        np.testing.assert_allclose(solver.contact_normal_force.numpy()[4:7].sum(axis=0),
                                   [0., 0., .25], atol=tol(config))
        assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(.5 * .25 * (G - H))


@pytest.mark.parametrize("bend", [0., .03125])
def test_distributed_patch(config: SolverConfig, bend: float) -> None:
    model = crossed()
    model._nodes.clear()
    model.element_meshes.clear()
    for part, z in [(1, 0.), (2, H)]:
        grid = model.add_nodes([[i, j, z + bend * (i - 2)**2] for i in range(5) for j in range(3)])
        cells = [[i, i + 3, i + 4, i + 1] for i in range(12) if i % 3 != 2]
        model.add_elements("shell4", part, grid[cells])
    solver = Solver(_couple(model), config)
    launch(solver)
    force = solver.contact_normal_force.numpy()
    assert np.all(force[15:, 2].reshape(5, 3).sum(axis=1) > 0.)
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=tol(config))
    if not bend:
        assert force[15:, 2].sum() == pytest.approx(8 * K * (G - H))
        assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(4 * K * (G - H)**2)


@pytest.mark.parametrize("single", [False, True])
def test_corner_keys_and_external_permutation(config: SolverConfig, single: bool) -> None:
    # Independent lower lips meet the same secondary vertex, on opposite
    # sides. Forces may cancel there but their histories must both survive.
    def capture(permuted: bool) -> np.ndarray:
        model = crossed()
        model.element_meshes.clear()
        model._nodes.clear()
        for i, (part, z, height) in enumerate(((1, -H, -2.), (1, H, 2.), (2, 0., 0.))):
            points = [[-.5, 0., z], [1.5, 0., z], [1.5, 0., z + height], [-.5, 0., z + height]]
            if part == 2:
                points = [[0., 0., 0.], [1., 1., 0.], [0., 2., 0.], [-1., 1., 0.]]
            ids = np.arange(4 * i + 1, 4 * i + 5)
            nodes = model.add_nodes(points, 13 - ids if permuted else ids)
            model.add_elements("shell4", part, [nodes], [3 - i if permuted else 1 + i])
        model.add_inivel(nodes, vx=1.)
        solver = Solver(_couple(model, mu=.25, single=single), config)
        launch(solver)
        state, = solver.contact_states
        keys = state.partner.numpy()
        # Each lip touches both incident edges of the diamond. Both ends
        # consume capacity, but each pair has just one signed traction.
        row, slot = np.nonzero(keys >= 0)
        other = keys[row, slot]
        edges = list(map(tuple, state.edges.conn.numpy()))
        lips = [edges.index(pair) for pair in ((0, 1), (4, 5))]
        corner = [edges.index(pair) for pair in ((8, 9), (8, 11))]
        expected = {(i, j) if single else (j, i) for i in lips for j in corner}
        assert len(row) == 4 and set(zip(row, other)) == expected
        degree = np.zeros(len(edges), dtype=int)
        degree[lips + corner] = 2
        np.testing.assert_array_equal(state.degree.numpy(), degree)
        drag = state.traction.numpy()[row, slot] * (-1. if single else 1.)
        np.testing.assert_allclose(drag, np.tile([-.03125, 0., 0.], (4, 1)), atol=tol(config), rtol=0.)
        np.testing.assert_allclose(drag.sum(axis=0), solver.contact_friction_force.numpy()[8:].sum(axis=0),
                                   atol=tol(config), rtol=0.)
        f = solver.contact_normal_force.numpy()
        np.testing.assert_allclose([f[:4, 2].sum(), f[4:8, 2].sum()], [-.25, .25], atol=tol(config))
        return np.column_stack((f, solver.contact_friction_force.numpy()))

    np.testing.assert_allclose(capture(True), capture(False), atol=tol(config), rtol=0.)


@pytest.mark.parametrize("ratio", [.5, 1., 2., 4.])
def test_crossed_lips_rectangular_work(config: SolverConfig, ratio: float) -> None:
    # The audit's s1, s2, p0, p1 rectangle would inject 0.703125 mJ
    # per lap with distance-scaled edge stiffness. Both endpoints of the
    # shorter lip remain within a gap of the opposite shell at L/g=0.5.
    model = _couple(crossed())
    length = G * ratio
    model._nodes[0][:, 0] = .5 * length * np.array([-1., 1., 1., -1.])
    model._nodes[1][:, 1] = np.array([0., length, length, 0.]) - .01
    solver = Solver(model, config)
    xyz = model.nodes
    for dt in (.01, .0001):
        work = 0.
        path = np.array([[.01, .015625], [.05, .015625], [.05, .03125],
                         [.01, .03125], [.01, .015625]])
        previous = np.zeros(3)
        for i, (s, p) in enumerate(path):
            x = xyz.copy()
            x[4:] += [0., .01 - s, G - p - H]
            solver.x.assign(x)
            launch(solver, i, dt)
            reaction = solver.contact_normal_force.numpy()[4:].sum(axis=0)
            np.testing.assert_allclose(reaction, [0., 0., K * p], atol=tol(config), rtol=0.)
            if i:
                ds, dp = path[i] - path[i - 1]
                work += .5 * (previous + reaction) @ [0., -ds, -dp]
            previous = reaction
        assert abs(work) < tol(config) * K * (G - H)**2
        print(f"{config.device} {config.precision} L/g={ratio} dt={dt} rectangle={work:.10g} J")


def _welded(probe: np.ndarray, single: bool, *, mu: float = 0., rise: float = 0.,
            strip: bool = False, copies: int = 1) -> Model:
    """Two welded quads and one independent upper panel per sampling station."""
    model = _couple(crossed(), single=single, mu=mu)
    model.element_meshes.clear()
    model._nodes.clear()
    base = np.array([[i, j, abs(i) * rise] for j in (-1, 1) for i in (-1, 0, 1)])
    if strip:
        base[:, :2] = (base[:, :2] + 1.) * [.5, .25]
    # Integer y translations preserve even the smallest float32 x and z
    # increments. The 2 m clear space exceeds the entire contact band.
    xyz = np.tile(np.vstack((base, probe)), (copies, 1, 1))
    xyz[:, :, 1] += 4. * np.arange(copies)[:, None]
    nodes = model.add_nodes(xyz.reshape(-1, 3)).reshape(copies, -1)
    model.add_elements("shell4", 1, nodes[:, [0, 1, 4, 3]])
    model.add_elements("shell4", 1, nodes[:, [1, 2, 5, 4]])
    model.add_elements("tri3" if len(probe) == 3 else "shell4", 2, nodes[:, 6:])
    return model


def _triangle(length: float) -> np.ndarray:
    return np.array([[-length, 0., H], [0., 0., H + 1./64.], [-length/2., .5, H + .5]])


def _check_seam_loop(config: SolverConfig, single: bool, probe: np.ndarray,
                     path: np.ndarray, levels: tuple[int, ...]) -> None:
    # Undamped static samples are independent. Evaluate the finest mesh in
    # batches and integrate each nested trapezoidal rule on its own abscissae.
    n = max(levels)
    points = np.linspace(path, np.roll(path, -1, axis=0), n, endpoint=False, axis=1).reshape(-1, 2)
    batch = 128
    model = _welded(probe, single, strip=len(probe) == 4, copies=batch)
    solver = Solver(model, config)
    xyz = model.nodes.reshape(batch, -1, 3)
    samples = np.empty_like(points)
    for start in range(0, len(points), batch):
        part = slice(start, start + batch)
        u, h = points[part].T
        xyz[:, 6:, 0] = probe[:, 0] + u[:, None]
        xyz[:, 6:, 2] = (probe[:, 2] - H) + h[:, None]
        solver.x.assign(xyz.reshape(-1, 3))
        launch(solver)
        forces = solver.contact_normal_force.numpy().reshape(xyz.shape)
        reaction = forces[:, 6:].sum(axis=1)
        np.testing.assert_allclose(forces.sum(axis=1), 0., atol=tol(config))
        np.testing.assert_allclose(reaction[:, :2], 0., atol=tol(config))
        np.testing.assert_allclose(reaction[:, 2], K * (G - h), atol=tol(config), rtol=0.)
        energy = solver.contact_states[0].elastic_energy.numpy().item()
        assert energy == pytest.approx(.5 * K * np.sum((G - h)**2), rel=tol(config))
        samples[part] = reaction[:, [0, 2]]

    potential = .5 * K * (G - path[:, 1])**2
    for count in levels:
        x = points[::n // count]
        force = samples[::n // count]
        dx = np.roll(x, -1, axis=0) - x
        mean = .5 * (force + np.roll(force, -1, axis=0))
        work = np.sum(mean * dx, axis=1).reshape(4, count).sum(axis=1)
        limit = tol(config) * K * (G - H)**2
        np.testing.assert_allclose(work, potential - np.roll(potential, -1), atol=limit, rtol=0.)
        assert abs(work.sum()) < limit


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("excursion", [2.**-10, 2.**-20])
def test_flat_seam_loop(config: SolverConfig, single: bool, excursion: float) -> None:
    probe = np.array([[.25, .125, H], [.5, .125, H], [.5, .375, H], [.25, .375, H]])
    path = np.array([[-excursion, G], [-excursion, H], [excursion, H], [excursion, G]])
    _check_seam_loop(config, single, probe, path, (1, 8, 32))


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("ratio", [.5, 1., 2., 4.])
def test_tilted_seam_loop(config: SolverConfig, single: bool, ratio: float) -> None:
    u = ratio * G / 4.
    path = np.array([[-u, H], [u, H], [u, .1015625], [-u, .1015625]])
    _check_seam_loop(config, single, _triangle(ratio * G), path, (8, 128, 512))


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("ratio", [.5, 1., 2., 4.])
def test_tilted_seam_slip(config: SolverConfig, single: bool, ratio: float) -> None:
    model = _welded(_triangle(ratio * G), single, mu=.25)
    model.add_inivel([6, 7, 8], vy=10.)
    solver = Solver(model, config)
    for u in (0., 2.**-20):
        x = model.nodes
        x[6:, 0] += u
        solver.x.assign(x)
        launch(solver)
        normal = solver.contact_normal_force.numpy()[6:].sum(axis=0)
        drag = solver.contact_friction_force.numpy()[6:].sum(axis=0)
        np.testing.assert_allclose(normal, [0., 0., .25], atol=tol(config), rtol=0.)
        np.testing.assert_allclose(drag, [0., -.0625, 0.], atol=tol(config), rtol=0.)


def _tip(x: float, h: float) -> np.ndarray:
    return np.array([[x, 0., h], [x + .125, 0., h + 1.], [x, .125, h + 1.]])


def _warped_tips(single: bool, swap: bool, *, three: bool = False, dy: float = 0.) -> Model:
    model = _couple(crossed(), single=single, mu=.25)
    model._nodes.clear()
    model.element_meshes.clear()
    quad = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., -.125], [0., 1., 0.]])
    order = np.array([0, 3, 2, 1] if swap else [0, 1, 2, 3])
    nodes = model.add_nodes(quad[order], order + 1)
    model.add_elements("shell4", 1, [nodes[np.argsort(order)]])
    u = 3. / 512.
    tips = [_tip(3./8., H), _tip(3./4., H)] if three else []
    tips.append(_tip(u, H) + [0., u + dy, 0.])
    model.add_elements("tri3", 2, model.add_nodes(np.vstack(tips)).reshape(-1, 3))
    return model


@pytest.mark.parametrize("single", [False, True])
def test_warped_tip_bisector(config: SolverConfig, single: bool) -> None:
    u = 3. / 512.
    d = np.hypot(H, u)
    # Each rim carries half a spring along its own separation. Multiplying
    # mean weights by the mean normal would mix the two corner loads.
    ab, ad = .5 * K * (G - d) / d * np.array([[0., u, H], [u, 0., H]])
    expected = ab + ad
    results = []
    for swap in (False, True):
        model = _warped_tips(single, swap)
        model.add_inivel([4, 5, 6], vx=10., vy=-10.)
        solver = Solver(model, config)
        launch(solver)
        force = solver.contact_normal_force.numpy()
        ordered = force[np.argsort(model.node_ids)]
        np.testing.assert_allclose(ordered[4:].sum(axis=0), expected, atol=tol(config), rtol=0.)
        np.testing.assert_allclose(ordered[:4].sum(axis=0), -expected, atol=tol(config), rtol=0.)
        np.testing.assert_allclose(ordered[:4], [-(1. - u)*expected, -u*ab, np.zeros(3), -u*ad],
                                   atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(np.cross(model.nodes, force).sum(axis=0), 0., atol=1.e-10)
        drag = solver.contact_friction_force.numpy()[4:].sum(axis=0)
        limit = .25 * np.linalg.norm(expected)
        np.testing.assert_allclose(drag, limit * np.array([-1., 1., 0.]) / np.sqrt(2.), atol=1.e-10)
        results.append(ordered)
    np.testing.assert_allclose(*results, atol=tol(config), rtol=0.)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("diagonal", [True, False], ids=["uh", "yz"])
@pytest.mark.parametrize("order", [8, 16])
def test_warped_tip_closed_work(config: SolverConfig, single: bool, diagonal: bool, order: int) -> None:
    model = _couple(_warped_tips(single, False), single=single)
    solver = Solver(model, config)
    u = 3. / 512.
    y, z = (3. / 1024., 7. / 64.) if diagonal else (1. / 256., 15. / 128.)
    x = y if diagonal else u
    path = np.array([[u, u, H], [u, u, z], [x, y, z], [x, y, H], [u, u, H]])
    points, weights = np.polynomial.legendre.leggauss(order)
    xyz = model.nodes
    offsets = xyz[4:] - xyz[4]
    work = []
    for a, b in zip(path, path[1:]):
        step = (b - a) / 2.
        leg = 0.
        for t, w in zip(points, weights):
            xyz[4:] = offsets + a + (1. + t) * step
            solver.x.assign(xyz)
            launch(solver)
            force = solver.contact_normal_force.numpy()
            leg += w * (force[4:].sum(axis=0) @ step)
        work.append(leg)
    # The nearest rim lies at distance hypot(min(x,y),z) along both paths.
    d = np.hypot(np.minimum(path[:, 0], path[:, 1]), path[:, 2])
    potential = .5 * K * (G - d)**2
    limit = tol(config) * K * (G - H)**2
    np.testing.assert_allclose(work, -np.diff(potential), atol=limit, rtol=0.)
    print(f"{config.device} {config.precision} {single=} {diagonal=} {order=} work={sum(work):.12g} J")
    assert abs(sum(work)) < limit


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("vis", [.5, .05])
def test_crease_damping_power(config: SolverConfig, single: bool, vis: float) -> None:
    model = _couple(_warped_tips(single, False), single=single)
    model.contacts[0].vis_n = vis
    solver = Solver(model, config)
    launch(solver)
    elastic = solver.contact_normal_force.numpy().copy()
    v = np.zeros_like(model.nodes)
    if vis == .5:
        v[1], v[3] = [16., -16., 0.], [-16., 16., 0.]
        v[4:, 2] = -3. / 1024.
    else:
        v[1], v[3] = [2., -1., 0.], [-1., 2., 0.]
    # The two rims recede at identical rates. Their velocity components
    # parallel to each rim cannot contribute to the dashpot power.
    u = 3. / 512.
    rate = (H * v[4, 2] - u**2 * v[1, 1]) / np.hypot(H, u)
    mass = solver.mass.numpy()
    lower = (1. - u) * mass[0] + .5 * u * (mass[1] + mass[3])
    cn = vis * np.sqrt(2. * K / (1. / lower + 1. / mass[4]))
    for translation in (0., 1024.):
        solver.v.assign(v + translation)
        launch(solver)
        power = np.sum((solver.contact_normal_force.numpy() - elastic) * v)
        print(f"{config.device} {config.precision} {single=} {vis=} {translation=} {power=:.12g} W")
        assert power < 0.
        assert power == pytest.approx(-cn * rate**2, rel=tol(config), abs=0.)


@pytest.mark.parametrize("single", [False, True])
def test_crease_capped_slip(config: SolverConfig, single: bool) -> None:
    model = _warped_tips(single, False)
    model.contacts[0].vis_n = .05
    solver = Solver(model, config)
    v = np.zeros_like(model.nodes)
    v[1], v[3] = [2., -1., 0.], [-1., 2., 0.]
    v[4:] = [2., -2., 0.]
    solver.v.assign(v)
    launch(solver)
    u = 3. / 512.
    axis = np.array([u, u, 2. * H])
    axis /= np.linalg.norm(axis)
    relative = v[4] - .5 * u * (v[1] + v[3])
    slip = relative - (relative @ axis) * axis
    normal = solver.contact_normal_force.numpy()[4:].sum(axis=0)
    drag = solver.contact_friction_force.numpy()[4:].sum(axis=0)
    assert np.linalg.norm(normal) > 0.
    np.testing.assert_allclose(drag, -.25 * np.linalg.norm(normal) * slip / np.linalg.norm(slip),
                               atol=1.e-12, rtol=0.)
    # When the separating speed removes the compressive load, drag must vanish too.
    v[4:, 2] = 128.
    solver.v.assign(v)
    launch(solver)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    np.testing.assert_array_equal(solver.contact_friction_force.numpy(), 0.)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("offset", [2.**-25, 2.**-47, 17. * 2.**-50])
@pytest.mark.parametrize("sign", [-1, 1])
def test_displaced_nested_square(config: SolverConfig, single: bool, offset: float, sign: int) -> None:
    # The two smallest offsets put the projected point just inside and
    # outside the physical foot tolerance. Reverse the neighboring triangles.
    model = _couple(crossed(), single=single)
    lower, upper = model._nodes
    lower[:] = [[0., 0., 0.], [.5, 0., 0.], [.5, .5, 0.], [0., .5, 0.]]
    upper[:] = lower / 4. + [1. / 32., 5. / 32. + sign * offset, H]
    solver = Solver(model, config)
    launch(solver)
    force = solver.contact_normal_force.numpy()[4:]
    np.testing.assert_allclose(force[:, 2], [.0625]*4, atol=1.e-12, rtol=0.)
    moment = np.cross(upper - upper.mean(axis=0), force).sum(axis=0)
    np.testing.assert_allclose(moment[:2], 0., atol=1.e-12)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("x,y,offset", [(.25, .25, 3. * 2.**-48), (.1, .225, 2.**-46)])
def test_cyclic_nested_square(config: SolverConfig, single: bool, x: float, y: float, offset: float) -> None:
    # Near a fan center or a spoke, two projections can each be within
    # tolerance of a third without being within tolerance of one another.
    model = _couple(crossed(), single=single)
    lower, upper = model._nodes
    lower[:] = [[0., 0., 0.], [.5, 0., 0.], [.5, .5, 0.], [0., .5, 0.]]
    conn = model.element_meshes[0].conn[0]
    order = conn.copy()
    for sign in (-1, 1):
        upper[:] = lower / 4. + [x, y + sign * offset, H]
        for roll in range(4):
            conn[:] = np.roll(order, roll)
            solver = Solver(model, config)
            launch(solver)
            force = solver.contact_normal_force.numpy()
            np.testing.assert_allclose(force[4:, 2], .0625, atol=1.e-12, rtol=0.)
            moment = np.cross(upper - upper.mean(axis=0), force[4:]).sum(axis=0)
            np.testing.assert_allclose(moment, 0., atol=1.e-12)
            if roll == 0:
                baseline = force.copy()
            else:
                np.testing.assert_allclose(force, baseline, atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("single", [False, True])
def test_distinct_crease_feet(config: SolverConfig, single: bool) -> None:
    # Adjacent fan planes z=s*x and z=s*y meet on the diagonal. The tip
    # has two distinct interior feet even though their distances coincide
    # with the distance to the common spoke to within length uncertainty.
    s = 2.**-22
    model = _couple(_probe(1.), single=single)
    model._nodes[0] -= [.5, .5, 0.]
    model._nodes[0][:, 2] = .5 * s * np.array([-1., 1., -1., 1.])
    model._nodes[1][:] = _tip(-.25, H - .25 * s) + [0., -.25, 0.]
    solver = Solver(model, config)
    launch(solver)
    length = np.hypot(1., s)
    expected = .5 * K * (G - H / length) * np.array([-s, -s, 2.]) / length
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[4], expected, atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("offset", [-2.**-25, -2.**-28])
def test_grazing_corner(config: SolverConfig, single: bool, offset: float) -> None:
    model = _couple(crossed(), single=single)
    lower, upper = model._nodes
    lower[:] = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]
    upper[:] = lower / 2. + [offset, offset, H]
    solver = Solver(model, config)
    launch(solver)
    force = solver.contact_normal_force.numpy()[4:].sum(axis=0)
    # The overlap has constant energy under independent lateral translations.
    for shift in np.vstack((np.eye(2), -np.eye(2))) * (offset / 2.):
        x = model.nodes
        x[4:, :2] += shift
        solver.x.assign(x)
        launch(solver)
        assert solver.contact_states[0].elastic_energy.numpy().item() == .5 * K * (G - H)**2
    np.testing.assert_allclose(force, [0., 0., K * (G - H)], atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("height,top,low_corner", [(1., 1.25, None), (1., 1.25, 1), (1., 1.25, 0), (.5, .75, None)])
@pytest.mark.parametrize("mu", [0., .25])
def test_grazing_rims(
    config: SolverConfig, single: bool, height: float, top: float, low_corner: int | None, mu: float,
) -> None:
    model = _couple(crossed(), single=single, mu=mu)
    lower, upper = model._nodes
    lower[:] = [[0., 0., 0.], [1., 0., 0.], [1., height, 0.], [0., height, 0.]]
    y = -2.**-25
    upper[:] = [[.25, y, H], [.75, y, H], [.75, top, H], [.25, top, H]]
    if low_corner is not None:
        upper[low_corner, 1] = -4.
    solver = Solver(model, config)
    state, = solver.contact_states
    for dy in (0., -2.**-26, 2.**-26):
        x = model.nodes
        x[4:, 1] += dy
        solver.x.assign(x)
        launch(solver)
        assert state.elastic_energy.numpy().item() == .5 * K * (G - H)**2
        if mu:
            # Only the two vertical sides cross each horizontal lower rim.
            # At the skew tip only the other outgoing side reveals descent.
            bottom_edges, top_edges = state.domain.edges.numpy()
            expected_pairs = {frozenset((a, b)) for a in top_edges[[1, 3]] for b in bottom_edges[[0, 2]]}
            pairs = [frozenset((row, col)) for row, slots in enumerate(state.partner.numpy())
                     for col in slots if col >= 0]
            assert len(pairs) == 4 and set(pairs) == expected_pairs
        # Each crossing contributes one quarter of the total normal force.
        # Average its two linear weights at the actual stored coordinates.
        stored = solver.x.numpy()[4:, 1].astype(float)
        t = (.5 * height - stored[:2]) / (stored[3:1:-1] - stored[:2])
        expected = np.zeros((4, 3))
        expected[:, 2] = .5 * K * (G - H) * np.r_[1. - t, t[::-1]]
        force = solver.contact_normal_force.numpy()[4:]
        np.testing.assert_allclose(force, expected, atol=1.e-12, rtol=0.)


def _inclined(x: float, y: float, width: float, z: float, slope: float) -> np.ndarray:
    return np.array([[x + i, y + j, z + slope * (x + i)]
                     for i, j in ((0., 0.), (width, 0.), (width, width), (0., width))])


@pytest.mark.parametrize("single", [False, True])
def test_inclined_translation(config: SolverConfig, single: bool) -> None:
    # Use precisely the same stored shape before and after translation.
    # A dyadic slope keeps the translated configuration exact in float32.
    slope = .05 if config.precision == "float64" else 1. / 16.
    model = _couple(crossed(), single=single)
    model._nodes[0][:] = _inclined(0., 0., .5, 1024., slope)
    model._nodes[1][:] = _inclined(0., .0625, .25, 1024. + H, slope)
    solver = Solver(model, config)
    results = []
    normal = np.array([-slope, 0., 1.]) / np.hypot(1., slope)
    expected = .25 * K * (G - H * normal[2]) * normal
    for dz in (1024., 0.):
        solver.x.assign(model.nodes - [0., 0., dz])
        launch(solver)
        results.append(solver.contact_normal_force.numpy().copy())
        np.testing.assert_allclose(results[-1][4:], np.tile(expected, (4, 1)), atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(*results, atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("single", [False, True])
def test_unloaded_packing_side(config: SolverConfig, single: bool) -> None:
    model = _couple(crossed(), single=single)
    model.properties[1].thickness = 1. / 1024.
    model._nodes[0][:] = _inclined(0., 0., 1., 131072., 1. / 64.)
    model._nodes[1][:] = _inclined(.25, .25, .0625, 131072. + 1. / 512., 1. / 64.)
    # The packed patch lies below the lower surface, still outside the gap.
    if config.precision == "float32":
        with pytest.raises(ValueError, match="geometry changed in float32"):
            Solver(model, config)
    else:
        original = Solver(model, config)
        launch(original)
        np.testing.assert_array_equal(original.contact_normal_force.numpy(), 0.)
    for nodes in model._nodes:
        nodes[:, 2] -= 131072.
    solver = Solver(model, config)
    launch(solver)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)


@pytest.mark.parametrize("single", [False, True])
def test_warped_tip_overflow(config: SolverConfig, single: bool) -> None:
    for swap in (False, True):
        model = _warped_tips(single, swap, three=True)
        quad = model.element_meshes[0].conn[0].copy()
        for shift in range(4):
            model.element_meshes[0].conn[0] = np.roll(quad, shift)
            solver = Solver(model, config)
            solver._launch_contacts(2, .02, .01, 0.)
            assert solver.status_buf.numpy()[0] == STATUS_CONTACT_OVERFLOW
            state, = solver.contact_states
            edges = np.sort(model.node_ids[state.edges.conn.numpy()], axis=1)
            for pair, count in (((1, 2), 6), ((1, 4), 2)):
                row, = np.flatnonzero((edges == pair).all(axis=1))
                assert state.degree.numpy()[row] == count


@pytest.mark.parametrize("single", [False, True])
def test_warped_tip_packing(device: str, single: bool) -> None:
    for swap in (False, True):
        model = _warped_tips(single, swap, three=True, dy=2.**-34)
        exact = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
        launch(exact)
        with pytest.raises(ValueError, match="geometry changed in float32"):
            Solver(model, SolverConfig(device=device, precision="float32", allow_cpu_fallback=False))


@pytest.mark.parametrize("single", [False, True])
def test_shallow_crease_handoff(config: SolverConfig, single: bool) -> None:
    # At x = m H the projection on the left plane reaches its boundary.
    # The right-hand foot is already interior throughout this sweep.
    m = 1. / 16.
    solver = Solver(_welded(_tip(m * H, H), single, rise=m), config)
    axis = np.array([-m, 0., 1.]) / np.hypot(1., m)
    for u in (m * H - 2.**-24, m * H, m * H + 2.**-24):
        x = solver.model.nodes
        x[6:] = _tip(u, H)
        solver.x.assign(x)
        launch(solver)
        force = solver.contact_normal_force.numpy()[6:].sum(axis=0)
        p = G - x[6] @ axis
        np.testing.assert_allclose(force, K * p * axis, atol=tol(config), rtol=0.)
        assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(.5 * K * p**2, rel=tol(config))


@pytest.mark.parametrize("single", [False, True])
def test_cyclic_triangle_seam(config: SolverConfig, single: bool) -> None:
    model = _couple(crossed(), single=single)
    model._nodes[0][:] = [[0., 0., 0.], [0., .5, 0.], [.4, .3, 0.], [-.4, .3, 0.]]
    model._nodes[1] = _tip(0., H) + [0., .4, 0.]
    expected = np.zeros((7, 3))
    expected[[0, 1, 4], 2] = [-.05, -.2, .25]
    for i in range(3):
        for j in range(3):
            model.element_meshes.clear()
            model.add_elements("tri3", 1, [np.roll([1, 0, 2], i), np.roll([0, 1, 3], j)])
            model.add_elements("tri3", 2, [[4, 5, 6]])
            solver = Solver(model, config)
            launch(solver)
            force = solver.contact_normal_force.numpy()
            np.testing.assert_allclose(force, expected, atol=tol(config), rtol=0.)
            np.testing.assert_array_equal(force[2:4], 0.)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("mode", range(6))
@pytest.mark.parametrize("capped", [False, True])
def test_thin_neighbor_out_of_range(config: SolverConfig, single: bool, mode: int, capped: bool) -> None:
    h = .078125 if capped else .109375
    model = _welded(_tip(0., h), single)
    model.add_property(ShellProperty(2, thickness=.0625, n_ipts=2))
    model.add_part(Part(3, "thin", 1, 2))
    model.element_meshes[1].part_id = 3
    spec, = model.contacts
    spec.surface = ContactSurfaceSpec(part_ids=[1, 2, 3] if single else [1, 3])
    spec.stiffness = None
    spec.stiffness_mode = mode
    gap = G
    if capped:
        model.add_property(ShellProperty(3, thickness=.09375, n_ipts=2))
        model.parts[2].property_id = 3
        spec.gap_scale = .8
        spec.gap_max_main = .05
        spec.gap_max_secondary = .04
        gap = .0825 if single else .0875
    # The right-hand gap is .09375 m uncapped, .0625 m capped.
    # It is smaller than h even when that face is geometrically closest.
    a, b = 16., 36. if capped else 48.
    first = .5 * (a + b) if single else a
    k = .5 * (first, first, .5 * (a + b), b, a, a * b / (a + b))[mode]
    solver = Solver(model, config)
    for u in (-.015625, 0., .015625):
        x = model.nodes
        x[6:] = _tip(u, h)
        solver.x.assign(x)
        launch(solver)
        separation = np.array([max(u, 0.), 0., h])
        d = np.linalg.norm(separation)
        force = solver.contact_normal_force.numpy()[6:].sum(axis=0)
        np.testing.assert_allclose(force, k * (gap - d) * separation / d, atol=tol(config), rtol=0.)
        energy = solver.contact_states[0].elastic_energy.numpy().item()
        assert energy == pytest.approx(.5 * k * (gap - d)**2, rel=tol(config))


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("mu", [0., .25])
def test_flat_overlap_half_turn(config: SolverConfig, single: bool, mu: float) -> None:
    model = _couple(crossed(), single=single, mu=mu)
    model._nodes[0][:] = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]]
    model._nodes[1][:] = model._nodes[0] + [0., 0., H]
    center = np.array([.5, .5, 0.])
    turn = np.array([-1., -1., 1.])
    velocity = np.zeros_like(model.nodes)
    velocity[4:] = np.cross([0., 0., 1.], model.nodes[4:] - center)
    solver = Solver(model, config)
    results = []
    for transform in (np.ones(3), turn):
        x = center + (model.nodes - center) * transform
        solver.x.assign(x)
        solver.v.assign(velocity * transform)
        launch(solver)
        force = solver.contact_normal_force.numpy()
        drag = solver.contact_friction_force.numpy()
        np.testing.assert_allclose(force[4:, 2], .0625, atol=tol(config), rtol=0.)
        np.testing.assert_allclose(np.cross(x[4:] - center, force[4:]).sum(axis=0), 0., atol=tol(config))
        np.testing.assert_allclose(drag[4:].sum(axis=0), 0., atol=tol(config))
        results.append(np.stack((force, drag)))
    np.testing.assert_allclose(results[1], results[0] * turn, atol=tol(config), rtol=0.)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("patch", ["nested", "congruent", "welded"])
def test_flat_overlap_3d_rotation(config: SolverConfig, single: bool, patch: str) -> None:
    model = _couple(crossed(), single=single, mu=.25)
    square = np.array([[0., 0., 0.], [.75, 0., 0.], [.75, .75, 0.], [0., .75, 0.]])
    model._nodes[0][:] = square
    upper = square + [0., 0., H]
    if patch == "nested":
        upper[:, :2] = square[:, :2] / 2. + 3. / 64.
    elif patch == "welded":
        # Two equal-energy feet on either side of the x=.75 seam must
        # continue to share the one material spring after rotation.
        upper[:, :2] = square[:, :2] / 2. + [.5625, .1875]
        right = model.add_nodes(square[[1, 2]] + [.75, 0., 0.])
        model.add_elements("shell4", 1, [[1, *right, 2]])
    model._nodes[1][:] = upper
    center = upper.mean(axis=0)
    xyz = model.nodes
    velocity = np.zeros_like(xyz)
    velocity[4:8] = np.cross([0., 0., 1.], upper - center)
    # Divide first so both coordinates and velocities are exactly
    # representable in either precision, including during initial packing.
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]])
    for matrix in (3 * np.eye(3), rotation):
        model._nodes = [(xyz / 3.) @ matrix.T]
        solver = Solver(model, config)
        solver.v.assign((velocity / 3.) @ matrix.T)
        launch(solver)
        force = solver.contact_normal_force.numpy()[4:8] @ matrix / 3.
        friction = solver.contact_friction_force.numpy()[4:8] @ matrix / 3.
        np.testing.assert_allclose(force, np.tile([0., 0., .0625], (4, 1)), atol=tol(config), rtol=0.)
        np.testing.assert_allclose(np.cross(upper - center, force).sum(axis=0), 0., atol=tol(config))
        np.testing.assert_allclose(friction.sum(axis=0), 0., atol=tol(config))
        assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(
            .5 * K * (G - H)**2, rel=tol(config))


@pytest.mark.parametrize("single", [False, True])
def test_three_panel_roundoff_chain(config: SolverConfig, single: bool) -> None:
    # Each height increment is below 64 eps times the common plate
    # diameter, but two increments exceed it. Pairwise ties would give
    # weights 0, 1/3, 1/2 and lose one sixth of the reaction.
    model = _couple(crossed(), single=single)
    model._nodes.clear()
    model.element_meshes.clear()
    model.add_nodes([[x, y, x * 2.**-45] for y in (0, 1) for x in range(4)])
    model.add_elements("shell4", 1, [[i, i + 1, i + 5, i + 4] for i in range(3)])
    upper = model.add_nodes([[0., 0., H], [3., 0., H], [3., 1., H], [0., 1., H]])
    model.add_elements("shell4", 2, [upper])
    solver = Solver(model, config)
    launch(solver)
    reaction = solver.contact_normal_force.numpy()[upper].sum(axis=0)
    np.testing.assert_allclose(reaction, [0., 0., K * (G - H)], atol=tol(config), rtol=0.)
    assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(
        .5 * K * (G - H)**2, rel=tol(config))


def test_welded_three_panel_bvh_order(config: SolverConfig) -> None:
    # Two horizontal panels share a seam at the tip. The vertical panel
    # is equally close. Changing BVH order must leave all three in the tie.
    h, length, width, z, b = .1142578125, 1.21875, 1.265625, 1.40625, .84375
    xyz = np.array([
        [-h, -width, 0.], [length, -width, 0.], [length, 0., 0.], [-h, 0., 0.],
        [-h, -width, z], [-h, 0., z], [length, b, 0.], [-h, b, 0.],
        [0., 0., h], [.09375, 0., h + .75], [0., .09375, h + .75],
    ])
    rotation = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]])
    rotated = (xyz / 3.) @ rotation.T
    for turn in (np.eye(3), np.diag([-1, 1, -1]), np.diag([1, -1, -1])):
        model = _couple(crossed())
        model._nodes.clear()
        model.element_meshes.clear()
        model.add_nodes(rotated @ turn.T)
        model.add_elements("shell4", 1, [[0, 3, 5, 4], [0, 1, 2, 3], [3, 2, 6, 7]])
        model.add_elements("tri3", 2, [[8, 9, 10]])
        solver = Solver(model, config)
        launch(solver, cycle=solver.contact_states[0].surface.REBUILD_INTERVAL)
        force = solver.contact_normal_force.numpy()[8:].sum(axis=0) @ turn @ rotation / 3.
        expected = K * (G - h) * np.array([1., 0., 2.]) / 3.
        np.testing.assert_allclose(force, expected, atol=tol(config), rtol=0.)


def _five_lips(single: bool, permuted: bool) -> Model:
    model = _couple(crossed(), single=single, mu=.25)
    model._nodes.clear()
    model.element_meshes.clear()
    ids = np.arange(1, 25).reshape(6, 4)
    if permuted:
        ids = 25 - ids
    for i, y in enumerate((0., .25, .5, .75, .875)):
        xyz = [[-.5, y, -H], [1.5, y, -H], [1.5, y, -H - 2.], [-.5, y, -H - 2.]]
        lip = model.add_nodes(xyz, ids[i])
        model.add_elements("shell4", 1, [lip])
    upper = model.add_nodes([[0., 0., 0.], [1., 1., 0.], [0., 2., 1.], [-1., 1., 1.]], ids[-1])
    model.add_inivel(upper, vx=1.)
    model.add_elements("shell4", 2, [upper])
    return model


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("permuted", [False, True])
def test_five_lip_cyclic_history(config: SolverConfig, single: bool, permuted: bool) -> None:
    model = _five_lips(single, permuted)
    upper = model.element_meshes[-1].conn[0].copy()
    for shift in range(4):
        model.element_meshes[-1].conn[0] = np.roll(upper, -shift)
        solver = Solver(model, config)
        solver._launch_contacts(2, .02, .01, 0.)
        assert solver.status_buf.numpy()[0] == STATUS_CONTACT_OVERFLOW
        state, = solver.contact_states
        row, = np.flatnonzero((state.edges.conn.numpy() == upper[:2]).all(axis=1))
        assert state.degree.numpy()[row] == 5


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("permuted", [False, True])
def test_five_lip_node_record_order(
    tmp_path: Path, config: SolverConfig, single: bool, permuted: bool,
) -> None:
    # The same physical AB edge meets all five lips. AD also meets the
    # first lip at A, regardless of whether B or D is stored first.
    source = _five_lips(single, permuted)
    ids = source.node_ids.reshape(6, 4)
    points = [f"{nid} {x} {y} {z}" for nid, (x, y, z) in zip(source.node_ids, source.nodes)]
    surfaces = ["/SURF/PART/6", "main", "1 2" if single else "1"]
    if not single:
        surfaces.extend(["/SURF/PART/7", "secondary", "2"])
    path = tmp_path / "five_lips.rad"
    for shift in range(4):
        upper = np.roll(ids[-1], -shift)
        for order in ([0, 1, 2, 3], [0, 3, 2, 1]):
            rows = [
                "/BEGIN", "lips", "2026 0", "kg m s", "kg m s",
                "/MAT/LAW1/1", "elastic", "8", "128 .25",
                "/PROP/TYPE1/1", "shell", "1 2 1", "0 0 0", "3 0 .125 0 0 1",
                "/PART/1", "lips", "1 1", "/PART/2", "upper", "1 1",
                "/NODE", *points[:20], *(points[20 + j] for j in order),
                "/SHELL/1", *(" ".join(map(str, [i, *face])) for i, face in enumerate(ids[:5], 1)),
                "/SHELL/2", " ".join(map(str, [6, *upper])),
                "/GRNOD/PART/1", "upper", "2", "/INIVEL/TRA/1", "slide", "1 0 0 1",
                *surfaces, "/INTER/TYPE25/1", "contact",
                ("6 0" if single else "7 6") + " 0 0 0 0 0 1", "0", "0 0", "1 .25", "/END",
            ]
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            model = load_rad(path)
            np.testing.assert_array_equal(model.node_ids[-4:], ids[-1, order])
            np.testing.assert_array_equal(model.node_ids[model.element_meshes[-1].conn[0]], upper)
            solver = Solver(model, config)
            solver._launch_contacts(2, .02, .01, 0.)
            assert solver.status_buf.numpy()[0] == STATUS_CONTACT_OVERFLOW
            state, = solver.contact_states
            pairs = np.sort(model.node_ids[state.edges.conn.numpy()], axis=1)
            for j, count in ((1, 5), (3, 1)):
                row, = np.flatnonzero((pairs == np.sort(ids[-1, [0, j]])).all(axis=1))
                assert state.degree.numpy()[row] == count


@pytest.mark.parametrize("copies", [1, 5])
def test_packing_preserves_rim_history(device: str, copies: int) -> None:
    model = _probe(1., mu=.25)
    model._nodes[1][:] = _tip(1. - 2.**-26, H) + [0., .5, 0.]
    for i in range(1, copies):
        model.add_elements("shell4", 1, [model.add_nodes(model.nodes[:4] - [0., 0., i / 256.])])
    exact = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    launch(exact)
    np.testing.assert_array_equal(exact.contact_states[0].partner.numpy(), -1)
    with pytest.raises(ValueError, match="geometry changed in float32"):
        Solver(model, SolverConfig(device=device, precision="float32", allow_cpu_fallback=False))


@pytest.mark.parametrize("reverse", [False, True])
def test_packing_cannot_create_a_crossing(device: str, reverse: bool) -> None:
    # Rounding both lips to z=1 can preserve the cross-product axis,
    # penetration to relative tolerance and history key, but lose the side.
    model = _couple(crossed(distance=2.**-26), mu=.25)
    for nodes in model._nodes:
        nodes[:, 2] += 1.
    if reverse:
        model._nodes[1][:] = model._nodes[1][[1, 0, 3, 2]]
    exact = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    launch(exact)
    assert exact.contact_states[0].minimum_distance.numpy().item() == 2.**-26
    with pytest.raises(ValueError, match="geometry changed in float32"):
        Solver(model, SolverConfig(device=device, precision="float32", allow_cpu_fallback=False))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("dt,horizon", [(0., 0.), (.01, 0.), (.01, .01)])
def test_unresolved_crossing(config: SolverConfig, reverse: bool, dt: float, horizon: float) -> None:
    model = _couple(crossed(distance=0.), mu=.25)
    if reverse:
        model._nodes[1][:] = model._nodes[1][[1, 0, 3, 2]]
    solver = Solver(model, config)
    solver._launch_contacts(int(dt > 0.), dt, dt, horizon)
    assert solver.status_buf.numpy()[0] == STATUS_CONTACT_EDGE
    state, = solver.contact_states
    np.testing.assert_array_equal(state.partner.numpy(), -1)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    assert state.elastic_energy.numpy().item() == 0.


def test_triangle_interior_piercing(config: SolverConfig) -> None:
    # A vertical edge pierces the interior, away from every corner and spoke.
    model = _probe(1.)
    model._nodes[1][:] = [[.25, .375, -.5], [.25, .375, .5], [.375, .375, .5]]
    solver = Solver(model, config)
    solver._launch_contacts(0, 0., 0., 0.)
    assert solver.status_buf.numpy()[0] == STATUS_CONTACT_EDGE


def test_warped_fan_cannot_tunnel(config: SolverConfig) -> None:
    model = _couple(crossed())
    model._nodes[0][:] = [[-1, -1, -.25], [1, -1, .25], [1, 1, -.25], [-1, 1, .25]]
    model._nodes[1][:] = [[-.75, -.75, .15625], [.75, .75, .15625],
                          [.75, .75, 1.15625], [-.75, -.75, 1.15625]]
    model.add_inivel([4, 5, 6, 7], vz=-3.)
    model.output.t_end = .0625
    solver = Solver(model, config)
    # A spoke to either high corner minimizes 2*s**2 + (h - s/4)**2.
    launch(solver, horizon=.0625)
    d = .15625 * np.sqrt(32. / 33.)
    assert solver.contact_states[0].minimum_distance.numpy().item() == pytest.approx(d, rel=tol(config))
    assert 0. < solver.dt_min_buf.numpy()[0] <= .5 * d / 3. * (1. + tol(config))
    # K*g**2/2 is only 0.0625 J. The incident lip carries several joules.
    # The safety bound must stop this overload before a sign change.
    class Monitor(Solver):
        peak = 0.

        def _accumulate_contact_work(self, dt_half: float) -> None:
            super()._accumulate_contact_work(dt_half)
            current = self.x.numpy().astype(float)
            assert current[4:6, 2].mean() > current[:4, 2].mean()
            self.peak = max(self.peak, self.contact_normal_force.numpy()[4:, 2].sum())

    solver = Monitor(model, config)
    with pytest.raises(RuntimeError, match="contact|edge normal"):
        solver.run()
    assert solver.last_status_code in (STATUS_CONTACT_EDGE, STATUS_CONTACT_NUMERICS)
    x = solver.x.numpy().astype(float)
    clearance = x[4:6, 2].mean() - x[:4, 2].mean()
    work = solver.energy_buf.numpy()[ENERGY_CONTACT_NORMAL]
    print(f"warped fan {config.device} {config.precision} separation={clearance:.10g}, work={work:.10g}")
    assert 0. < clearance < H
    assert work < 0. and solver.peak > 0.


def test_coordinate_resolution_limit(config: SolverConfig) -> None:
    for offset in (0., 393216.):
        model = _couple(crossed())
        for nodes in model._nodes:
            nodes[:, 2] += offset
        model.add_inivel([4, 5, 6, 7], vx=1.)
        solver = Solver(model, config)
        solver.dt_min_buf.fill_(1.)
        solver._launch_contacts(0, 0., 0., .125)
        unresolved = offset and config.precision == "float32"
        assert solver.status_buf.numpy()[0] == (STATUS_CONTACT_NUMERICS if unresolved else 0)
        assert solver.contact_states[0].minimum_distance.numpy().item() == pytest.approx(H)


def test_welded_ridge_is_swept_before_promotion(config: SolverConfig) -> None:
    # A closed convex ridge has no free edge until a parent dies. Its
    # swept geometry still limits travel even without a current spring.
    model = _couple(crossed())
    model.add_nodes([(-.5, 2., -2.), (1.5, 2., -2.)])
    model.add_elements("shell4", 1, [[1, 0, 8, 9]])
    model.add_inivel([4, 5, 6, 7], vz=-2.)
    solver = Solver(model, config)
    launch(solver, horizon=.125)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    assert 0. < solver.dt_min_buf.numpy()[0] <= H / 4.
    x = model.nodes
    x[4:8, 2] -= H
    solver.x.assign(x)
    solver._launch_contacts(1, .01, .01, 0.)
    assert solver.status_buf.numpy()[0] == STATUS_CONTACT_EDGE
