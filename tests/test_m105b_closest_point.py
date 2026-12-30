# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed segment projection, first-endpoint weights and contact exclusions."""

from itertools import product
from typing import Any

import numpy as np
import pytest
import warp as wp

from m105b_helpers import config, crossed, launch, tol
from miniexp import (
    ContactSurfaceSpec, EdgeContact, ElasticMaterial, Model, OutputRequest, Part,
    ShellProperty, Solver, SolverConfig, get_precision,
)
from miniexp.contact._edge_geometry import closest_points, edge_valid, normal_valid
from miniexp.solver import STATUS_CONTACT_EDGE, raise_contact_error

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel(enable_backward=False)
def _probe(x: wp.array2d(dtype=Any), out: wp.array2d(dtype=wp.float64)):
    i = wp.tid()
    s1 = wp.vec3d(x[i, 0])
    s2 = wp.vec3d(x[i, 1])
    m1 = wp.vec3d(x[i, 2])
    m2 = wp.vec3d(x[i, 3])
    if edge_valid(s1, s2) and edge_valid(m1, m2):
        a, b, axis, d = closest_points(s1, s2, m1, m2)
        out[i, 0] = a
        out[i, 1] = b
        for j in range(3):
            out[i, 2 + j] = d * axis[j]
        out[i, 5] = wp.float64(1.0)
        if normal_valid(s1, s2, m1, m2, d):
            out[i, 5] = wp.float64(2.0)


def _project(points: np.ndarray, device: str, precision: str) -> np.ndarray:
    x = wp.array(points, dtype=get_precision(precision).wp_vec3, device=device)
    result = wp.zeros((len(points), 6), dtype=wp.float64, device=device)
    wp.launch(_probe, dim=len(points), inputs=[x, result], device=device)
    return result.numpy()


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_stationarity_and_boundary_kkt(device: str, precision: str) -> None:
    # The nearly parallel skew pair has a unique interior solution even
    # though its directly evaluated Gram determinant rounds to zero.
    tiny = 2.**-32
    pairs = [
        [(-1, 0, 0), (3, 0, 0), (0, -3, .25), (0, 1, .25)],
        [(-1, 0, 0), (1, 0, 0), (-1, -tiny, .25), (1, tiny, .25)],
        [(0, 0, 0), (2, 0, 0), (1, 1, 0), (3, 1, 0)],
        [(0, 0, 0), (2, 0, 0), (3, 1, 0), (1, 1, 0)],
        [(0, 0, 0), (1, 0, 0), (3, 0, 0), (4, 0, 0)],
        [(0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 4, 0)],
        [(0, 0, 0), (1, 0, 0), (2, -1, 0), (2, 3, 0)],
        [(-1, 0, 0), (1, 0, 0), (-1, -3*tiny, .25), (1, -tiny, .25)],
    ]
    random_pairs = np.random.default_rng(133).normal(size=(256, 4, 3))
    original = np.concatenate([pairs, random_pairs])
    x = original.astype(precision).astype(np.float64)
    result = _project(x, device, precision)
    assert np.all(result[:, 5] == 2)
    np.testing.assert_array_equal(result[:2, :2], [[.75, .25], [.5, .5]])
    np.testing.assert_array_equal(result[4:7, :2], [[0, 1], [0, 1], [0, .75]])
    # The last pair has distinct endpoint distances that round to the same
    # binary64 value. The true constrained minimum is at the right end.
    np.testing.assert_array_equal(result[7, :2], [0, 0])
    a, b = result[:, 0:1], result[:, 1:2]
    delta = result[:, 2:5]
    s1, s2, m1, m2 = x.transpose(1, 0, 2)
    tol = 1.e-5 if precision == "float32" else 1.e-10
    if device != "cpu":
        np.testing.assert_allclose(result, _project(x, "cpu", precision), atol=tol, rtol=0.)
    if precision == "float32":
        np.testing.assert_allclose(result, _project(original, device, "float64"), atol=1.e-4, rtol=0.)
    swapped = _project(x[:, [2, 3, 0, 1]], device, precision)
    np.testing.assert_allclose(swapped[:, [1, 0]], result[:, :2], atol=tol, rtol=0.)
    np.testing.assert_allclose(swapped[:, 2:5], -delta, atol=tol, rtol=0.)
    assert np.all((result[:, :2] >= 0.) & (result[:, :2] <= 1.))
    np.testing.assert_allclose(delta, a*s1 + (1-a)*s2 - b*m1 - (1-b)*m2, atol=tol, rtol=0.)
    # The objective is convex. Nonnegative directional derivatives toward
    # every end of the two parameter intervals suffice for a global minimum.
    for w, direction in ((a, s1 - s2), (b, m2 - m1)):
        gradient = np.sum(delta * direction, axis=1, keepdims=True)
        assert np.min(-w * gradient) >= -tol
        assert np.min((1. - w) * gradient) >= -tol


def test_oblique_nearly_parallel_support_points(device: str) -> None:
    # All coordinates are exact binary fractions. The midpoint offset is
    # perpendicular to both directions. A naive cross product can move the
    # load all the way to one endpoint while preserving the reported distance.
    u = np.array([798723277, 662123577, 809121811]) * 2.**-30
    offset = np.array([0., u[2], -u[1]]) / 8.
    pairs = []
    for exponent in (-16, -24, -28, -32):
        v = u + [2.**exponent, 0., 0.]
        pairs.append([-.5*u, .5*u, offset - .5*v, offset + .5*v])
    rows = _project(np.array(pairs), device, "float64")
    np.testing.assert_allclose(rows[:, :2], .5, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(rows[:, 2:5], np.tile(-offset, (len(rows), 1)), atol=1.e-10, rtol=0.)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_parallel_overlap_independent_of_edge_and_node_order(device: str, precision: str) -> None:
    # Reversing the direction of projection can change the final bit of the
    # squared distance, selecting opposite ends of this oblique overlap.
    points = np.array([(0., 0., 0.), (3., 3., 3.), (1.25, 1.125, .875), (4.25, 4.125, 3.875)])
    orders = []
    for i, j, swap in product(range(2), repeat=3):
        s, m = [i, 1-i], [2+j, 3-j]
        orders.append(m + s if swap else s + m)
    rows = _project(points[orders], device, precision)
    locations = []
    for order, (a, b, *_) in zip(orders, rows):
        s1, s2, m1, m2 = points[order]
        pair = [a*s1 + (1-a)*s2, b*m1 + (1-b)*m2]
        locations.append(pair if order[0] < 2 else pair[::-1])
    np.testing.assert_allclose(locations, [locations[0]] * 8, atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(np.linalg.norm(rows[:, 2:5], axis=1), np.sqrt(7./96.), rtol=1.e-14)


def test_near_parallel_pair_retains_its_force(device: str) -> None:
    # Round 4 regression. The old endpoint rewrite inflated the distance to
    # 0.36577 m and dropped the pair despite its positive penetration.
    s = [(4., 4., .09375), (3., 3., .09375)]
    m = [(3. + 2.**-51, 3., 0.), (3.25, 3.25, 2.**-50)]
    row, = _project(np.array([s + m]), device, "float64")
    assert np.linalg.norm(row[2:5]) == pytest.approx(.09375, abs=1.e-14)
    solver = Solver(crossed(), SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    state, = solver.contact_states
    # Isolate the selected segments from the other six perimeter edges.
    conn = state.conn.numpy()
    live = np.all(conn == [0, 1], axis=1) | np.all(conn == [4, 5], axis=1)
    assert live.sum() == 2
    state.active.assign(live.astype(np.int32))
    points = solver.x.numpy().copy()
    points[:2], points[4:6] = m, s
    solver.x.assign(points)
    launch(solver)
    assert state.min_distance.numpy().item() == pytest.approx(.09375, abs=1.e-14)
    expected = 6. * .03125 / (1. - .03125 / .1125)
    assert solver.contact_normal_force.numpy()[4:, 2].sum() == pytest.approx(expected, rel=1.e-12)


@pytest.mark.parametrize("defect", ["contact", "distance", "penetration", "normal", "weights", "cutoff"])
def test_initial_packing_rejects_changed_contact(device: str, defect: str) -> None:
    if defect == "contact":
        model = crossed(distance=.125 - 2.**-30)
    elif defect == "distance":
        model = crossed(distance=2.**-12 + 2.**-23)
        for panel in model._nodes:
            panel[:, 2] += 8.
    elif defect == "penetration":
        model = crossed(distance=.125 - 2.**-18 - 2.**-30)
    elif defect == "cutoff":
        # The exact distance is above the binary32 safety limit, but rounds
        # to equality. The exact and packed penetrations still agree to 1e-8.
        model = crossed(gap_min=20000 * 2.**-17, distance=2009 * 2.**-17 + 2.**-33)
    else:
        model = crossed()
        if defect == "weights":
            model._nodes[0][:, 0] += 8192. + 2.**-12
            model._nodes[1][:, 0] += 8192.
        else:
            model._nodes[0][:, 0] += 4096.
            model._nodes[1][:, 0] += 4097.5 + 2.**-14
    with pytest.raises(ValueError, match="contact geometry changed in float32"):
        Solver(model, SolverConfig(device=device, precision="float32", allow_cpu_fallback=False))


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_scale_offset_and_undefined_normals(device: str, precision: str) -> None:
    pairs = np.array([
        [(-1, 0, 0), (3, 0, 0), (0, -3, .25), (0, 1, .25)],
        [(0, 0, 0), (2, 0, 0), (1, 0, 0), (3, 0, 0)],
        [(0, 0, 0), (3, 0, 0), (1, -2, 0), (1, 1, 0)],
        [(0, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)],
    ])
    shift = 2.**(16 if precision == "float32" else 40)
    scales = np.array([2.**-30, 1., 2.**30])
    x = (pairs + [shift, -shift, shift]) * scales[:, None, None, None]
    result = _project(x.reshape(-1, 4, 3), device, precision).reshape(3, 4, 6)
    assert np.isfinite(result).all()
    for scale, rows in zip(scales, result):
        np.testing.assert_array_equal(rows[:, 5], [2, 1, 1, 0])
        np.testing.assert_array_equal(rows[0, :2], [.75, .25])
        np.testing.assert_array_equal(rows[0, 2:5] / scale, [0., 0., -.25])


def _corner(collapse: bool = False) -> Model:
    model = Model()
    model.output = OutputRequest(t_end=1.)
    model.add_material(ElasticMaterial(1, "sheet", 8., E=128., nu=.25))
    model.add_property(ShellProperty(1, thickness=.125, n_ipts=2))
    model.add_nodes([(0, 0, 0), (0 if collapse else 1, 0, 0), (1, 1, 0), (0, 1, 0),
                     (2, 1, 0), (2, 2, 0), (1, 2, 0)])
    for pid, nodes in ((1, [0, 1, 2, 3]), (2, [2, 4, 5, 6])):
        model.add_part(Part(pid, "sheet", 1, 1))
        model.add_elements("shell4", pid, [nodes])
    model.add_contact(EdgeContact(surface=ContactSurfaceSpec(part_ids=[1]),
                                 secondary_surface=ContactSurfaceSpec(part_ids=[2])))
    return model


@pytest.mark.host
def test_distinct_nodes_on_zero_length_edge_rejected() -> None:
    with pytest.raises(ValueError, match="zero-length edge"):
        _corner(collapse=True).validate()


def test_two_lines_sharing_one_node_do_not_react(config: SolverConfig) -> None:
    solver = Solver(_corner(), config)
    launch(solver)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    np.testing.assert_array_equal(solver.nodal_k_contact.numpy(), 0.)


def test_self_contact_each_physical_pair_once(config: SolverConfig) -> None:
    reference = Solver(crossed(), config)
    single = Solver(crossed(self_contact=True), config)
    launch(reference)
    launch(single)
    # Adjacent edges sharing shell vertices must not trigger d = 0. The
    # crossing of the two nonincident rims must carry exactly one reaction.
    force = reference.contact_normal_force.numpy()
    assert np.linalg.norm(force) > 0.
    np.testing.assert_allclose(single.contact_normal_force.numpy(), force, rtol=tol(config))
    np.testing.assert_allclose(single.nodal_k_contact.numpy(), reference.nodal_k_contact.numpy(),
                               rtol=tol(config))


@pytest.mark.parametrize("defect", ["collapse", "crossing", "collinear"])
def test_runtime_geometry_error(config: SolverConfig, defect: str) -> None:
    solver = Solver(crossed(), config)
    # Change the device positions after setup, isolating the contact phase
    # from the shell Jacobian check on the same degenerate geometry.
    points = solver.x.numpy().copy()
    if defect == "collapse":
        points[1] = points[0]
    elif defect == "crossing":
        points[4:, 2] -= points[4, 2]
    else:
        points[4:] = [(-.25, 0, 0), (.75, 0, 0), (.75, 0, 2), (-.25, 0, 2)]
    solver.x.assign(points)
    solver.dt_min_buf.fill_(1.e4)
    solver._launch_contacts(1, .01, .01, 0.)
    status = int(solver.status_buf.numpy()[0])
    assert status == STATUS_CONTACT_EDGE
    with pytest.raises(RuntimeError, match="edge"):
        raise_contact_error(status, 1)
    assert np.isfinite(solver.contact_normal_force.numpy()).all()
