# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Independent geometric checks of the M9 closest-point device function."""

from functools import lru_cache
from typing import Any

import numpy as np
import pytest
import warp as wp

from miniexp import ContactSurfaceSpec, Model, OutputRequest, PenaltyContact, Solver, SolverConfig
from miniexp.contact._projection import get_projection
from miniexp.precision import Precision, get_precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@lru_cache(maxsize=2)
def _probe(prec: Precision) -> Any:
    V = prec.wp_vec3
    W = wp.vec4d if prec.wp_float == wp.float64 else wp.vec4f
    project = get_projection(prec)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def probe(
        x: wp.array2d(dtype=V), count: wp.array(dtype=wp.int32),
        delta: wp.array(dtype=V), normal: wp.array(dtype=V), weights: wp.array(dtype=W),
    ):
        i = wp.tid()
        r, n, w = project(x[i, 0], x[i, 1], x[i, 2], x[i, 3], x[i, 4], count[i])
        delta[i] = V(r)
        normal[i] = V(n)
        weights[i] = W(w)

    return probe


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_segment_projection(device: str, precision: str) -> None:
    prec = get_precision(precision)
    tol = 32 * float(np.finfo(prec.np_float).eps)
    tri = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0., 0., 0.]])
    square = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    skew = np.array([[0., 0., 0.], [2., 0., .1], [1.7, 1.6, .4], [.5, 1., -.3]])
    u, v = .21, .73
    shape = np.array([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v])
    du = (1-v)*(skew[1]-skew[0]) + v*(skew[2]-skew[3])
    dv = (1-u)*(skew[3]-skew[0]) + u*(skew[2]-skew[1])
    normal = np.cross(du, dv)
    normal /= np.linalg.norm(normal)
    collapsed = np.array([[0., 0., 0.], [1., 0., 0.], [1., 0., 0.], [0., 0., 0.]])
    saddle = np.array([[-1., -1., 2.], [1., -1., -2.], [1., 1., 2.], [-1., 1., -2.]])
    offset = 2.**36 if precision == "float64" else 2.**12
    near = 1.e-10 if precision == "float64" else 1.e-5
    cases = [
        (3, tri, [.5, .25, -.5], [.625, .25, .125, 0.]),
        (3, tri, [1.5, 1.5, .5], [0., .5, .5, 0.]),
        (3, tri, [-2., -.5, 1.], [1., 0., 0., 0.]),
        (4, skew, shape @ skew + .0625 * normal, shape),
        (4, square, [1.25, .75, .5], [0., .25, .75, 0.]),
        (4, square, [-1., 2., .25], [0., 0., 0., 1.]),
        (4, square + offset, np.array([.25, .5, .125]) + offset, [.375, .125, .125, .375]),
        (4, collapsed, [.75, .5, 0.], [.25, .75, 0., 0.]),
        (3, collapsed, [.75, .5, 0.], [.25, .75, 0., 0.]),
        (4, square, [near, .5, .1], [.5*(1-near), .5*near, .5*near, .5*(1-near)]),
        (4, saddle, [0., 0., 1.], None),
    ]
    coords = np.array([np.vstack((p, xyz)) for _, xyz, p, _ in cases], dtype=prec.np_float)
    count = np.array([k for k, *_ in cases], dtype=np.int32)
    W = wp.vec4d if precision == "float64" else wp.vec4f
    outputs = [wp.empty(len(cases), dtype=t, device=device) for t in (prec.wp_vec3, prec.wp_vec3, W)]
    wp.launch(_probe(prec), dim=len(cases), device=device, inputs=[
        wp.array(coords, dtype=prec.wp_vec3, device=device),
        wp.array(count, dtype=wp.int32, device=device),
    ], outputs=outputs)
    delta, normals, weights = [a.numpy() for a in outputs]
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=tol, rtol=0.)
    assert np.all(weights >= 0.)
    for i, (_, xyz, p, expected) in enumerate(cases):
        if expected is not None:
            np.testing.assert_allclose(weights[i], expected, atol=tol, rtol=0.)
        # Compute in the same translated frame even for the large-origin case.
        foot = weights[i] @ (xyz - xyz[0])
        np.testing.assert_allclose(delta[i], (p - xyz[0]) - foot, atol=tol, rtol=0.)
    np.testing.assert_allclose(normals[3], normal, atol=tol, rtol=0.)
    np.testing.assert_allclose(normals[7:9], 0., atol=tol)
    np.testing.assert_allclose(np.linalg.norm(np.delete(normals, [7, 8], axis=0), axis=1), 1., atol=tol)
    # z=2xy has two equal minima at x=y=+/-0.5. The center is stationary
    # but its squared distance is 1, so a single Newton seed would fail.
    assert delta[-1] @ delta[-1] == pytest.approx(.75, abs=tol)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("arity", [3, 4])
@pytest.mark.parametrize("length,skew", [(1.e-12, False), (1., True), (1.e10, False)])
def test_affine_projection_force(device: str, precision: str, arity: int, length: float, skew: bool) -> None:
    """Check the force and reaction shape at u=v=1/4 in the original units."""
    if skew:
        # Nearly parallel tangents lose the small Gram cofactors in float32.
        b, d = np.array([length, 0., 0.]), np.array([length, 1.e-4 * length, 0.])
        gap = 2.e-6 * length
    else:
        b, d = np.array([length, 0., 0.]), np.array([0., length, 0.])
        gap = length / 8
    model = Model()
    vertices = [np.zeros(3), b, d] if arity == 3 else [np.zeros(3), b, b + d, d]
    master = model.add_nodes(vertices)
    slave = model.add_node(*(.25 * (b + d) + [0., 0., gap / 2]))
    model.add_point_mass(range(model.num_nodes), 1.)
    model.add_bc(range(model.num_nodes), True, True, True)
    model.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=[master]), [slave], penalty_law="linear",
        gap_min=gap, stiffness=128., vis_n=0., vis_t=0.,
    ))
    model.output = OutputRequest(t_end=.001)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    assert solver.run().reached_t_end
    weights = np.array([.5, .25, .25]) if arity == 3 else np.array([9., 3., 1., 3.]) / 16
    normalized = solver.f.numpy() / (128 * gap / 2)
    np.testing.assert_allclose(normalized[:, 2], np.r_[-weights, 1.], rtol=1.e-6, atol=0.)
    np.testing.assert_allclose(normalized[:, :2], 0., atol=1.e-12)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_warped_quad_uses_nearer_interior_minimum(device: str, precision: str) -> None:
    model = Model()
    master = model.add_nodes([
        (-1., -1., -2.310), (1., -1., .409), (1., 1., -2.469), (-1., 1., 1.456),
    ])
    slave = model.add_node(.847, .527, -.216)
    model.add_point_mass(range(5), 1.)
    model.add_bc(range(5), True, True, True)
    model.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=[master]), [slave], penalty_law="linear",
        gap_min=.899, stiffness=128., vis_n=0., vis_t=0.,
    ))
    model.output = OutputRequest(t_end=.001)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    assert solver.run().reached_t_end
    # The other stationary minimum at distance .90087002 is outside the gap.
    u, v = .9036964072136706, .42919703299193424
    shape = np.array([(1-u)*(1-v), u*(1-v), u*v, (1-u)*v])
    delta = model.nodes[slave] - shape @ model.nodes[master]
    distance = np.linalg.norm(delta)
    expected = (128. * (.899 - distance) / distance) * delta
    np.testing.assert_allclose(solver.f.numpy()[slave], expected, atol=2.e-5 if precision == "float32" else 1.e-12)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_warped_quad_against_dense_rulings(device: str, precision: str) -> None:
    """Every fixed-v slice is a segment, so only v needs dense sampling."""
    prec = get_precision(precision)
    rng = np.random.default_rng(4207)
    count = 64
    x = np.empty((count, 5, 3), dtype=prec.np_float)
    x[:, 0] = rng.uniform(-1.5, 1.5, size=(count, 3))
    x[:, 1:, :2] = [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
    x[:, 1:, 2] = rng.uniform(-4., 4., size=(count, 4))
    W = wp.vec4d if precision == "float64" else wp.vec4f
    outputs = [wp.empty(count, dtype=t, device=device) for t in (prec.wp_vec3, prec.wp_vec3, W)]
    wp.launch(_probe(prec), dim=count, device=device, inputs=[
        wp.array(x, dtype=prec.wp_vec3, device=device),
        wp.full(count, 4, dtype=wp.int32, device=device),
    ], outputs=outputs)
    delta, normals, weights = [a.numpy().astype(np.float64) for a in outputs]
    tol = 64 * np.finfo(prec.np_float).eps
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1., atol=tol, rtol=0.)
    v = np.linspace(0., 1., 4097)[:, None]
    for i, (p, a, b, c, d) in enumerate(x.astype(np.float64)):
        start = (1.-v)*a + v*d
        direction = (1.-v)*b + v*c - start
        u = np.sum((p-start)*direction, axis=1) / np.sum(direction**2, axis=1)
        residual = p - start - np.clip(u, 0., 1.)[:, None]*direction
        sampled = np.linalg.norm(residual, axis=1).min()
        np.testing.assert_allclose(delta[i], p - weights[i] @ x[i, 1:], atol=tol, rtol=0.)
        assert np.linalg.norm(delta[i]) <= sampled + tol


@pytest.mark.parametrize("origin,separation,gap,expected_vz", [
    (2.**21 + .1, .0625, .125, .008),
    (2.**22 + .23, .0625, .125, .008),  # packed separation .5 exceeds the BVH padding
    (2.**21, .34375, .3, 0.),  # packing would create contact
])
def test_initial_gap_classification_survives_packing(
    device: str, origin: float, separation: float, gap: float, expected_vz: float,
) -> None:
    model = Model()
    master = model.add_nodes([(x, y, origin) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    slave = model.add_node(0., 0., origin + separation)
    model.add_point_mass(range(5), 1.)
    model.add_bc(master, True, True, True)
    model.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=[master]), [slave], gap_min=gap, stiffness=128., vis_n=0.,
    ))
    model.output = OutputRequest(t_end=.001)
    with pytest.raises(ValueError, match="separation.*float32"):
        Solver(model, SolverConfig(device=device, precision="float32"))
    result = Solver(model, SolverConfig(device=device, precision="float64")).run()
    assert result.v[slave, 2] == pytest.approx(expected_vz)
