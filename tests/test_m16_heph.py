# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Elastic HEPH operator checks against OpenCourant solidez/szhour3.F."""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import ElasticMaterial, Model, Part, SolidProperty, Solver, SolverConfig

_SIGNS = np.array([
    [-1., -1., -1.], [1., -1., -1.], [1., 1., -1.], [-1., 1., -1.],
    [-1., -1., 1.], [1., -1., 1.], [1., 1., 1.], [-1., 1., 1.],
])
_MODES = np.prod(_SIGNS, axis=1, keepdims=True) * np.column_stack((_SIGNS, np.ones(8)))


def _brick(coords: np.ndarray, nu: float = .25) -> Model:
    model = Model()
    model.add_material(ElasticMaterial(1, "elastic", 1., E=2.*(1.+nu), nu=nu))
    model.add_property(SolidProperty(1, heph=True))
    model.add_part(Part(1, "brick", 1, 1))
    model.add_nodes(coords)
    model.add_elements("hex8", 1, np.arange(8).reshape(1, 8))
    return model


def _mean_rate(xyz: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Independent Gauss integration of the velocity gradient on the midpoint map."""
    vol = 0.
    integral = np.zeros((3, 3))
    for gp in _SIGNS / np.sqrt(3.):
        factors = 1. + _SIGNS * gp
        deriv = _SIGNS * np.roll(factors, 1, axis=1) * np.roll(factors, 2, axis=1) / 8.
        jac = xyz.T @ deriv
        weight = np.linalg.det(jac)
        vol += weight
        integral += weight * velocity.T @ deriv @ np.linalg.inv(jac)
    grad = integral / vol
    return .5 * (grad + grad.T)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_coupled_heph_modes(device: str, precision: str) -> None:
    edges = np.array([2., .5, 1.])
    solver = Solver(_brick(.5*_SIGNS*edges), SolverConfig(device=device, precision=precision))
    rates = np.array([[1., 2., 3.], [2., 3., -1.], [-1., 1., 2.], [2., -1., 1.]])
    solver.v.assign((_MODES @ rates).astype(precision))
    solver.dt_min_buf.fill_(1.e20)
    dt = 1.e-3
    solver._launch_internal_forces(dt, .8)
    assert not solver.status_buf.numpy()[0]
    tol = 2.e-5 if precision == "float32" else 1.e-10
    expected = rates * dt / (12. * edges)
    np.testing.assert_allclose(solver.block_states[0][1].hg_state.numpy().reshape(4, 3),
                               expected, atol=0., rtol=tol)
    # Explicit source rows for J=(8,2,4) and nu=1/4, independent of kernel loops.
    u, v, w = rates.T
    response = np.array([
        [20*u[0]+4*v[1]+2*w[2], (128*v[0]+8*u[1])/3, (32*w[0]+4*u[2])/3],
        [(8*u[1]+8*v[0])/3, 5*v[1]+4*u[0]+8*w[2], (32*w[1]+16*v[2])/3],
        [(8*u[2]+4*w[0])/3, (128*v[2]+16*w[1])/3, 17*w[2]+2*u[0]+8*v[1]],
        [5*u[3]/6, 80*v[3]/6, 20*w[3]/6],
    ])
    visc = .00666666667 * .25 * .1 * np.sqrt(3.)
    modal = response * (dt/3 + visc)
    # At the current affine geometry, bulk forces do not enter modal work.
    # The midpoint map does warp under simultaneous non-affine rates, so
    # the material and pressure contributions to total force need mean D.
    np.testing.assert_allclose(-_MODES.T @ solver.f.numpy(), modal, atol=tol*abs(modal).max(), rtol=tol)
    v = _MODES @ rates
    d = _mean_rate(.5*_SIGNS*edges - .5*dt*v, v)
    stress = dt * (2.*d + np.trace(d)*np.eye(3))
    compression = max(0., -np.trace(d))
    pressure = compression * (1.5**2*compression + .06*np.sqrt(3.))
    force = -_MODES @ modal / 8 - (_SIGNS/(4.*edges)) @ (stress - pressure*np.eye(3))
    np.testing.assert_allclose(solver.f.numpy(), force, atol=tol*abs(force).max(), rtol=tol)
    work = np.sum(rates*response)*dt*(dt/6 + visc)
    work += dt * (.5*np.sum(stress*d) + pressure*compression)
    assert solver.energy_buf.numpy()[0] == pytest.approx(work, rel=tol)
    assert solver.energy_buf.numpy()[1] == 0.
    np.testing.assert_allclose(solver.mass.numpy(), 1./8, rtol=tol)
    assert 0 < solver.dt_min_buf.numpy()[0] < .8*edges.min()/np.sqrt(3.)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("scale", [.001, 1., 1000.])
def test_affine_heph_patch(device: str, precision: str, scale: float) -> None:
    # A rotated, non-affine brick needs the SZDERI3 projection to reproduce
    # homogeneous stretch with zero stabilization and no resultant or couple.
    coords = .5 * _SIGNS
    coords[5] += [.2, -.05, .03]
    coords = scale * (coords @ np.array([[.8, -.6, 0.], [.6, .8, 0.], [0., 0., 1.]]))
    solver = Solver(_brick(coords), SolverConfig(device=device, precision=precision))
    solver.v.assign((coords/scale).astype(precision))
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(scale*.001, .8)
    assert not solver.status_buf.numpy()[0]
    block = solver.block_states[0][1]
    tol = 2.e-6 if precision == "float32" else 1.e-13
    np.testing.assert_allclose(block.hg_state.numpy(), 0., atol=.001*tol)
    force = solver.f.numpy()
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=tol*np.linalg.norm(force))
    np.testing.assert_allclose(np.cross(coords, force).sum(axis=0), 0., atol=tol*scale*np.linalg.norm(force))
    expected = np.eye(3)*.005/(1.-.0005)
    np.testing.assert_allclose(block.stress.numpy()[0], expected, atol=.005*tol)
    assert block.hg_state.numpy().nbytes == 12 * np.dtype(precision).itemsize


@pytest.mark.host
def test_heph_is_a_distinct_specialization() -> None:
    model = _brick(_SIGNS)
    model.add_property(SolidProperty(2))
    model.add_part(Part(2, "legacy", 1, 2))
    model.add_elements("hex8", 2, np.arange(8).reshape(1, 8))
    blocks = model.build_element_blocks()
    assert sorted(b.formulation for b in blocks) == [0, 24]
    for size in (4, 8):
        assert blocks[0].estimate_block_bytes(size) == blocks[1].estimate_block_bytes(size)
    for params in (dict(isolid=1), dict(hg_visc=0.), dict(hg_stiff=0.)):
        with pytest.raises(ValueError, match="HEPH"):
            SolidProperty(1, heph=True, **params).validate()


@pytest.mark.host
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_heph_kernel_cache_and_packed_poisson_ratio(precision: str) -> None:
    from miniexp.elements.hex8 import Hex8Handler, _build_hex8_kernels
    from miniexp.precision import get_precision

    model = _brick(_SIGNS, nu=-.125)
    model.add_property(SolidProperty(2))
    model.add_part(Part(2, "legacy", 1, 2))
    model.add_elements("hex8", 2, np.arange(8).reshape(1, 8))
    prec = get_precision(precision)
    law = model.materials[1].law_type
    fb = _build_hex8_kernels(law, None, prec)
    heph = _build_hex8_kernels(law, None, prec, True)
    assert heph["mat_spec"].supports_heph
    assert heph["internal_forces"].module is not fb["internal_forces"].module
    assert heph["init_geom"].module is not fb["init_geom"].module
    assert heph["reassemble_active_mass"] is fb["reassemble_active_mass"]
    for block in model.build_element_blocks():
        state = Hex8Handler().init_block(block, model.nodes, "cpu", prec)
        assert state.kernels is (heph if block.formulation == 24 else fb)
        assert state.mat_params_arr.numpy()["nu"].item() == -.125


def _deck(tmp_path, *, mid=1, other="", viscosity="1.5 .06", ismstr=2):
    from miniexp.io.rad import load_rad

    path = tmp_path / "brick.rad"
    path.write_text(f"""/BEGIN
heph
2024 0
kg m s
kg m s
/MAT/LAW1/1
elastic
1
2 .25
/MAT/LAW2/2
plastic
1
2 .3
1 1 1 0 0
0.01 2 0 0 0 0
/PROP/SOLID/1
solid
24 {ismstr}
{viscosity}
/PART/1
brick
1 {mid}
/NODE
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
5 0 0 1
6 1 0 1
7 1 1 1
8 0 1 1
/BRICK/1
1 1 2 3 4 5 6 7 8
{other}
/END
""", encoding="ascii")
    return load_rad(path)


@pytest.mark.host
def test_heph_card_defaults_and_rejections(tmp_path) -> None:
    prop = _deck(tmp_path, viscosity="0 0").properties[1]
    assert (prop.heph, prop.q1_quad, prop.q2_lin) == (True, 1.1, .05)
    assert _deck(tmp_path, viscosity="0 0", ismstr=0).properties[1] == prop
    assert not _deck(tmp_path, mid=2).properties[1].heph
    with pytest.raises(ValueError, match="HEPH"):
        _deck(tmp_path, viscosity="1.5 .06 .02")
    with pytest.raises(ValueError, match="unknown material_id"):
        _deck(tmp_path, mid=3)
    for mid in (1, 2):
        with pytest.raises(ValueError, match="HEPH"):
            _deck(tmp_path, mid=mid, other=f"/PART/2\nother\n1 {3-mid}\n/BRICK/2\n2 1 2 3 4 5 6 7 8")
    tet = "/PART/2\nother\n1 1\n/TETRA4/2\n2 1 2 3 5"
    model = _deck(tmp_path, other=tet)
    assert {b.elem_type: b.formulation for b in model.build_element_blocks()} == {"hex8": 24, "tet4": 0}
    shared = _deck(tmp_path, other=tet, viscosity="0 0")
    assert {b.elem_type: b.formulation for b in shared.build_element_blocks()} == {"hex8": 24, "tet4": 0}
    assert (shared.properties[1].q1_quad, shared.properties[1].q2_lin) == (1.1, .05)


@pytest.mark.host
@pytest.mark.parametrize("invalid", [0, 1, None, "False", "true", np.bool_(True)])
def test_heph_requires_boolean(invalid) -> None:
    with pytest.raises(ValueError, match="heph must be a bool"):
        SolidProperty(1, heph=invalid).validate()


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("offset", [0., -.1])
def test_heph_corner_inversion(device: str, precision: str, offset: float) -> None:
    # One collapsed or reversed edge still gives positive interior samples.
    coords = .5 * (_SIGNS + 1.)
    folded = coords.copy()
    folded[6] = folded[5] + [0., offset, 0.]
    cfg = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    with pytest.raises(ValueError, match="locally inverted initial volume"):
        Solver(_brick(folded), cfg)
    for current, midpoint in ((folded, coords), (coords, folded)):
        solver = Solver(_brick(coords), cfg)
        solver.x.assign(current.astype(precision))
        solver.v.assign((2.*(current-midpoint)).astype(precision))
        solver._launch_internal_forces(1., .8)
        assert tuple(solver.status_buf.numpy()[:2]) == (1, 1)
        np.testing.assert_array_equal(solver.block_states[0][1].hg_state.numpy(), 0.)
        np.testing.assert_array_equal(solver.f.numpy(), 0.)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("rate,cfl,capped", [
    (.2, .8, False), (-.02, .25, False), (-.02, .5, True), (-.2, 1., True),
])
def test_heph_bulk_pressure_and_stable_step(
    device: str, precision: str, rate: float, cfl: float, capped: bool,
) -> None:
    """Check expansion, secant-controlled compression and the tangent cap.

    OpenCourant engine/source/materials/mat_share/mqviscb.F:181-216,257-258.
    E=2, nu=0, rho=1 gives c=sqrt(2) and principal acoustic stiffness 2G.
    """
    edges = np.array([4., 2., 1.])
    xyz = .5 * _SIGNS * edges
    solver = Solver(_brick(xyz, nu=0.), SolverConfig(device=device, precision=precision,
                                                     allow_cpu_fallback=False))
    solver.v.assign((rate * xyz).astype(precision))
    solver.dt_min_buf.fill_(1.e20)
    dt = .002
    solver._launch_internal_forces(dt, cfl)
    assert not solver.status_buf.numpy()[0]
    volume = edges.prod()
    length = np.cbrt(volume)
    slope = rate / (1. - .5*dt*rate)
    compression = max(0., -3.*slope)
    qx = .06*np.sqrt(2.) + 1.5**2 * length * compression
    pressure = length * compression * qx
    stress = 2.*dt*slope
    force = (pressure - stress) * _SIGNS * volume / (4.*edges)
    tol = 2.e-5 if precision == "float32" else 1.e-10
    np.testing.assert_allclose(solver.f.numpy(), force, rtol=tol, atol=0.)
    work = volume * dt * (1.5*stress*slope + pressure*compression)
    assert solver.energy_buf.numpy()[0] == pytest.approx(work, rel=tol)
    assert solver.energy_buf.numpy()[1] == 0.
    # On this 4:2:1 brick the acoustic bound dominates all elastic HG rows.
    inv_l = np.linalg.norm(1./edges)
    secant = qx * inv_l
    tangent = length * (qx + 1.5**2 * length * compression) * inv_l**2
    target = cfl / (np.sqrt(2. + secant**2) + secant)
    critical = 1. / (np.sqrt(2. + tangent**2) + tangent)
    assert (target > critical) == capped
    assert solver.dt_min_buf.numpy()[0] == pytest.approx(min(target, critical), rel=tol)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_heph_distorted_interior_equilibrium(device: str, precision: str) -> None:
    """Audit patch: two warped faces must cancel at their common interior node."""
    from examples.m9_contact import grid

    xyz, conn = grid(*([np.arange(3.)]*3))
    xyz[19, 0] += .2
    xyz[23, 1] += .2
    model = Model()
    model.add_material(ElasticMaterial(1, "elastic", 1., E=2.5, nu=.25))
    model.add_property(SolidProperty(1, heph=True))
    model.add_part(Part(1, "patch", 1, 1))
    model.add_nodes(xyz)
    model.add_elements("hex8", 1, conn)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    solver.v.assign(xyz.astype(precision))
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(.001, .8)
    assert not solver.status_buf.numpy()[0]
    block = solver.block_states[0][1]
    force = solver.f.numpy()
    tol = 2.e-6 if precision == "float32" else 1.e-13
    stress = np.eye(3)*.005/(1.-.0005)
    print(device, precision, "interior force", force[13], "peak", np.linalg.norm(force, axis=1).max())
    np.testing.assert_allclose(block.stress.numpy(), np.broadcast_to(stress, (8, 3, 3)), atol=.005*tol, rtol=0.)
    np.testing.assert_allclose(block.hg_state.numpy(), 0., atol=.001*tol)
    np.testing.assert_allclose(force[13], 0., atol=tol*np.linalg.norm(force, axis=1).max())
    assert 0. < solver.dt_min_buf.numpy()[0] < .8/np.sqrt(3.)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_heph_inversion_between_samples(device: str, precision: str) -> None:
    # det(2J) = (1-3t)(1-4t) changes sign twice below the center.
    xyz = .5*(_SIGNS+1.)
    folded = xyz.copy()
    folded[4:, 0] *= -2.
    folded[4:, 1] *= -3.
    cfg = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    with pytest.raises(ValueError, match="locally inverted initial volume"):
        Solver(_brick(folded), cfg)
    for current, midpoint in ((folded, xyz), (xyz, folded)):
        solver = Solver(_brick(xyz), cfg)
        solver.x.assign(current.astype(precision))
        solver.v.assign((2.*(current-midpoint)).astype(precision))
        solver._launch_internal_forces(1., .8)
        assert tuple(solver.status_buf.numpy()[:2]) == (1, 1)
        np.testing.assert_array_equal(solver.block_states[0][1].hg_state.numpy(), 0.)
        np.testing.assert_array_equal(solver.f.numpy(), 0.)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_heph_translation(device: str, precision: str) -> None:
    xyz = .5*(_SIGNS+1.)
    xyz[5] += [.25, -.0625, .03125]
    model = _brick(xyz)
    model.materials[1].E = 70.e9
    model.materials[1].rho = 2700.
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    solver.v.assign(np.tile([100., 15., 37.], (8, 1)).astype(precision))
    solver._launch_internal_forces(2.**-14, .8)
    assert not solver.status_buf.numpy()[0]
    state = solver.block_states[0][1]
    np.testing.assert_array_equal(state.stress.numpy(), 0.)
    np.testing.assert_array_equal(state.hg_state.numpy(), 0.)
    np.testing.assert_array_equal(solver.f.numpy(), 0.)
    np.testing.assert_array_equal(solver.energy_buf.numpy(), 0.)


def test_heph_slender_affine_shear(device: str) -> None:
    a, b, c = np.array([[1., 0., 1.], [0., 1., 1.], [1., 1., 2.+1./128.]])
    xyz = np.array([np.zeros(3), a, a+b, b, c, a+c, a+b+c, b+c])
    velocity = np.zeros_like(xyz)
    velocity[:, 0] = -xyz[:, 2]
    model = _brick(xyz, nu=0.)
    model.materials[1].E = 1.e9
    model.materials[1].rho = 1.e3
    shear = np.zeros((3, 3))
    shear[0, 2] = shear[2, 0] = -5.
    area = _SIGNS @ np.linalg.inv(np.array([a, b, c])).T / (4.*128.)
    expected = -area @ shear
    forces = []
    for precision in ("float64", "float32"):
        solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
        solver.v.assign(velocity.astype(precision))
        solver._launch_internal_forces(1.e-8, .8)
        assert not solver.status_buf.numpy()[0]
        state = solver.block_states[0][1]
        np.testing.assert_allclose(state.stress.numpy()[0], shear, atol=1.e-6, rtol=1.e-6)
        np.testing.assert_allclose(state.hg_state.numpy(), 0., atol=1.e-10)
        forces.append(solver.f.numpy())
        np.testing.assert_allclose(forces[-1], expected, atol=1.e-6, rtol=1.e-6)
    print(device, "relative force difference", np.linalg.norm(forces[0]-forces[1])/np.linalg.norm(forces[0]))
    np.testing.assert_allclose(forces[0], forces[1], atol=1.e-6, rtol=1.e-6)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("family", ["hex8", "penta6"])
def test_physical_history_rejected_step(device: str, precision: str, family: str) -> None:
    """A failed final time-step check must leave the accepted state intact."""
    from test_m16_penta6 import _prism

    if family == "hex8":
        model = _brick(.5*_SIGNS)
        mode = _MODES[:, 1]
    else:
        model = _prism()
        mode = np.array([-1., 1., 0., 1., -1., 0.])
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    motion = np.zeros_like(model.nodes, dtype=precision)
    motion[:, 0] = mode
    solver.v.assign(motion)
    block = solver.block_states[0][1]
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(.001, .8)
    assert not solver.status_buf.numpy()[0]
    history = block.hg_state.numpy().copy()
    assert np.any(history)
    stress = block.stress.numpy().copy()
    forces = solver.f.numpy().copy()
    energy = solver.energy_buf.numpy().copy()
    step = solver.dt_min_buf.numpy().copy()
    # The internal kernel probe supplies zero CFL to force a late rejection
    # after evaluating an otherwise valid nonzero mode increment.
    solver._launch_internal_forces(.001, 0.)
    assert solver.status_buf.numpy()[0] == 1
    np.testing.assert_array_equal(block.hg_state.numpy(), history)
    np.testing.assert_array_equal(block.stress.numpy(), stress)
    np.testing.assert_array_equal(solver.f.numpy(), forces)
    np.testing.assert_array_equal(solver.energy_buf.numpy(), energy)
    np.testing.assert_array_equal(solver.dt_min_buf.numpy(), step)
