# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""OpenCourant engine/source/elements/solid/solide6z/s6zhourg3.F90
and starter/source/elements/thickshell/solide6c/s6mass3.F.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from miniexp import (
    STATUS_INVERSION, STATUS_OK, ElasticMaterial, Model, OutputRequest, Part,
    SolidProperty, Solver, SolverConfig, estimate_model_memory,
)
from miniexp.io.rad import load_rad

X = np.array([[0., 0., 0.], [1., 0., 0.], [.5, 1., 0.],
              [0., 0., 1.], [1., 0., 1.], [.5, 1., 1.]])


def _prism(nodes: np.ndarray = X) -> Model:
    model = Model()
    model.add_nodes(nodes.copy())
    model.add_material(ElasticMaterial(1, "elastic", 1., E=2., nu=0.))
    model.add_property(SolidProperty(1, isolid=24))
    model.add_part(Part(1, "prism", 1, 1))
    model.add_elements("penta6", 1, [list(range(6))], elem_ids=[81])
    return model


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_penta6_modal_work(device: str, precision: str) -> None:
    solver = Solver(_prism(), SolverConfig(device=device, precision=precision))
    dt = .001
    motion = np.zeros_like(X)
    motion[:, 0] = [-1, 1, 0, 1, -1, 0]
    solver.v.assign(motion.astype(precision))
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(dt, .8)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    block = solver.block_states[0][1]
    tol = 1.e-5 if precision == "float32" else 1.e-10
    # S6ZHOUR3 collapsed virtual prism has J=(2,4,4), H11=8.
    # Only modes xz and xyz have nonzero rates (-1/2, +1/2).
    np.testing.assert_allclose(block.stress.numpy(), 0., atol=tol*dt)
    expected = np.zeros((4, 3))
    expected[[1, 3], 0] = [-dt/12, dt/12]
    np.testing.assert_allclose(block.hg_state.numpy().reshape(4, 3), expected, atol=tol*dt)
    damping = .00666666667 * .25 * .1 * np.cbrt(.5) * np.sqrt(2.)
    work_rate = 4. + 4./3.
    work = work_rate * dt * (dt/6. + damping)
    assert solver.energy_buf.numpy()[0] == pytest.approx(work, rel=tol, abs=0.)
    assert solver.energy_buf.numpy()[1] == 0.
    f = solver.f.numpy()
    np.testing.assert_allclose(f, -motion * work_rate * (dt/3. + damping)/4., atol=tol*dt)
    np.testing.assert_allclose(np.cross(X, f).sum(axis=0), 0., atol=tol*dt)
    assert 0. < solver.dt_min_buf.numpy()[0] < 1.


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_mass_planning_and_output(device: str, precision: str, tmp_path: Path) -> None:
    model = _prism()
    model.output = OutputRequest(t_end=.001, output_dir=str(tmp_path))
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    size = np.dtype(precision).itemsize
    fixed = (31 + 6)*size + 8 + size + 4
    expected = 48 + (9 + 2 + 12 + 5)*size + fixed
    assert solver.resource_plan.estimate.element_bytes == expected
    assert estimate_model_memory(model, solver.element_blocks, precision).element_bytes == expected
    np.testing.assert_allclose(solver.mass.numpy(), 1./12, rtol=1.e-14)
    result = solver.run()
    assert result.status_code == STATUS_OK and result.vtk_pvd_path
    data = ET.parse(max(result.vtk_pvd_path.parent.glob("*.vtu")))
    for name, values in (("types", [13]), ("offsets", [6]), ("connectivity", list(range(6)))):
        raw = data.findtext(f".//DataArray[@Name='{name}']")
        np.testing.assert_array_equal(np.fromstring(raw, sep=" "), values)
    handler, block = solver.block_states[0]
    solver.mass.zero_()
    solver.node_elem_count.zero_()
    handler.reassemble_active_mass(block, solver.mass, solver.node_elem_count)
    np.testing.assert_allclose(solver.mass.numpy(), 1./12, rtol=1.e-14)
    np.testing.assert_array_equal(solver.node_elem_count.numpy(), 1)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_penta6_fold(device: str, precision: str) -> None:
    cfg = SolverConfig(device=device, precision=precision)
    # The top triangle reverses both in-plane axes. Endpoint and center
    # Jacobians remain positive, yet J(t) = (1-4t)(1-3t) is negative inside.
    twist = X.copy()
    twist[3:, :2] *= [-3., -2.]
    # The two endpoint faces also admit an axial double root. Floating
    # division at the minimum can round this zero to a positive value.
    folds = [twist]
    for lower, upper in ((11./16., -19./16.), (13., -9.)):
        pinch = X.copy()
        pinch[:3, :2] *= lower
        pinch[3:, :2] *= upper
        folds.append(pinch)
    for bad in (*folds, X[[0, 2, 1, 3, 5, 4]], X[[0, 1, 2, 3, 5, 4]]):
        with pytest.raises(ValueError, match="element ID 81"):
            Solver(_prism(bad), cfg)
    for twist, middle in ((shape, mid) for shape in folds for mid in (False, True)):
        solver = Solver(_prism(), cfg)
        if middle:
            solver.v.assign((2.*(X-twist)).astype(precision))
        else:
            solver.x.assign(twist.astype(precision))
        solver._launch_internal_forces(1., .8)
        assert tuple(solver.status_buf.numpy()[:2]) == (STATUS_INVERSION, 81)
        np.testing.assert_array_equal(solver.f.numpy(), 0.)
        np.testing.assert_array_equal(solver.block_states[0][1].hg_state.numpy(), 0.)


@pytest.mark.host
def test_penta6_rad(tmp_path: Path) -> None:
    path = tmp_path / "prism.rad"
    rows = "\n".join(f"{i} {x} {y} {z}" for i, (x, y, z) in enumerate(1000.*X, 1))
    deck = (
        "/BEGIN\nsolid\n2024 0\nMg mm s\nkg m s\n"
        "/PART/1\nsolid\n1 1\n/PROP/SOLID/1\nsolid\n24 2\n"
        "/MAT/LAW1/1\nlinear\n1.e-12\n2.e-6 0\n/NODE\n"
        f"{rows}\n/PENTA6/1\n81 1 2 3 4 5 6\n/END\n"
    )
    path.write_text(deck, encoding="ascii")
    model = load_rad(path)
    np.testing.assert_allclose(model.nodes, X)
    assert model.materials[1].rho == pytest.approx(1.)
    assert model.materials[1].E == pytest.approx(2.)
    assert (model.properties[1].q1_quad, model.properties[1].q2_lin) == (1.1, .05)
    np.testing.assert_array_equal(model.element_meshes[0].conn, [np.arange(6)])
    for old, new in (("5 6", "5"), ("5 6", "5 5"), ("5 6", "5 6 7"),
                     ("24 2", "1 2"), ("24 2", "24 0"), ("24 2", "24 2\n1.5 .06 .1")):
        path.write_text(deck.replace(old, new), encoding="ascii")
        with pytest.raises(ValueError):
            load_rad(path)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_penta6_viscosity(device: str, precision: str) -> None:
    # mqviscb.F:216, SI, unit density, no stabilization for affine velocity.
    model = _prism()
    prop = model.properties[1]
    prop.q1_quad, prop.q2_lin = 1.1, .05
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    solver.v.assign((-X).astype(precision))
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(0., .8)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    compression = 3.*np.cbrt(.5)
    pressure = compression * (1.1**2 * compression + .05*np.sqrt(2.))
    # Outward force on the top triangular face, area 1/2.
    tol = 1.e-5 if precision == "float32" else 1.e-10
    assert solver.f.numpy()[3:, 2].sum() == pytest.approx(.5*pressure, rel=tol)


@pytest.mark.host
def test_penta6_unsupported_inputs() -> None:
    model = _prism()
    model.properties[1].hg_visc = .19
    with pytest.raises(ValueError, match="penta6"):
        model.validate()
    model = _prism()
    model.add_pressure([[0, 1, 2, 2]], 1.)
    with pytest.raises(ValueError, match="penta6"):
        model.validate()


def _quadrature(nodes: np.ndarray) -> tuple[float, np.ndarray]:
    """Triangle degree two times axial Gauss, independent of the analytic volume."""
    volume, flux = 0., np.zeros((6, 3))
    planar = np.array([[-1., -1.], [1., 0.], [0., 1.]])
    for vertex in range(3):
        shape = np.roll([2./3., 1./6., 1./6.], vertex)
        for z in (.5-.5/np.sqrt(3.), .5+.5/np.sqrt(3.)):
            deriv = np.vstack([np.column_stack(((1.-z)*planar, -shape)),
                               np.column_stack((z*planar, shape))])
            jac = nodes.T @ deriv
            weight = np.linalg.det(jac)/12.
            volume += weight
            flux += weight * (deriv @ np.linalg.inv(jac))
    return volume, flux


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_warped_prism_patch(device: str, precision: str) -> None:
    xyz = np.indices((3, 3, 3)).reshape(3, -1).T.astype(float)
    xyz[1, 2] += .2
    xyz[5, 1] += .2
    xyz[13, 0] += .2
    conn = []
    for i, j, k in np.ndindex(2, 2, 2):
        for tri in ([0, 3, 4], [0, 4, 1]):
            r = 9*i + 3*j + k + np.array(tri)
            conn.append(np.r_[r, r+9])
    model = Model()
    model.add_nodes(xyz)
    model.add_material(ElasticMaterial(1, "elastic", 1000., E=1.e9, nu=0.))
    model.add_property(SolidProperty(1))
    model.add_part(Part(1, "patch", 1, 1))
    model.add_elements("penta6", 1, conn)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    solver.v.assign((xyz * [1., 0., 0.]).astype(precision))
    dt = 1.e-6
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(dt, .4)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    step = solver.dt_min_buf.numpy()[0]
    assert 0. < step < .4/1000.
    block = solver.block_states[0][1]
    mass = solver.mass.numpy().sum()
    force = solver.f.numpy()
    print(precision, mass, force[13], step, np.abs(block.hg_state.numpy()).max())
    assert mass == pytest.approx(8000., rel=1.e-10)
    expected = np.zeros_like(xyz)
    sigma = 1.e9*dt/(1.-.5*dt)
    volumes = block.vol0.numpy()
    for index, cell in enumerate(conn):
        vol, flux = _quadrature(xyz[cell])
        assert volumes[index] == pytest.approx(vol, rel=1.e-10)
        expected[cell, 0] -= sigma*flux[:, 0]
    tol = 1.e-4 if precision == "float32" else 1.e-9
    np.testing.assert_allclose(force, expected, atol=tol*sigma)
    np.testing.assert_allclose(force[13], 0., atol=tol*sigma)
    np.testing.assert_allclose(block.hg_state.numpy(), 0., atol=tol*sigma)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_slender_prism_shear(device: str, precision: str) -> None:
    """An isochoric affine shear must not create compressive viscosity."""
    a, b, c = np.array([[1., 0., 1.], [0., 1., 1.], [1., 1., 2.+1./128.]])
    x = np.array([a*0., a, b, c, a+c, b+c])
    model = _prism(x)
    model.materials[1].rho = 1.e3
    model.materials[1].E = 1.e9
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    velocity = np.zeros_like(x)
    velocity[:, 0] = x[:, 2]
    solver.v.assign(velocity.astype(precision))
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(1.e-8, .8)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    block = solver.block_states[0][1]
    expected = np.array([[0., 0., 5.], [0., 0., 0.], [5., 0., 0.]])
    _, flux = _quadrature(x)
    exact = -flux @ expected
    force = solver.f.numpy()
    relative = np.linalg.norm(force-exact)/np.linalg.norm(exact)
    print(precision, relative, block.stress.numpy(), block.hg_state.numpy())
    tol = 1.e-4 if precision == "float32" else 1.e-9
    assert relative <= tol
    np.testing.assert_allclose(block.stress.numpy()[0], expected, atol=5.*tol)
    np.testing.assert_allclose(block.hg_state.numpy(), 0., atol=5.*tol)
    assert solver.energy_buf.numpy()[1] == 0.
