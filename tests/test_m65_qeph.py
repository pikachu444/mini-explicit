# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/elements/shell/coquez/czfintn.F and czproj.F

"""QEPH projection scale and signed physical stiffness."""

import numpy as np
import pytest

from miniexp import (
    CowperSymondsMaterial, ElasticMaterial, JohnsonCookFailure, JohnsonCookMaterial, Solver, SolverConfig,
    TabulatedPlasticMaterial, ZerilliArmstrongMaterial,
)
from miniexp.io.units import resolve_unit_scale
from test_m6_shell4 import _build_plate_mesh
from test_m65_advanced_shells import GMM, PRECISIONS, SI, _evaluate, _model


@PRECISIONS
@pytest.mark.parametrize("side", [1.e-7, 1.e-11])
def test_tiny_square_projection(device, prec, side):
    thickness = 0.05 * side
    expected = (70e9 / (1. - 0.3**2)) * 1.e-6 * thickness * side / 2.
    forces = []
    for units in (SI, GMM):
        scale = resolve_unit_scale(SI, units)
        length = side * scale.length
        x, q, _, _ = _build_plate_mesh(length, length, 1, 1)
        material = ElasticMaterial(1, "Al", 2700.*scale.density, E=70e9*scale.stress, nu=0.3)
        model = _model("qeph", x, q, material=material)
        model.properties[1].thickness = thickness * scale.length
        sol = Solver(model, SolverConfig(device=device, precision=prec))
        v = x * [1.e5*scale.strain_rate, 0., 0.]
        f, m = _evaluate(sol, x, v, 0.*x, 1.e-11*scale.time)
        assert np.isfinite(f).all() and np.isfinite(m).all()
        forces.append(f[0, 0]/scale.force)
    print(f"[QEPH tiny {device}/{prec}] SI, g-mm-ms Fx (N)={forces}")
    np.testing.assert_allclose(forces, expected, atol=0., rtol=3.e-6 if prec == "float32" else 1.e-11)


@PRECISIONS
def test_auxetic_stabilization(device, prec):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    mat = ElasticMaterial(1, "auxetic", 2700., E=1.e9, nu=-0.5)
    model = _model("qeph", x, q, material=mat)
    sol = Solver(model, SolverConfig(device=device, precision=prec))
    v = np.zeros_like(x)
    v[q[0], 0] = [1., -1., 1., -1.]
    f, m = _evaluate(sol, x, v, 0.*x, 1.e-6)
    a11 = mat.E / (1. - mat.nu**2)
    stress = 2.*a11*1.e-6 / 0.1
    tol = 2.e-6 if prec == "float32" else 1.e-11
    np.testing.assert_allclose(sol.block_states[0][1].hg_state.numpy()[0, :2],
                               [stress, -mat.nu*stress], rtol=tol)
    ie, loss = sol.energy_buf.numpy()[:2]
    assert ie == pytest.approx(0.5*(4./3.)*a11*0.01*1.e-12, rel=tol)
    assert np.isfinite(f).all() and np.isfinite(m).all() and np.isfinite(loss) and loss > 0.


@PRECISIONS
def test_qeph_rate_dependent_ideal_plastic_zero_stiffness(device, prec):
    x, q, _, _ = _build_plate_mesh(0.1, 0.1, 1, 1)
    material = JohnsonCookMaterial(
        1, "JC-rate-ideal", 2700., E=70e9, nu=0.3, A=150e6, B=0., C=0.2,
        eps0_dot=1.0, rate_mode="total",
    )
    model = _model("qeph", x, q, material=material, hm=0., hf=0., hr=0.)
    sol = Solver(model, SolverConfig(device=device, precision=prec))
    mode = np.zeros_like(x)
    mode[q[0], 0] = [1., -1., 1., -1.]
    v = x * [500., -500., 0.] + 2. * mode
    _evaluate(sol, x, v, 0. * x, 1.e-5)
    block = sol.block_states[0][1]
    assert np.all(block.state.numpy()[:, 0] > 0.)
    hg_mem = block.hg_state.numpy()[0, [0, 1, 6, 7]]
    atol = 1.e-6 if prec == "float64" else 1.e-1
    np.testing.assert_allclose(hg_mem, 0., atol=atol)


@PRECISIONS
def test_type1_vp2_shear_yields(device: str, prec: str) -> None:
    """CZFORC3:579-588 and SIGEPS02C:135-138 give 200/sqrt(3) for VP=2."""
    x, q, _, _ = _build_plate_mesh(.1, .1, 1, 1)
    mat = JohnsonCookMaterial(
        1, "steel", 7800., E=210.e9, nu=.3, A=250.e6, B=0., C=.1,
        eps0_dot=120., rate_mode="total",
    )
    model = _model("qeph", x, q, material=mat, n_ipts=4, type1_integration=True)
    solver = Solver(model, SolverConfig(device=device, precision=prec))
    v = np.zeros_like(x)
    v[:, 0] = 200.*x[:, 1]
    _evaluate(solver, x, v, 0.*x, 9.e-6)
    block = solver.block_states[0][1]
    state = block.state.numpy()
    stress = block.stress.numpy().astype(float)
    xx, yy, xy = stress[:, 0, 0], stress[:, 1, 1], stress[:, 0, 1]
    mises = np.sqrt(xx**2 + yy**2 - xx*yy + 3.*xy**2)
    # The 251.814 MPa trial would stay elastic at the 3D tensor rate.
    tol = 5.e-6 if prec == "float32" else 2.e-11
    np.testing.assert_allclose(state[:, 2], 200./np.sqrt(3.), rtol=tol)
    np.testing.assert_allclose(mises, mat.A, rtol=tol)
    assert np.all(state[:, 0] > 0.)


@PRECISIONS
def test_qeph_zerilli_armstrong_unit_invariance(device, prec):
    unit_systems = (SI, ("Mg", "mm", "s"), GMM, ("kg", "mm", "ms"))
    energies = []
    for units in unit_systems:
        scale = resolve_unit_scale(SI, units)
        length = 0.1 * scale.length
        x, q, _, _ = _build_plate_mesh(length, length, 1, 1)
        material = ZerilliArmstrongMaterial(
            1, "ZA", 2700. * scale.density, E=70e9 * scale.stress, nu=0.3,
            C0=100e6 * scale.stress, C1=500e6 * scale.stress,
            C3=0.002, C4=0.0004, C5=0., temp_ref=300.,
            eps0_dot=1.0 * scale.strain_rate,
        )
        model = _model("qeph", x, q, material=material, hm=0., hf=0., hr=0.)
        model.properties[1].thickness = 0.01 * scale.length
        sol = Solver(model, SolverConfig(device=device, precision=prec))
        mode = np.zeros_like(x)
        mode[q[0], 0] = [1., -1., 1., -1.]
        dt = 1.e-5 * scale.time
        amp = 69.4018e-6 * scale.length
        _evaluate(sol, x, (amp / dt) * mode, 0. * x, dt)
        energies.append(float(sol.energy_buf.numpy()[0]) / scale.energy)
    print(f"[QEPH ZA units {device}/{prec}] IE (J)={energies}")
    rtol = 1.e-10 if prec == "float64" else 1.e-4
    np.testing.assert_allclose(energies, energies[0], rtol=rtol, atol=0.)


def _shell_material(law, nu):
    inputs = dict(mat_id=1, name="Al", rho=2700., E=70.e9, nu=nu)
    if law == 1:
        return ElasticMaterial(**inputs)
    elif law == 2:
        return JohnsonCookMaterial(**inputs, A=150.e6)
    elif law == 36:
        return TabulatedPlasticMaterial(
            **inputs, curves=[(0., np.array([0., .1]), np.array([150.e6, 200.e6]))],
        )
    else:
        return CowperSymondsMaterial(**inputs, A=150.e6)


@PRECISIONS
@pytest.mark.parametrize("kind", ["qeph", "tri3"])
@pytest.mark.parametrize("law", [1, 2, 36, 44])
def test_type1_group_membrane_viscosity(device, prec, kind, law):
    """OpenCourant set_elgroup_param.F:105 and mulawc.F90:3024-3054.

    Ishell=24 stores IHBE=23 for both element families sharing TYPE1.
    Affine extension has no hourglass modes. Check the resultant, fiber
    stress and trapezoidal work independently, including the second step.
    """
    x, q, _, _ = _build_plate_mesh(.1, .1, 1, 1)
    nu = .3
    material = _shell_material(law, nu)
    model = _model(kind, x, q, material=material, hm=.03, hf=.03, hr=.03)
    if kind == "tri3":
        # Both local first edges must be parallel to the applied strain.
        model.element_meshes[0].conn[1] = q[0, [2, 3, 0]]
    prop = model.properties[1]
    prop.ishell, prop.dm = 24, .015
    sol = Solver(model, SolverConfig(device=device, precision=prec))
    b = sol.block_states[0][1]
    assert b.block.shell_property_bytes(np.dtype(prec).itemsize) == (
        b.prop_params_arr.capacity + b.viscous.capacity)
    area = .01 / b.n_elem
    dt, rate = 2.e-7, 100.
    current = area * (1. + .5*rate*dt)
    # SIGEPS36C and SIGEPS44C overwrite PM(27) before the MULAWC Dm term.
    a11 = material.E / (1. - nu**2)
    speed = np.sqrt((a11 if law in (36, 44) else material.E) / material.rho)
    visc = 1.414 * .015 * material.rho * speed * np.sqrt(current) * rate
    tol = 4.e-6 if prec == "float32" else 2.e-11
    for step in (1, 2):
        f, _ = _evaluate(sol, x, x * [rate, 0., 0.], 0*x, dt)
        elastic = a11 * step * rate * dt
        np.testing.assert_allclose(b.stress.numpy()[:, 0, 0], elastic, rtol=tol)
        np.testing.assert_allclose(b.viscous.numpy()[:, 0], visc, rtol=tol)
        assert f[x[:, 0] == 0., 0].sum() == pytest.approx((elastic + visc) * .1 * .01, rel=tol)
        work = (.5 * step * elastic * area + (step - .5) * visc * current) * b.n_elem * .01 * rate * dt
        assert sol.energy_buf.numpy()[0] == pytest.approx(work, rel=tol)
    print(f"[{kind} LAW{law} {device}/{prec}] Dm stress={b.viscous.numpy()[0, 0]:.12g} Pa")


@PRECISIONS
@pytest.mark.parametrize("kind", ["qeph", "bt", "tri3"])
@pytest.mark.parametrize("law", [2, 36, 44])
def test_type1_elastic_transverse_shear(device, prec, kind, law):
    """TYPE1 keeps transverse shear elastic above the in-plane yield limit."""
    x, q, _, _ = _build_plate_mesh(.1, .1, 1, 1)
    mat = _shell_material(law, .3)
    model = _model(kind, x, q, material=mat, n_ipts=4, type1_integration=True)
    solver = Solver(model, SolverConfig(device=device, precision=prec))
    block = solver.block_states[0][1]
    w = np.zeros_like(x)
    w[:, 1] = 1000.
    g = mat.E / (2.*(1. + mat.nu))
    a = model.properties[1].ashear
    tol = 5.e-6 if prec == "float32" else 2.e-12
    for step in (1, 2):
        _evaluate(solver, x, 0*x, w, 1.e-5)
        shear = np.linalg.norm(block.stress.numpy()[:, :2, 2], axis=1)
        gamma = step*.01
        np.testing.assert_allclose(shear, np.sqrt(a)*g*gamma, rtol=tol)
        np.testing.assert_array_equal(block.state.numpy()[:, 0], 0.)
        assert solver.energy_buf.numpy()[0] == pytest.approx(.5*.01*.01*a*g*gamma**2, rel=tol)


@PRECISIONS
def test_type1_damage_uses_in_plane_triaxiality(device, prec):
    x, q, _, _ = _build_plate_mesh(.1, .1, 1, 1)
    mat = JohnsonCookMaterial(1, "Al", 2700., E=70.e9, nu=.3, A=150.e6)
    model = _model("qeph", x, q, material=mat, n_ipts=4, type1_integration=True)
    model.add_failure(JohnsonCookFailure(fail_id=1, mat_id=1, D1=.1, D2=.2, D3=-2.))
    solver = Solver(model, SolverConfig(device=device, precision=prec))
    w = np.zeros_like(x)
    w[:, 1] = 1000.
    _evaluate(solver, x, x*[500., 0., 0.], w, 1.e-5)
    block = solver.block_states[0][1]
    stress = block.stress.numpy().astype(float)
    assert (abs(stress[:, 0, 2]) > mat.A).all()
    ep = block.state.numpy()[:, 0]
    assert (ep > 0.).all()
    xx, yy, xy = stress[:, 0, 0], stress[:, 1, 1], stress[:, 0, 1]
    eta = (xx + yy) / (3.*np.sqrt(xx**2 + yy**2 - xx*yy + 3.*xy**2))
    np.testing.assert_allclose(block.fail_state.numpy()[:, 0], ep/(.1 + .2*np.exp(-2.*eta)),
                               rtol=5.e-6 if prec == "float32" else 2.e-11)


@PRECISIONS
@pytest.mark.parametrize("count", [2, 4, 9])
def test_type1_bending_work(device, prec, count):
    """COQINI uses independent moment weights, even for two surface points."""
    x, q, _, _ = _build_plate_mesh(.1, .1, 1, 1)
    model = _model("qeph", x, q, nu=0., n_ipts=count, type1_integration=True)
    solver = Solver(model, SolverConfig(device=device, precision=prec))
    w = np.zeros_like(x)
    w[:, 1] = 1.e4 * (x[:, 0] - .05)
    _, moment = _evaluate(solver, x, 0*x, w, 1.e-5)
    curvature, thickness = .1, .01
    tol = 5.e-6 if prec == "float32" else 2.e-11
    stress = solver.block_states[0][1].stress.numpy()[:, 0, 0]
    np.testing.assert_allclose(stress / (70.e9*curvature*thickness), np.linspace(-.5, .5, count),
                               rtol=0., atol=tol)
    bending = 70.e9*thickness**3/12 * curvature
    assert moment[x[:, 0] == 0., 1].sum() == pytest.approx(.1*bending, rel=tol)
    assert solver.energy_buf.numpy()[0] == pytest.approx(.5*.01*bending*curvature, rel=tol)


@PRECISIONS
def test_qeph_courant_without_membrane_history(device, prec):
    """CNDT3:82-85 applies Dn even with Dm=0 and no allocated viscous stress."""
    x, q, _, _ = _build_plate_mesh(.1, .1, 1, 1)
    steps = []
    for dn in (0., .03):
        model = _model("qeph", x, q, dm=0., hm=dn, hf=dn, hr=dn)
        sol = Solver(model, SolverConfig(device=device, precision=prec))
        assert sol.block_states[0][1].viscous is None
        _evaluate(sol, x, 0*x, 0*x, 0.)
        steps.append(float(sol.dt_min_buf.numpy()[0]))
    ratio = steps[1] / steps[0]
    print(f"[QEPH {device}/{prec}] dt(Dn=.03)/dt(0)={ratio:.12g}")
    assert ratio == pytest.approx(np.sqrt(1. + .03**2) - .03,
                                  rel=2.e-7 if prec == "float32" else 1.e-13)


def test_qeph_corner_gather(device: str) -> None:
    """One rounded nodal resultant, including mixed blocks and deleted neighbors."""
    import warp as wp

    x, q, _, _ = _build_plate_mesh(.1, .1, 2, 2)
    model = _model("qeph", x, q)
    sol = Solver(model, SolverConfig(device=device, precision="float32"))
    b = sol.block_states[0][1]
    corners = q.ravel()
    middle = np.bincount(corners).argmax()
    shared = np.flatnonzero(corners == middle)
    assert len(shared) == 4
    np.testing.assert_array_equal(b.corner_order.numpy(), np.argsort(corners, kind="stable"))
    arrays = (b.corner_order, b.corner_force, b.corner_moment)
    assert sum(arr.capacity for arr in arrays) == 112 * len(q)
    # The common material budget reserves the largest parameter structs.
    # Compare the full QEPH increment to a BT block with the same material.
    bt = Solver(_model("bt", x, q), SolverConfig(device=device, precision="float32"))
    other = bt.block_states[0][1]
    assert other.corner_order is other.corner_force is other.corner_moment is None
    extra = sum(arr.capacity for arr in arrays) + b.hg_state.capacity - other.hg_state.capacity
    assert b.block.estimate_block_bytes(4) - other.block.estimate_block_bytes(4) == extra

    # A finite prior contribution and the middle +1 would disappear
    # when accumulated one at a time in float32 at this scale.
    loads = np.zeros((len(corners), 3), dtype=np.float32)
    loads[shared, 0] = [2.**26, 1., -2.**26, 100.]
    active = np.ones(len(q), dtype=np.int32)
    active[shared[-1] // 4] = 0
    b.active.assign(active)
    b.corner_force.assign(loads)
    b.corner_moment.assign(-loads)
    sol.f.fill_(wp.vec3f(1., 0., 0.))
    sol.moment.zero_()
    wp.launch(b.kernels["gather"], dim=len(corners), device=device, inputs=[
        b.conn, b.corner_order, b.active, b.corner_force, b.corner_moment, sol.f, sol.moment,
    ])
    np.testing.assert_array_equal(sol.f.numpy()[middle], [2., 0., 0.])
    np.testing.assert_array_equal(sol.moment.numpy()[middle], [-1., 0., 0.])
