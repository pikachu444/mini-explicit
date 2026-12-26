# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/elements/sh3n/coque3n/c3curv3.F, c3evec3.F
# and starter/source/elements/sh3n/coque3n/c3inmas.F.

"""Independent C0 triangle vibration and finite-motion checks."""

import numpy as np
import pytest

from miniexp import ElasticMaterial, Model, OutputRequest, Part, ShellProperty, Solver, SolverConfig
from test_m65_advanced_shells import _evaluate

E, RHO, L = 70e9, 2700., .1
ORDERS = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])


def _solver(device, x, ish3n, t, n, *, nu=0., ashear=5/6, cyclic=False):
    m = Model("C0")
    m.add_nodes(np.tile(x, (3, 1)) if cyclic else x)
    m.add_material(ElasticMaterial(1, "Al", RHO, E=E, nu=nu))
    m.add_property(ShellProperty(1, thickness=t, n_ipts=n, ish3n=ish3n, ashear=ashear))
    m.add_part(Part(1, "triangle", 1, 1))
    m.add_elements("tri3", 1, ORDERS + 3*np.arange(3)[:, None] if cyclic else ORDERS[:1])
    m.output = OutputRequest(t_end=1e-4)
    return Solver(m, SolverConfig(device=device, precision="float64"))


def _critical_step(x, x0, t, n, nu, ashear):
    """Solve K phi = omega^2 M phi on all 18 DOFs, using edge shear interpolation."""
    shape = np.column_stack((np.ones(3), x[:, :2]))
    g = np.linalg.inv(shape)[1:]
    area = np.linalg.det(shape)/2
    area0 = np.linalg.det(np.column_stack((np.ones(3), x0[:, :2])))/2
    membrane, bending = np.zeros((2, 3, 18))
    shear = np.zeros((2, 18))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p, q = g[:, i]
        col = 6*i
        membrane[:, col:col+2] = [[p, 0], [0, q], [q, p]]
        bending[:, col+3:col+5] = [[0, p], [-q, 0], [-p, q]]
        shear[:, col+2] = g[:, i]
        # Centroid value of (N_i grad N_j - N_j grad N_i) times
        # the edge integral of the linearly interpolated director tilt.
        dx, dy = x[j, :2] - x[i, :2]
        for k in (i, j):
            shear[:, 6*k+3:6*k+5] += np.outer(g[:, j] - g[:, i], [-dy, dx])/6
    elasticity = E/(1-nu**2)*np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1-nu)/2]])
    stiffness = membrane.T @ elasticity @ membrane
    if n > 1:
        stiffness += t**2/12 * bending.T @ elasticity @ bending
        stiffness += ashear*E/(2*(1+nu)) * shear.T @ shear
    mass = RHO*area0*t/3
    inertia = mass * (t**2/12 + 2*area0/9)
    root_m = np.sqrt(np.tile([mass]*3 + [inertia]*3, 3))
    omega2 = np.linalg.eigvalsh(area*t*stiffness/np.outer(root_m, root_m))[-1]
    return 2/np.sqrt(omega2)


@pytest.mark.parametrize("ish3n", [1, 2])
@pytest.mark.parametrize("n", [1, 5])
@pytest.mark.parametrize("tip", [(.5, np.sqrt(3)/2), (0., 1.), (1.32, .18)],
                         ids=["equilateral", "right", "skew"])
def test_lumped_eigenproblem(device, ish3n, n, tip):
    x = L*np.array([[0., 0., 0.], [1., 0., 0.], [*tip, 0.]])
    steps = []
    for ratio in (.001, .01, .1, .2):
        t = ratio * L
        sol = _solver(device, x, ish3n, t, n)
        _evaluate(sol, x, 0*x, 0*x, 0.)
        step = sol.dt_min_buf.numpy()[0]/.6
        critical = _critical_step(x, x, t, n, 0., 5/6)
        if n == 5 and tip[0] == .5 and ratio == .1:
            assert critical*1e6 == pytest.approx(13.999, abs=.001)
        assert 0. < step <= critical*(1+1e-13)
        steps.append(step)
    # In-plane scale controls the thin limit. Introducing a thickness-wave
    # cap would shrink the first step by a factor of ten here.
    assert steps[0] == pytest.approx(steps[1], rel=.002)


@pytest.mark.parametrize("nu", [-.5, .3])
@pytest.mark.parametrize("n", [1, 5])
def test_reference_inertia_and_courant_cap(device, nu, n):
    x0 = L*np.array([[0., 0., 0.], [1., 0., 0.], [.25, .7, 0.]])
    x = x0 * [2., 1.3, 1.]
    t, ashear = .02, 2.
    sol = _solver(device, x0, 2, t, n, nu=nu, ashear=ashear)
    _evaluate(sol, x, 0*x, 0*x, 0.)
    step = sol.dt_min_buf.numpy()[0]/.6
    speed = np.sqrt(E*(1-nu)/(RHO*(1+nu)*(1-2*nu)))
    altitude = np.linalg.norm(np.cross(x[1], x[2]))/np.linalg.norm(x[1]-x[2])
    critical = _critical_step(x, x0, t, n, nu, ashear)
    assert 0. < step <= min(critical, altitude/speed)*(1+1e-13)
    if n == 1:
        assert step == pytest.approx(min(critical, altitude/speed), rel=1e-13)


def _frame(x):
    a, b = x[1:] - x[0]
    e1 = a/np.linalg.norm(a)
    e3 = np.cross(a, b)
    e3 /= np.linalg.norm(e3)
    return np.array([e1, np.cross(e3, e1), e3])


def _assert_same(values, scale=None):
    if scale is None:
        scale = np.max(abs(values))
    for other in values[1:]:
        np.testing.assert_allclose(values[0], other, rtol=0., atol=256*np.finfo(float).eps*scale)


@pytest.mark.parametrize("ish3n", [1, 2])
def test_ten_equal_stretch_increments(device, ish3n):
    x = L * np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    sol = _solver(device, x, ish3n, .01, 5, cyclic=True)
    dx, dt = x*[.001, 0., 0.], 1e-5
    for _ in range(10):
        mid = np.tile(x + dx/2, (3, 1))
        f, _ = _evaluate(sol, mid, np.tile(dx/dt, (3, 1)), 0*mid, dt)
        x += dx
    sig = sol.block_states[0][1].stress.numpy()[::5]
    global_sig = np.array([_frame(x[o]).T @ s @ _frame(x[o]) for o, s in zip(ORDERS, sig)])
    _assert_same(global_sig)
    _assert_same(f.reshape(3, 3, 3))
    print(f"[stretch {device}/{ish3n}] xy={global_sig[:, 0, 1]} Pa, Fy0={f[::3, 1]} N")
    assert np.max(abs(global_sig[:, 0, 1])) < 1e-14*E*.01
    assert np.max(abs(f[::3, 1])) < 1e-14*E*.01*.01*L


@pytest.mark.parametrize("ish3n", [1, 2])
@pytest.mark.parametrize("motion", ["stretch", "shear", "rigid", "combined"])
def test_cyclic_transport(device, ish3n, motion):
    x = L * np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
    dt = 1e-5
    sol = _solver(device, x, ish3n, .01, 5, cyclic=True)
    block = sol.block_states[0][1]
    sig = np.zeros((5, 3, 3))
    spin = np.zeros(3)
    grad = np.zeros((3, 3))
    if motion in ("rigid", "combined"):
        spin[:] = [.29, -.37, .54]
        # Include transverse stress and bending prestress at distinct fibers.
        sig[:] = E*np.array([[.18, .03, -.01], [.03, -.06, .04], [-.01, .04, 0.]])
        sig[:, 0, 0] += np.linspace(-.03, .03, 5)*E
        initial = np.concatenate([_frame(x[o]) @ sig @ _frame(x[o]).T for o in ORDERS])
        block.stress.assign(initial)
        grad = np.cross(spin, np.eye(3)).T
    if motion in ("stretch", "combined"):
        grad[0, 0] = .08
    if motion in ("shear", "combined"):
        grad[0, 1] += .04
        grad[1, 0] += .04

    # A Cayley step gives exactly skew midpoint motion for the rigid case.
    transform = np.linalg.solve(np.eye(3) - grad/2, np.eye(3) + grad/2)
    for _ in range(4):
        mid = np.linalg.solve(np.eye(3) - grad/2, x.T).T
        velocity = mid @ grad.T / dt
        forces, moments = _evaluate(sol, np.tile(mid, (3, 1)), np.tile(velocity, (3, 1)),
                                    np.tile(spin/dt, (9, 1)), dt)
        x = mid + .5*dt*velocity
        local = block.stress.numpy().reshape((3, 5, 3, 3))
        global_sig = np.array([_frame(x[o]).T @ s @ _frame(x[o]) for o, s in zip(ORDERS, local)])
        _assert_same(global_sig)
        _assert_same(forces.reshape((3, 3, 3)))
        # Pure membrane loading cancels the first moment of the fibers.
        # Use the pre-cancellation moment scale for the roundoff check.
        _assert_same(moments.reshape((3, 3, 3)), max(abs(moments).max(), .01*abs(forces).max()))
        if motion == "rigid":
            sig = transform @ sig @ transform.T
        elif motion != "combined":
            sig += E*grad
        if motion != "combined":
            np.testing.assert_allclose(global_sig[0], sig, rtol=0., atol=128*np.finfo(float).eps*E)
