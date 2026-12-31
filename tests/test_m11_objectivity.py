# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Prescribed rigid motions of a nonmatching shell joint.

OpenCourant engine/source/interfaces/interf/i2vit3.F uses spatial angular
velocity and a lever arm. Test finite increments against Rodrigues rotations
independent of the device quaternion update.
"""

from __future__ import annotations

import numpy as np
import pytest

from miniexp.model import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, ShellProperty, TiedContact,
)
from miniexp.solver import STATUS_TIED_NUMERICS, Solver, SolverConfig


def _joint(device: str, precision: str, gap: float) -> Solver:
    model = Model("rigid shell joint")
    model.add_material(ElasticMaterial(1, "plate", 2700., E=70.e9, nu=0.))
    model.add_property(ShellProperty(1, thickness=.01, n_ipts=5, ishell=1))
    model.add_part(Part(1, "main", 1, 1))
    model.add_part(Part(2, "secondary", 1, 1))
    model.add_nodes([(0, 0, 0), (.1, 0, 0), (.1, .04, 0), (0, .04, 0)])
    model.add_nodes([(x, y, gap) for x in (.1, .2) for y in (0., .02, .04)])
    model.add_elements("shell4", 1, [[0, 1, 2, 3]])
    model.add_elements("shell4", 2, [[4, 7, 8, 5], [5, 8, 9, 6]])
    model.add_tie(TiedContact([4, 5, 6], ContactSurfaceSpec(segments=[[0, 1, 2, 3]]),
                              dsearch=.005 if gap else 0.))
    model.output = OutputRequest(t_end=1.e-6)
    return Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))


def _cross_matrix(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    k = _cross_matrix(axis)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def _restore(solver: Solver, x: np.ndarray, v: np.ndarray, omega: np.ndarray, dt: float) -> None:
    # Clear all three dependent nodes so an omitted projection cannot pass.
    for array, values in ((solver.x, x), (solver.v, v), (solver.omega, np.tile(omega, (len(x), 1)))):
        packed = values.astype(solver.prec.np_float)
        packed[4:7] = 0.
        array.assign(packed)
    solver.tied.restore(solver.x, solver.v, solver.a, dt, solver.status_buf, solver.omega, solver.alpha)


def _check_frames(solver: Solver, expected: np.ndarray, tolerance: float) -> None:
    directors = solver.tied.shell_directors.numpy()
    assert np.linalg.norm(directors - expected[:, 2], axis=1).max() <= tolerance
    for q in solver.tied.rotation.numpy():
        # Warp stores the vector part before the scalar. Do not renormalize
        # here, since that would hide a length drift in the device state.
        assert abs(q @ q - 1.) <= tolerance
        skew = _cross_matrix(q[:3])
        frame = np.eye(3) + 2 * (q[3] * skew + skew @ skew)
        assert np.linalg.norm(frame.T @ frame - np.eye(3)) <= tolerance
        assert abs(np.linalg.det(frame) - 1.) <= tolerance
        assert np.linalg.norm(frame - expected) <= tolerance


def _rigid_stress(solver: Solver, tolerance: float) -> None:
    # Shell rates use midpoint geometry. A large finite chord used as an
    # instantaneous velocity would introduce a fictitious radial strain.
    dt = 1.e-6
    midpoint = solver.x.numpy().astype(float)
    solver.x.assign((midpoint + .5 * dt * solver.v.numpy()).astype(solver.prec.np_float))
    solver.f.zero_()
    solver.moment.zero_()
    solver.dt_min_buf.fill_(1.e20)
    solver._launch_internal_forces(dt_old=dt, cfl=.6)
    assert solver.status_buf.numpy()[0] == 0
    for _, block in solver.block_states:
        stress = block.stress.numpy().astype(float)
        assert np.linalg.norm(stress, axis=(-2, -1)).max() / 70.e9 <= tolerance
    # Reference elastic energy at uniform axial strain 1e-4 in both plates.
    reference = .5 * 70.e9 * (.2 * .04 * .01) * 1.e-8
    assert np.abs(solver.energy_buf.numpy()[:2]).sum() / reference <= tolerance


@pytest.mark.parametrize("gap", [0., .002])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_prescribed_shell_motion(device: str, precision: str, gap: float) -> None:
    solver = _joint(device, precision, gap)
    tol = 1.e-10 if precision == "float64" else 1.e-5
    dt = .025
    axis = np.array([2., -3., 4.]) / np.sqrt(29.)
    other = np.array([-1., 2., 1.]) / np.sqrt(6.)
    drift = np.array([.5, -.25, .125])
    # Translation, 90/180/270/360 degrees, then two noncommuting rotations.
    motions = [(axis, 0., drift)] + [(axis, np.pi / 2, np.zeros(3))] * 4
    motions.extend([(other, .7, drift), (axis, -1.2, drift)])
    frame, origin = np.eye(3), np.zeros(3)
    initial = solver.model.nodes
    previous = initial
    for direction, angle, translation in motions:
        frame = _rotation(direction, angle) @ frame
        origin = origin + dt * translation
        x = initial @ frame.T + origin
        omega = direction * (angle / dt)
        chord = (x - previous) / dt
        speed = np.linalg.norm(translation) + .2 * np.linalg.norm(omega)
        _restore(solver, x, chord, omega, dt)
        computed = solver.x.numpy().astype(float)
        assert np.linalg.norm(computed - x, axis=1).max() / .2 <= tol
        assert np.linalg.norm(solver.v.numpy() - chord, axis=1).max() / speed <= tol
        assert np.linalg.norm(solver.omega.numpy() - omega, axis=1).max() * .2 / speed <= tol
        expected_arm = frame[:, 2] * gap
        assert np.linalg.norm(solver.tied.arm.numpy() - expected_arm, axis=1).max() / .2 <= tol
        _check_frames(solver, frame, tol)

        velocity = translation + np.cross(omega, x - origin)
        _restore(solver, x, velocity, omega, 0.)
        assert np.linalg.norm(solver.v.numpy() - velocity, axis=1).max() / speed <= tol
        _rigid_stress(solver, tol)
        previous = x

    # After the noncommuting rotations a force on the middle node must
    # transfer the current lever-arm moment and preserve the global wrench.
    force = np.zeros_like(initial, dtype=solver.prec.np_float)
    force[5] = [8., -4., 2.]
    solver.f.assign(force)
    solver.moment.zero_()
    solver.tied.transfer(solver.f, solver.status_buf, solver.moment)
    assert solver.status_buf.numpy()[0] == 0
    transferred = solver.f.numpy().astype(float)
    couples = solver.moment.numpy().astype(float)
    np.testing.assert_allclose(transferred.sum(axis=0), force[5], atol=tol, rtol=0.)
    np.testing.assert_allclose(couples.sum(axis=0), np.cross(expected_arm, force[5]), atol=tol, rtol=0.)
    total = (np.cross(x, transferred) + couples).sum(axis=0)
    np.testing.assert_allclose(total, np.cross(x[5], force[5]), atol=tol, rtol=0.)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_shell_midpoint_spin_convergence(device: str, precision: str) -> None:
    """For theta=t³, midpoint quadrature under-rotates by exactly 1/(4n²)."""
    errors = []
    for n in (8, 16, 32):
        solver = _joint(device, precision, .002)
        # Rotate the main shell directors around a fixed global x axis.
        # This is a prescribed kinematic integration test without a force kick.
        for step in range(n):
            t_mid = (step + .5) / n
            solver.omega.fill_([3 * t_mid**2, 0., 0.])
            solver.tied.restore(solver.x, solver.v, solver.a, 1. / n, solver.status_buf,
                                solver.omega, solver.alpha)
        assert solver.status_buf.numpy()[0] == 0
        arm = solver.tied.arm.numpy()
        angle = np.arctan2(-arm[:, 1], arm[:, 2])
        error = 1. - angle
        np.testing.assert_allclose(error, .25 / n**2, atol=1.e-10 if precision == "float64" else 1.e-5,
                                   rtol=0.)
        errors.append(error.max())
    ratios = np.array(errors[:-1]) / errors[1:]
    assert np.all((ratios > 3.9) & (ratios < 4.1))


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("defect", ["collapsed_edge", "reversed_director"])
def test_shell_invalid_frame_stops_transfer(device: str, precision: str, defect: str) -> None:
    solver = _joint(device, precision, .002)
    x = solver.model.nodes.copy()
    if defect == "collapsed_edge":
        x[3] = x[0]  # The other three corners retain a positive area.
    else:
        x[:, 1] *= -1.  # Flip the face without rotating its directors.
    _restore(solver, x, np.zeros_like(x), np.zeros(3), 0.)
    assert solver.status_buf.numpy()[0] == STATUS_TIED_NUMERICS
