# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fixed acceleration and follower pressure in kg-m-s.

OpenCourant engine/source/loads/general/grav/gravit.F and
engine/source/loads/general/force.F90 (3-D surface pressure).
"""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import STATUS_OK, Solver, SolverConfig
from miniexp.model import ElasticMaterial, Model, OutputRequest, Part, ShellProperty


_FACES = np.array([[0, 1, 4, 3], [1, 2, 5, 4]])
# Each unit shell contributes one quarter kilogram to each corner.
_MASSES = np.array([.25, .5, .25, .25, .5, .25])
_DT = 1 / 256
_STEPS = 24
_END = _STEPS * _DT


@pytest.fixture(params=["float32", "float64"])
def config(device: str, request: pytest.FixtureRequest) -> SolverConfig:
    return SolverConfig(device=device, precision=request.param, allow_cpu_fallback=False)


def _plate() -> Model:
    """Two adjacent unit squares with unit mass per area."""
    model = Model("two-shell plate")
    model.add_material(ElasticMaterial(1, "elastic", 8., E=64., nu=.25))
    model.add_property(ShellProperty(1, thickness=.125))
    model.add_part(Part(1, "plate", 1, 1))
    model.add_nodes([(x, y, 1 / 64) for y in range(2) for x in range(3)])
    model.add_elements("shell4", 1, _FACES)
    model.output = OutputRequest(t_end=_END, dt_max=_DT, dt_vtk=_DT)
    return model


@pytest.mark.parametrize("wall", [False, True], ids=["fall", "impact"])
def test_gravity_balance(config: SolverConfig, wall: bool) -> None:
    model = _plate()
    model.add_gravity(range(6), az=-8.)
    if wall:
        model.add_rwall((0., 0., 0.), (0., 0., 1.))
    result = Solver(model, config).run()
    assert result.status_code == STATUS_OK and result.cycles == _STEPS
    tol = 5e-4 if config.precision == "float32" else 1e-8
    mass = 2.
    np.testing.assert_allclose(result.mass, _MASSES, rtol=tol)
    # The first kick spans half a step. Work includes the full last drift,
    # so comparing directly to staggered KE would introduce an O(dt) offset.
    clock = _END - _DT / 2
    impulse = np.array([0., 0., -8. * mass * clock])
    if wall:
        normal, friction = result.rwall_impulses[1]
        # First touch occurs exactly on step 16. The plate then rests on
        # the wall, whose impulse also includes the subsequent support.
        np.testing.assert_allclose(result.x[:, 2], 0., atol=tol / 64)
        np.testing.assert_allclose(normal, -impulse, atol=tol * abs(impulse[2]), rtol=0.)
        np.testing.assert_array_equal(friction, np.zeros(3))
        impulse += normal
    else:
        np.testing.assert_allclose(result.v[:, 2] / clock, -8., rtol=tol)
        np.testing.assert_allclose(result.x[:, 2] - 1 / 64, -4. * _END**2, rtol=tol)
    momentum = _MASSES @ result.v
    momentum_error = np.linalg.norm(momentum - impulse) / (8 * mass * clock)
    assert momentum_error <= tol
    work = -8. * np.dot(_MASSES, result.x[:, 2] - result.x0[:, 2])
    observed = result.energy_history.records[-1].external_work
    assert observed == pytest.approx(work, rel=tol)
    print(f"gravity wall={wall} vz={momentum[2] / mass:.9g} Jz={normal[2] if wall else 0.:.9g} "
          f"W={observed:.9g} err_P={momentum_error:.3g} err_W={abs(observed / work - 1):.3g}")


@pytest.mark.parametrize("face", [[0, 1, 2, 2], [0, 1, 2, 3], [3, 2, 1, 0]])
def test_signed_pressure(config: SolverConfig, face: list[int]) -> None:
    """Inclined rectangle with area vector (-2, -2, 2), or its first half."""
    model = Model("signed pressure")
    nodes = model.add_nodes([(0, 0, 0), (2, 0, 2), (2, 1, 3), (0, 1, 1)])
    model.add_point_mass(nodes, 1.)
    model.add_pressure([face], -6.)
    model.output = OutputRequest(t_end=_DT)
    result = Solver(model, config).run()
    assert result.status_code == STATUS_OK and result.cycles == 1
    expected = np.zeros((4, 3))
    count = len(set(face))
    area = np.array([-2., -2., 2.]) * (.5 if count == 3 else 1.)
    expected[:count] = (-6. if face[0] == 0 else 6.) * area / count
    tol = 2e-5 if config.precision == "float32" else 1e-11
    np.testing.assert_allclose(result.v / (_DT / 2), expected, rtol=tol)
    print(f"face={face} err_F={np.max(np.abs(result.v / (_DT / 2) - expected)) / np.max(abs(expected)):.3g}")


class _Frames:
    """Record the actual drifts and the configurations preceding each kick."""

    def __init__(self) -> None:
        self.points: list[np.ndarray] = []
        self.velocities: list[np.ndarray] = []

    def write_frame(self, step_index, time, points, cell_blocks, point_data, cell_data) -> None:
        assert time == len(self.points) * _DT
        self.points.append(points)
        self.velocities.append(point_data["velocity"])

    def finalize(self, history):
        return None, None


@pytest.mark.parametrize("follower", [True, False], ids=["pressure", "fixed"])
def test_turning_plate(config: SolverConfig, follower: bool) -> None:
    """Initial spin and extension change both the load direction and the area."""
    model = _plate()
    for x in range(3):
        model.add_inivel([x, x + 3], vx=x, vz=2*x, wy=-2.)
    model.add_curve(1, [0., _END / 2], [1., 2.])
    if follower:
        model.add_pressure(_FACES, 8., curve_id=1, time_scale=2.)
    else:
        model.add_gravity(range(6), az=8., curve_id=1, time_scale=2.)
    frames = _Frames()
    solver = Solver(model, config)
    result = solver.run(frames)
    assert result.status_code == STATUS_OK and result.cycles == _STEPS
    assert len(frames.points) == _STEPS + 1

    # Polygon edge sums give the signed area vector independent of the
    # diagonal-cross formulation. Uniform shares act at the vertex mean.
    impulse = np.zeros(3)
    work = 0.
    for i, points in enumerate(frames.points[:-1]):
        vertices = points[_FACES]
        areas = .5 * np.cross(vertices, np.roll(vertices, -1, axis=1)).sum(axis=1)
        magnitude = 8. * (1. + i / _STEPS)
        forces = np.zeros_like(points)
        if follower:
            for face, area in zip(_FACES, areas):
                forces[face] += magnitude * area / 4
        else:
            forces[:, 2] = _MASSES * magnitude
        impulse += forces.sum(axis=0) * (_DT / 2 if i == 0 else _DT)
        work += _DT * np.sum(forces * frames.velocities[i + 1])

    assert np.all(np.linalg.norm(areas, axis=1) > 1.03)
    assert np.all(areas[:, 0] < -.1)
    # Final synchronization refreshes stresses only. The retained external
    # forces correspond to the last kick, one drift before the final geometry.
    actual = solver._external_force.numpy()
    force_tol = 2e-5 if config.precision == "float32" else 1e-11
    scale = np.linalg.norm(forces.sum(axis=0))
    np.testing.assert_allclose(actual, forces, atol=force_tol * scale, rtol=0.)
    force_error = np.linalg.norm(actual.sum(axis=0) - forces.sum(axis=0)) / scale
    assert force_error <= force_tol
    moment = np.cross(points, forces).sum(axis=0)
    observed_moment = np.cross(points, actual).sum(axis=0)
    moment_error = np.linalg.norm(observed_moment - moment) / np.linalg.norm(moment)
    assert moment_error <= force_tol
    tol = 5e-4 if config.precision == "float32" else 1e-8
    delta_p = _MASSES @ (result.v - frames.velocities[0])
    momentum_error = np.linalg.norm(delta_p - impulse) / np.linalg.norm(impulse)
    assert momentum_error <= tol
    observed = result.energy_history.records[-1].external_work
    assert observed == pytest.approx(work, rel=tol)
    print(f"follower={follower} area={np.linalg.norm(areas, axis=1).sum():.9g} "
          f"F={actual.sum(axis=0)} M={observed_moment} W={observed:.9g} "
          f"err_F={force_error:.3g} err_M={moment_error:.3g} "
          f"err_P={momentum_error:.3g} err_W={abs(observed / work - 1):.3g}")
