# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""LAW28 fixed-frame dwell and elastic increments after finite rotation.

OpenCourant engine/source/materials/mat/mat028/sigeps28.F:173–329.
"""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from miniexp import (
    ElasticMaterial, HoneycombFailure, JohnsonCookFailure, Solver, SolverConfig, STATUS_OK,
)
from test_m17_erosion import _base


@pytest.mark.host
@pytest.mark.parametrize("field", ["E", "cap", "rho"])
@pytest.mark.parametrize("value", [True, np.bool_(True), None, np.array(1.), np.array([1.]), "1", np.nan, np.inf, 0., -1.])
def test_law28_requires_real_positive_scalars(field: str, value: object) -> None:
    model = _base(1.)
    setattr(model.materials[1], field, value)
    with pytest.raises(ValueError, match="LAW28"):
        model.validate()


@pytest.mark.host
@pytest.mark.parametrize("other_law", [False, True])
def test_incompatible_failure_before_upload(other_law: bool) -> None:
    model = _base(1.)
    block, = model.build_element_blocks()
    if other_law:
        model.materials[1] = ElasticMaterial(1, "elastic", 100., E=1.e6)
        model.properties[1].aligned_orthotropic = False
        failure = HoneycombFailure(1, 1, limits=(.01, 0., 0., 0., 0., 0.))
    else:
        failure = JohnsonCookFailure(1, 1, D1=.1)
    model.add_failure(failure)
    for operation in (model.validate, model.build_element_blocks):
        with pytest.raises(ValueError, match="LAW28|fail_honeycomb"):
            operation()
    inconsistent = replace(block, materials=model.materials, law_type=model.materials[1].law_type,
                           failures=model.failures, failure_type=failure.fail_type)
    with pytest.raises(ValueError, match="fail_honeycomb|fail_johnson_cook"):
        inconsistent.estimate_block_bytes(4)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_rotated_dwell_and_microstrain(device: str, precision: str) -> None:
    model = _base(1.)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    block = solver.block_states[0][1]
    dt = .001
    tol = 1.e-4 if precision == "float32" else 1.e-9
    angle = .0534375
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    X = model.nodes
    A = X * [1.008, 1.003, .997]
    B = A @ rotation.T

    def repeat(n: int) -> None:
        for _ in range(n):
            solver.f.zero_()
            solver._launch_internal_forces(dt, .8)
        assert solver.status_buf.numpy()[0] == STATUS_OK

    for old, new in ((X, A), (A, B)):
        solver.x.assign(new.astype(precision))
        solver.v.assign(((new-old)/dt).astype(precision))
        repeat(1)
    stress = block.stress.numpy().copy()
    state = block.state.numpy().copy()
    solver.v.zero_()
    repeat(2048)
    np.testing.assert_array_equal(block.stress.numpy(), stress)
    np.testing.assert_array_equal(block.state.numpy(), state)

    # Only z stretches. The two transverse stresses must remain stationary.
    scale = 1. + np.arange(1, 513)*1.e-6
    frames = np.repeat(B[None], len(scale), axis=0)
    frames[:, :, 2] *= scale[:, None]
    positions = wp.array(frames.astype(precision), dtype=solver.x.dtype, device=device)
    solver.v.assign((B * [0., 0., 1.e-6/dt]).astype(precision))
    for k in range(len(scale)):
        wp.copy(solver.x, positions[k])
        solver.f.zero_()
        solver._launch_internal_forces(dt, .8)
    expected = stress.astype(float)
    expected[0, 2, 2] += 1.e6 * np.log(scale[-1])
    np.testing.assert_allclose(block.stress.numpy(), expected, rtol=0, atol=tol*1.e4)

    # Repeat the same affine midpoint gradient, without a geometry time loop.
    # The increment is below one float32 position ULP but resolvable in stress.
    step = 2.**-26
    solver.v.assign((frames[-1] * (step / dt)).astype(precision))
    repeat(512)
    expected += 512 * 1.e6 * step / (1.-.5*step) * np.eye(3)
    np.testing.assert_allclose(block.stress.numpy(), expected, rtol=0, atol=tol*1.e4)


@pytest.mark.parametrize("steps", [512, 2048])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_prestressed_quarter_turn(device: str, precision: str, steps: int) -> None:
    """A pure rotation should preserve the material-frame stress at every step."""
    model = _base(1.)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    block = solver.block_states[0][1]
    dt = .001
    X = model.nodes
    A = X * [1.008, 1.003, .997]
    theta = np.arange(steps+1) * (np.pi/(2*steps))
    rotations = np.repeat(np.eye(3)[None], steps+1, axis=0)
    rotations[:, 0, 0] = rotations[:, 1, 1] = np.cos(theta)
    rotations[:, 1, 0] = np.sin(theta)
    rotations[:, 0, 1] = -np.sin(theta)
    positions = A @ rotations.transpose(0, 2, 1)
    velocities = np.diff(positions, axis=0, prepend=X[None])/dt
    x = wp.array(positions.astype(precision), dtype=solver.x.dtype, device=device)
    v = wp.array(velocities.astype(precision), dtype=solver.v.dtype, device=device)
    history = wp.empty(steps+1, dtype=block.stress.dtype, device=device)
    for k in range(steps+1):
        wp.copy(solver.x, x[k])
        wp.copy(solver.v, v[k])
        solver.f.zero_()
        solver._launch_internal_forces(dt, .8)
        wp.copy(history, block.stress, dest_offset=k, count=1)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    stress = history.numpy()
    target = rotations @ stress[0] @ rotations.transpose(0, 2, 1)
    err = np.max(np.abs(stress - target))
    print(device, precision, steps, "peak rotation error (Pa)", err)
    assert err <= (1.e-4 if precision == "float32" else 1.e-9) * model.materials[1].cap
