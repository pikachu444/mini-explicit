# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic LAW28 component and two-cell hysteresis checks, SI units.

OpenCourant engine/source/materials/mat/mat028/sigeps28.F:173–329 and
starter/source/materials/mat/mat028/hm_read_mat28.F.
"""

from functools import cache

import numpy as np
import pytest
import warp as wp

from m10_replay import ReplaySolver
from miniexp import (
    STATUS_OK, HoneycombFailure, HoneycombMaterial, Model, OutputRequest, Part,
    SolidProperty, SolverConfig,
)
from miniexp.materials.failure import make_honeycomb_failure_spec
from miniexp.materials.law28_honeycomb import make_law28_spec
from miniexp.model.history import EnergyRecord
from miniexp.model.materials import resolve_state_cols
from miniexp.precision import get_precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

E, CAP, RHO = 1.e6, 1.e4, 100.


def _core() -> HoneycombMaterial:
    return HoneycombMaterial(1, "core", RHO, E=E, cap=CAP)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_component_limits_and_corotation(device: str, precision: str) -> None:
    """Reach each strict threshold exactly, spin, then continue on the same material axis."""
    prec = get_precision(precision)
    ft, mt = prec.wp_float, prec.wp_mat33
    law, failure = make_law28_spec(prec), make_honeycomb_failure_spec(prec)
    assert resolve_state_cols(law.law_type, failure.fail_type) == (law.n_state, failure.n_fail_state)
    params, limits = law.param_struct, failure.param_struct
    update, check = law.update_stress, failure.check_failure

    @wp.kernel(module="unique", enable_backward=False,
               module_options={"fuse_fp": False, "enable_backward": False})
    def probe(p: wp.array(dtype=params), fp: wp.array(dtype=limits),
              data: wp.array(dtype=ft), meta: wp.array(dtype=wp.int32),
              state: wp.array2d(dtype=ft), damage: wp.array2d(dtype=ft),
              strain: wp.array(dtype=mt), spin: wp.array(dtype=mt),
              stress: wp.array2d(dtype=mt), out: wp.array2d(dtype=ft)):
        j = wp.tid()
        eye = wp.identity(n=3, dtype=ft)
        q = spin[0]
        d = strain[j]
        a, wa, ok1 = update(mt(), d, d, eye, ft(1.), p[0], state, j, data, meta)
        at_limit = check(a, state, damage, j, ft(1.), fp[0])
        rotated = q * a * wp.transpose(q)
        b, wb, ok2 = update(rotated, mt(), mt(), q, ft(1.), p[0], state, j, data, meta)
        after_spin = check(b, state, damage, j, ft(1.), fp[0])
        rate = q * d * wp.transpose(q)
        c, wc, ok3 = update(b, rate, rate, eye, ft(1.), p[0], state, j, data, meta)
        stress[j, 0] = a
        stress[j, 1] = b
        stress[j, 2] = c
        out[j, 0] = ft(ok1 + ok2 + ok3)
        out[j, 1] = ft(at_limit + after_spin)
        out[j, 2] = ft(check(c, state, damage, j, ft(1.), fp[0]))
        out[j, 3] = ft(wa)
        out[j, 4] = ft(wb)
        out[j, 5] = ft(wc)

    # Dyadic increments make "equal" unambiguous in both solver precisions.
    thresholds = np.arange(5, 11) / 1024
    criterion = HoneycombFailure(1, 1, limits=tuple(thresholds))
    q = np.array([[.8, -.6, 0], [.6, .8, 0], [0, 0, 1.]])
    strain = np.zeros((12, 3, 3))
    expected = np.zeros((12, 6))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))):
        for row, sign in ((k, 1), (k+6, -1)):
            strain[row, i, j] = strain[row, j, i] = sign * thresholds[k]
            expected[row, k] = (2 if i == j else 4) * sign * thresholds[k]
    state = wp.zeros((12, law.n_state), dtype=ft, device=device)
    damage = wp.zeros((12, failure.n_fail_state), dtype=ft, device=device)
    stress = wp.zeros((12, 3), dtype=mt, device=device)
    out = wp.zeros((12, 6), dtype=ft, device=device)
    wp.launch(probe, dim=12, inputs=[
        wp.array([law.pack_params(_core())], dtype=params, device=device),
        wp.array([failure.pack_params(criterion)], dtype=limits, device=device),
        wp.zeros(1, dtype=ft, device=device), wp.zeros(1, dtype=wp.int32, device=device),
        state, damage, wp.array(strain, dtype=mt, device=device),
        wp.array(q[None], dtype=mt, device=device), stress, out,
    ], device=device)
    tol = 1.e-4 if precision == "float32" else 1.e-9
    a = E * strain
    c = np.clip(2 * a, -CAP, CAP)
    reference = np.stack((a, q @ a @ q.T, q @ c @ q.T), axis=1)
    np.testing.assert_allclose(stress.numpy(), reference, rtol=0, atol=tol*CAP)
    np.testing.assert_allclose(state.numpy()[:, :6], expected, rtol=0, atol=tol*.04)
    rupture = np.r_[np.ones(6), np.zeros(3), np.ones(3)]
    np.testing.assert_array_equal(out.numpy()[:, :3], np.column_stack((np.full(12, 3), np.zeros(12), rupture)))
    np.testing.assert_array_equal(damage.numpy()[:, 0], rupture)
    work = np.column_stack((.5*(a*strain).sum((1, 2)), np.zeros(12), .5*((a+c)*strain).sum((1, 2))))
    np.testing.assert_allclose(out.numpy()[:, 3:], work, rtol=0, atol=tol*CAP*.02)


def _balance(records: list[EnergyRecord], width: np.ndarray, dt: float,
             de: np.ndarray, pressure: np.ndarray, tol: float) -> float:
    """Reconstruct work from the prescribed trajectory without using solver forces."""
    # Each driven face carries half the mass of its unit cell. Velocity is
    # staggered by dt/2. Only the first kick spans half a drift interval.
    mass = 2 * RHO / 2
    dx = np.diff(width)
    v = np.r_[0., dx/dt]
    kick = np.full(len(dx), dt)
    kick[0] *= .5
    kinetic = .5*mass*v**2
    inertia = np.r_[0., np.cumsum(mass*np.diff(v)/kick*dx)]
    # A smooth drive has an O(dt) mismatch. A speed jump instead leaves
    # 1/2 m (Δv)^2 per kick, plus the initial half-kick excess m v_1^2.
    excess = np.r_[0., mass*v[1]**2 + .5*mass*np.cumsum(np.diff(v)**2)]
    np.testing.assert_allclose(inertia - kinetic, excess, rtol=0, atol=tol*kinetic.max())

    # The actuator opposes the previous stress on two unit faces. IE uses
    # current volume, midpoint stress and the current compressive pressure.
    sigma = np.zeros(len(width))
    for i, increment in enumerate(de):
        sigma[i+1] = np.clip(sigma[i] + E*increment, -CAP, CAP)
    resistance = np.r_[0., np.cumsum(2*(sigma[:-1] - np.r_[0., pressure[:-1]])*dx)]
    internal = np.r_[0., np.cumsum(width[1:]*(sigma[1:] + sigma[:-1] - 2*pressure)*de)]
    peak = (kinetic + internal).max()
    residual = np.array([r.total_energy for r in records])
    np.testing.assert_allclose([r.kinetic_energy for r in records], kinetic, rtol=0, atol=tol*kinetic.max())
    np.testing.assert_allclose([r.internal_energy for r in records], internal, rtol=0, atol=tol*peak)
    np.testing.assert_allclose([r.external_work for r in records], inertia + resistance, rtol=0, atol=tol*peak)
    np.testing.assert_allclose(residual, internal - resistance - excess, rtol=0, atol=tol*peak)
    ratio = np.abs(residual).max()/peak
    print("KE, inertia work, resistance work, residual J, peak ratio",
          kinetic[-1], inertia[-1], resistance[-1], residual[-1], ratio)
    return ratio


@cache
def _cycle(device: str, precision: str, dt: float, ramp: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    model = Model("two unit cells sharing the y=1 face")
    nodes = model.add_nodes([(x, y, z) for z in range(2) for y in range(3) for x in range(2)])
    model.add_material(_core())
    model.add_property(SolidProperty(1, isolid=1, aligned_orthotropic=True))
    model.add_part(Part(1, "honeycomb", 1, 1))
    model.add_elements("hex8", 1, [[0, 1, 3, 2, 6, 7, 9, 8], [2, 3, 5, 4, 8, 9, 11, 10]])
    model.add_bc(nodes[::2], fix_x=True, fix_y=True, fix_z=True)
    model.add_bc(nodes[1::2], fix_y=True, fix_z=True)
    steps = np.array([0, 32, 96, 160])
    displacement = np.array([0., -1., 1., -1.])/32
    model.output = OutputRequest(t_end=160*dt, dt_max=dt)
    if ramp:
        # Triangular velocity on each leg preserves endpoints and duration.
        # Integrate each linear interval exactly at the drift midpoint.
        knots = np.array([0, 16, 32, 64, 96, 128, 160])*dt
        speed = np.array([0., -1., 0., 1., 0., -1., 0.])/(512*dt)
        model.add_curve(1, knots, speed)
        model.add_motion(nodes[1::2], 0, 1, kind="velocity")
        dt /= ramp
        model.output.dt_max = dt
        steps *= ramp
        dx = dt*np.interp((np.arange(steps[-1])+.5)*dt, knots, speed)
        width = 1 + np.r_[0., np.cumsum(dx)]
        np.testing.assert_array_equal(width[steps], 1 + displacement)
    else:
        model.add_curve(1, steps*dt, displacement)
        model.add_motion(nodes[1::2], 0, 1, kind="displacement")
        width = 1 + np.interp(np.arange(161), steps, displacement)
    solver = ReplaySolver(model, SolverConfig(device=device, precision=precision,
                                              energy_log_every=1, allow_cpu_fallback=False))
    block = solver.block_states[0][1]
    used = sum(a.capacity for a in vars(block).values() if isinstance(a, wp.array))
    assert used <= block.block.estimate_block_bytes(np.dtype(precision).itemsize)
    samples = []

    def observe(t: float, stress: np.ndarray) -> None:
        samples.append(stress)

    result = solver.replay(observe, stress=block.stress)
    assert result.status_code == STATUS_OK and result.reached_t_end
    records = result.energy_history.records
    np.testing.assert_array_equal([r.time for r in records], np.arange(len(width))*dt)
    tol = 1.e-4 if precision == "float32" else 1.e-9
    eps = np.log(width)
    stress = np.asarray(samples, dtype=float)
    # Closed-form envelope from each known reversal, independent of solver history.
    axial = np.maximum(-CAP, E*eps)
    low, high = steps[1:3]
    axial[low:] = np.minimum(CAP, -CAP + E*(eps[low:] - eps[low]))
    axial[high:] = np.maximum(-CAP, CAP + E*(eps[high:] - eps[high]))
    reference = np.zeros_like(stress)
    reference[:, :, 0, 0] = axial[:, None]
    np.testing.assert_allclose(stress, reference, rtol=0, atol=.03*CAP)
    np.testing.assert_allclose(stress[:, 0], stress[:, 1], rtol=0, atol=tol*CAP)
    # Integrated midpoint D differs from continuous log strain by O(dt²).
    de = np.diff(width)/(.5*(width[1:] + width[:-1]))
    np.testing.assert_allclose(block.state.numpy()[:, 0], de.sum(), rtol=0, atol=tol*.03)
    np.testing.assert_allclose(block.state.numpy()[:, 0], eps[-1], rtol=.03, atol=0)

    # The closed loop starts and ends at negative yield with equal elastic energy.
    # Its specific dissipation excludes the separate FB bulk pressure in solver IE.
    area = np.trapezoid(stress[low:, 0, 0, 0], eps[low:])
    exact = 2*CAP*(eps[high] - eps[low] - 2*CAP/E)
    assert area == pytest.approx(exact, rel=.05)
    h = 1 / np.sqrt(2 + width[1:]**-2)
    speed = h*np.maximum(0., -de/dt)
    pressure = RHO/width[1:] * speed * (1.5*speed + .06*np.sqrt(E/RHO))
    viscous = -2*width[1:]*pressure*de
    work = 2*width[1:] * .5*(axial[1:]+axial[:-1])*de
    energy = np.array([r.internal_energy for r in records])
    target = np.r_[0., np.cumsum(work + viscous)]
    np.testing.assert_allclose(energy, target, rtol=0, atol=.03*target.max())
    assert max(abs(r.hourglass_energy) for r in records) <= tol*target.max()
    print(device, precision, "dt, loop J/m^3, IE J, bulk J", dt, area, energy[-1], viscous.sum())
    return stress, energy, _balance(records, width, dt, de, pressure, tol)


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_crush_unload_reversal(device: str, precision: str) -> None:
    slow, fast = [_cycle(device, precision, dt) for dt in (1/512, 1/2048)]
    tol = 1.e-4 if precision == "float32" else 1.e-9
    np.testing.assert_allclose(slow[0], fast[0], rtol=0, atol=tol*CAP)
    assert fast[1][-1] > slow[1][-1]
    if device != "cpu":
        for dt, (stress, energy, ratio) in zip((1/512, 1/2048), (slow, fast)):
            cpu_stress, cpu_energy, cpu_ratio = _cycle("cpu", precision, dt)
            np.testing.assert_allclose(stress, cpu_stress, rtol=0, atol=tol*CAP)
            np.testing.assert_allclose(energy, cpu_energy, rtol=0, atol=tol*cpu_energy.max())
            assert abs(ratio - cpu_ratio) <= tol


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("dt", [1/512, 1/2048])
def test_continuous_velocity_control(device: str, precision: str, dt: float) -> None:
    """A separate refinement control cannot qualify the M15 velocity jumps."""
    coarse, fine = [_cycle(device, precision, dt, ramp=n)[2] for n in (1, 4)]
    assert fine < coarse
    assert fine < .02
