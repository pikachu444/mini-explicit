# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time-dependent concentrated loads on free point masses."""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import (
    STATUS_LOAD_NUMERICS, EnergyHistory, Model, OutputRequest, Solver, SolverConfig,
    estimate_model_memory, plan_execution,
)
from miniexp.resources import DeviceMemoryInfo, HostMemoryInfo, query_device_memory
from miniexp.solver import ENERGY_EXTERNAL


def _overlap(forces: list[float], mass: float = 1.) -> Model:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], mass)
    model.add_inivel([0], vx=1.)
    for cid, force in enumerate(forces, start=1):
        model.add_curve(cid, [0., 1.], [1., 1. / cid])
        model.add_load([0], fx=force, curve_id=cid)
    model.output = OutputRequest(t_end=1., dt_max=1.)
    return model


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_cancelled_loads_preserve_kick_and_work(device: str, precision: str) -> None:
    model = _overlap([2.**20, 1/32, -2.**20])
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    est = solver.resource_plan.estimate
    assert est.load_bytes == solver._external_force.numpy().nbytes + sum(
        group.nodes.numpy().nbytes + group.forces.numpy().nbytes for group in solver._loads
    )
    result = solver.run()
    # First staggered kick uses dt/2. The work uses the entire drift dt*v_new.
    assert solver.f.numpy()[0, 0] == 1/32
    assert result.v[0, 0] == 1.015625
    assert result.energy_history.records[-1].external_work == 1.015625 / 32


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_near_limit_load_order(device: str, precision: str) -> None:
    maximum, ulp = float(np.finfo(np.float32).max), 2.**104
    forces = [maximum - 2 * ulp, .625 * ulp, .625 * ulp, .625 * ulp]
    expected = float(np.dtype(precision).type(maximum - .125 * ulp))
    for order in (forces, forces[::-1]):
        model = _overlap(order, mass=2.**127)
        solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
        result = solver.run()
        assert solver.f.numpy()[0, 0] == expected
        velocity = 1. + expected / 2.**128
        assert result.v[0, 0] == velocity
        assert solver.v.numpy()[0, 0] == velocity
        assert result.energy_history.records[-1].external_work == expected * velocity


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_nonfinite_nodal_load_aborts_before_kick(device: str, precision: str) -> None:
    solver = Solver(_overlap([1.]), SolverConfig(
        device=device, precision=precision, allow_cpu_fallback=False, abort_on_inversion=False,
    ))
    # Force a device-side assembly failure beyond the host input validation.
    solver._loads[0].forces.assign(np.array([[np.inf, 0., 0.]], dtype=precision))
    with pytest.raises(RuntimeError, match="Nonfinite assembled force"):
        solver.run()
    assert solver.last_status_code == STATUS_LOAD_NUMERICS
    np.testing.assert_array_equal(solver.v.numpy(), [[1., 0., 0.]])
    np.testing.assert_array_equal(solver.x.numpy(), 0.)


def test_nonfinite_work_on_final_point_mass_drift(device: str) -> None:
    # The force and velocity fit separately, but their product overflows.
    solver = Solver(_overlap([1.e200]), SolverConfig(
        device=device, precision="float64", allow_cpu_fallback=False,
    ))
    with pytest.raises(RuntimeError, match="external work"):
        solver.run()
    assert solver.last_status_code == STATUS_LOAD_NUMERICS
    assert np.isfinite(solver.v.numpy()).all()


def test_mass_weighted_kinetic_energy_avoids_intermediate_overflow(device: str) -> None:
    model = _overlap([2.**32], mass=2.**-500)
    # Keep the initial KE large enough for the final energy ratios to fit.
    model.initial_velocities[0].vx = 2.**32
    result = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False)).run()
    # The first half kick gives 2**531. Its square overflows before multiplication by mass.
    assert result.v[0, 0] == 2.**531
    assert result.energy_history.records[-1].kinetic_energy == 2.**561
    assert result.energy_history.records[-1].external_work == 2.**563
    assert result.energy_history.records[-1].energy_ratio == -3. * 2.**998


def test_finite_load_channels_overflow_energy_ratio(device: str) -> None:
    model = _overlap([2.**100])
    model.initial_velocities[0].vx = 2.**-500
    solver = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    assert solver.compute_kinetic_energy() == 2.**-1001
    with pytest.raises(RuntimeError, match="Nonfinite diagnostic energy ratio at cycle=1"):
        solver.run()
    assert solver.compute_kinetic_energy() == 2.**197
    assert solver.energy_buf.numpy()[ENERGY_EXTERNAL] == 2.**199


@pytest.mark.host
def test_energy_history_rejects_overflow_before_append() -> None:
    history = EnergyHistory()
    with pytest.raises(RuntimeError, match="balanced energy"):
        history.append(1, 1., 1., 1.e308, initial_energy=1., contact_normal_work=-1.e308)
    with pytest.raises(RuntimeError, match="energy balance ratio"):
        history.append(1, 1., 1., 1., initial_energy=2.**-1001, rwall_normal_work=-2.**100)
    with pytest.raises(RuntimeError, match="reference energy"):
        history.append(1, 1., 1., 1., initial_energy=float("inf"))
    assert not history.records


@pytest.mark.host
def test_energy_history_zero_reference_ratios() -> None:
    history = EnergyHistory()
    initial = history.append(0, 0., 0., 0.)
    assert initial.energy_ratio == initial.energy_balance_ratio == 1.
    loaded = history.append(1, 1., 1., 1., contact_normal_work=1.)
    assert np.isnan(loaded.energy_ratio) and loaded.energy_balance_ratio == 1.
    unloaded = history.append(2, 2., 1., 0., contact_normal_work=1.)
    assert unloaded.energy_ratio == 1. and np.isnan(unloaded.energy_balance_ratio)


def test_nonfinite_diagnostic_energy_rejected_at_readback(device: str) -> None:
    config = SolverConfig(device=device, precision="float64", allow_cpu_fallback=False)
    model = _overlap([1.])
    model.initial_velocities[0].vx = 2.**520
    with pytest.raises(RuntimeError, match="Nonfinite diagnostic kinetic energy"):
        Solver(model, config).run()
    solver = Solver(_overlap([1.]), config)
    solver.energy_buf.assign(np.array([np.inf, 0., 0., 0., 0., 0., 0.]))
    with pytest.raises(RuntimeError, match="Nonfinite diagnostic energy"):
        solver.run()
    solver = Solver(_overlap([1.]), config)
    solver.energy_buf.assign(np.array([1.e308, 1.e308, 0., 0., 0., 0., 0.]))
    with pytest.raises(RuntimeError, match="Nonfinite diagnostic total energy"):
        solver.run()


def _large_curve() -> Model:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_curve(1, np.arange(100_001), np.ones(100_001))
    model.add_curve(2, [0., 1.], [1., 2.])
    model.add_load([0], fx=1., curve_id=1)
    model.add_load([0], fy=1., curve_id=1)
    model.add_load(np.array([], dtype=np.int32), fz=1., curve_id=2)
    return model


@pytest.mark.host
def test_zero_free_vram_and_unavailable_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    class GPU:
        is_cuda = True
        total_memory = 4096
        free_memory = 0

        def __str__(self) -> str:
            return "cuda:0"

    gpu = GPU()
    monkeypatch.setattr("warp.get_device", lambda device: gpu)
    model = _overlap([1.])
    host = HostMemoryInfo(4096, 4096)
    dev = query_device_memory("cuda:0")
    assert dev.free_bytes == 0
    for device in ("cuda", "cuda:0", "auto"):
        with pytest.raises(MemoryError, match="Insufficient memory on cuda:0"):
            plan_execution(model, [], device=device, allow_cpu_fallback=False,
                           _device_mem_override=dev, _host_mem_override=host)
    with pytest.warns(ResourceWarning, match="Falling back to CPU"):
        plan = plan_execution(model, [], device="auto", _device_mem_override=dev, _host_mem_override=host)
    assert plan.selected_device == "cpu" and plan.fell_back_to_cpu
    gpu.total_memory = 0
    assert query_device_memory("cuda:0").free_bytes is None
    gpu.total_memory = 4096
    monkeypatch.delattr(GPU, "free_memory")
    unknown = query_device_memory("cuda:0")
    assert unknown.free_bytes is None
    plan = plan_execution(model, [], device="cuda", _device_mem_override=unknown, _host_mem_override=host)
    assert plan.selected_device == "cuda:0" and plan.usable_bytes is None


@pytest.mark.host
def test_load_curve_cpu_preflight_and_fallback() -> None:
    model = _large_curve()
    estimate = estimate_model_memory(model, [], "float32")
    assert estimate.load_bytes == 2 * (4 + 3 * 4) + 24
    assert estimate.host_curve_bytes == 1_600_016
    assert estimate.host_load_scratch_bytes == 24 + 2 * (4 + 3 * 4)
    need = estimate.total_bytes + 1_600_016 + 56
    assert estimate.cpu_total_bytes == need
    cpu = DeviceMemoryInfo("cpu", "cpu", False, need, need)
    gpu = DeviceMemoryInfo("cuda:0", "gpu", True, need, estimate.total_bytes - 1)
    for request, dev in (("cpu", cpu), ("auto", gpu)):
        with pytest.raises(MemoryError, match="Insufficient"):
            plan_execution(model, [], device=request, precision="float32", memory_buffer_frac=0.,
                           _device_mem_override=dev, _host_mem_override=HostMemoryInfo(need, need - 1))
    with pytest.warns(ResourceWarning, match="Falling back to CPU"):
        fallback = plan_execution(model, [], device="auto", precision="float32", memory_buffer_frac=0.,
                                  _device_mem_override=gpu, _host_mem_override=HostMemoryInfo(need, need))
    assert fallback.fell_back_to_cpu and fallback.usable_bytes == need
    fits = DeviceMemoryInfo("cuda:0", "gpu", True, need, estimate.total_bytes)
    direct = plan_execution(model, [], device="auto", precision="float32", memory_buffer_frac=0.,
                            _device_mem_override=fits, _host_mem_override=HostMemoryInfo(need, need))
    assert direct.selected_device == "cuda:0"


@pytest.mark.host
@pytest.mark.parametrize("request_device", ["cuda:0", "auto"])
def test_cuda_requires_separate_host_load_budget(request_device: str) -> None:
    model = _large_curve()
    estimate = estimate_model_memory(model, [], "float32")
    gpu = DeviceMemoryInfo("cuda:0", "gpu", True, estimate.total_bytes, estimate.total_bytes)
    host_need = 1_600_016 + 56
    for available in (0, 1024, host_need - 1):
        with pytest.raises(MemoryError, match="Insufficient host RAM"):
            plan_execution(model, [], device=request_device, precision="float32", memory_buffer_frac=0.,
                           _device_mem_override=gpu, _host_mem_override=HostMemoryInfo(host_need, available))
    plan = plan_execution(model, [], device=request_device, precision="float32", memory_buffer_frac=0.,
                          _device_mem_override=gpu, _host_mem_override=HostMemoryInfo(host_need, host_need))
    assert plan.selected_device == "cuda:0"


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_cpu_load_packing_peak_at_initialization(monkeypatch: pytest.MonkeyPatch, precision: str) -> None:
    model = _large_curve()
    model.add_load([0, 0, 0], fz=1.)
    estimate = estimate_model_memory(model, [], precision)
    # Each group is released after upload. Only the larger three-entry group
    # needs staging alongside the shared per-DOF bound and the curve snapshot.
    scratch = 24 + 3 * (4 + 3 * np.dtype(precision).itemsize)
    need = estimate.total_bytes + 1_600_016 + scratch
    config = SolverConfig(device="cpu", precision=precision, memory_buffer_frac=0.)
    monkeypatch.setattr("miniexp.resources.query_host_memory", lambda: HostMemoryInfo(need, need - 1))
    with pytest.raises(MemoryError, match="Insufficient host RAM"):
        Solver(model, config)
    monkeypatch.setattr("miniexp.resources.query_host_memory", lambda: HostMemoryInfo(need, need))
    solver = Solver(model, config)
    assert solver.resource_plan.estimate.cpu_total_bytes == need
    assert [group.nodes.size for group in solver._loads] == [2, 3]


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_load_curves_impulse_and_work(device: str, precision: str) -> None:
    model = Model()
    model.add_nodes(np.zeros((2, 3)))
    model.add_point_mass([0, 1], [1., 2.])
    model.add_curve(1, [.25, .75], [1., -1.])
    model.add_curve(2, [0., 1.], [0., 1.])
    model.add_load([0, 1], fx=2., curve_id=1)
    model.add_load([1], fx=-1., curve_id=1)
    model.add_load([0], fx=4., curve_id=2)
    model.add_load([1], fx=1.)
    model.output = OutputRequest(t_end=1.125, dt_max=.25)
    config = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False, energy_log_every=1)
    solver = Solver(model, config)
    # A constructed solver owns its input snapshot.
    model.curves[1].y[:] = 0.
    result = solver.run()

    # At t = 0, .25, .5, .75, 1 the first multiplier holds its
    # endpoints then passes through zero. The last drift is shortened.
    force = np.array([[2., 2.], [3., 2.], [2., 1.], [1., 0.], [2., 0.]])
    dt = np.array([.25, .25, .25, .25, .125])
    kick = .5 * (dt + np.r_[0., dt[:-1]])
    velocity = np.cumsum(force * kick[:, None], axis=0) / [1., 2.]
    drift = velocity * dt[:, None]
    work = np.cumsum((force * drift).sum(axis=1))
    np.testing.assert_array_equal(result.v[:, 0], velocity[-1])
    np.testing.assert_array_equal(result.x[:, 0], drift.sum(axis=0))
    np.testing.assert_array_equal([r.external_work for r in result.energy_history.records], np.r_[0., work])


@pytest.mark.host
def test_load_requires_valid_curve_id() -> None:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_load([0], fx=2., curve_id=7)
    with pytest.raises(ValueError, match="unknown curve_id=7"):
        model.validate()
    model.add_curve(7, [0., 1.], [0., 1.])
    model.validate()
    model.loads[0].curve_id = 7.0
    with pytest.raises(ValueError, match="curve_id must be an integer"):
        model.validate()


def test_load_scale_must_be_representable() -> None:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_load([0], fx=1.e30, curve_id=1)
    model.add_curve(1, [0., 1.], [1.e-47, 1.])
    model.output = OutputRequest(t_end=1., dt_max=.5)
    config = SolverConfig(device="cpu", precision="float32")
    with pytest.raises(ValueError, match="Unrepresentable load multiplier"):
        Solver(model, config).run()
    model.curves[1].y[1] = 1.e10
    with pytest.raises(ValueError, match="ConcentratedLoad exceeds"):
        Solver(model, config)


def test_scaled_load_component_and_overlapping_load_range() -> None:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.output = OutputRequest(t_end=1., dt_max=.25)
    model.add_curve(1, [0., 1.], [1.e-20, 1.])
    model.add_load([0], fx=1.e-30, curve_id=1)
    config = SolverConfig(device="cpu", precision="float32")
    with pytest.raises(ValueError, match="Scaled force underflows"):
        Solver(model, config).run()
    model.curves[1].y[:] = 2.
    model.loads[0].fx = 1.e38
    model.add_load([0], fx=2.e38)
    with pytest.raises(ValueError, match="Overlapping concentrated loads"):
        Solver(model, config)
