# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M12a sparse nodal samples, force clocks and default CSV sink."""

import csv
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from miniexp import Model, OutputRequest, Part, Solver, SolverConfig, SpringProperty, estimate_model_memory
from miniexp.resources import DeviceMemoryInfo, HostMemoryInfo, plan_execution


@pytest.mark.host
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_history_uses_host_budget_even_on_gpu(device: str) -> None:
    model = Model()
    nodes = model.add_nodes(np.zeros((10_000, 3)))
    model.add_point_mass(nodes, 1.)
    model.add_node_history(nodes, ("velocity_x",))
    model.output = OutputRequest(t_end=1., dt_max=.001, dt_history=.001)
    ram = 8 << 20
    dev = DeviceMemoryInfo(device, device, device != "cpu", 1 << 30, 1 << 30)
    with pytest.raises(MemoryError, match="Insufficient host RAM"):
        plan_execution(model, [], device=device, _device_mem_override=dev,
                       _host_mem_override=HostMemoryInfo(ram, ram))
    est = estimate_model_memory(model, [])
    assert est.total_bytes < ram
    assert est.host_history_bytes >= 10_000 * 1001 * 1024


@pytest.mark.host
def test_history_limits_and_motion_map() -> None:
    model = Model()
    nodes = model.add_nodes(np.zeros((100, 3)))
    model.add_point_mass(nodes, 1.)
    model.add_curve(1, [0., 1.], [0., 1.])
    model.add_motion(nodes, 0, 1, kind="velocity")
    model.add_node_history(nodes, ("reaction_x",))
    model.output = OutputRequest(t_end=1., dt_max=.5, dt_history=1.e-8)
    few = estimate_model_memory(model, [])
    assert 3 * 100 * 1024 <= few.host_history_bytes < 4 * 100 * 1024
    assert few.host_motion_bytes >= 100 * 128
    model.output.max_cycles = 2
    model.output.dt_max = .001
    assert estimate_model_memory(model, []).host_history_bytes == few.host_history_bytes
    model.output.max_cycles = None
    model.output.dt_history = None
    by_cycle = estimate_model_memory(model, [], energy_log_every=500)
    assert by_cycle.host_history_bytes == few.host_history_bytes
    gpu = DeviceMemoryInfo("cuda:0", "gpu", True, few.total_bytes, few.total_bytes)
    host = by_cycle.cpu_total_bytes - by_cycle.total_bytes
    plan = plan_execution(model, [], device="cuda:0", memory_buffer_frac=0., energy_log_every=500,
                          _device_mem_override=gpu, _host_mem_override=HostMemoryInfo(host, host))
    assert plan.node_history_row_limit == 300
    with pytest.raises(MemoryError, match="Insufficient host RAM"):
        plan_execution(model, [], device="cuda:0", memory_buffer_frac=0., energy_log_every=1,
                       _device_mem_override=gpu, _host_mem_override=HostMemoryInfo(host, host))


def test_runtime_history_limit_refuses_whole_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    # No prescribed step cap. The spring's stability limit forces more than
    # the initial and final frames anticipated from the output request.
    model = Model()
    nodes = model.add_nodes([[0., 0., 0.], [1., 0., 0.]])
    model.add_property(SpringProperty(1, mass=2., k=100.))
    model.add_part(Part(1, "spring", None, 1))
    model.add_elements("spring", 1, [[0, 1]])
    model.add_node_history(nodes, ("velocity_y",))
    model.output = OutputRequest(t_end=1.)
    budget = estimate_model_memory(model, model.build_element_blocks()).cpu_total_bytes + 1024
    monkeypatch.setattr("miniexp.resources.query_host_memory", lambda: HostMemoryInfo(budget, budget))
    solver = Solver(model, SolverConfig(device="cpu", energy_log_every=1, memory_buffer_frac=0.))
    assert solver.resource_plan.node_history_row_limit == 4
    with pytest.raises(MemoryError, match="nodal history"):
        solver.run()
    assert [s.cycle for s in solver._recorder.samples] == [0, 0, 1, 1]


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_sparse_history_clocks_and_csv(tmp_path: Path, device: str, precision: str) -> None:
    model = Model()
    model.add_nodes([[0., 0., 0.], [2., 0., 0.], [4., 0., 0.]], node_ids=[5, 10, 42])
    model.add_point_mass([0, 1, 2], 1.)
    model.add_bc([2], fix_y=True)
    model.add_curve(1, [0., 1.], [1., 3.])
    model.add_load([2], fy=2., curve_id=1)
    model.add_inivel([0], vx=-1.)
    model.add_node_history([2], ("reaction_y",))
    model.add_node_history([0, 2], ("displacement_x", "velocity_x"))
    model.output = OutputRequest(t_end=.625, dt_max=.25, dt_history=.5, output_dir=str(tmp_path))
    result = Solver(model, SolverConfig(device=device, precision=precision)).run()

    assert result.device == device
    assert len(result.node_history) == 6
    for node_id in (5, 42):
        samples = [r for r in result.node_history if r.node_id == node_id]
        assert [(r.cycle, r.time, r.dt) for r in samples] == [
            (e.cycle, e.time, e.dt) for e in result.energy_history.records
        ] == [(0, 0., 0.), (2, .5, .25), (3, .625, .125)]
        assert [r.kick_dt for r in samples] == [0., .25, .1875]
        if node_id == 5:
            assert all(r.displacement[0] == -r.time and r.velocity[0] == -1. for r in samples)
        else:
            # The unlogged first kick contributes -2 * .125 N s. No kick at final sync.
            assert [r.reaction[1] for r in samples] == [0., -3., -4.]
            assert [r.impulse[1] for r in samples] == [0., -1., -1.75]
            assert all(r.work == (0., 0., 0.) for r in samples)

    assert result.node_csv_path == tmp_path / "node_history.csv"
    with result.node_csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(result.node_history)
    for row, sample in zip(rows, result.node_history, strict=True):
        assert int(row["node_id"]) == sample.node_id
        assert float(row["kick_dt"]) == sample.kick_dt
        assert float(row["displacement_x"]) == sample.displacement[0]
        assert "reaction_x" not in row
        if sample.node_id == 42:
            assert float(row["reaction_y"]) == sample.reaction[1]
            assert float(row["impulse_y"]) == sample.impulse[1]
            assert float(row["work_y"]) == sample.work[1]
        else:
            assert row["reaction_y"] == row["impulse_y"] == row["work_y"] == ""


def test_no_request_no_node_csv(tmp_path: Path) -> None:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.output = OutputRequest(t_end=0., output_dir=str(tmp_path))
    result = Solver(model, SolverConfig(device="cpu")).run()
    assert result.node_history == []
    assert not (tmp_path / "node_history.csv").exists()


def test_csv_uses_initialized_history_channels(tmp_path: Path) -> None:
    model = Model()
    model.add_node(0., 0., 0., node_id=71)
    model.add_point_mass([0], 1.)
    model.add_node_history([0], ("velocity_y",))
    model.output = OutputRequest(t_end=0., output_dir=str(tmp_path))
    solver = Solver(model, SolverConfig(device="cpu"))
    model.node_ids[0] = 99
    model.node_histories.clear()
    model.add_node_history([0], ("displacement_z",))
    result = solver.run()
    with result.node_csv_path.open(newline="", encoding="utf-8") as stream:
        row, = csv.DictReader(stream)
    assert row["node_id"] == "71"
    assert "velocity_y" in row and "displacement_z" not in row


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_sparse_device_bytes_and_reaction_selection(device: str, precision: str) -> None:
    model = Model()
    model.add_nodes([[0., 0., 0.], [1., 0., 0.], [2.**20, 0., 0.]])
    model.add_point_mass([0, 1, 2], 1.)
    model.add_bc([0, 2], fix_y=True)
    model.add_curve(1, [0., 1.], [1., 1.])
    model.output = OutputRequest(t_end=.03125)
    baseline = estimate_model_memory(model, [], precision)
    model.add_motion([2, 1, 0], 0, 1, kind="velocity")
    model.add_node_history([2, 0], ("displacement_x",))
    model.add_node_history([0], ("reaction_x", "reaction_y"))
    estimated = estimate_model_memory(model, [], precision)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    result = solver.run()
    actual = sum(a.capacity for state in (solver._motion, solver._recorder)
                 for a in vars(state).values() if isinstance(a, wp.array))
    assert actual == 3 * 36 + 2 * 136
    extra = solver._drift_error.capacity if precision == "float64" else 0
    assert estimated.total_bytes - baseline.total_bytes == actual + extra
    # The end node travels less than one float32 ulp at its absolute position.
    observed = {s.node_id: s for s in result.node_history if s.cycle == 1}
    assert observed[3].displacement[0] == .03125
    assert observed[1].reaction[0] == 64.
    assert observed[3].reaction[0] == observed[3].impulse[0] == observed[3].work[0] == 0.


def test_sub_ulp_output_period_samples_each_accepted_endpoint(tmp_path: Path) -> None:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_node_history([0], ("velocity_x",))
    model.output = OutputRequest(t_end=1., dt_max=.5, dt_history=1e-18,
                                 dt_vtk=1e-18, output_dir=str(tmp_path))
    result = Solver(model, SolverConfig(device="cpu")).run()
    assert [sample.time for sample in result.node_history] == [0., .5, 1.]
    assert len(list(tmp_path.glob("*.vtu"))) == 3


def test_dense_time_requests_coalesce_on_adaptive_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Model()
    nodes = model.add_nodes([[0., 0., 0.], [1., 0., 0.]])
    model.add_property(SpringProperty(1, mass=2., k=100.))
    model.add_part(Part(1, "spring", None, 1))
    model.add_elements("spring", 1, [[0, 1]])
    model.add_node_history(nodes, ("velocity_y",))
    model.output = OutputRequest(t_end=1., dt_history=1.e-18)
    monkeypatch.setattr("miniexp.resources.query_host_memory", lambda: HostMemoryInfo(8 << 20, 8 << 20))
    solver = Solver(model, SolverConfig(device="cpu"))
    result = solver.run()
    assert result.reached_t_end and result.cycles > 1
    assert len(result.node_history) == 2 * (1 + result.cycles)
    assert solver.resource_plan.node_history_row_limit is not None


@pytest.mark.host
def test_single_node_budget_includes_synchronized_energy_records() -> None:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_node_history([0], ("velocity_x",))
    model.output = OutputRequest(t_end=1., dt_max=.0001, dt_history=.0001)
    ram = 12 << 20
    with pytest.raises(MemoryError, match="Insufficient host RAM"):
        plan_execution(model, [], device="cpu", _host_mem_override=HostMemoryInfo(ram, ram),
                       _device_mem_override=DeviceMemoryInfo("cpu", "cpu", False, ram, ram))


@pytest.mark.host
def test_dense_history_has_same_budget_on_cpu_fallback() -> None:
    model = Model()
    nodes = model.add_nodes([[0., 0., 0.], [1., 0., 0.]])
    model.add_property(SpringProperty(1, mass=2., k=100.))
    model.add_part(Part(1, "spring", None, 1))
    model.add_elements("spring", 1, [[0, 1]])
    model.add_node_history(nodes, ("velocity_y",))
    model.output = OutputRequest(t_end=1., dt_history=.001)
    blocks = model.build_element_blocks()
    est = estimate_model_memory(model, blocks)
    ram = est.host_bytes + est.total_bytes // 2
    host = HostMemoryInfo(ram, ram)
    cpu = DeviceMemoryInfo("cpu", "cpu", False, ram, ram)
    gpu = DeviceMemoryInfo("cuda:0", "gpu", True, 1024, 1)
    direct = plan_execution(model, blocks, device="cpu", memory_buffer_frac=0.,
                            _device_mem_override=cpu, _host_mem_override=host)
    with pytest.warns(ResourceWarning, match="Falling back"):
        auto = plan_execution(model, blocks, device="auto", memory_buffer_frac=0.,
                              _device_mem_override=gpu, _host_mem_override=host)
    assert auto.selected_device == "cpu" and auto.fell_back_to_cpu
    assert auto.node_history_row_limit == direct.node_history_row_limit
