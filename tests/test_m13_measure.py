# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import warp as wp

from examples import m13_measure
from examples.bench_scaling import _build_box_model
from examples.m13_measure import _Intervals, measure
from miniexp import OutputRequest, Solver, SolverConfig
from miniexp.resources import HostMemoryInfo


@pytest.mark.host
def test_snapshot_budget_includes_shell_points_and_nodal_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    solver = Mock(
        config=SolverConfig(memory_buffer_frac=0.0),
        num_nodes=12,
        block_states=[(None, SimpleNamespace(n_elem=4)), (None, SimpleNamespace(n_elem=2, max_ipts=5))],
    )
    required = 128 * 12 + 512 * (4 + 2 * 5)
    boundary = (required * 100 + 84) // 85
    query = Mock(side_effect=[
        HostMemoryInfo(total_bytes=100_000, available_bytes=boundary),
        HostMemoryInfo(total_bytes=100_000, available_bytes=boundary - 1),
    ])
    monkeypatch.setattr(m13_measure, "query_host_memory", query)
    m13_measure._check_snapshot_memory(solver)
    with pytest.raises(MemoryError, match=f"{required} bytes.*15%"):
        m13_measure._check_snapshot_memory(solver)


@pytest.mark.host
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_unknown_host_ram_stops_after_mapping_before_run(
    device: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _build_box_model(1, 1, 1, 2)
    config = SolverConfig(device=device, allow_cpu_fallback=False)
    solver = Mock(device=device, config=config, num_nodes=model.num_nodes, block_states=[])
    constructor = Mock(return_value=solver)
    monkeypatch.setattr(m13_measure, "_MeasuredSolver", constructor)
    monkeypatch.setattr(m13_measure, "ensure_warp_init", Mock())
    monkeypatch.setattr(wp, "synchronize_device", Mock())
    monkeypatch.setattr(m13_measure, "query_host_memory", lambda: HostMemoryInfo(0, 0))
    with pytest.raises(MemoryError, match="final host snapshots"):
        measure(model, config)
    constructor.assert_called_once_with(model, config)
    solver.run.assert_not_called()


@pytest.mark.host
def test_cuda_intervals_defer_all_event_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = Mock()
    elapsed = Mock(return_value=2.5)
    monkeypatch.setattr(wp, "get_stream", lambda device: stream)
    monkeypatch.setattr(wp, "Event", Mock(side_effect=object_factory))
    monkeypatch.setattr(wp, "get_event_elapsed_time", elapsed)
    intervals = _Intervals("cuda:0")
    wrapped = intervals.timed("assembly_s", abs)
    for _ in range(3):
        assert wrapped(-42) == 42
    assert stream.record_event.call_count == 6
    elapsed.assert_not_called()
    assert intervals.resolve_after_sync()["assembly_s"] == pytest.approx(0.0075)
    assert elapsed.call_count == 3
    assert all(call.kwargs == {"synchronize": False} for call in elapsed.call_args_list)


def object_factory(device: object, *, enable_timing: bool) -> object:
    assert enable_timing
    return object()


@pytest.mark.host
def test_measure_requires_explicit_device_and_final_output() -> None:
    model = _build_box_model(1, 1, 1, 2)
    with pytest.raises(ValueError, match="fallback"):
        measure(model, SolverConfig(device="cuda:0"))
    model.output = OutputRequest(t_end=1e-6, dt_history=1e-7)
    with pytest.raises(ValueError, match="final snapshots"):
        measure(model, SolverConfig(device="cpu", allow_cpu_fallback=False))


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_measure_preserves_step_and_final_snapshot(device: str, precision: str) -> None:
    model = _build_box_model(2, 2, 2, 10)
    model.output = OutputRequest(t_end=4e-6, dt_max=1e-6)
    config = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    launch = wp.launch
    _, result, times = measure(model, config)
    assert wp.launch is launch
    reference = Solver(model, config).run()
    assert result.reached_t_end and result.cycles == reference.cycles
    np.testing.assert_allclose(result.x, reference.x, rtol=1e-6, atol=1e-12)
    assert times["stepping_s"] + times["output_s"] == pytest.approx(times["run_s"])
    assert times["ms_per_cycle"] == pytest.approx(1000 * times["stepping_s"] / result.cycles)
    assert times["assembly_s"] > 0 and times["integration_s"] > 0
    assert times["contact_s"] == times["search_s"] == times["bvh_s"] == 0
