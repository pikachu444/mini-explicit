# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M13 timings for a single solver in an isolated benchmark process.

Wall-clock boundaries follow M12. Within stepping, CPU intervals use host
time and CUDA intervals use events on the launch stream. These are inclusive
intervals (including possible stream idle time), not exclusive kernel times.
"""

from __future__ import annotations

from contextlib import ExitStack
from time import perf_counter
from typing import Callable
from unittest.mock import patch

import warp as wp

from miniexp import Model, RunResult, Solver, SolverConfig
from miniexp.precision import ensure_warp_init
from miniexp.resources import query_host_memory


def _check_snapshot_memory(solver: Solver) -> None:
    """Reserve final host output workspace for the two fixed M13 decks.

    Count float64 storage even for float32 launches. RunResult needs x, x0,
    v, optional omega, mass and a vector transfer buffer (16 scalars/node).
    Solid and shell extraction in elements/_common.py and shell4.py uses
    stress, deviator, normalized stress, a tensor temporary and transfer
    staging (5 x 9), plus 19 scalars for reductions and merged cell fields.
    Sum all blocks and nodal copies even though their peaks need not overlap.
    """
    points = sum(
        state.n_elem * getattr(state, "max_ipts", 1)
        for _, state in solver.block_states
    )
    required = 8 * (16 * solver.num_nodes + 64 * points)
    available = query_host_memory().available_bytes
    buffer = max(0.15, solver.config.memory_buffer_frac)
    usable = int(available * (1.0 - buffer))
    if required > usable:
        raise MemoryError(
            f"M13 final host snapshots need {required} bytes, "
            f"{usable} usable after {buffer:.0%} buffer ({available} available)"
        )


class _MeasuredSolver(Solver):
    contact_mapping_s = 0.0

    def _init_contacts(self, *args, **kwargs) -> None:
        if not self.model.contacts:
            return super()._init_contacts(*args, **kwargs)
        wp.synchronize_device(self.device)
        start = perf_counter()
        super()._init_contacts(*args, **kwargs)
        wp.synchronize_device(self.device)
        self.contact_mapping_s = perf_counter() - start

    def _record_energies(self, *args, **kwargs) -> None:
        # Only the final sample is enabled. Include its host copies and the
        # remaining RunResult snapshots in the output interval.
        wp.synchronize_device(self.device)
        self.output_start = perf_counter()
        super()._record_energies(*args, **kwargs)


class _Intervals:
    def __init__(self, device: str) -> None:
        self.stream = wp.get_stream(device) if device != "cpu" else None
        self.seconds = dict.fromkeys(
            ("assembly_s", "integration_s", "contact_s", "search_s", "bvh_s"), 0.0
        )
        self.pending: list[tuple[str, wp.Event, wp.Event]] = []

    def timed(self, key: str, function: Callable) -> Callable:
        def invoke(*args, **kwargs):
            if self.stream is None:
                start = perf_counter()
                result = function(*args, **kwargs)
                self.seconds[key] += perf_counter() - start
            else:
                first = wp.Event(self.stream.device, enable_timing=True)
                last = wp.Event(self.stream.device, enable_timing=True)
                self.stream.record_event(first)
                result = function(*args, **kwargs)
                self.stream.record_event(last)
                self.pending.append((key, first, last))
            return result

        return invoke

    def resolve_after_sync(self) -> dict[str, float]:
        for key, first, last in self.pending:
            self.seconds[key] += wp.get_event_elapsed_time(first, last, synchronize=False) * 1e-3
        self.pending.clear()
        return self.seconds


def measure(model: Model, config: SolverConfig) -> tuple[Solver, RunResult, dict[str, float]]:
    """Measure the fixed M13 decks with final snapshots only and no fallback."""
    if config.allow_cpu_fallback or config.device == "auto" or not config.check_memory:
        raise ValueError("M13 requires an explicit device, memory checks and no CPU fallback")
    if model.output is None or model.output.t_end <= 0 or model.output.max_cycles == 0:
        raise ValueError("M13 requires a positive simulation interval and cycle budget")
    if config.energy_log_every or model.output.dt_history or model.output.output_dir is not None:
        raise ValueError("M13 timing requires final snapshots only")

    ensure_warp_init()
    wp.synchronize_device(config.device)
    start = perf_counter()
    solver = _MeasuredSolver(model, config)
    wp.synchronize_device(solver.device)
    mapping = perf_counter() - start
    _check_snapshot_memory(solver)
    intervals = _Intervals(solver.device)
    timed = intervals.timed

    # Solver.run launches the kick and drift directly. Limit this process-wide
    # hook to their kernel identities, and restore all hooks even on failure.
    integration = {id(solver._kernels[name]) for name in (
        "compute_acceleration_and_bc", "compute_rot_acceleration_and_bc",
        "leapfrog_step", "leapfrog_rot_step",
    )}
    launch = wp.launch
    launch_step = timed("integration_s", launch)

    def dispatch(kernel, *args, **kwargs):
        call = launch_step if id(kernel) in integration else launch
        return call(kernel, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(wp, "launch", dispatch))
        stack.enter_context(patch.object(
            solver, "_launch_internal_forces", timed("assembly_s", solver._launch_internal_forces)
        ))
        stack.enter_context(patch.object(
            solver, "_launch_contacts", timed("contact_s", solver._launch_contacts)
        ))
        for state in solver.contact_states:
            # TYPE7 fuses traversal, candidate tests and response. BVH update
            # is a subset of apply, itself a subset of the full contact pass.
            stack.enter_context(patch.object(state, "apply", timed("search_s", state.apply)))
            surface = state.surface
            stack.enter_context(patch.object(surface, "update", timed("bvh_s", surface.update)))

        run_start = perf_counter()
        result = solver.run()
        wp.synchronize_device(solver.device)
        end = perf_counter()

    stepping = solver.output_start - run_start
    return solver, result, {
        "mapping_s": mapping,
        "contact_mapping_s": solver.contact_mapping_s,
        "run_s": end - run_start,
        "output_s": end - solver.output_start,
        "stepping_s": stepping,
        "ms_per_cycle": 1e3 * stepping / result.cycles,
        **intervals.resolve_after_sync(),
    }
