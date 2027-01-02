# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run one fixed M13 case per process. See docs/m13.md for the campaign."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
import platform
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from typing import Iterator

import numpy as np
import warp as wp

from examples.m13_checks import _physical_failures
from miniexp import Model, SolverConfig
from miniexp.resources import query_device_memory, query_host_memory
from miniexp.solver import RunResult


def _peak_ram() -> int:
    if os.name != "nt":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if platform.system() == "Darwin" else 1024
        )

    class Counters(ct.Structure):
        # PROCESS_MEMORY_COUNTERS begins with two DWORDs and eight SIZE_Ts.
        _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                    ("peak", ct.c_size_t), ("other", ct.c_size_t * 7)]

    counters = Counters()
    size = counters.size = ct.sizeof(counters)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(counters), size):
        raise ct.WinError()
    return counters.peak


@contextmanager
def _sample_vram(device: str, memory: dict) -> Iterator[None]:
    """NVML reports whole-device usage, including other clients, without CUDA sync."""
    if device == "cpu":
        yield
        return

    class Usage(ct.Structure):
        _fields_ = [(name, ct.c_uint64) for name in ("total", "free", "used")]

    nvml = ct.WinDLL("nvml.dll") if os.name == "nt" else ct.CDLL("libnvidia-ml.so.1")
    handle = ct.c_void_p()
    stop = Event()
    samples = []

    def poll() -> None:
        usage = Usage()
        while True:
            if nvml.nvmlDeviceGetMemoryInfo(handle, ct.byref(usage)):
                return
            samples.append(usage.used)
            if stop.wait(0.01):
                return

    if nvml.nvmlInit_v2():
        raise RuntimeError("NVML initialization failed")
    try:
        bus = (wp.get_device(device).pci_bus_id + ".0").encode("ascii")
        if nvml.nvmlDeviceGetHandleByPciBusId_v2(bus, ct.byref(handle)):
            raise RuntimeError(f"NVML device not found on {bus!r}")
        thread = Thread(target=poll)
        thread.start()
        try:
            yield
            if not thread.is_alive():
                raise RuntimeError("NVML sampling failed")
        finally:
            stop.set()
            thread.join()
            memory.update(sampled_peak_vram=max(samples, default=None), samples=len(samples))
    finally:
        nvml.nvmlShutdown()


def _response(model: Model, result: RunResult) -> dict[str, float]:
    records = result.energy_history.records
    last = records[-1]
    specimen = np.ones(len(result.mass), dtype=bool)
    for body in model.rigid_bodies:
        specimen[body.node_indices] = False
        specimen[body.reference] = False
    base = result.x0[:, 2] == 0
    # Fixed X/Y positions in the slab are rounded once at device packing.
    axes = slice(None) if model.rigid_bodies else slice(2, 3)
    packed = result.x0[base, axes].astype(result.precision)
    return {
        "mass_kg": float(result.mass.sum()),
        "dz_m": float(result.x[-1, 2] - result.x0[-1, 2]),
        "base_dz_m": float(np.abs(result.x[base, 2]).max()),
        "base_constraint_error_m": float(np.abs(result.x[base, axes] - packed).max()),
        "pz_kg_m_s": float(np.sum(result.mass * result.v[:, 2], where=specimen)),
        "ke0_j": records[0].kinetic_energy,
        "ke_j": last.kinetic_energy,
        "ie_j": last.internal_energy,
        "hg_j": last.hourglass_energy,
        "external_work_j": last.external_work,
        "contact_work_j": last.contact_normal_work,
        "balance_ratio": last.energy_balance_ratio,
        "balance_error_j": last.total_energy - last.contact_normal_work - records[0].kinetic_energy,
        "dt_s": last.dt,
    }


def run_case(case: str, device: str, precision: str, out: Path) -> dict:
    from examples.m13_measure import measure
    from examples.m13_models import build_model

    dev = query_device_memory(device)
    available = query_host_memory().available_bytes
    # Guard mesh construction before Solver applies its exact allocation plan.
    required = (512 if case == "basic" else 128) * 1024**2
    if available < required:
        raise MemoryError(f"Need {required} bytes before model construction, available {available}")
    if dev.device != device or dev.free_bytes is None:
        raise RuntimeError(f"Cannot verify device or free memory for {device}")
    config = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    memory = dict(available_ram=available, free_device=dev.free_bytes)
    with _sample_vram(device, memory):
        start = perf_counter()
        model = build_model(case)
        build_s = perf_counter() - start
        elements = sum(len(mesh.conn) for mesh in model.element_meshes)
        if elements != {"basic": 1_000_000, "mixed": 100_000}[case]:
            raise ValueError(f"Wrong element count: {elements}")
        solver, result, timing = measure(model, config)
        timing["build_s"] = build_s
        start = perf_counter()
        result.energy_history.write_csv(out.with_suffix(".csv"))
        timing["csv_s"] = perf_counter() - start
        estimated = solver.resource_plan.estimate.total_bytes
        memory.update(peak_ram=_peak_ram(), estimated=estimated,
                      estimated_per_element=estimated / elements,
                      peak_pool=wp.get_mempool_used_mem_high(device) if dev.is_cuda else None)

    qoi = _response(model, result)
    failures = _physical_failures(case, precision, qoi)
    if (result.status_code or not result.reached_t_end or result.final_time != 1e-6
            or result.cycles <= 0 or result.contact_deactivations):
        failures.append("termination or deactivation")
    if result.device != device or result.precision != precision or solver.resource_plan.fell_back_to_cpu:
        failures.append("device or precision")
    fields = (result.x, result.v, result.mass, result.omega, *result.cell_fields.values())
    if not all(np.isfinite(a).all() for a in fields if a is not None):
        failures.append("nonfinite snapshot")
    return dict(case=case, device=str(result.device), precision=result.precision,
                requested_device=device, requested_precision=precision,
                reached_t_end=bool(result.reached_t_end),
                hardware=dev.name, python=platform.python_version(), warp=wp.__version__,
                nodes=model.num_nodes, elements=elements, cycles=result.cycles,
                status=result.status_code, final_time_s=result.final_time,
                timing=timing, memory=memory, qoi=qoi, failures=failures)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("basic", "mixed"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), required=True)
    parser.add_argument("--precision", choices=("float32", "float64"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".json":
        parser.error("--out must end in .json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = run_case(args.case, args.device, args.precision, args.out)
        data = json.dumps(report, indent=2, allow_nan=False)
    except Exception as exc:
        report = dict(case=args.case, device=args.device, precision=args.precision,
                      failures=[f"{type(exc).__name__}: {exc}"])
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise
    args.out.write_text(data, encoding="utf-8")
    print(data)
    if report["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
