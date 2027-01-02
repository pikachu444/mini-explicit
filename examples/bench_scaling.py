# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Portable CPU vs GPU / FP32 vs FP64 scaling and memory-buffer benchmark."""

from __future__ import annotations

import argparse
import math
import time
from typing import List, Tuple

import numpy as np

from miniexp import (
    JohnsonCookMaterial,
    Model,
    OutputRequest,
    Part,
    SolidProperty,
    Solver,
    SolverConfig,
)
from miniexp.resources import query_device_memory, query_host_memory


def _grid_dims(target_elems: int) -> Tuple[int, int, int]:
    nx = max(2, int(round(target_elems ** (1.0 / 3.0))))
    ny = nx
    nz = max(2, int(round(target_elems / (nx * ny))))
    return nx, ny, nz


def _build_box_model(nx: int, ny: int, nz: int, cycles: int) -> Model:
    if (nx + 1) * (ny + 1) * (nz + 1) - 1 > np.iinfo(np.int32).max:
        raise ValueError("Box node indices exceed int32 connectivity")
    lx, ly, lz = 0.04, 0.04, 0.04
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    zs = np.linspace(0.0, lz, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    del gx, gy, gz

    # Slice the node grid in HEX8 winding order. C order keeps k fastest
    # for both nodes and elements without eight flattened index copies.
    grid = np.arange(len(nodes), dtype=np.int32).reshape(nx + 1, ny + 1, nz + 1)
    conn = np.stack((
        grid[:-1, :-1, :-1], grid[1:, :-1, :-1],
        grid[1:, 1:, :-1], grid[:-1, 1:, :-1],
        grid[:-1, :-1, 1:], grid[1:, :-1, 1:],
        grid[1:, 1:, 1:], grid[:-1, 1:, 1:],
    ), axis=-1).reshape(-1, 8)
    del grid

    m = Model(title=f"bench_{nx}x{ny}x{nz}")
    m.add_nodes(nodes)
    m.add_property(SolidProperty(prop_id=1, name="hex8", isolid=24))
    m.add_material(
        JohnsonCookMaterial(
            mat_id=1, name="steel", rho=7800.0, E=200e9, nu=0.3, A=300e6, B=400e6, n=0.4
        )
    )
    m.add_part(Part(part_id=1, name="box", property_id=1, material_id=1))
    m.add_elements("hex8", part_id=1, conn=conn)
    z0 = np.where(nodes[:, 2] < 1e-12)[0]
    m.add_bc(z0, fix_z=True)
    m.add_inivel(np.arange(nodes.shape[0]), vz=-50.0)
    m.output = OutputRequest(t_end=1.0, cfl=0.9, max_cycles=cycles)
    return m


def _resolve_devices(spec: str) -> List[str]:
    import warp as wp

    wp.init()
    s = spec.strip().lower()
    if s == "auto":
        devs = ["cpu"]
        if wp.is_cuda_available():
            devs.append("cuda:0")
        return devs
    return [d.strip() for d in spec.split(",") if d.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark mini-explicit CPU/GPU and FP32/FP64 scaling.")
    parser.add_argument("--sizes", default="200,1000", help="Comma-separated target element counts")
    parser.add_argument("--cycles", type=int, default=40, help="Measured cycles per run")
    parser.add_argument("--devices", default="auto", help="auto or comma-separated devices (cpu,cuda:0)")
    parser.add_argument("--precisions", default="float32,float64", help="Comma-separated precisions")
    parser.add_argument("--buffer", type=float, default=0.15, help="Memory headroom buffer fraction")
    args = parser.parse_args()

    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]
    devices = _resolve_devices(args.devices)
    precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]

    host = query_host_memory()
    print(
        f"Host RAM: avail={host.available_bytes / 1024**3:.2f} GiB / "
        f"total={host.total_bytes / 1024**3:.2f} GiB | buffer={args.buffer:.0%}"
    )
    for d in devices:
        info = query_device_memory(d)
        if info.is_cuda:
            print(
                f"Device {info.device}: {info.name} (arch sm_{info.arch}, "
                f"free={(info.free_bytes or 0) / 1024**3:.2f} / {(info.total_bytes or 0) / 1024**3:.2f} GiB)"
            )
    print()

    rows: List[Tuple[int, int, str, str, float, float, float, float]] = []
    timings: dict[Tuple[int, str, str], float] = {}

    # Warm-up 1 cycle per (device, precision) to exclude JIT compilation from throughput timing
    warm_model = _build_box_model(2, 2, 2, cycles=2)
    for dev in devices:
        for prec in precisions:
            sw = Solver(warm_model, SolverConfig(device=dev, precision=prec, memory_buffer_frac=args.buffer))
            sw.run()

    for target in sizes:
        nx, ny, nz = _grid_dims(target)
        n_elem = nx * ny * nz
        model = _build_box_model(nx, ny, nz, cycles=args.cycles)
        for dev in devices:
            for prec in precisions:
                solver = Solver(
                    model,
                    SolverConfig(
                        device=dev,
                        precision=prec,
                        memory_buffer_frac=args.buffer,
                        allow_cpu_fallback=False,
                    ),
                )
                est_mb = solver.resource_plan.estimate.total_mb
                t0 = time.perf_counter()
                res = solver.run()
                elapsed = time.perf_counter() - t0
                cps = res.cycles / max(elapsed, 1e-12)
                meps = (n_elem * res.cycles) / max(elapsed, 1e-12) / 1e6
                rows.append((n_elem, model.num_nodes, dev, prec, est_mb, elapsed, cps, meps))
                timings[(n_elem, dev, prec)] = meps

    print("| `N_elem` | `N_nodes` | Device | Precision | Est. MiB | Elapsed (s) | cycles/s | M elem-cyc/s | Speedup vs CPU |")
    print("|---:|---:|---|---|---:|---:|---:|---:|---:|")
    for n_elem, n_nodes, dev, prec, est_mb, elapsed, cps, meps in rows:
        cpu_meps = timings.get((n_elem, "cpu", prec))
        speedup = f"{meps / cpu_meps:.2f}x" if (cpu_meps and dev != "cpu") else "—"
        if math.isfinite(meps):
            print(
                f"| {n_elem} | {n_nodes} | `{dev}` | `{prec}` | {est_mb:.2f} | "
                f"{elapsed:.3f} | {cps:.1f} | {meps:.3f} | {speedup} |"
            )


if __name__ == "__main__":
    main()
