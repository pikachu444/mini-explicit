# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Hardware-agnostic model memory estimation and execution planning.

This module is strictly Warp-free at import time so `estimate_model_memory()`
and `query_host_memory()` work in pure-Python/CPU-only environments even before
`wp.init()`. Live CUDA queries lazy-import `warp` inside `query_device_memory()`.

Precision policy: `plan_execution()` NEVER silently downgrades user-requested
precision (`float64` -> `float32`). If `device="auto"` and VRAM is insufficient,
it falls back to host CPU RAM keeping the exact requested precision (emitting a
`UserWarning`); explicit `device="cuda"` / `"cuda:0"` raises `MemoryError`.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Callable, List, Optional, Sequence
import warnings

from miniexp.model.core import Model
from miniexp.model.entities import ELEM_NODE_COUNTS, ElementBlock
from miniexp.model.materials import FAILURE_STATE_COLS, LAW_STATE_COLS

_CONSUMER_GPU_TOKENS = ("geforce", "gtx", "rtx")
_DATACENTER_GPU_TOKENS = ("a100", "h100", "h200", "v100", "p100", "b100", "b200", "gh200", "tesla")


@dataclass(frozen=True)
class MemoryBreakdown:
    """Estimated device-resident byte footprint by solver subsystem."""

    precision: str
    nodal_bytes: int
    temp_init_bytes: int
    element_bytes: int
    contact_bytes: int
    load_bytes: int
    total_bytes: int

    @property
    def total_mb(self) -> float:
        return self.total_bytes / (1024.0 * 1024.0)


@dataclass(frozen=True)
class HostMemoryInfo:
    """Available and total physical host RAM reported by the OS."""

    total_bytes: int
    available_bytes: int


@dataclass(frozen=True)
class DeviceMemoryInfo:
    """Queried execution device memory and identity."""

    device: str
    name: str
    is_cuda: bool
    total_bytes: Optional[int]
    free_bytes: Optional[int]
    arch: Optional[int] = None
    sm_count: Optional[int] = None


@dataclass(frozen=True)
class ResourcePlan:
    """Pre-allocation execution decision returned by `plan_execution()`."""

    requested_device: str
    selected_device: str
    precision: str
    memory_buffer_frac: float
    estimate: MemoryBreakdown
    device_memory: DeviceMemoryInfo
    host_memory: HostMemoryInfo
    usable_bytes: Optional[int]
    fell_back_to_cpu: bool = False
    advisories: List[str] = field(default_factory=list)


def _format_bytes(n: int) -> str:
    mb = n / (1024.0 * 1024.0)
    if mb >= 1024.0:
        return f"{mb / 1024.0:.2f} GiB"
    return f"{mb:.2f} MiB"


def _default_block_bytes(block: ElementBlock, precision_name: str) -> int:
    fsize = 8 if precision_name == "float64" else 4
    n_elem = int(block.conn.shape[0])
    npe = ELEM_NODE_COUNTS.get(block.elem_type, int(block.conn.shape[1]) if block.conn.ndim == 2 else 8)
    if block.law_type not in LAW_STATE_COLS:
        raise KeyError(
            f"Unsupported material law {block.law_type!r}. "
            f"Available: {sorted(LAW_STATE_COLS)}"
        )
    n_state = LAW_STATE_COLS[block.law_type]
    if block.failure_type is None:
        n_fail = 0
    elif block.failure_type not in FAILURE_STATE_COLS:
        raise KeyError(
            f"Unsupported failure model {block.failure_type!r}. "
            f"Available: {sorted(FAILURE_STATE_COLS)}"
        )
    else:
        n_fail = FAILURE_STATE_COLS[block.failure_type]
    hg_cols = 12 if block.elem_type == "hex8" else 0
    per_elem = (
        npe * 4  # conn
        + 4 * 4  # elem_ids, elem_mat_idx, elem_prop_idx, active
        + 8  # vol0 (float64)
        + 9 * fsize  # stress
        + max(1, n_state) * fsize  # state
        + max(1, n_fail) * fsize  # fail_state
        + hg_cols * fsize  # hg_state
    )
    total = n_elem * per_elem
    total += len(block.materials) * (32 * fsize + 8)
    prop_floats = 3 if block.elem_type == "tet4" else 5
    total += len(block.properties) * (prop_floats * fsize)
    for mat in block.materials.values():
        curves = getattr(mat, "curves", None)
        if curves:
            n_pts = sum(len(c[1]) for c in curves)
            total += (2 * n_pts + len(curves) * 4) * fsize + len(curves) * 16
        load_curve = getattr(mat, "load_curve", None)
        if load_curve is not None:
            n_pts = len(load_curve[0])
            unload_curve = getattr(mat, "unload_curve", None)
            if unload_curve is not None:
                n_pts += len(unload_curve[0])
            total += 2 * n_pts * fsize + 4
        ogden_terms = getattr(mat, "ogden_terms", None)
        if ogden_terms:
            total += 2 * len(ogden_terms) * fsize + 4
    return int(total)


def estimate_model_memory(
    model: Model,
    blocks: Sequence[ElementBlock],
    precision_name: str = "float64",
    block_bytes_estimator: Optional[Callable[[ElementBlock, str], int]] = None,
) -> MemoryBreakdown:
    """Estimate device-resident array bytes purely from model counts (Warp-free)."""
    prec = precision_name.strip().lower()
    if prec in ("float64", "f64", "double", "fp64"):
        norm = "float64"
        fsize = 8
    elif prec in ("float32", "f32", "single", "fp32"):
        norm = "float32"
        fsize = 4
    else:
        raise ValueError(f"Unsupported precision {precision_name!r}")

    n_nodes = model.num_nodes
    # x0, x, v, a, f (5 * vec3) + mass, base_point_mass (2 * float64) + node_elem_count, bc_mask (2 * int32)
    nodal_bytes = n_nodes * (5 * 3 * fsize + 2 * 8 + 2 * 4)
    # Shared temporary float64 coordinate upload during init_block / assemble_mass
    temp_init_bytes = n_nodes * 24 if blocks else 0

    estimator = block_bytes_estimator or _default_block_bytes
    element_bytes = sum(int(estimator(b, norm)) for b in blocks)

    contact_bytes = 0
    for rw in model.rigid_walls:
        n_slaves = n_nodes if rw.node_indices is None else int(rw.node_indices.size)
        contact_bytes += n_slaves * 4
    if len(model.rigid_walls) > 1:
        contact_bytes += n_nodes * 3 * fsize  # _rwall_v_ref

    load_entries = sum(int(ld.node_indices.size) for ld in model.loads)
    load_bytes = load_entries * (4 + 3 * fsize)

    # Tiny scalar buffers (dt_min, energy_buf, ke_buf, mom_buf, status_buf)
    scalar_bytes = fsize + 5 * 8 + 8 + 24 + 16
    total = nodal_bytes + temp_init_bytes + element_bytes + contact_bytes + load_bytes + scalar_bytes
    return MemoryBreakdown(
        precision=norm,
        nodal_bytes=nodal_bytes,
        temp_init_bytes=temp_init_bytes,
        element_bytes=element_bytes,
        contact_bytes=contact_bytes,
        load_bytes=load_bytes,
        total_bytes=total,
    )


def query_host_memory() -> HostMemoryInfo:
    """Query total and currently available physical RAM via OS APIs (zero extra deps)."""
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return HostMemoryInfo(
                total_bytes=int(stat.ullTotalPhys),
                available_bytes=int(stat.ullAvailPhys),
            )

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        vals: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                key = parts[0][:-1]
                try:
                    vals[key] = int(parts[1]) * 1024
                except ValueError:
                    continue
        if "MemTotal" in vals:
            avail = vals.get("MemAvailable", vals.get("MemFree", vals["MemTotal"]))
            return HostMemoryInfo(total_bytes=vals["MemTotal"], available_bytes=avail)

    if hasattr(os, "sysconf"):
        try:
            page = int(os.sysconf("SC_PAGE_SIZE"))
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            total = page * pages
            avail_pages = int(os.sysconf("SC_AVPHYS_PAGES")) if "SC_AVPHYS_PAGES" in os.sysconf_names else pages
            return HostMemoryInfo(total_bytes=total, available_bytes=page * avail_pages)
        except (OSError, ValueError):
            pass

    return HostMemoryInfo(total_bytes=0, available_bytes=0)


def query_device_memory(device: str) -> DeviceMemoryInfo:
    """Query live device memory via Warp (lazy-imports `warp`)."""
    from miniexp.precision import ensure_warp_init
    import warp as wp

    ensure_warp_init()
    dev = wp.get_device(device)
    if getattr(dev, "is_cuda", False):
        return DeviceMemoryInfo(
            device=str(dev),
            name=str(getattr(dev, "name", device)),
            is_cuda=True,
            total_bytes=int(getattr(dev, "total_memory", 0)) or None,
            free_bytes=int(getattr(dev, "free_memory", 0)) or None,
            arch=getattr(dev, "arch", None),
            sm_count=getattr(dev, "sm_count", None),
        )
    host = query_host_memory()
    return DeviceMemoryInfo(
        device="cpu",
        name=str(getattr(dev, "name", "cpu")),
        is_cuda=False,
        total_bytes=host.total_bytes or None,
        free_bytes=host.available_bytes or None,
    )


def is_consumer_fp64_gpu(name: str) -> bool:
    """Return True for consumer GeForce/GTX/RTX GPUs with throttled FP64 throughput."""
    low = name.lower()
    if any(tok in low for tok in _DATACENTER_GPU_TOKENS):
        return False
    return any(tok in low for tok in _CONSUMER_GPU_TOKENS)


def plan_execution(
    model: Model,
    blocks: Sequence[ElementBlock],
    *,
    device: str = "auto",
    precision: str = "float64",
    memory_buffer_frac: float = 0.15,
    allow_cpu_fallback: bool = True,
    check_memory: bool = True,
    block_bytes_estimator: Optional[Callable[[ElementBlock, str], int]] = None,
    _device_mem_override: Optional[DeviceMemoryInfo] = None,
    _host_mem_override: Optional[HostMemoryInfo] = None,
) -> ResourcePlan:
    """Validate memory headroom and choose execution device without altering precision."""
    if not (0.0 <= memory_buffer_frac < 1.0):
        raise ValueError(f"memory_buffer_frac must be in [0, 1), got {memory_buffer_frac}")

    estimate = estimate_model_memory(
        model, blocks, precision_name=precision, block_bytes_estimator=block_bytes_estimator
    )
    host_mem = _host_mem_override if _host_mem_override is not None else query_host_memory()

    req = device.strip().lower()
    if _device_mem_override is not None:
        dev_mem = _device_mem_override
    else:
        from miniexp.precision import select_device

        resolved = select_device(device)
        dev_mem = query_device_memory(resolved)

    selected = dev_mem.device
    fell_back = False
    advisories: List[str] = []
    usable: Optional[int] = (
        int(dev_mem.free_bytes * (1.0 - memory_buffer_frac))
        if dev_mem.free_bytes is not None and dev_mem.free_bytes > 0
        else None
    )

    if check_memory and usable is not None and estimate.total_bytes > usable:
        if dev_mem.is_cuda:
            host_usable = (
                int(host_mem.available_bytes * (1.0 - memory_buffer_frac))
                if host_mem.available_bytes > 0
                else None
            )
            if req == "auto" and allow_cpu_fallback and (host_usable is None or estimate.total_bytes <= host_usable):
                selected = "cpu"
                fell_back = True
                usable = host_usable
                msg = (
                    f"Model requires ~{_format_bytes(estimate.total_bytes)} ({estimate.precision}), "
                    f"exceeding usable GPU VRAM {_format_bytes(int(dev_mem.free_bytes * (1.0 - memory_buffer_frac)))} "
                    f"(buffer={memory_buffer_frac:.0%}). Falling back to CPU RAM while preserving {estimate.precision}."
                )
                advisories.append(msg)
                warnings.warn(msg, ResourceWarning, stacklevel=2)
            else:
                raise MemoryError(
                    f"Insufficient memory on {dev_mem.device} ({dev_mem.name}): model requires "
                    f"~{_format_bytes(estimate.total_bytes)} ({estimate.precision}) but only "
                    f"{_format_bytes(usable)} is usable after {memory_buffer_frac:.0%} buffer "
                    f"(free={_format_bytes(dev_mem.free_bytes or 0)})."
                )
        else:
            raise MemoryError(
                f"Insufficient host RAM: model requires ~{_format_bytes(estimate.total_bytes)} "
                f"({estimate.precision}) but only {_format_bytes(usable)} is usable after "
                f"{memory_buffer_frac:.0%} buffer (available={_format_bytes(dev_mem.free_bytes or 0)})."
            )

    if selected != "cpu" and dev_mem.is_cuda and estimate.precision == "float64" and is_consumer_fp64_gpu(dev_mem.name):
        advisories.append(
            f"Note: {dev_mem.name} is a consumer GPU with reduced FP64 throughput; "
            "pass precision='float32' explicitly if you want faster exploratory runs."
        )

    return ResourcePlan(
        requested_device=device,
        selected_device=selected,
        precision=estimate.precision,
        memory_buffer_frac=memory_buffer_frac,
        estimate=estimate,
        device_memory=dev_mem,
        host_memory=host_mem,
        usable_bytes=usable,
        fell_back_to_cpu=fell_back,
        advisories=advisories,
    )
