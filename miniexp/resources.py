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
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator, List, Optional, Sequence
import warnings

import numpy as np

from miniexp.model.core import Model
from miniexp.model.entities import ElementBlock
from miniexp.model.history import PENALTY_TIED_HISTORY_SLOTS, TIED_HISTORY_SLOTS
from miniexp.model.properties import TET10_OUTPUT_BATCH

if TYPE_CHECKING:
    from miniexp.model.contact import ContactDirection, ExtractedSurface
    from miniexp.model.edge_contact import EdgeContact

_CONSUMER_GPU_TOKENS = ("geforce", "gtx", "rtx")
_DATACENTER_GPU_TOKENS = ("a100", "h100", "h200", "v100", "p100", "b100", "b200", "gh200", "tesla")


# Five Python triples, 15 floats, sample object, attributes, ID and list slot.
# Allow for allocator rounding and shared clock fields on 64-bit CPython.
_NODE_ROW_BYTES = 1024
# One synchronized EnergyRecord and its clock per frame, shared by all nodes.
_ENERGY_RECORD_BYTES = 1024


@dataclass(frozen=True)
class MemoryBreakdown:
    """Device allocations and host storage for loads, motion and nodal output."""

    precision: str
    nodal_bytes: int
    temp_init_bytes: int
    element_bytes: int
    contact_bytes: int
    load_bytes: int
    total_bytes: int
    host_curve_bytes: int = 0
    host_load_scratch_bytes: int = 0
    host_motion_bytes: int = 0
    host_history_bytes: int = 0
    host_history_scratch_bytes: int = 0
    history_nodes: int = 0
    host_cell_output_bytes: int = 0

    @property
    def host_load_bytes(self) -> int:
        """Host RAM needed for snapshots and packing, even on CUDA."""
        return self.host_curve_bytes + self.host_load_scratch_bytes

    @property
    def host_bytes(self) -> int:
        return (self.host_load_bytes + self.host_motion_bytes + self.host_history_bytes
                + self.host_history_scratch_bytes + self.host_cell_output_bytes)

    @property
    def cpu_total_bytes(self) -> int:
        return self.total_bytes + self.host_bytes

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
    node_history_row_limit: Optional[int] = None


def _format_bytes(n: int) -> str:
    mb = n / (1024.0 * 1024.0)
    if mb >= 1024.0:
        return f"{mb / 1024.0:.2f} GiB"
    return f"{mb:.2f} MiB"


def _default_block_bytes(block: ElementBlock, precision_name: str) -> int:
    fsize = 8 if precision_name == "float64" else 4
    return block.estimate_block_bytes(fsize)


def _bvh_bytes(n: int) -> tuple[int, int]:
    """Warp 1.20.1 native/bvh.cu and bvh.h, leaf_size=1, excluding input boxes."""
    # Each node has two packed halves, parent and refit count (CPU omits
    # the count). Add primitive indices, root and the 64-bit descriptor.
    nodes = 2 * n - 1
    resident = nodes * 40 + n * 4 + 4 + 112
    # LBVH indices, keys, deltas, three range/count arrays and three vec3s.
    # Device-specific radix sort workspace still needs headroom.
    return resident, 28 * n + 12 * nodes + 36


def _edge_bytes(
    model: Model, spec: EdgeContact, blocks: Sequence[ElementBlock],
    coordinates: np.ndarray, fsize: int,
) -> tuple[int, int]:
    """One physical edge table and search tree, shared across both sides."""
    from miniexp.model.edge_contact import EDGE_HISTORY_SLOTS, resolve_edges, uses_edge_history

    data = resolve_edges(model, spec, blocks, coordinates)
    n, links, nodes = len(data.conn), len(data.parent_indices), model.num_nodes
    total, scratch = _bvh_bytes(n)
    # Endpoints, side, activity, cutoff, half gap, stiffness and float3 boxes.
    total += n * (8 + 3 * 4 + 2 * fsize + 24)
    total += 2 * 8 + 2 * 4  # potential, minimum distance, removal count and index
    if spec.delete_segments_on_fail:
        total += 8 * (n + 1) + 4 * links  # edge -> parents
        total += 4 * sum(len(block.conn) for block in blocks)
    if uses_edge_history(spec):
        total += n * EDGE_HISTORY_SLOTS * (4 + 3 * fsize)  # opposite edge and traction per slot
    if fsize == 4:
        scratch = max(scratch, 24 * nodes + 8 * n)  # original coordinates and gaps
    return total, scratch


def _shell_edge_bytes(data: ExtractedSurface, fsize: int, *, history: bool) -> int:
    """All selected edges use the swept boxes of their parent facets."""
    from miniexp.model.edge_contact import EDGE_HISTORY_SLOTS
    from miniexp.model.shell_edges import shell_edges

    edges = shell_edges(data)
    n = len(edges.conn)
    total = (edges.conn.nbytes + edges.face_edges.nbytes
             + edges.parent_indptr.nbytes + edges.parent_indices.nbytes)
    total += n * (2 * 4 + 2 * fsize)  # active, free, half gap, stiffness
    if history:
        total += n * (4 + EDGE_HISTORY_SLOTS * (4 + 3 * 8))  # degree, partner and double traction
    return total


def _penalty_bytes(model: Model, blocks: Sequence[ElementBlock], fsize: int) -> tuple[int, int, int]:
    """Resident contact storage, using CUDA's larger tree for either device."""
    from miniexp.model.contact import resolve_contact_directions
    from miniexp.model.shell_edges import combine_shells, unified_shells

    host_packing = 0
    # Nodal stiffness, two force vectors, pre-kick velocity, shared by interfaces.
    # Stability sums and contact reactions stay double even for single-precision positions.
    total = model.num_nodes * (3 * fsize + 9 * 8) + fsize  # frozen sweep horizon
    if model.rigid_walls or model.rigid_bodies:
        total += model.num_nodes * 2 * 8  # wall projection displacement and speed bounds
    end = model.output.t_end if model.output else 0.0
    has_window = False
    scratch = 0
    # A single potential scalar is shared by the two directions. All trees
    # coexist, but only one is rebuilt or checked for packing loss at a time.
    total += 8 * sum(spec.symmetric for spec in model.contacts)
    coordinates = model.nodes
    for spec in model.contacts:
        if spec.edge_contact:
            has_window |= 0 < spec.t_start < end or 0 < spec.t_stop < end
            resident, temporary = _edge_bytes(model, spec, blocks, coordinates, fsize)
            total += resident
            scratch = max(scratch, temporary)

    def surfaces() -> Iterator[tuple[ContactDirection, ExtractedSurface, bool]]:
        # Resolve each interface once, without retaining other meshes while
        # counting its CSR tables. Unified shell pairs share one facet tree.
        for contact in model.contacts:
            if contact.edge_contact:
                continue
            directions = resolve_contact_directions(model, contact, blocks, coordinates)
            if contact.edge_mode and unified_shells(directions):
                yield directions[0], combine_shells(directions[0]), True
            else:
                for direction in directions:
                    yield direction, direction.main, False

    for direction, data, unified in surfaces():
        spec = direction.spec
        if model.rigid_bodies:
            # Compact node ID, moving-axis mask and packing limit for each
            # side of a rigid interface, including unconstrained main nodes.
            count = len(data.node_indices) + len(spec.slave_nodes)
            total += count * 16
            host_packing += 128 * count
        if not direction.fully_excluded:
            has_window |= 0 < spec.t_start < end or 0 < spec.t_stop < end
        n = len(data.conn)
        # Connectivity, activity, area, half thickness, gap or signed search
        # depth, stiffness, two float3 boxes.
        total += n * (16 + 4 + 4 * fsize + 24)
        resident, temporary = _bvh_bytes(n)
        total += resident
        scratch = max(scratch, temporary)
        if spec.delete_segments_on_fail:
            total += 8 * int((data.parent_block >= 0).sum())
            if not spec.symmetric or (not spec.self_contact and spec.secondary_surface is None):
                total += len(spec.slave_nodes) * 4  # initial incident element counts
        if spec.symmetric:
            # Each parent contributes all its nodes, even the opposite
            # solid vertices. Shell incidence doubles as director adjacency.
            entries = sum(block.conn.shape[1] * int(np.count_nonzero(data.parent_block == b))
                          for b, block in enumerate(blocks))
            total += 8 * (model.num_nodes + 1) + 4 * entries
            if direction.pair_exclusions is not None:
                total += sum(a.nbytes for a in direction.pair_exclusions)
            if direction.spring_owners is not None:
                total += direction.spring_owners[1].nbytes  # activity aliases the element block
            if spec.edge_mode and np.any(data.half_thickness):
                total += _shell_edge_bytes(data, fsize, history=unified and spec.friction_coeff > 0)
            if unified:
                total += 8  # minimum distance, in addition to the shared potential
                total += 8 * n  # initial sheet label and root population, both int32
                if fsize == 4:
                    # Compare unrounded coordinates, half thicknesses and stiffnesses.
                    scratch = max(scratch, 24 * model.num_nodes + 16 * n)
                continue
            if not np.any(data.half_thickness):
                total += 4 * n  # edge-connected solid skin labels
            total += fsize * (model.num_nodes + 2 * len(spec.slave_nodes))
            directors = 24 * model.num_nodes if spec.requires_vertex_normals and np.any(data.half_thickness) else 0
            total += directors
            if fsize == 4:
                # Reference coordinates, both unrounded gap arrays and facet depths.
                scratch = max(scratch, 32 * model.num_nodes + 8 * (len(spec.slave_nodes) + n) + directors)
            if not spec.self_contact and spec.secondary_surface is None:
                group = direction.secondary
                if group is not None:
                    # Vertex incidence, connectivity and activity for opposition.
                    total += 8 * (model.num_nodes + 1) + 4 * int(np.count_nonzero(group.conn >= 0))
                    total += 20 * len(group.conn)
                    if spec.delete_segments_on_fail:
                        total += (8 + 2 * fsize) * len(group.conn)  # owner pairs and live shell fields
        elif spec.self_contact:
            # Immutable int64 offsets and int32 facet IDs. Triangle padding is absent.
            total += 8 * (model.num_nodes + 1) + 4 * int(np.count_nonzero(data.conn >= 0))
        total += len(spec.slave_nodes) * 4
        if not spec.symmetric:
            total += 8  # singular cutoff count and representative index
        if spec.friction_form == "incremental":
            total += len(spec.slave_nodes) * 4 * (8 + 3 * fsize)
    if has_window:
        total += model.num_nodes * 6 * 8  # split impulses at window boundaries
    return total, scratch, host_packing


def _history_frames(model: Model, energy_log_every: int, *, capped_steps: bool = False) -> int:
    """Estimate distinct accepted output cycles including initial and final.

    Time triggers skipped within one drift produce only one sample. Point
    masses have a known step schedule. For structural models the Courant
    limit can add cycles, so the recorder also guards every actual frame.
    """
    out = model.output
    if out is None or out.t_end == 0 or out.max_cycles == 0:
        return 1
    end = out.t_end
    cap = out.dt_max or out.dt_init or end
    first = min(out.dt_init or cap, cap, end)
    # Saturate extreme ratios above any feasible row count.
    steps = 1 + math.ceil(min((end - first) / cap, 2**63))
    limit = out.max_cycles
    if capped_steps or not (model.element_meshes or model.contacts or model.ties):
        limit = min(limit, steps) if limit is not None else steps
    intervals = 1
    if out.dt_history and out.dt_history > 0:
        intervals = math.ceil(min(end / out.dt_history, 2**63))
    if energy_log_every > 0:
        intervals += (steps - 1) // energy_log_every
    if limit is not None:
        intervals = min(intervals, limit)
    return 1 + intervals


def estimate_model_memory(
    model: Model,
    blocks: Sequence[ElementBlock],
    precision_name: str = "float64",
    block_bytes_estimator: Optional[Callable[[ElementBlock, str], int]] = None,
    *,
    energy_log_every: int = 0,
) -> MemoryBreakdown:
    """Estimate device arrays and separate host storage without initializing Warp."""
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
    has_rot = any(b.has_rotational_dofs for b in blocks)
    # x0, x, v, a, f (5 * vec3) + mass, base_point_mass (2 * float64) + node_elem_count, bc_mask (2 * int32)
    nodal_bytes = n_nodes * (5 * 3 * fsize + 2 * 8 + 2 * 4)
    if fsize == 4 or model.motions:
        # Compensate all single-precision drifts and prescribed motion in double.
        nodal_bytes += 3 * fsize * n_nodes
    if has_rot:
        # omega, alpha, moment (3 * vec3) + rot_mass (float64)
        nodal_bytes += n_nodes * (3 * 3 * fsize + 8)
    # Shared temporary float64 coordinate upload during init_block / assemble_mass
    temp_init_bytes = n_nodes * 24 if blocks or (model.contacts and fsize == 4) else 0

    estimator = block_bytes_estimator or _default_block_bytes
    element_bytes = sum(int(estimator(b, norm)) for b in blocks)

    contact_bytes, tree_scratch, host_packing = _penalty_bytes(model, blocks, fsize) if model.contacts else (0, 0, 0)
    mapping = model.build_tied_mapping() if model.ties else None
    history_slots = 0
    if mapping is not None and mapping.penalty_stiffness is not None:
        # Secondary, four main IDs and weights, k, c, stabilized k, local displacement.
        contact_bytes += len(mapping.secondary) * (4 + 16 + 32 + 3 * 8 + 24)
        # Force, nodal stiffness, elastic and viscous bounds, two energies, maximum rate.
        contact_bytes += n_nodes * (24 + 8 + 16) + 3 * 8
        history_slots = PENALTY_TIED_HISTORY_SLOTS
    elif mapping is not None:
        history_slots = TIED_HISTORY_SLOTS
        # Secondary, four main IDs and weights, four transpose slots, saved force.
        rows = len(mapping.secondary)
        contact_bytes += rows * (4 + 16 + 32 + 16 + 24)
        # Independent masses, dependent mask, CSR offsets, work and two peaks.
        contact_bytes += n_nodes * (8 + 4) + 4 * (n_nodes + 1) + 3 * 8
        if mapping.rotational:
            # Effective inertia plus moment, reference and current arms,
            # reference normal and the unit quaternion for each row.
            contact_bytes += 8 * n_nodes + rows * (4 * 24 + 32)
            # Four node indices and one transported material normal per shell.
            contact_bytes += mapping.shell_cells.nbytes + len(mapping.shell_cells) * 3 * 8
    if model.rigid_bodies:
        bodies = len(model.rigid_bodies)
        members = sum(b.node_indices.size for b in model.rigid_bodies)
        # Condensed translation mass and dependent mask, member and body maps,
        # reference arms, two IDs, mass, packing limit, ten vectors, three full tensors.
        nodal_bytes += 12 * n_nodes + 32 * members + (8 + 16 + 10 * 24 + 3 * 72) * bodies + 4
        if any(ld.node_indices.size for ld in model.loads):
            nodal_bytes += bodies * 72  # orientation before the loaded drift
        temp_init_bytes = max(temp_init_bytes, n_nodes * 3 * fsize)
    temp_init_bytes = max(temp_init_bytes, tree_scratch)
    for rw in model.rigid_walls:
        # RigidWallHandler packs each slave once to avoid concurrent writes.
        n_slaves = n_nodes if rw.node_indices is None else int(np.unique(rw.node_indices).size)
        contact_bytes += n_slaves * 4 + 2 * 3 * 8  # normal and friction impulses (vec3d)
    if len(model.rigid_walls) > 1:
        contact_bytes += n_nodes * 3 * fsize  # _rwall_v_ref

    group_sizes: dict[Optional[int], int] = {}
    for ld in model.loads:
        if ld.node_indices.size:
            group_sizes[ld.curve_id] = group_sizes.get(ld.curve_id, 0) + int(ld.node_indices.size)
    load_entries = sum(group_sizes.values())
    # One vec3d resultant per node, shared by all active load groups.
    entry_bytes = 4 + 3 * fsize
    gravity_count = sum(int(ld.node_indices.size) for ld in model.gravity_loads)
    face_count = sum(len(ld.faces) for ld in model.pressure_loads)
    distributed_bytes = 4 * gravity_count + 16 * face_count
    nodal_load_bytes = 24 * n_nodes if load_entries or distributed_bytes else 0
    load_bytes = load_entries * entry_bytes + nodal_load_bytes + distributed_bytes
    host_curve_bytes = 16 * sum(int(model.curves[cid].x.size) for cid in group_sizes if cid is not None)
    # Each distributed load owns a working-time copy, even for shared IDs.
    largest_curve = 0
    for family in (model.gravity_loads, model.pressure_loads):
        for ld in family:
            if ld.curve_id is not None:
                points = int(model.curves[ld.curve_id].x.size)
                host_curve_bytes += 16 * points
                largest_curve = max(largest_curve, points)
    # Index, previous target velocity, reaction, impulse and work.
    driven = sum(int(m.node_indices.size) for m in model.motions)
    load_bytes += (4 + 4 * 8) * driven
    # Tuple-keyed slot map, boxed indices, hash table slack and drive objects.
    host_motion = 256 * driven + 512 * len(model.motions)
    host_curve_bytes += 16 * sum(int(model.curves[m.curve_id].x.size) for m in model.motions)
    host_history = history_scratch = history_nodes = 0
    if model.node_histories:
        # Sparse gather map, state, reaction, impulse and work per sampled node.
        requested = {int(i) for req in model.node_histories for i in req.node_indices}
        history_nodes = len(requested)
        nodal_bytes += (4 * 4 + 15 * 8) * history_nodes
        frame_bytes = _NODE_ROW_BYTES * history_nodes + _ENERGY_RECORD_BYTES
        host_history = frame_bytes * _history_frames(model, energy_log_every)
        # Per-node field snapshot, external ID, reference, transfer and displacement staging.
        history_scratch = 1536 * history_nodes
    # The per-DOF bound coexists with one group's packed indices and vectors.
    host_scratch = (24 * n_nodes if load_entries else 0) + max(group_sizes.values(), default=0) * entry_bytes
    if distributed_bytes:
        # Validation and packing are sequential. Allow for scaled abscissae,
        # differences, slopes and masks, or the largest face batch (indexed
        # corner coordinates, keys, normals, corner vectors and cross scratch).
        # Face validation gathers only its own nodes. The mesh-wide term
        # covers the mass and boundary masks used while packing node groups.
        largest_face_batch = max((len(ld.faces) for ld in model.pressure_loads), default=0)
        largest_selection = max((ld.node_indices.size for ld in model.gravity_loads), default=0)
        host_scratch = max(host_scratch, 8 * n_nodes + max(
            48 * largest_curve, 640 * largest_face_batch, 16 * largest_selection,
        ))
    if model.rigid_bodies:
        # Node ownership, mass readback/copy, packed arms and COM scratch,
        # principal-value checks, matrix inversion and body maps coexist.
        host_scratch += 64 * n_nodes + 256 * members + 1024 * bodies + host_packing
        # Two coordinate batches, Jacobian tensors and singular-value workspace.
        hex_count = sum(len(b.conn) for b in blocks if b.elem_type == "hex8")
        host_scratch += min(2048, hex_count) * 1024

    # Final cell fields are collected even when VTK output is disabled.
    # TET10 processes four points per cell, one block batch at a time.
    # Account for a device readback, four double tensors (cast, deviator,
    # scaled, square), eight scalar work arrays and NumPy reduction buffers.
    tet10_sizes = [len(b.conn) for b in blocks if b.elem_type == "tet10"]
    host_cells = 0
    if any(tet10_sizes):
        batch = min(TET10_OUTPUT_BATCH, max(tet10_sizes))
        workspace = batch * 4 * (9 * fsize + (4 * 9 + 8) * 8) + 128 * 1024
        # Per-block and concatenated von Mises, pressure and active arrays.
        host_cells = 2 * (8 + 8 + 4) * sum(tet10_sizes) + workspace

    # Tiny scalar buffers (dt_min, energy_buf, ke_buf, mom_buf, status_buf)
    scalar_bytes = fsize + 7 * 8 + 8 + 24 + 16
    scalar_bytes += 8 * history_slots
    total = nodal_bytes + temp_init_bytes + element_bytes + contact_bytes + load_bytes + scalar_bytes
    return MemoryBreakdown(
        precision=norm,
        nodal_bytes=nodal_bytes,
        temp_init_bytes=temp_init_bytes,
        element_bytes=element_bytes,
        contact_bytes=contact_bytes,
        load_bytes=load_bytes,
        total_bytes=total,
        host_curve_bytes=host_curve_bytes,
        host_load_scratch_bytes=host_scratch,
        host_motion_bytes=host_motion,
        host_history_bytes=host_history,
        host_history_scratch_bytes=history_scratch,
        history_nodes=history_nodes,
        host_cell_output_bytes=host_cells,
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
        total = getattr(dev, "total_memory", None)
        free = getattr(dev, "free_memory", None)
        # All-zero counters indicate missing telemetry. A GPU with known
        # capacity and no free bytes has no usable allocation budget.
        if free == 0 and not total:
            free = None
        return DeviceMemoryInfo(
            device=str(dev),
            name=str(getattr(dev, "name", device)),
            is_cuda=True,
            total_bytes=int(total) if total else None,
            free_bytes=int(free) if free is not None else None,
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
    energy_log_every: int = 0,
    block_bytes_estimator: Optional[Callable[[ElementBlock, str], int]] = None,
    _device_mem_override: Optional[DeviceMemoryInfo] = None,
    _host_mem_override: Optional[HostMemoryInfo] = None,
) -> ResourcePlan:
    """Validate memory headroom and choose execution device without altering precision."""
    if not (0.0 <= memory_buffer_frac < 1.0):
        raise ValueError(f"memory_buffer_frac must be in [0, 1), got {memory_buffer_frac}")

    estimate = estimate_model_memory(
        model, blocks, precision_name=precision, block_bytes_estimator=block_bytes_estimator,
        energy_log_every=energy_log_every,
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
        if dev_mem.free_bytes is not None
        else None
    )

    host_usable = (
        int(host_mem.available_bytes * (1.0 - memory_buffer_frac))
        if host_mem.available_bytes > 0 or host_mem.total_bytes > 0
        else None
    )
    if not dev_mem.is_cuda and host_usable is not None:
        usable = min(usable, host_usable) if usable is not None else host_usable
    host_budget = host_usable if dev_mem.is_cuda else usable
    host_required = estimate.host_bytes
    consider_cpu = (dev_mem.is_cuda and req == "auto" and allow_cpu_fallback
                    and usable is not None and estimate.total_bytes > usable)
    cpu_arrays = estimate.total_bytes if not dev_mem.is_cuda or consider_cpu else 0
    if (check_memory and estimate.host_history_bytes and host_budget is not None
            and host_required + cpu_arrays > host_budget):
        # An adaptive drift may cross many output times. If the nominal
        # schedule does not fit, reserve the frames implied by the step cap
        # and enforce the actual remaining row budget at every sample.
        frames = _history_frames(model, energy_log_every)
        capped = _history_frames(model, energy_log_every, capped_steps=True)
        if capped < frames:
            host_required -= (frames - capped) * (estimate.host_history_bytes // frames)
            advisories.append("Dense nodal output may exceed RAM. Enforcing the row budget during integration.")
    if check_memory and dev_mem.is_cuda and host_usable is not None and host_required > host_usable:
        raise MemoryError(
            f"Insufficient host RAM for loads, motion and output on {dev_mem.device}: "
            f"requires {host_required} bytes but only {host_usable} are usable "
            f"after {memory_buffer_frac:.0%} buffer."
        )
    required = estimate.total_bytes if dev_mem.is_cuda else estimate.total_bytes + host_required
    if check_memory and usable is not None and required > usable:
        if dev_mem.is_cuda:
            if consider_cpu and (host_usable is None or cpu_arrays + host_required <= host_usable):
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
                f"Insufficient host RAM: model requires ~{_format_bytes(required)} "
                f"({estimate.precision}) but only {_format_bytes(usable)} is usable after "
                f"{memory_buffer_frac:.0%} buffer (available={_format_bytes(dev_mem.free_bytes or 0)})."
            )

    if selected != "cpu" and dev_mem.is_cuda and estimate.precision == "float64" and is_consumer_fp64_gpu(dev_mem.name):
        advisories.append(
            f"Note: {dev_mem.name} is a consumer GPU with reduced FP64 throughput; "
            "pass precision='float32' explicitly if you want faster exploratory runs."
        )

    row_limit = None
    host_budget = usable if selected == "cpu" else host_usable
    if check_memory and model.node_histories and host_budget is not None:
        # Reserve all other allocations. Adaptive steps may require more rows
        # than predicted but must not consume the user's headroom.
        host_need = estimate.cpu_total_bytes if selected == "cpu" else estimate.host_bytes
        available = host_budget - host_need + estimate.host_history_bytes
        frame_bytes = _NODE_ROW_BYTES * estimate.history_nodes + _ENERGY_RECORD_BYTES
        row_limit = (available // frame_bytes) * estimate.history_nodes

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
        node_history_row_limit=row_limit,
    )
