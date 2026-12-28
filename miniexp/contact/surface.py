# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device storage for mixed triangle/quad surfaces and their moving BVH."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import warp as wp

from miniexp.contact._surface_kernels import get_bounds_kernel, get_initial_separation_kernel, sync_active
from miniexp.model import ElementBlock, Model, PenaltyContact
from miniexp.model.contact import extract_surface
from miniexp.precision import Precision


def checked_contact_values(values: np.ndarray | float, field: str, prec: Precision) -> np.ndarray:
    """Reject overflow and loss of positive inputs when packing float32."""
    with np.errstate(over="ignore", under="ignore"):
        packed = np.asarray(values, dtype=prec.np_float)
    if not np.all(np.isfinite(packed)) or np.any((packed == 0) & (np.asarray(values) != 0)):
        raise ValueError(f"Contact {field} cannot be represented in {prec.name}")
    return packed


class ContactSurface:
    """One immutable segment numbering with live element activity and geometry."""

    # Refit is sufficient for correctness. Periodic LBVH/SAH rebuilds bound
    # degradation of the tree after large relative displacements.
    REBUILD_INTERVAL = 128

    def __init__(
        self, model: Model, spec: PenaltyContact, blocks: Sequence[ElementBlock],
        block_states: Sequence[tuple[Any, Any]], x: wp.array, v: wp.array, prec: Precision,
        free_massless: np.ndarray, slave_nodes: wp.array, status: wp.array,
    ) -> None:
        data = extract_surface(model, spec.surface, blocks=blocks, contact=spec)
        if free_massless[data.conn[data.conn >= 0]].any() or free_massless[spec.slave_nodes].any():
            raise ValueError("Free contact nodes must have positive mass on both sides of the interface")
        self.device = x.device
        self.prec = prec
        self.count = len(data.conn)
        # Follow a moving material point, including when its parent fails.
        # Both build and query fetch this same point directly on the device.
        self.reference_node = int(data.conn[0, 0])
        self.conn = wp.array(data.conn, dtype=wp.int32, device=self.device)
        if spec.self_contact:
            indptr, indices = data.node_to_segments(model.num_nodes)
            self.excluded_csr_indptr = wp.array(indptr, dtype=wp.int64, device=self.device)
            self.excluded_csr_indices = wp.array(indices, dtype=wp.int32, device=self.device)
        else:
            self.excluded_csr_indptr = wp.empty(0, dtype=wp.int64, device=self.device)
            self.excluded_csr_indices = wp.empty(0, dtype=wp.int32, device=self.device)
        self.seg_active = wp.ones(self.count, dtype=wp.int32, device=self.device)
        self.owners: list[tuple[wp.array, wp.array]] = []
        if spec.delete_segments_on_fail:
            for block_id, (_, state) in enumerate(block_states):
                ids = np.flatnonzero(data.parent_block == block_id)
                if ids.size:
                    pairs = np.column_stack((ids, data.parent_local[ids])).astype(np.int32)
                    self.owners.append((wp.array(pairs, device=self.device), state.active))

        def upload(values: np.ndarray, field: str) -> wp.array:
            packed = checked_contact_values(values, field, prec)
            return wp.array(packed, dtype=prec.wp_float, device=self.device)

        self.area = upload(data.area, "area")
        self.half_thickness = upload(data.half_thickness, "half_thickness")
        self.gap = upload(data.gap, "gap")
        self.stiffness = upload(data.stiffness, "stiffness")
        self.lower = wp.empty(self.count, dtype=wp.vec3f, device=self.device)
        self.upper = wp.empty_like(self.lower)
        self._bounds = get_bounds_kernel(prec)
        self._update_bounds(x, v, v, wp.zeros(1, dtype=prec.wp_float, device=self.device), status,
                            wp.empty(0, dtype=wp.vec2d, device=self.device))
        if status.numpy()[0] == 9:
            raise ValueError("Initial contact BVH bounds exceed the finite float32 range")
        self.bvh = wp.Bvh(self.lower, self.upper)
        if prec.wp_float == wp.float32:
            # The gap is constant over this interface. Pass its original
            # value and the per-axis bound by value, only at initialization.
            nodes = model.nodes
            master = nodes[data.node_indices]
            error = np.max(np.abs(master - master.astype(np.float32)), axis=0)
            wp.launch(
                get_initial_separation_kernel(spec.self_contact), dim=len(slave_nodes), device=self.device,
                inputs=[self.bvh.id, self.reference_node, self.conn,
                        self.excluded_csr_indptr, self.excluded_csr_indices, slave_nodes,
                        wp.array(nodes, dtype=wp.vec3d, device=self.device), x, self.gap,
                        float(data.gap[0]), wp.vec3d(*error),
                        spec.penalty_law == "hyperbolic_gap", status],
            )
            code = int(status.numpy()[0])
            if code == 9:
                raise ValueError("Initial contact BVH query exceeds the finite float32 range")
            if code == 8:
                raise ValueError("Initial contact separation or segment changed classification in float32. "
                                 "Use float64 or shift the origin.")

    def _update_bounds(
        self, x: wp.array, v: wp.array, predicted: wp.array, horizon: wp.array, status: wp.array,
        wall_bounds: wp.array,
    ) -> None:
        wp.launch(
            self._bounds, dim=self.count, device=self.device,
            inputs=[x, v, predicted, self.reference_node, self.conn, self.seg_active, self.gap,
                    self.half_thickness, horizon, self.lower, self.upper, status, wall_bounds],
        )

    def sync_owners(self) -> None:
        for pairs, active in self.owners:
            wp.launch(sync_active, dim=len(pairs), inputs=[pairs, active, self.seg_active], device=self.device)

    def update(
        self, x: wp.array, v: wp.array, predicted: wp.array, horizon: wp.array,
        cycle: int, deleted: bool, status: wp.array, wall_bounds: wp.array,
    ) -> None:
        self._update_bounds(x, v, predicted, horizon, status, wall_bounds)
        if deleted or (cycle > 0 and cycle % self.REBUILD_INTERVAL == 0):
            self.bvh.rebuild()
        else:
            self.bvh.refit()
