# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Persistent edge topology, search and launches for a single interface.

OpenCourant engine/source/interfaces/int11/i11mainf.F.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import warp as wp

from miniexp.contact._edge_kernels import get_edge_kernel
from miniexp.contact._edge_pairs import check_packing
from miniexp.contact._edge_state import commit_cutoff, edge_bounds, refresh_edges
from miniexp.contact.surface import ContactSurface, checked_contact_values
from miniexp.model import EdgeContact, ElementBlock, Model, OutputRequest
from miniexp.model.edge_contact import (
    EDGE_HISTORY_SLOTS, EMPTY_EDGE_HISTORY, resolve_edges, uses_edge_history,
)
from miniexp.precision import Precision


class EdgeContactHandler:
    """One tree over both lines, with canonical ownership for overlapping sets."""

    def __init__(
        self, model: Model, spec: EdgeContact, blocks: Sequence[ElementBlock],
        block_states: Sequence[tuple[Any, Any]], x: wp.array, v: wp.array, prec: Precision,
        initial_count: np.ndarray, free_massless: np.ndarray, status: wp.array,
    ) -> None:
        self.spec = spec
        coordinates = model.nodes
        data = resolve_edges(model, spec, blocks, coordinates)
        if free_massless[data.conn].any():
            raise ValueError("Free contact edge nodes must have positive mass")
        self.count = count = len(data.conn)
        device = x.device
        self._start_cycle = 0
        self._cfl = (model.output or OutputRequest(t_end=0.0)).cfl
        for field in ("vis_n", "vis_t", "friction_coeff"):
            checked_contact_values(getattr(spec, field), field, prec)

        def upload(values: np.ndarray, dtype: Any = wp.int32) -> wp.array:
            return wp.array(values, dtype=dtype, device=device, copy=True)

        def scalar(values: np.ndarray, name: str) -> wp.array:
            return upload(checked_contact_values(values, name, prec), prec.wp_float)

        self.conn = upload(data.conn)
        self.side = upload(data.side)
        self.gap = scalar(data.gap, "edge gap")
        self.stiffness = scalar(data.stiffness, "edge stiffness")
        self.active = upload(data.active)
        if spec.delete_segments_on_fail:
            self.parent_indptr = upload(data.parent_indptr, wp.int64)
            self.parent_indices = upload(data.parent_indices)
            self._blocks = tuple((len(block.conn), getattr(state, "active", None))
                                 for block, (_, state) in zip(blocks, block_states))
            self.owners = wp.ones(sum(n for n, _ in self._blocks), dtype=wp.int32, device=device)

        self.lower = wp.empty(count, dtype=wp.vec3f, device=device)
        self.upper = wp.empty_like(self.lower)
        self.elastic_energy = wp.zeros(1, dtype=wp.float64, device=device)
        self.min_distance = wp.full(1, np.inf, dtype=wp.float64, device=device)
        self.deactivations = upload(np.array([0, np.iinfo(np.int32).max]))
        self.cutoff = wp.zeros(count, dtype=wp.int32, device=device)
        incremental = uses_edge_history(spec)
        rows = count if incremental else 0
        self.history_ids = wp.full((rows, EDGE_HISTORY_SLOTS), EMPTY_EDGE_HISTORY, dtype=wp.int32, device=device)
        self.history_force = wp.zeros((rows, EDGE_HISTORY_SLOTS), dtype=prec.wp_vec3, device=device)
        self._kernel = get_edge_kernel(prec, incremental)

        # Widen the first boxes for the classification check. No host pair list.
        pad = wp.vec3d()
        if prec.wp_float == wp.float32:
            pad = wp.vec3d(*np.max(np.abs(coordinates - coordinates.astype(np.float32)), axis=0))
        self._bounds(x, v, v, wp.zeros(1, dtype=prec.wp_float, device=device),
                     wp.empty(0, dtype=wp.vec2d, device=device), status, pad)
        if status.numpy()[0]:
            raise ValueError("Collapsed initial contact edge or unrepresentable BVH bounds")
        self.bvh = wp.Bvh(self.lower, self.upper)
        if prec.wp_float == wp.float32:
            wp.launch(check_packing, dim=count, device=device, inputs=[
                self.bvh.id, self.lower, self.upper, self.conn, self.side, x,
                upload(coordinates, wp.vec3d), self.gap, upload(data.gap, wp.float64),
                status,
            ])
            if status.numpy()[0]:
                raise ValueError("Initial edge contact geometry changed in float32. Use float64 or shift the origin.")

    def _bounds(
        self, x: wp.array, start: wp.array, predicted: wp.array, horizon: wp.array,
        wall: wp.array, status: wp.array, pad: wp.vec3d,
    ) -> None:
        wp.launch(edge_bounds, dim=self.count, device=x.device, inputs=[
            self.conn, self.active, self.gap, x, start, predicted,
            horizon, wall, self.lower, self.upper, status, pad,
        ])

    def sync_owners(self) -> None:
        offset = 0
        for count, active in self._blocks:
            if active is not None:
                wp.copy(self.owners, active, dest_offset=offset, count=count)
            offset += count
        wp.launch(refresh_edges, dim=self.count, device=self.conn.device, inputs=[
            self.parent_indptr, self.parent_indices, self.owners, self.active,
        ])

    def apply(
        self, cycle: int, time: float, dt_old: float, dt12: float, horizon: wp.array, deleted: bool,
        x: wp.array, v: wp.array, mass: wp.array, status: wp.array,
        normal: wp.array, friction: wp.array, nodal_k: wp.array, dt_min: wp.array,
        node_elem_count: wp.array, nodal_kc: wp.array,
        start: wp.array, predicted: wp.array, bc_mask: wp.array,
        event: float | None, prior_n: wp.array, prior_t: wp.array, sweep: bool, wall_bounds: wp.array,
    ) -> None:
        spec = self.spec
        if not sweep:
            self.elastic_energy.zero_()
            self.min_distance.fill_(np.inf)
        if deleted and spec.delete_segments_on_fail:
            self.sync_owners()
        active = spec.t_start <= time <= spec.t_stop and not (sweep and time == spec.t_stop)
        if active or deleted:
            self._bounds(x, start, predicted, horizon, wall_bounds, status, wp.vec3d())
            if deleted or (not sweep and cycle > 0 and cycle % ContactSurface.REBUILD_INTERVAL == 0):
                self.bvh.rebuild()
            else:
                self.bvh.refit()
        if not active:
            if not sweep and len(self.history_ids):
                self.history_ids.fill_(EMPTY_EDGE_HISTORY)
                self.history_force.zero_()
            return
        phases = 0 if event is None else int(event > spec.t_start) + 2 * int(event < spec.t_stop)
        if time == spec.t_start:
            self._start_cycle = cycle
        if cycle == self._start_cycle:
            dt_old = dt12 = 0.0
        elif cycle == self._start_cycle + 1:
            dt12 = 0.5 * dt_old

        # No force or history is written until every secondary cutoff has
        # been decided. In self-contact a removed edge can also be a main.
        for probe in ((False,) if sweep else (True, False)):
            wp.launch(self._kernel, dim=self.count, device=x.device, inputs=[
                self.bvh.id, self.lower, self.upper, self.conn, self.side, self.active,
                self.gap, self.stiffness,
                x, v, mass, bc_mask, status, wp.float64(dt_old), wp.float64(dt12), wp.float64(spec.vis_n),
                wp.float64(spec.vis_t), wp.float64(spec.friction_coeff), wp.float64(spec.stiffness_min),
                wp.float64(spec.stiffness_max), wp.float64(spec.dt_min), wp.float64(self._cfl),
                self.history_ids, self.history_force, normal, friction, nodal_k, dt_min, horizon,
                nodal_kc, start, predicted, phases, prior_n, prior_t, sweep, wall_bounds, probe,
                self.cutoff, self.elastic_energy, self.min_distance, time == spec.t_stop,
            ])
            if probe:
                wp.launch(commit_cutoff, dim=self.count, device=x.device,
                          inputs=[self.cutoff, self.active, self.deactivations])
