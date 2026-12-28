# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Host launch state for one directed node-to-surface interface."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import warp as wp

from miniexp.contact._penalty_kernels import get_penalty_kernel
from miniexp.contact._surface_kernels import detach_slaves
from miniexp.contact.surface import ContactSurface, checked_contact_values
from miniexp.model import ElementBlock, Model, PenaltyContact
from miniexp.precision import Precision


class PenaltyContactHandler:
    def __init__(
        self, model: Model, spec: PenaltyContact, blocks: Sequence[ElementBlock],
        block_states: Sequence[tuple[Any, Any]], x: wp.array, v: wp.array, prec: Precision,
        initial_count: np.ndarray, free_massless: np.ndarray, status: wp.array,
    ) -> None:
        self.spec = spec
        for field in ("vis_n", "vis_t", "friction_coeff"):
            checked_contact_values(getattr(spec, field), field, prec)
        self.slave_nodes = wp.array(spec.slave_nodes, dtype=wp.int32, device=x.device, copy=True)
        self.surface = ContactSurface(model, spec, blocks, block_states, x, v, prec,
                                      free_massless, self.slave_nodes, status)
        self.deactivations = wp.array([0, np.iinfo(np.int32).max], dtype=wp.int32, device=x.device)
        self._start_cycle = 0
        self.initial_count = (
            wp.array(initial_count[spec.slave_nodes], dtype=wp.int32, device=x.device)
            if spec.delete_segments_on_fail else None
        )
        self._kernel = get_penalty_kernel(prec, spec.penalty_law, spec.friction_form, spec.self_contact)
        rows = len(spec.slave_nodes) if spec.friction_form == "incremental" else 0
        self.slot_seg_id = wp.full((rows, 4), -1, dtype=wp.int32, device=x.device)
        self.slot_side = wp.zeros((rows, 4), dtype=wp.int32, device=x.device)
        self.slot_ft = wp.zeros((rows, 4), dtype=prec.wp_vec3, device=x.device)

    def apply(
        self, cycle: int, time: float, dt_old: float, dt12: float, horizon: wp.array, deleted: bool,
        x: wp.array, v: wp.array, mass: wp.array, status: wp.array,
        normal: wp.array, friction: wp.array, nodal_k: wp.array, dt_min: wp.array,
        node_elem_count: wp.array, nodal_kc: wp.array,
        start: wp.array, predicted: wp.array, bc_mask: wp.array,
        event: float | None, prior_n: wp.array, prior_t: wp.array, sweep: bool, wall_bounds: wp.array,
    ) -> None:
        spec = self.spec
        surf = self.surface
        if deleted and self.initial_count is not None:
            surf.sync_owners()
            wp.launch(
                detach_slaves, dim=len(self.slave_nodes), device=x.device,
                inputs=[self.slave_nodes, self.initial_count, node_elem_count, surf.seg_active,
                        self.slot_seg_id, self.slot_side, self.slot_ft],
            )
        if time < spec.t_start or time > spec.t_stop or (sweep and time == spec.t_stop):
            if deleted:
                surf.update(x, start, predicted, horizon, 0 if sweep else cycle, deleted, status, wall_bounds)
            return
        surf.update(x, start, predicted, horizon, 0 if sweep else cycle, deleted, status, wall_bounds)
        phases = 0
        if event is not None:
            phases = int(event > spec.t_start) + 2 * int(event < spec.t_stop)
        # Final synchronization has no kick routing, but can itself be
        # the first active evaluation (including a max_cycles stop).
        if time == spec.t_start:
            self._start_cycle = cycle
        if cycle == self._start_cycle:
            dt_old = dt12 = 0.0
        elif cycle == self._start_cycle + 1:
            # Only the forward half of the activation kick was active.
            dt12 = 0.5 * dt_old
        scalar = surf.prec.wp_float
        wp.launch(
            self._kernel, dim=len(self.slave_nodes), device=x.device,
            inputs=[
                surf.bvh.id, surf.reference_node, surf.conn, surf.seg_active,
                surf.excluded_csr_indptr, surf.excluded_csr_indices, surf.gap,
                surf.stiffness, self.slave_nodes, x, v, mass, status, wp.float64(dt_old), wp.float64(dt12),
                scalar(spec.vis_n), scalar(spec.vis_t), scalar(spec.friction_coeff),
                self.slot_seg_id, self.slot_ft, self.slot_side, normal, friction,
                nodal_k, dt_min, horizon, scalar(2.0 if spec.stiffness is None else 1.0),
                nodal_kc, start, predicted, bc_mask, phases, prior_n, prior_t, sweep, self.deactivations, wall_bounds,
                time == spec.t_stop,
            ],
        )
