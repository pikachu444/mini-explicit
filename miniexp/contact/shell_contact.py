# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single-tree shell contact with evolving free boundaries.

OpenCourant engine/source/interfaces/intsort/i25main_free.F:75-95,
i25optcd_edg.F:118-140 and i25trivox_edg.F:171-172,686-700.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import warp as wp

from miniexp.contact._shell_components import initialize_components
from miniexp.contact._shell_edges import ShellEdges
from miniexp.contact._shell_kernels import shell_kernel
from miniexp.contact._shell_partition import Domain, check_packing
from miniexp.contact.surface import ContactSurface
from miniexp.model import ElementBlock, Model, PenaltyContact
from miniexp.model.contact import ContactDirection
from miniexp.model.edge_contact import EDGE_HISTORY_SLOTS, EMPTY_EDGE_HISTORY
from miniexp.model.shell_edges import combine_shells
from miniexp.precision import Precision


class ShellContactHandler:
    """Each swept facet box bounds its vertices, interior and boundary edges."""

    def __init__(
        self, model: Model, spec: PenaltyContact, blocks: Sequence[ElementBlock],
        block_states: Sequence[tuple[Any, Any]], x: wp.array, v: wp.array, prec: Precision,
        free_massless: np.ndarray, status: wp.array, coordinates: np.ndarray, forward: ContactDirection,
    ) -> None:
        self.spec = spec
        self.deactivations = None
        data = combine_shells(forward)
        self.split = 0 if spec.self_contact else len(forward.main.conn)
        # The search bound must include either role in a self pair.
        depth = np.minimum(data.half_thickness * spec.gap_scale,
                           max(spec.gap_max_main, spec.gap_max_secondary))
        self.surface = ContactSurface(
            model, spec, blocks, block_states, x, v, prec, free_massless,
            wp.empty(0, dtype=wp.int32, device=x.device), status, data=data, search_depth=depth,
        )
        self.edges = ShellEdges(data, self.surface)
        surf = self.surface
        self.labels, self.sizes = initialize_components(surf, self.split)
        self.domain = Domain()
        self.domain.bvh = surf.bvh.id
        self.domain.lower, self.domain.upper = surf.lower, surf.upper
        self.domain.conn, self.domain.active = surf.conn, surf.seg_active
        self.domain.edges, self.domain.free = self.edges.face_edges, self.edges.edge_free
        self.domain.labels, self.domain.sizes = self.labels, self.sizes
        self.domain.split, self.domain.scale = self.split, spec.gap_scale
        self.domain.cap_a, self.domain.cap_b = spec.gap_max_secondary, spec.gap_max_main
        self.domain.mode = spec.stiffness_mode
        self.domain.kmin, self.domain.kmax = spec.stiffness_min, spec.stiffness_max
        self.domain.fixed = spec.stiffness or 0.0
        self.elastic_energy = wp.zeros(1, dtype=wp.float64, device=x.device)
        self.minimum_distance = wp.full(1, np.inf, dtype=wp.float64, device=x.device)
        rows = len(self.edges.conn) if spec.friction_coeff else 0
        self.degree = wp.zeros(rows, dtype=wp.int32, device=x.device)
        self.partner = wp.full((rows, EDGE_HISTORY_SLOTS), EMPTY_EDGE_HISTORY, dtype=wp.int32, device=x.device)
        self.traction = wp.zeros((rows, EDGE_HISTORY_SLOTS), dtype=wp.vec3d, device=x.device)
        self.kernel = shell_kernel(prec)
        if prec.wp_float == wp.float32:
            pad = np.max(np.abs(coordinates - coordinates.astype(np.float32)), axis=0)
            wp.launch(check_packing, dim=self.surface.count - self.split, device=x.device, inputs=[
                self.domain, surf.half_thickness, surf.stiffness, x, wp.array(coordinates, dtype=wp.vec3d, device=x.device),
                wp.array(data.half_thickness, dtype=wp.float64, device=x.device),
                wp.array(data.stiffness, dtype=wp.float64, device=x.device), bool(rows),
                wp.vec3f(*(2.0 * pad)), status,
            ])
            if status.numpy()[0]:
                raise ValueError("Initial shell contact geometry changed in float32. Use float64 or shift the origin.")

    def apply(
        self, cycle: int, time: float, dt_old: float, dt12: float, horizon: wp.array, deleted: bool,
        x: wp.array, v: wp.array, mass: wp.array, status: wp.array,
        normal: wp.array, friction: wp.array, nodal_k: wp.array, dt_min: wp.array,
        node_elem_count: wp.array, nodal_kc: wp.array,
        start: wp.array, predicted: wp.array, bc_mask: wp.array,
        event: float | None, prior_n: wp.array, prior_t: wp.array, sweep: bool, wall_bounds: wp.array,
    ) -> None:
        surf, spec = self.surface, self.spec
        if not sweep:
            self.elastic_energy.zero_()
            self.minimum_distance.fill_(np.inf)
            if len(self.partner):
                # Viscous Coulomb has no elastic shear memory. Snapshot the
                # current pair tractions without transferring any old spring.
                self.degree.zero_()
                self.partner.fill_(EMPTY_EDGE_HISTORY)
                self.traction.zero_()
        if deleted and spec.delete_segments_on_fail:
            surf.sync_owners()
            self.edges.refresh(surf)
        active = spec.t_start <= time <= spec.t_stop and not (sweep and time == spec.t_stop)
        if active or deleted:
            surf.update(x, start, predicted, horizon, 0 if sweep else cycle, deleted, status, wall_bounds)
        if active:
            phases = 0 if event is None else int(event > spec.t_start) + 2 * int(event < spec.t_stop)
            wp.launch(self.kernel, dim=surf.count - self.split, device=x.device, inputs=[
                self.domain, surf.half_thickness, surf.stiffness,
                wp.float64(spec.vis_n), wp.float64(spec.friction_coeff), wp.float64(dt_old),
                x, v, mass, bc_mask, status, normal, friction, nodal_k, dt_min, horizon, nodal_kc,
                start, predicted, phases, prior_n, prior_t, sweep, wall_bounds, self.elastic_energy,
                self.minimum_distance, self.partner, self.traction, self.degree,
            ])
