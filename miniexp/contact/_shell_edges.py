# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Live shell boundary after owner synchronization.

OpenCourant engine/source/interfaces/int25/i25edge_switch.F:75-180 and
engine/source/interfaces/intsort/i25main_free.F:75-95.
"""

from __future__ import annotations

import warp as wp

from miniexp.contact._shell_components import _refresh_boundary
from miniexp.contact.surface import ContactFacets
from miniexp.model.contact import ExtractedSurface
from miniexp.model.shell_edges import shell_edges


class ShellEdges:
    """Stable edge keys and live half-thickness and stiffness of each free edge."""

    def __init__(self, data: ExtractedSurface, surf: ContactFacets) -> None:
        table = shell_edges(data)
        device = surf.device
        self.conn = wp.array(table.conn, dtype=wp.int32, device=device)
        self.face_edges = wp.array(table.face_edges, dtype=wp.int32, device=device)
        self.parent_indptr = wp.array(table.parent_indptr, dtype=wp.int64, device=device)
        self.parent_indices = wp.array(table.parent_indices, dtype=wp.int32, device=device)
        self.edge_active = wp.empty(len(table.conn), dtype=wp.int32, device=device)
        self.edge_free = wp.empty_like(self.edge_active)
        self.edge_gap = wp.empty(len(table.conn), dtype=surf.prec.wp_float, device=device)
        self.edge_stiffness = wp.empty_like(self.edge_gap)
        self.refresh(surf)

    def refresh(self, surf: ContactFacets) -> None:
        if len(self.conn):
            wp.launch(_refresh_boundary, dim=len(self.conn), device=surf.device, inputs=[
                self.parent_indptr, self.parent_indices, surf.seg_active, surf.half_thickness,
                surf.stiffness, self.edge_active, self.edge_free, self.edge_gap, self.edge_stiffness,
            ])
