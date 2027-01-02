# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explicit release of TYPE25 pairs on TYPE4 deletion.

OpenCourant engine/source/elements/spring/r1def3.F defines the rupture flag.
The attachment policy here is a Python option, independent of i25sto.F.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from miniexp.model.contact import ExtractedSurface
    from miniexp.model.core import Model
    from miniexp.model.entities import ElementBlock


@dataclass(frozen=True)
class SpringLinks:
    block: int
    local: np.ndarray
    endpoints: np.ndarray

    def exclusions(self, main: ExtractedSurface, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One row per secondary endpoint, with one deletion owner per candidate."""
        ptr, faces = main.node_to_segments(count)
        a, b = self.endpoints.T
        first_main = ptr[a + 1] != ptr[a]
        source = np.where(first_main, b, a)
        target = np.where(first_main, a, b)
        order = np.argsort(source)
        source, target = source[order], target[order]
        degree = ptr[target + 1] - ptr[target]
        offsets = np.zeros(count + 1, dtype=np.int64)
        offsets[source + 1] = degree
        np.cumsum(offsets, out=offsets)
        slots = np.arange(offsets[-1], dtype=np.int64) + np.repeat(ptr[target] - offsets[source], degree)
        return offsets, faces[slots], np.repeat(self.local[order], degree)


def resolve_spring_links(
    model: Model, blocks: Sequence[ElementBlock], ids: Sequence[int],
    main: ExtractedSurface, secondary: ExtractedSurface | None, coordinates: np.ndarray,
) -> SpringLinks:
    """Admit one-to-one attachments between independent, non-eroding solids."""
    if model.ties or secondary is None:
        raise ValueError("Spring exclusions require two surfaces without ties")
    left, right = main.node_indices, secondary.node_indices
    for surface, other in ((main, right), (secondary, left)):
        for index in np.unique(surface.parent_block):
            block = blocks[index]
            if block.elem_type not in ("hex8", "tet4") or block.failure_type is not None:
                raise ValueError("Spring exclusions require non-eroding solid surfaces")
            # The candidate CSR can replace the static one only if no secondary
            # node belongs to an opposing parent, even on its unselected side.
            parents = surface.parent_local[surface.parent_block == index]
            if np.isin(block.conn[parents], other).any():
                raise ValueError("Spring exclusions require disjoint solid parents")

    explicit = [mesh.elem_ids for mesh in model.element_meshes
                if mesh.elem_type == "spring" and mesh.elem_ids is not None]
    if not explicit or not np.isin(ids, np.concatenate(explicit)).all():
        raise ValueError("Spring exclusions require explicit spring element IDs")
    # Linear TYPE4 properties share one homogeneous element block and hence
    # one device activity vector. Never encode global element IDs as offsets.
    for index, block in enumerate(blocks):
        if block.elem_type != "spring" or block.formulation != 4:
            continue
        local = np.flatnonzero(np.isin(block.elem_ids, ids)).astype(np.int32)
        if len(local) != len(ids):
            continue
        for pid in np.unique(block.prop_ids[local]):
            if not block.properties[pid].is_linear_tensile_attachment:
                raise ValueError("Spring exclusions require linear undamped Ileng=0 TYPE4 with tensile rupture only")
        endpoints = block.conn[local]
        if len(np.unique(endpoints)) != endpoints.size:
            raise ValueError("Spring exclusions require distinct endpoints")
        for side in (left, right):
            if np.any(np.isin(endpoints, side).sum(axis=1) != 1):
                raise ValueError("Each spring must connect the two selected surfaces")
        a, b = endpoints.T
        lengths = np.linalg.norm(coordinates[a] - coordinates[b], axis=1)
        if not np.all(np.isfinite(lengths) & (lengths > 0)):
            raise ValueError("Spring exclusions require finite positive initial length")
        return SpringLinks(index, local, endpoints)
    raise ValueError("Spring exclusions require linear TYPE4 elements in one block")
