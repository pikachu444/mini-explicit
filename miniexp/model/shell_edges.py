# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Selected shell perimeter incidence for evolving free boundaries.

OpenCourant starter/source/interfaces/inter3d1/i25neigh.F:199-243,805-818,913-921.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from miniexp.model.contact import ContactDirection, ExtractedSurface


@dataclass(frozen=True)
class ShellEdgeTopology:
    """Dense endpoint keys, local sides and their inverse incidence by facet."""

    conn: np.ndarray
    face_edges: np.ndarray
    parent_indptr: np.ndarray
    parent_indices: np.ndarray


def unified_shells(directions: tuple[ContactDirection, ...]) -> bool:
    """Only shell-to-shell opposition can compete with a free-edge pair."""
    return all(np.any(d.main.half_thickness) for d in directions)


def combine_shells(forward: ContactDirection) -> ExtractedSurface:
    """Use one facet numbering for both searches and element deletion."""
    main, other = forward.main, forward.secondary
    if forward.spec.self_contact:
        return main
    if other is None:
        raise ValueError("Shell edge contact requires two surfaces or self-contact")
    if len(main.conn) + len(other.conn) > np.iinfo(np.int32).max:
        raise ValueError("Shell contact facet index exceeds int32 range")
    return replace(
        main,
        conn=np.concatenate((main.conn, other.conn)),
        parent_block=np.concatenate((main.parent_block, other.parent_block)),
        parent_local=np.concatenate((main.parent_local, other.parent_local)),
        area=np.concatenate((main.area, other.area)),
        half_thickness=np.concatenate((main.half_thickness, other.half_thickness)),
        stiffness=np.concatenate((main.stiffness, other.stiffness)),
        gap=np.concatenate((main.gap, other.gap)),
        depth=(np.concatenate((main.depth, other.depth))
               if main.depth is not None and other.depth is not None else None),
    )


def shell_edges(data: ExtractedSurface) -> ShellEdgeTopology:
    """Retain interior seams because rupture can expose either incident shell.

    The parent IDs are local to this selected skin. Solid facets have zero
    half-thickness and contribute no perimeter, even in a mixed model.
    """
    conn = data.conn
    if len(conn) > np.iinfo(np.int32).max:
        raise ValueError("Shell contact facet index exceeds int32 range")
    face, corner = np.nonzero((conn >= 0) & (data.half_thickness[:, None] > 0))
    nxt = (corner + 1) % np.where(conn[face, 3] < 0, 3, 4)
    pairs = np.sort(np.column_stack((conn[face, corner], conn[face, nxt])), axis=1)
    edges, inverse, count = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    if np.any(count > 2):
        raise ValueError("Non-manifold shell edge with more than two parents")
    if len(edges) > np.iinfo(np.int32).max:
        raise ValueError("Shell contact edge index exceeds int32 range")
    inverse = inverse.ravel()
    face_edges = np.full(conn.shape, -1, dtype=np.int32)
    face_edges[face, corner] = inverse
    offsets = np.empty(len(edges) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(count, out=offsets[1:])
    parents = face[np.argsort(inverse, kind="stable")].astype(np.int32)
    return ShellEdgeTopology(edges.astype(np.int32, copy=False), face_edges, offsets, parents)
