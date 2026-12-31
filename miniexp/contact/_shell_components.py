# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Initial welded sheets and evolving free edges for TYPE25.

Quadrature uses transitive node incidence at initialization. Only boundary
ownership follows deletion per OpenCourant engine/source/interfaces/int25/
i25edge_switch.F:75-180 and engine/source/interfaces/intsort/i25main_free.F:75-95.
"""

from typing import Any

import warp as wp

from miniexp.contact.surface import ContactFacets

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.kernel(enable_backward=False)
def _reset(labels: wp.array(dtype=int), sizes: wp.array(dtype=int)):
    i = wp.tid()
    labels[i] = i
    sizes[i] = 0


@wp.func
def _root(labels: wp.array(dtype=int), face: int):
    # Other node stars may be joining these trees concurrently. Shorten a
    # path only if the observed link is still current. Links only decrease.
    i = face
    parent = wp.atomic_add(labels, i, 0)
    while parent != i:
        ancestor = wp.atomic_add(labels, parent, 0)
        wp.atomic_cas(labels, i, parent, ancestor)
        i = parent
        parent = ancestor
    return i


@wp.kernel(enable_backward=False)
def _weld(
    offsets: wp.array(dtype=wp.int64), faces: wp.array(dtype=int),
    split: int, labels: wp.array(dtype=int),
):
    node = wp.tid()
    cursor = offsets[node]
    first = int(-1)
    while cursor < offsets[node + 1]:
        face = faces[cursor]
        cursor += wp.int64(1)
        # Each shell incidence row is sorted by facet, main before secondary.
        # With split == 0 all facets belong to the same self-contact search.
        if first < 0 or (first < split and face >= split):
            first = face
            continue
        a = _root(labels, first)
        b = _root(labels, face)
        while a != b:
            hi = wp.max(a, b)
            lo = wp.min(a, b)
            if wp.atomic_cas(labels, hi, hi, lo) == hi:
                break
            # Another union claimed hi. Retry at the new roots so that
            # neither of the two already assembled subtrees is detached.
            a = _root(labels, hi)
            b = _root(labels, lo)


@wp.kernel(enable_backward=False)
def _count(labels: wp.array(dtype=int), sizes: wp.array(dtype=int)):
    face = wp.tid()
    root = _root(labels, face)
    wp.atomic_min(labels, face, root)
    wp.atomic_add(sizes, root, 1)


def initialize_components(surf: ContactFacets, split: int) -> tuple[wp.array, wp.array]:
    """Keep the original integration weights even when an unloaded bridge fails."""
    labels = wp.empty(surf.count, dtype=wp.int32, device=surf.device)
    sizes = wp.empty_like(labels)
    offsets = surf.excluded_csr_indptr
    wp.launch(_reset, dim=surf.count, device=surf.device, inputs=[labels, sizes])
    wp.launch(_weld, dim=len(offsets) - 1, device=surf.device, inputs=[
        offsets, surf.excluded_csr_indices, split, labels,
    ])
    wp.launch(_count, dim=surf.count, device=surf.device, inputs=[labels, sizes])
    return labels, sizes


@wp.kernel(enable_backward=False)
def _refresh_boundary(
    offsets: wp.array(dtype=wp.int64), parents: wp.array(dtype=int),
    live: wp.array(dtype=int), half: wp.array(dtype=Any), stiffness: wp.array(dtype=Any),
    active: wp.array(dtype=int), free: wp.array(dtype=int),
    edge_gap: wp.array(dtype=Any), edge_stiffness: wp.array(dtype=Any),
):
    e = wp.tid()
    count = int(0)
    owner = int(0)
    j = offsets[e]
    while j < offsets[e + 1]:
        face = parents[j]
        if live[face] != 0:
            count += 1
            owner = face
        j += wp.int64(1)
    active[e] = int(count > 0)
    free[e] = int(count == 1)
    # A two-parent seam has no unique edge material until one parent fails.
    edge_gap[e] = half[owner] if count == 1 else type(half[owner])(0.0)
    edge_stiffness[e] = stiffness[owner] if count == 1 else type(stiffness[owner])(0.0)
