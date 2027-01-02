# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M12c diagnostic counterpart to per-pair OpenCourant engine/source/interfaces/int07/i7for3.F.

Partition one frictionless interface into node-disjoint facet sets so every
eligible pair survives the within-interface coplanar ownership filter.
Projection, penalty, damping, integration and output remain mini-explicit's.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from miniexp.model import Model
from miniexp.model.contact import extract_surface
import test_m12b_indent as indent


def sum_facets(model: Model) -> None:
    """Retain the original explicit quads and their physical coefficients."""
    contact, = model.contacts
    assert contact.gap_min > 0. and not contact.friction_coeff and not contact.vis_t
    assert not contact.self_contact and not contact.symmetric
    original = extract_surface(model, contact.surface, contact=contact)
    assert np.all(original.conn >= 0)
    sets: list[list[int]] = []
    used: list[set[int]] = []
    for i, row in enumerate(original.conn):
        for group, nodes in zip(sets, used, strict=True):
            if nodes.isdisjoint(row):
                nodes.update(row)
                group.append(i)
                break
        else:
            sets.append([i])
            used.append(set(row))

    # Validate the partition independently of the greedy grouping above.
    # Every original facet must occur exactly once, and no interface may
    # retain two facets sharing a node (and thus a possible boundary foot).
    np.testing.assert_array_equal(np.sort(np.concatenate(sets)), np.arange(len(original.conn)))
    split = []
    for group in sets:
        segments = original.conn[group]
        assert np.unique(segments).size == segments.size
        surface = replace(contact.surface, segments=segments)
        spec = replace(contact, surface=surface, interface_id=None)
        actual = extract_surface(model, surface, contact=spec)
        for name in ("conn", "parent_block", "parent_local", "gap", "stiffness"):
            np.testing.assert_array_equal(getattr(actual, name), getattr(original, name)[group])
        split.append(spec)
    model.contacts[:] = split


def summed_trace(folder: Path, cfl: float, device: str, precision: str) -> indent.Trace:
    """Run the M12b instrumentation uncached, preserving the baseline cache."""
    load = indent.load_rad

    def read(starter: Path, engine: Path) -> Model:
        model = load(starter, engine)
        sum_facets(model)
        return model

    with patch.object(indent, "load_rad", read):
        return indent._mini.__wrapped__(folder, cfl, device, precision)
