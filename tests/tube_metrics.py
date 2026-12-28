# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare axial crush curves without fitting a time or displacement shift."""

import numpy as np
from scipy.spatial import cKDTree
import warp as wp

from examples.m10_tube import THICKNESS
from miniexp.precision import get_precision
from test_m9_projection import _probe


def synchronized_impulse(time: np.ndarray, staggered: np.ndarray) -> np.ndarray:
    """Compare on the momentum clock of OpenCourant engine/source/output/ecrit.F:190-225.

    Interpolate between adjacent half-steps at t_i. Preserve the pre-impact
    origin and the final measured impulse, with no terminal extrapolation.
    """
    dt = np.diff(time)
    impulse = staggered.copy()
    impulse[1:-1] += np.diff(staggered[1:]) * (dt[:-1] / (dt[:-1] + dt[1:]))
    return impulse


def compare_force(case: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> float:
    """Exact relative L2 of bin-average wall forces on the common stroke."""
    x, y = case["stroke"], ref["stroke"]
    assert np.all(np.diff(x) > 0.) and np.all(np.diff(y) > 0.)
    assert len(x) == len(case["force"]) + 1 and len(y) == len(ref["force"]) + 1
    grid = np.union1d(x, y)
    grid = grid[(grid >= max(x[0], y[0])) & (grid <= min(x[-1], y[-1]))]
    widths = np.diff(grid)
    assert len(widths) > 0
    f = case["force"][np.searchsorted(x, grid[:-1], side="right") - 1]
    g = ref["force"][np.searchsorted(y, grid[:-1], side="right") - 1]
    return float(np.sqrt((widths @ (f - g)**2) / (widths @ g**2)))


def _certify_separation(relative: np.ndarray) -> None:
    """Prove separation throughout each linear drift, independently of projection.

    The relative trajectory of a bilinear subpatch is a convex combination of
    its four corners at both endpoints. A coordinate interval excluding zero
    therefore rules out crossing. Subdivide only ambiguous parameter regions.
    """
    for _ in range(8):
        low = relative.min(axis=(1, 2))
        high = relative.max(axis=(1, 2))
        unresolved = ((low <= 0.) & (high >= 0.)).all(axis=1)
        if not unresolved.any():
            return
        cells = relative[unresolved]
        mid = (cells + np.roll(cells, -1, axis=2)) / 2
        center = np.broadcast_to(cells.mean(axis=2, keepdims=True), cells.shape)
        children = np.stack((cells, mid, center, np.roll(mid, 1, axis=2)), axis=3)
        relative = children.transpose(0, 2, 1, 3, 4).reshape(-1, 2, 4, 3)
    raise AssertionError("Nonincident swept node–quad pair could not be separated")


def _geometry(frames: list[np.ndarray], conn: np.ndarray) -> np.ndarray:
    """Independent swept broad phase. Use the M9 geometric probe only for p/g."""
    x = np.asarray(frames)
    distances = np.full(len(x), THICKNESS)
    low, high = x.min(axis=0), x.max(axis=0)
    qlow, qhigh = low[conn].min(axis=1), high[conn].max(axis=1)
    # Each KD radius covers the swept quad box, the largest node excursion
    # about its box center and the full positive gap, over the entire batch.
    radius = (np.linalg.norm(qhigh - qlow, axis=1) + np.linalg.norm(high - low, axis=1).max()) / 2
    tree = cKDTree((low + high) / 2)
    groups = tree.query_ball_point((qlow + qhigh) / 2, radius + THICKNESS)
    ids = np.repeat(np.arange(len(conn)), [len(group) for group in groups])
    nodes = np.concatenate(groups).astype(np.int64)
    live = (conn[ids] != nodes[:, None]).all(axis=1)
    bound = np.maximum(np.maximum(low[nodes] - qhigh[ids], qlow[ids] - high[nodes]), 0.)
    live &= np.linalg.norm(bound, axis=1) <= THICKNESS
    if not live.any():
        return np.zeros(len(x))
    point = x[:, nodes[live]]
    face = x[:, conn[ids[live]]]
    rel = face - point[:, :, None]
    # Discard all pairs certified clear for this whole batch before checking
    # the remaining swept pairs one interval at a time.
    maybe = ((rel.min(axis=(0, 2)) <= 0.) & (rel.max(axis=(0, 2)) >= 0.)).all(axis=1)
    if maybe.any():
        intervals = np.stack((rel[:-1, maybe], rel[1:, maybe]), axis=2)
        _certify_separation(intervals.reshape(-1, 2, 4, 3))
    box = np.maximum(np.maximum(rel.min(axis=2), -rel.max(axis=2)), 0.)
    step, pair = np.where(np.linalg.norm(box, axis=2) <= THICKNESS)
    if len(step):
        coords = np.concatenate((point[step, pair, None], face[step, pair]), axis=1)
        outputs = [wp.empty(len(step), dtype=d, device="cpu") for d in (wp.vec3d, wp.vec3d, wp.vec4d)]
        wp.launch(_probe(get_precision("float64")), dim=len(step), device="cpu", inputs=[
            wp.array(coords, dtype=wp.vec3d, device="cpu"),
            wp.full(len(step), 4, dtype=wp.int32, device="cpu"),
        ], outputs=outputs)
        assert np.all(np.linalg.norm(outputs[1].numpy(), axis=1) > 0.)
        np.minimum.at(distances, step, np.linalg.norm(outputs[0].numpy(), axis=1))
    return 1. - distances / THICKNESS
