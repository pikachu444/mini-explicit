# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-project identical native snapshots, without changing the trajectory.

OpenCourant engine/source/output/anim/generate/genani.F:1127–1248 and
engine/source/interfaces/int07/{i7dst3.F:129–370,i7for3.F:278–321,970–980}.
Only penetration and elastic storage use the nearest of the four triangles.
Native force direction and distribution do not follow from this scalar probe.
"""

from __future__ import annotations

import csv
from pathlib import Path
from struct import Struct

import numpy as np
from scipy.spatial import cKDTree
import warp as wp

from miniexp.io.rad import load_rad
from miniexp.model.contact import extract_surface
from miniexp.precision import get_precision
from test_m9_projection import _probe


def _snapshots(folder: Path, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match ANIM positions to T01 samples on this no-skew, solid-only deck."""
    history = folder / "xpullT01.csv"
    with history.open(encoding="ascii") as source:
        names = next(csv.reader(source))
        data = np.loadtxt(source, delimiter=",")
    t = data[:, names.index("time")]
    ce = data[:, names.index("CONTACT ENERGY")]
    np.testing.assert_array_equal(ce, data[:, names.index("ELASTIC CONTACT ENERGY")])
    header = Struct(">if243x10i8i")
    frames = sorted(folder.glob("xpullA*"))
    assert len(frames) == 14
    rows, points = [], []
    for index, frame in enumerate(frames):
        raw = frame.read_bytes()
        magic, stamp, *flags = header.unpack_from(raw)
        assert magic == 21548 and flags[-8:] == [len(nodes)] + [0] * 7
        xyz = np.frombuffer(raw, ">f4", nodes.size, header.size).reshape(-1, 3)
        if index == 0:
            # The massless reference node moves to the centre of mass at startup.
            # Neither side of the interface uses it.
            _, order = cKDTree(xyz).query(nodes[:-1])
            assert len(np.unique(order)) == len(nodes) - 1
            np.testing.assert_array_equal(xyz[order], nodes[:-1].astype(np.float32))
        row = np.argmin(abs(t - stamp))
        assert abs(t[row] - stamp) <= 6.e-11  # T01 converter prints seven significant digits.
        rows.append(row)
        points.append(xyz[order].astype(np.float64))
    assert np.all(np.diff(rows) > 0)
    return t[rows], ce[rows], np.stack(points)


def _distances(points: np.ndarray, faces: np.ndarray, arity: int) -> tuple[np.ndarray, np.ndarray]:
    """Batch all point/face combinations through the solver's double projection."""
    shape = (len(points), points.shape[1], faces.shape[1])
    coordinates = np.empty((*shape, 5, 3))
    coordinates[..., 0, :] = points[:, :, None]
    coordinates[..., 1:, :] = faces[:, None]
    count = int(np.prod(shape))
    inputs = [wp.array(coordinates.reshape(-1, 5, 3), dtype=wp.vec3d, device="cpu"),
              wp.array(np.full(count, arity, dtype=np.int32), dtype=wp.int32, device="cpu")]
    outputs = [wp.empty(count, dtype=dtype, device="cpu") for dtype in (wp.vec3d, wp.vec3d, wp.vec4d)]
    wp.launch(_probe(get_precision("float64")), dim=count, inputs=inputs, outputs=outputs, device="cpu")
    delta, normals, weights = [out.numpy() for out in outputs]
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
    return np.linalg.norm(delta, axis=1).reshape(shape), weights.reshape(*shape, 4)


def _storage(distance: np.ndarray, gap: float, stiffness: float) -> tuple[np.ndarray, np.ndarray]:
    # A single globally nearest facet is a counterfactual, not mini's rule.
    # mini removes coincident coplanar boundary feet only.
    penetration = np.maximum(0., 1. - distance / gap)
    energy = stiffness * gap**2 * (-penetration - np.log1p(-penetration))
    return energy.sum(axis=(1, 2)), energy.max(axis=2).sum(axis=1)


def compare_storage(folder: Path) -> None:
    model = load_rad(folder / "xpull_0000.rad", folder / "xpull_0001.rad")
    contact, = model.contacts
    surface = extract_surface(model, contact.surface, contact=contact)
    gap, stiffness = contact.gap_min, surface.stiffness[0]
    np.testing.assert_allclose(surface.stiffness, stiffness, rtol=1.e-12)
    t, ce, xyz = _snapshots(folder, model.nodes)
    points, quads = xyz[:, contact.slave_nodes], xyz[:, surface.conn]
    bilinear, w = _distances(points, quads, 4)
    centres = np.broadcast_to(quads.mean(axis=2, keepdims=True), quads.shape)
    triangles = np.stack((centres, quads, np.roll(quads, -1, axis=2), centres), axis=3)
    tri, _ = _distances(points, triangles.reshape(len(t), -1, 4, 3), 3)
    fan = tri.reshape(*bilinear.shape, 4).min(axis=-1)
    fan_all, fan_one = _storage(fan, gap, stiffness)
    quad_all, quad_one = _storage(bilinear, gap, stiffness)
    active = fan < gap
    n_points = active.any(axis=2).sum(axis=1)
    n_pairs = active.sum(axis=(1, 2))
    print("time_us points pairs CE_J fan_all fan_nearest bilinear_all bilinear_nearest")
    print(np.column_stack((t * 1.e6, n_points, n_pairs, ce, fan_all, fan_one, quad_all, quad_one)))
    print("peak |fan-CE|, |bilinear-fan|, |fan-nearest| J",
          np.max(abs(fan_all-ce)), np.max(abs(quad_all-fan_all)), np.max(abs(fan_all-fan_one)))
    # Dynamic output is float32 ANIM and 7-digit CSV. Use the declared
    # single-precision scale on peak storage, never a small unloading value.
    assert np.max(ce) > 0. and np.any(n_pairs > n_points)
    np.testing.assert_allclose(fan_all, ce, rtol=0., atol=.002 * np.max(ce))
    np.testing.assert_array_equal(bilinear < gap, active)
    # During first touch the slab is still flat to ANIM precision. Subsequent
    # warped facets can have multiple distinct interior feet for one slave.
    # In that case mini's coplanar boundary filter cannot reduce the count.
    interior = (active & np.all(w > 0., axis=-1)).sum(axis=(1, 2))
    print("bilinear interior pair counts", interior)
    peak = int(np.argmax(ce))
    assert n_pairs[peak] > n_points[peak] and interior[peak] == n_pairs[peak]
    assert fan_one[peak] < fan_all[peak] and quad_one[peak] < quad_all[peak]
