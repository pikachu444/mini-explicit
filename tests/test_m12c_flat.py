# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Static M12b slab patches with independent probes at quadrature points.

OpenCourant starter/source/interfaces/inter3d1/i7sti3.F:442 and
engine/source/interfaces/int07/i7for3.F:934-980 give the automatic spring
and its potential. Splitting the interface lets each facet contribute once.
"""

from __future__ import annotations

import numpy as np
import pytest

from miniexp import Solver, SolverConfig, STATUS_OK
from miniexp.model import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, PenaltyContact, SolidProperty,
)

_GAP = .001
_Z = .00087  # node 11 at maximum prescribed stroke
_A, _B, _H = .010, .012, .010
_K = .5 * (70.e9 / (3 * (1 - 2 * .33))) * _A * _B / _H
_F = _K * _GAP * (_GAP / _Z - 1.)
_W = _K * _GAP**2 * (_Z / _GAP - 1. - np.log(_Z / _GAP))
_QUADS = np.array([[i, i + 1, i + 4, i + 3] for i in (0, 1, 3, 4)])
_XY = np.array([(x, y) for y in (-_B, 0., _B) for x in (-_A, 0., _A)])


def _samples(xy: np.ndarray, separate: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Split the vertical integral at first touch of each finite rectangle."""
    corners = _XY[_QUADS]
    offsets = xy - np.clip(xy, corners.min(axis=1), corners.max(axis=1))
    if not separate:
        offsets = offsets[[np.argmin(np.linalg.norm(offsets, axis=1))]]
    radius2 = np.sum(offsets**2, axis=1)
    cuts = np.unique(np.r_[_Z, np.sqrt(np.maximum(_Z**2, _GAP**2 - radius2))])
    # A 1 um offset adds a sub-nanometre onset interval. Merge its quadrature
    # with the adjacent interval to avoid unresolved near-touch FP32 samples.
    cuts = cuts[np.r_[np.diff(cuts) > 2.e-9, True]]
    gauss, weights = np.polynomial.legendre.leggauss(6)
    half = np.diff(cuts)[:, None] / 2
    z = np.r_[_Z, (cuts[:-1, None] + half * (1 + gauss)).ravel()]
    points = np.column_stack((np.broadcast_to(xy, (len(z), 2)), z))
    delta = points[:, None, :] - np.column_stack((xy - offsets, np.zeros(len(offsets))))
    distance = np.linalg.norm(delta, axis=2)
    force = _K * _GAP * np.maximum(0., _GAP / distance - 1.)
    expected = np.sum((force / distance)[:, :, None] * delta, axis=1)
    ratio = np.minimum(distance[0] / _GAP, 1.)
    work = _K * _GAP**2 * np.sum(ratio - 1 - np.log(ratio))
    return points, (half * weights).ravel(), expected, work


def _solve(points: np.ndarray, separate: bool, device: str, precision: str,
           shift: float = 0.) -> np.ndarray:
    """Keep reactions independent by giving each probe a fixed 2x2 patch."""
    model = Model("M12c fixed patches")
    model.add_material(ElasticMaterial(1, "aluminium", 2700., E=70.e9, nu=.33))
    model.add_property(SolidProperty(1, isolid=24))
    model.add_part(Part(1, "slab", 1, 1))
    xyz = np.column_stack((np.tile(_XY, (2, 1)), np.repeat([-_H, 0.], 9)))
    xyz[xyz[:, 0] == 0., 0] += shift
    local = np.concatenate((np.broadcast_to(xyz, (len(points), 18, 3)), points[:, None]), axis=1)
    index = np.arange(len(points))
    origins = .032 * np.column_stack((index % 16 - 8, index // 16 - 8, np.zeros_like(index)))
    nodes = model.add_nodes((local + origins[:, None]).reshape(-1, 3)).reshape(-1, 19)
    bottom = nodes[:, _QUADS]
    model.add_elements("hex8", 1, np.concatenate((bottom, bottom + 9), axis=2).reshape(-1, 8))
    model.add_point_mass(nodes[:, -1], 1.)
    model.add_bc(nodes.ravel(), fix_x=True, fix_y=True, fix_z=True)
    for facets in np.split(bottom + 9, 4 if separate else 1, axis=1):
        model.add_contact(PenaltyContact(
            surface=ContactSurfaceSpec(segments=facets.reshape(-1, 4).tolist()),
            slave_nodes=nodes[:, -1], gap_min=_GAP,
        ))
    model.output = OutputRequest(t_end=1.e-10)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end and result.cycles == 1
    forces = solver.f.numpy().astype(float).reshape(local.shape)
    tol = .002 if precision == "float32" else 1.e-8
    np.testing.assert_allclose(forces.sum(axis=1), 0., atol=tol * _F)
    moments = np.cross(local, forces).sum(axis=1)
    np.testing.assert_allclose(moments, 0., atol=tol * _F * _B)
    return forces


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("separate", [False, True], ids=["owner", "sum"])
def test_slab_patch(device: str, precision: str, separate: bool) -> None:
    tol = .002 if precision == "float32" else 1.e-8
    shifts = (-1.e-4, -1.e-6, 0., 1.e-6, 1.e-4)
    locations = [(_A / 2, _B / 2), *((s, _B / 2) for s in shifts),
                 *((s, s) for s in shifts), *((s, -s) for s in shifts),
                 *((_A + s, _B / 2) for s in shifts), (_A + .0001, _B + .0001)]
    samples = [_samples(np.array(xy), separate) for xy in locations]
    points = np.concatenate([s[0] for s in samples])
    observed = _solve(points, separate, device, precision)[:, -1]
    start = 0
    for (x, y), (probe, weights, expected, work) in zip(locations, samples, strict=True):
        f = observed[start:start + len(probe)]
        start += len(probe)
        np.testing.assert_allclose(f, expected, rtol=0., atol=tol * _F)
        integral = weights @ f[1:, 2]
        assert abs(integral - work) <= tol * _W
        if abs(x) <= _A and abs(y) <= _B:
            if separate and x == 0.:
                # Reproducing multiplicity also proves failure of the single-plane criterion.
                count = 4 if y == 0. else 2
                assert abs(f[0, 2] / _F - count) <= tol
                assert abs(integral / _W - count) <= tol
            elif not separate:
                np.testing.assert_allclose(f[0] / _F, [0., 0., 1.], rtol=0., atol=tol)
                assert abs(integral / _W - 1.) <= tol


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("separate", [False, True], ids=["owner", "sum"])
@pytest.mark.parametrize("shift", [0., -.005], ids=["uniform", "unequal"])
def test_work_across_seam(device: str, precision: str, separate: bool, shift: float) -> None:
    """Traverse a closed path on one material, changing only the mesh split.

    Contact work is negative on descent. At fixed depth, a switch between
    unequal springs changes stored energy without any horizontal traction.
    """
    reach = np.sqrt(_GAP**2 - _Z**2)
    width = .0006  # endpoint contacts a single facet even at maximum depth
    path = np.array([(-width, _GAP), (-width, _Z), (-reach, _Z), (0., _Z),
                     (reach, _Z), (width, _Z), (width, _GAP)])
    # The return leg at z=g has identically zero force.
    gauss, weights = np.polynomial.legendre.leggauss(10)
    half = np.diff(path, axis=0) / 2
    xz = (path[:-1, None] + (gauss[:, None] + 1.) * half[:, None]).reshape(-1, 2)
    points = np.column_stack((xz[:, 0] + shift, np.full(len(xz), _B / 2), xz[:, 1]))
    force = _solve(points, separate, device, precision, shift)[:, -1, :][:, [0, 2]]
    work = np.sum(force.reshape(len(half), -1, 2) * half[:, None], axis=2) @ weights
    left = _W * (1 + shift / _A)
    right = _W * (1 - shift / _A)
    tol = .002 if precision == "float32" else 1.e-8
    net = work.sum()
    limit = tol * _W
    verdict = "PASS" if abs(net) <= limit else "BLOCK"
    print(
        f"seam {device} {precision} {'sum' if separate else 'owner'} shift_m={shift:g} "
        f"descent_J={work[0]:.12g} traverse_J={[float(w) for w in work[1:-1]]} "
        f"ascent_J={work[-1]:.12g} return_J=0 net_J={net:.12g} "
        f"limit_J={limit:.12g} conservation={verdict}"
    )
    np.testing.assert_allclose(work[[0, -1]], [-left, right], rtol=0., atol=tol * _W)
    # With summation, the second spring stores energy on approach to the
    # seam and the first releases it on departure. The owner omits both.
    expected = [0., -right, left, 0.] if separate else np.zeros(4)
    np.testing.assert_allclose(work[1:-1], expected, rtol=0., atol=tol * _W)
    assert abs(net - (0. if separate else right - left)) <= limit


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("separate", [False, True], ids=["owner", "sum"])
def test_right_angle(device: str, precision: str, separate: bool) -> None:
    """An inside corner has two physical projections at equal distance."""
    model = Model("right angle")
    model.add_nodes([(0., 0., 0.), (_A, 0., 0.), (_A, _B, 0.), (0., _B, 0.),
                     (0., 0., _A), (0., _B, _A)])
    n = model.add_node(_Z, _B / 2, _Z)
    nodes = np.arange(model.num_nodes)
    model.add_point_mass(nodes, 1.)
    model.add_bc(nodes, fix_x=True, fix_y=True, fix_z=True)
    faces = [(0, 1, 2, 3), (0, 3, 5, 4)]
    for facets in ([[face] for face in faces] if separate else [faces]):
        model.add_contact(PenaltyContact(
            surface=ContactSurfaceSpec(segments=facets), slave_nodes=[n], gap_min=_GAP, stiffness=_K,
        ))
    model.output = OutputRequest(t_end=1.e-10)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    f = solver.f.numpy().astype(float)
    tol = .002 if precision == "float32" else 1.e-8
    np.testing.assert_allclose(f[n] / _F, [1., 0., 1.], rtol=0., atol=tol)
    np.testing.assert_allclose(f.sum(axis=0), 0., atol=tol * _F)
    np.testing.assert_allclose(np.cross(model.nodes, f).sum(axis=0), 0., atol=tol * _F * _B)
