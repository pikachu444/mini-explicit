# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CGS-1-derived load transfer across deformable solid skins.

Reactions include both directions of OpenCourant engine/source/interfaces/
int24/i24for3.F and int25/i25ass3.F. Sample each accepted endpoint using
the batched Step 4b clock, with no frame writer or per-step host copies.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pytest
import warp as wp

from examples.m105a_patch import CELLS, DEPTH, LAYERS, PRESSURE, RAMP, WIDTH, contact_patch
from miniexp import SolverConfig, STATUS_OK
from m10_replay import ReplaySolver


@dataclass(frozen=True)
class PatchResult:
    pressure: np.ndarray
    reaction: float
    reaction_error: float
    pressure_error: float
    cv: float
    tangential_ratio: float
    penetration_ratio: float
    kinetic_ratio: float
    balance_error: float


def _areas(kind: str) -> np.ndarray:
    """Reference tributary areas on the lower skin, including its free edges."""
    area = np.zeros((CELLS + 1, CELLS + 1))
    # The SW-NE diagonal places those two corners in both triangular faces.
    weights = (2, 1, 2, 1) if kind == "tet4" else (1, 1, 1, 1)
    for (j, i), w in zip(((0, 0), (0, 1), (1, 1), (1, 0)), weights, strict=True):
        area[j:j+CELLS, i:i+CELLS] += w * (WIDTH / CELLS)**2 / sum(weights)
    return area


def measure_patch(
    kind: str, ratio: int, formulation: str, swap: bool = False,
    device: str = "cpu", precision: str = "float64", *, cap_kind: str | None = None,
) -> PatchResult:
    """Report physical base reactions independently of the main/secondary labels."""
    m = contact_patch(kind, ratio, formulation, swap, cap_kind=cap_kind)
    assert -sum(load.fz * len(load.node_indices) for load in m.loads) == pytest.approx(PRESSURE * WIDTH**2)
    solver = ReplaySolver(m, SolverConfig(
        device=device, precision=precision, energy_log_every=1, allow_cpu_fallback=False,
    ))
    # The two initially touching faces are contiguous in model numbering.
    lower = (CELLS + 1)**2
    upper = (CELLS * ratio + 1)**2
    base = slice(LAYERS * lower, (LAYERS + 1) * lower)
    interface = slice(base.start, base.stop + upper)
    assert np.all(m.nodes[interface, 2] == 0.)
    z_overlap = []
    forces = []

    def observe(time: float, points: np.ndarray, contact: np.ndarray, stiffness: np.ndarray) -> None:
        # A conservative geometric bound over all projected points, independent
        # of the search, shape weights, force magnitude and contact activity.
        z_overlap.append(float(points[:lower, 2].max()) - float(points[lower:, 2].min()))
        forces.append(contact)
        # Lateral guides keep opposite nodes aligned throughout the run. A
        # closed vertex needs a reaction even if every adjacent face tilts.
        base_z = points[:lower, 2].reshape(CELLS + 1, CELLS + 1)
        cap_z = points[lower:, 2].reshape(CELLS * ratio + 1, CELLS * ratio + 1)
        k = stiffness.reshape(cap_z.shape)
        assert np.all(k[::ratio, ::ratio][base_z > cap_z[::ratio, ::ratio]] > 0.)
        if ratio == 2 and kind == "hex8":
            # A fine node lies above every fan centroid. A warped quad can
            # have its nearest point on an interior spoke instead of a face.
            center = .25 * (base_z[:-1, :-1] + base_z[:-1, 1:] + base_z[1:, :-1] + base_z[1:, 1:])
            assert np.all(k[1::2, 1::2][center > cap_z[1::2, 1::2]] > 0.)

    run = solver.replay(
        observe, points=solver.x[interface], contact=solver.contact_normal_force[base],
        stiffness=solver.nodal_k_contact[base.stop:interface.stop],
    )
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    records = run.energy_history.records
    clock = np.array([r.time for r in records])
    assert len(clock) == len(forces) == run.cycles + 1
    assert np.all(np.diff(clock) > 0.) and np.isfinite(forces).all() and np.isfinite(z_overlap).all()
    # Time-average the full hold interval. Clip its first partial interval
    # analytically to avoid a step-size-dependent bias at the end of the ramp.
    dt = np.diff(clock)
    length = np.maximum(0., clock[1:] - np.maximum(clock[:-1], RAMP))
    left = .5 * length**2 / dt
    weights = (np.r_[left, 0.] + np.r_[0., length - left]) / (clock[-1] - RAMP)
    force = np.asarray(forces)
    reaction_z = -force[:, :, 2]
    pressure = (weights @ reaction_z).reshape(CELLS + 1, CELLS + 1) / _areas(kind)
    center = pressure[3:6, 3:6]
    reaction = float(weights @ reaction_z.sum(axis=1))
    # Opposite radial tractions cancel in the vector sum on a symmetric patch.
    tangential = np.linalg.norm(force[:, :, :2], axis=2).sum(axis=1)
    # KE trails IE by half a step. Exclude the singular zero-load startup
    # and evaluate the maximum from 20% of the prescribed load through hold.
    loaded = np.interp(clock, m.curves[1].x, m.curves[1].y) >= .2
    ke = np.array([r.kinetic_energy for r in records])[loaded]
    ie = np.array([r.internal_energy for r in records])[loaded]
    # W_ext uses dt * v_new. Normalize the O(dt) residual by peak work
    # because the initially stationary, stress-free blocks have zero E0.
    work = max(r.external_work for r in records)
    assert records[0].total_energy == 0. and work > 0.
    balance = max(abs(r.total_energy - r.contact_normal_work - r.contact_friction_work) for r in records)
    assert reaction > 0. and center.mean() > 0. and np.all(ie > 0.)
    result = PatchResult(
        pressure, reaction, abs(reaction / (PRESSURE * WIDTH**2) - 1.),
        abs(center.mean() / PRESSURE - 1.), center.std() / center.mean(),
        float(weights @ tangential) / reaction, max(z_overlap) / (DEPTH / (LAYERS * ratio)), np.max(ke / ie),
        balance / work,
    )
    print(f"{kind}/{cap_kind or kind} {ratio}:1 {formulation} {swap=} {device} {precision} {run.cycles} cycles, "
          f"R={reaction:.7g} N ({result.reaction_error:.5%}), center={center.mean():.7g} Pa "
          f"({result.pressure_error:.5%}), CV={result.cv:.5%}, T/N={result.tangential_ratio:.5g}, "
          f"p/h<={result.penetration_ratio:.6g}, KE/IE={result.kinetic_ratio:.5%}, "
          f"balance={result.balance_error:.5%}")
    return result


SampleKey = tuple[str, str, int, str, bool, str, str]


@pytest.fixture(scope="module")
def samples() -> dict[SampleKey, PatchResult]:
    """Pair completed runs without charging any CPU reruns to a CUDA test."""
    return {}


# Keep both directions together so each CUDA sample checks CPU parity and
# surface exchange. The refined cap exercises nonmatching, mixed skins.
_CUDA_PATCHES = {
    ("float64", "type24", 1, "hex8", "hex8"),
    ("float32", "type25", 2, "hex8", "tet4"),
}
_SOLIDS = ("hex8", "tet4")


@pytest.mark.slow
@pytest.mark.parametrize("swap", [False, True], ids=["direct", "swapped"])
@pytest.mark.parametrize("device,precision,formulation,ratio,cap_kind,kind", [
    pytest.param(device, *case, marks=() if device == "cpu" or case in _CUDA_PATCHES else pytest.mark.nightly)
    for device in (("cpu", "cuda:0") if wp.is_cuda_available() else ("cpu",))
    for case in product(("float64", "float32"), ("type24", "type25"), (1, 2), _SOLIDS, _SOLIDS)
], indirect=["device"])
def test_cgs1_patch(
    kind: str, cap_kind: str, ratio: int, formulation: str, device: str, precision: str,
    swap: bool, samples: dict[SampleKey, PatchResult],
) -> None:
    case = measure_patch(kind, ratio, formulation, swap, device, precision, cap_kind=cap_kind)
    assert case.reaction_error <= .01
    assert case.pressure_error <= .02
    assert case.cv <= .05
    assert case.tangential_ratio <= .001
    assert 0. < case.penetration_ratio <= .02
    assert case.kinetic_ratio <= .05
    assert case.balance_error <= .01
    key = kind, cap_kind, ratio, formulation, swap, device, precision
    for other, reference in samples.items():
        if other[:-2] != key[:-2] or (other[-2] != device and other[-1] != precision):
            continue
        tol = .002 if other[-1] == precision else .01
        assert case.reaction == pytest.approx(reference.reaction, rel=tol)
        assert np.linalg.norm(case.pressure - reference.pressure) <= tol * np.linalg.norm(reference.pressure)
    samples[key] = case
    reverse = samples.get((kind, cap_kind, ratio, formulation, not swap, device, precision))
    if reverse is not None:
        difference = abs(case.reaction - reverse.reaction) / (WIDTH**2 * PRESSURE)
        print(f"Surface swap reaction difference {difference:.6%}")
        assert difference <= .01
