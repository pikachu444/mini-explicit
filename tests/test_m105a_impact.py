# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tier 2-C. Symmetric impact, compression, sliding, and a connected fold.

Signed contact follows OpenCourant engine/source/interfaces/int24/i24dst3.F
and engine/source/interfaces/int25/i25dst3_3.F. The crossing check uses the
mesh and drift endpoints independently of the contact candidate list.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
import pytest
import warp as wp

from examples.m105a_contact import Impact, folded_strip, two_blocks
from examples.m9_contact import grid
from m10_replay import ReplaySolver
from miniexp import (
    STATUS_OK, ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, PenaltyContact,
    ShellProperty, SolidProperty, Solver, SolverConfig,
)


@dataclass
class ImpactTrace:
    time: np.ndarray
    reaction: np.ndarray
    penetration: np.ndarray
    balance: np.ndarray
    velocity: np.ndarray
    metrics: dict[str, float]
    stations: np.ndarray | None


@pytest.mark.parametrize("formulation", ["type24", "type25"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_separating_dashpot_is_unilateral(device: str, precision: str, formulation: str) -> None:
    """A separating pair still stores penalty energy, but cannot pull or drag."""
    model = Model()
    model.add_property(ShellProperty(1, thickness=.125, n_ipts=2))
    for pid, z in ((1, 0.), (2, .125 - 2.**-14)):
        model.add_material(ElasticMaterial(pid, "plate", 8. * pid, E=128. if pid == 1 else 384., nu=.25))
        model.add_part(Part(pid, "plate", pid, 1))
        xyz, cells = grid([-1., 1.], [-1., 1.], [z])
        nodes = model.add_nodes(xyz)
        model.add_elements("shell4", pid, nodes[cells])
    model.add_inivel(nodes, vx=1., vz=1.)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1]), secondary_surface=ContactSurfaceSpec(part_ids=[2]),
        symmetric=True, formulation=formulation, penalty_law="linear", stiffness_mode=5,
        vis_n=.05, friction_coeff=.25,
    ))
    model.output = OutputRequest(t_end=1.)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    solver._launch_contacts(0, 0., 0., 0.)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    # Each traversal owns k=6 N/m and m_red=2/3 kg. The separating
    # dashpot exceeds kp in both directions (i24for3.F:715-742, i25for3.F:410-433).
    assert .05 * np.sqrt(2. * 6. * (2. / 3.)) > 6. * 2.**-14
    assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(24. * 2.**-28)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    np.testing.assert_array_equal(solver.contact_friction_force.numpy(), 0.)


@pytest.mark.slow
@pytest.mark.parametrize("formulation", ["type24", "type25"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_ilev3_guided_rebound(device: str, precision: str, formulation: str) -> None:
    """Aligned sidewalls must never mask the loaded face of a complete skin."""
    model = Model()
    model.add_property(SolidProperty(1))
    model.add_material(ElasticMaterial(1, "elastic", 8., E=96., nu=.25))
    for pid, z in ((1, -1.), (2, 1. / 512.)):
        model.add_part(Part(pid, "block", 1, 1))
        xyz, cells = grid([-1., 1.], [-1., 1.], [z, z + 1.])
        nodes = model.add_nodes(xyz)
        model.add_elements("hex8", pid, nodes[cells])
        model.add_bc(nodes, fix_x=True, fix_y=True, fix_z=pid == 1)
    front = nodes[:4]
    model.add_inivel(nodes, vz=-.125)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1]), slave_nodes=front, symmetric=True,
        formulation=formulation, penalty_law="linear", vis_n=0.,
    ))
    model.output = OutputRequest(t_end=8.125, cfl=.5, dt_max=1. / 128.)
    solver = ReplaySolver(model, SolverConfig(
        device=device, precision=precision, energy_log_every=1, allow_cpu_fallback=False,
    ))
    heights = []

    def observe(time: float, x: np.ndarray) -> None:
        heights.append(x[front, 2].min())

    result = solver.replay(observe, x=solver.x)
    assert result.status_code == STATUS_OK and result.reached_t_end
    # The fixed back is at z=-1. Linear drifts attain the minimum at an
    # endpoint. Signed normal work is negative on compression and recovers
    # on release, so measure the positive work done during restitution.
    work = np.array([r.contact_normal_work for r in result.energy_history.records])
    rebound_work = work[-1] - work.min()
    print(f"{min(heights)=:.9g} {heights[-1]=:.9g} {result.v[front, 2].min()=:.9g} {rebound_work=:.9g}")
    assert len(heights) == result.cycles + 1
    assert -1. < min(heights) < 0. < heights[-1]
    assert np.all(result.v[front, 2] > 0.) and work.min() < 0. < rebound_work
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)


def _swept_envelope(case: Impact, z: np.ndarray) -> tuple[np.ndarray, int]:
    """Bound axial overlap and certify that no node traverses the other body.

    Each drift is affine in time. For every potential pair of vertices the
    relative z coordinate reaches its extrema at the two endpoints. All points
    on a moving triangle or quad lie between its vertex extremes, including
    when the projection moves between patches. Thus disjoint z intervals at
    both endpoints certify the entire drift. Solids allow entry into a front
    face, but never through its opposing back. Shell midsurfaces cannot cross.
    """
    lower, upper = case.fronts
    top = z[:, lower].max(axis=1)
    bottom = z[:, upper].min(axis=1)
    if case.gap:
        clearance = bottom - top
    else:
        low_back, high_back = case.backs
        clearance = np.minimum(z[:, high_back].min(axis=1) - top,
                               bottom - z[:, low_back].max(axis=1))
    swept = np.minimum(clearance[1:], clearance[:-1])
    return np.maximum(0., case.gap + top - bottom), int(np.count_nonzero(swept <= 0.))


@pytest.mark.host
@pytest.mark.parametrize("element", ["hex8", "tet4", "shell4", "tri3"])
def test_drift_crossing_without_endpoint_contact(element: str) -> None:
    """A step exchanging two disjoint bodies has no active endpoint pair."""
    case = two_blocks(element)
    z = case.model.nodes[:, 2]
    lower, upper = case.bodies
    jump = np.stack([z, z.copy()])
    jump[1, lower] += .03
    jump[1, upper] -= .03
    assert jump[1, lower].min() > jump[1, upper].max() + case.gap
    assert _swept_envelope(case, jump)[1] == 1


def _relative_field_error(a: np.ndarray, b: np.ndarray) -> float:
    """Worst local vector discrepancy, normalized by peak displacement."""
    peak = max(np.linalg.norm(f, axis=-1).max() for f in (a, b))
    assert peak > 0.
    return np.linalg.norm(a - b, axis=-1).max() / peak


def _front_stations(displacement: np.ndarray, face: np.ndarray, triangle: bool) -> np.ndarray:
    """Interpolate the two skin meshes at the same reference-plane stations.

    Include both free edges and off-node stations. Tet faces follow
    the SW–NE diagonal of the brick subdivision. The quad faces are bilinear.
    """
    cells = int(np.sqrt(len(face))) - 1
    assert (cells + 1)**2 == len(face)
    axis = np.linspace(0., cells, 11)
    a, b = np.meshgrid(axis, axis)
    j = np.minimum(a.astype(int), cells - 1)
    k = np.minimum(b.astype(int), cells - 1)
    u, v = a - j, b - k
    ne = np.minimum(u, v) if triangle else u * v
    weights = np.stack((1. - u - v + ne, u - ne, ne, v - ne), axis=-1)
    sw = k * (cells + 1) + j
    corners = face[sw[..., None] + [0, 1, cells + 2, cells + 1]]
    return np.einsum("ijka,ijk->ija", displacement[corners], weights)


def _mirror_map(case: Impact, fold: bool) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = case.bodies
    if fold:
        # Reflection in z preserves the bend, including its x and y motion.
        sign = np.array([1., 1., -1.])
        xyz = case.model.nodes
        order = np.linalg.norm(xyz[lower, None] * sign - xyz[upper], axis=2).argmin(axis=1)
        upper = upper[order]
    else:
        # Central inversion also reverses the offset and the slip velocity
        # and maps each tetrahedron around the body diagonal onto its mate.
        sign = -np.ones(3)
        upper = upper[::-1]
    np.testing.assert_allclose(case.model.nodes[lower] * sign, case.model.nodes[upper], atol=1.e-16)
    return upper, sign


def simulate_impact(
    element: str = "hex8", formulation: str = "type24", *,
    nonmatching: bool = False, oblique: bool = False, swap: bool = False,
    device: str = "cpu", precision: str = "float64", reflected: bool = False,
) -> ImpactTrace:
    """Replay full drifts in batches, including the final force synchronization."""
    if element == "fold":
        case = folded_strip(formulation)
    else:
        case = two_blocks(element, formulation, nonmatching=nonmatching, oblique=oblique,
                          swap=swap, reflected=reflected)
    solver = ReplaySolver(case.model, SolverConfig(
        device=device, precision=precision, energy_log_every=1, allow_cpu_fallback=False,
    ))
    # Reduce each replay batch on the host. Keeping four vector fields for
    # every cycle of both refined blocks would dominate the memory budget.
    mass = solver.mass.numpy().copy()
    lower, upper = case.bodies
    backs = np.concatenate(case.backs)
    if not nonmatching:
        partner, sign = _mirror_map(case, element == "fold")
    frames, samples = [], []
    x0 = solver.x.numpy().astype(float)
    initial = np.linalg.norm(solver.v.numpy().astype(float), axis=1) @ mass

    def observe(time: float, x: np.ndarray, v: np.ndarray,
                normal: np.ndarray, tangent: np.ndarray) -> None:
        assert all(np.isfinite(a).all() for a in (x, v, normal, tangent))
        # No reported pair may reach an opposing back. Tangential force
        # vanishes everywhere for the frictionless experiments.
        assert not normal[backs].any()
        if not oblique:
            assert not tangent.any()
        u = x - x0
        net = normal + tangent
        resultant = np.stack([net[body].sum(axis=0) for body in case.bodies])
        frames.append((x[:, 2].copy(), np.einsum("nk,n->k", v, mass),
                       normal[upper, 2].sum(), v[upper, 2] @ mass[upper], resultant))
        if nonmatching:
            samples.append(np.stack([_front_stations(u, face, element == "tet4") for face in case.fronts]))
        else:
            error = np.linalg.norm(u[lower] * sign - u[partner], axis=1).max()
            samples.append((error, np.linalg.norm(u, axis=1).max()))

    run = solver.replay(observe, x=solver.x, v=solver.v,
                        normal=solver.contact_normal_force, tangent=solver.contact_friction_force)
    assert run.status_code == STATUS_OK and run.reached_t_end and not run.contact_deactivations
    records = run.energy_history.records
    assert len(frames) == len(records) == run.cycles + 1
    time = np.array([r.time for r in records])
    z, momentum, reaction, upper_momentum, forces = (np.asarray(a, dtype=float) for a in zip(*frames))
    # Step 4b stores velocity at t - dt_old/2 while force and strain energy
    # correspond to t. The O(dt) balance error is bounded over the whole run.
    balance = np.abs([r.energy_balance_ratio - 1. for r in records])
    residual = np.linalg.norm(momentum - momentum[0], axis=1).max() / initial
    penetration, crossings = _swept_envelope(case, z)
    touching = np.flatnonzero(penetration > 0.)
    assert len(touching) > 1 and 0 < touching[0] < touching[-1] < len(time) - 1
    assert np.all(reaction >= 0.), f"Tensile reaction {reaction.min()} N"
    assert reaction[touching[0]] > 0. and reaction.max() > 0.
    # A warped matching mesh can move all normal feet just outside their
    # incident facets. Detect lost contact on *every* compressed approach,
    # even when the trajectory subsequently recovers and rebounds.
    if not oblique and not nonmatching and element != "fold":
        lower_front, upper_front = case.fronts
        local = case.gap + z[:, lower_front] - z[:, upper_front]
        closing = np.all((local[1:] > 0.) & (np.diff(local, axis=0) > 0.), axis=1)
        assert closing.any() and np.all(reaction[1:][closing] > 0.)
    # At t=0 the bodies are separated. Integrate each side's reaction over
    # the very same staggered interval used to update its momentum.
    dt = np.diff(time)
    kicks = .5 * (dt + np.r_[0., dt[:-1]])
    impulse, displacement = [], []
    for side, body in enumerate(case.bodies):
        impulse.append(kicks @ forces[:-1, side])
        displacement.append((z[:, body] - z[0, body]) @ mass[body] / mass[body].sum())
    assert impulse[1][2] > 0.
    velocity = upper_momentum / mass[upper].sum()
    if element != "fold":
        assert velocity[0] < 0. < velocity[-1]
        # There is no applied axial force. The contact impulse independently
        # predicts the measured COM momentum change of the free upper body.
        change = (velocity[-1] - velocity[0]) * mass[upper].sum()
        assert impulse[1][2] == pytest.approx(change, rel=1.e-8 if precision == "float64" else 1.e-4)
    if oblique:
        assert records[-1].contact_friction_work < 0. and impulse[1][0] > 0.
    mirrored = np.abs(displacement[0] + displacement[1]).max()
    internal = max(r.internal_energy for r in records)
    assert internal > 0.
    metrics = dict(
        momentum=residual, bilateral=np.linalg.norm(impulse[0] + impulse[1]) / np.linalg.norm(impulse[1]),
        displacement=mirrored / np.abs(displacement).max(), balance=balance.max(),
        penetration=penetration.max() / (case.gap or case.depth), crossings=crossings,
        hourglass=max(abs(r.hourglass_energy) for r in records) / internal,
        minimum_reaction=reaction.min(),
        residual=np.abs(reaction[touching[-1]+1:]).max() / reaction.max(),
        impulse=impulse[1][2], peak=reaction.max(), friction_work=records[-1].contact_friction_work,
    )
    stations = None
    if nonmatching:
        stations = np.asarray(samples)
        # A fine body and a coarse body are not discrete mirror images.
        # Report this discretization discrepancy independently of the
        # reflected experiment, which preserves each body's own mesh.
        metrics["coarse_fine"] = _relative_field_error(stations[:, 0], -stations[:, 1, ::-1, ::-1])
    else:
        error, peak = np.max(samples, axis=0)
        metrics["field"] = error / peak
    print(f"[{element} {formulation} {device} {precision} {nonmatching=} {oblique=} {swap=} {reflected=}] "
          + " ".join(f"{name}={value:.8g}" for name, value in metrics.items()))
    return ImpactTrace(time, reaction, penetration, balance, velocity, metrics, stations)


def _check(trace: ImpactTrace, precision: str) -> None:
    q = trace.metrics
    assert q["momentum"] <= (1.e-8 if precision == "float64" else 1.e-4)
    assert q["bilateral"] <= .001
    assert q["displacement"] <= .01 and q["balance"] <= .01
    if trace.stations is None:
        assert q["field"] <= .01
    assert q["hourglass"] <= .05
    assert 0. < q["penetration"] <= .05 and q["crossings"] == 0
    assert q["residual"] <= 1.e-5


@pytest.fixture(scope="module")
def impact_results() -> Callable[..., ImpactTrace]:
    """Cache the direct solve for swap, reflection and parity comparisons."""
    @cache
    def simulate(element: str, formulation: str, mode: str, device: str, precision: str) -> ImpactTrace:
        trace = simulate_impact(element, formulation, device=device, precision=precision,
                                nonmatching="nonmatching" in mode, oblique="oblique" in mode)
        _check(trace, precision)
        return trace

    return simulate


_IMPACTS = [
    *((element, mode, variant) for element in ("hex8", "tet4")
      for mode in ("matching", "nonmatching", "oblique", "nonmatching-oblique")
      for variant in (("direct", "swap", "mirror") if "nonmatching" in mode else ("direct", "swap"))),
    *((element, "matching", variant) for element in ("shell4", "tri3") for variant in ("direct", "swap")),
    ("fold", "self", "direct"),
]

# Keep matching and sliding solids with their swaps, including a reflected
# nonmatching experiment. Collect the float64 control before the float32
# parity check so the latter can reuse the measured direct impact.
_CUDA_IMPACTS = {
    ("hex8", "matching", "float64", "type24"): ("direct", "swap"),
    ("tet4", "nonmatching-oblique", "float64", "type25"): ("direct",),
    ("tet4", "nonmatching-oblique", "float32", "type25"): ("direct", "swap", "mirror"),
    ("shell4", "matching", "float64", "type25"): ("direct", "swap"),
    ("tri3", "matching", "float64", "type24"): ("direct", "swap"),
}


@pytest.mark.slow
@pytest.mark.parametrize("device,element,mode,variant,precision,formulation", [
    pytest.param(
        device, element, mode, variant, precision, formulation,
        marks=() if (device == "cpu" or element == "fold" or
                     variant in _CUDA_IMPACTS.get((element, mode, precision, formulation), ()))
        else pytest.mark.nightly,
    )
    for device in (("cpu", "cuda:0") if wp.is_cuda_available() else ("cpu",))
    for element, mode, variant in _IMPACTS
    for precision in ("float64", "float32")
    for formulation in ("type24", "type25")
], indirect=["device"])
def test_symmetric_impact(
    device: str, precision: str, formulation: str, element: str, mode: str, variant: str,
    impact_results: Callable[..., ImpactTrace],
) -> None:
    case = (element, formulation, mode)
    baseline = impact_results(*case, device, precision)
    if variant == "direct":
        if device != "cpu":
            host = impact_results(*case, "cpu", precision)
            assert baseline.metrics["impulse"] == pytest.approx(host.metrics["impulse"], rel=.002)
        if precision == "float32":
            double = impact_results(*case, device, "float64")
            assert baseline.metrics["impulse"] == pytest.approx(double.metrics["impulse"], rel=.01)
        return
    other = simulate_impact(element, formulation, device=device, precision=precision,
                            nonmatching="nonmatching" in mode, oblique="oblique" in mode,
                            swap=variant == "swap", reflected=variant == "mirror")
    _check(other, precision)
    if variant == "mirror":
        np.testing.assert_array_equal(baseline.time, other.time)
        field = _relative_field_error(baseline.stations, -other.stations[:, ::-1, ::-1, ::-1])
        print(f"{field=:.8g}")
        assert field <= .01
    else:
        for key in ("peak", "impulse"):
            assert abs(other.metrics[key]/baseline.metrics[key] - 1.) <= .01
