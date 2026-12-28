# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dynamic checks for node-to-surface contact.

OpenCourant engine/source/interfaces/int07/i7for3.F (force and friction)
and engine/source/interfaces/int07/i7ass3.F (shape-weighted assembly).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from miniexp import ContactDeactivation, Solver, SolverConfig, STATUS_CONTACT_NUMERICS, STATUS_OK
from miniexp.io.rad import load_rad
from miniexp.model import (
    ContactSurfaceSpec, ElasticMaterial, JohnsonCookMaterial, Model, OutputRequest,
    Part, PenaltyContact, SolidProperty,
)


@pytest.fixture(params=["float32", "float64"])
def precision(request: pytest.FixtureRequest) -> str:
    return request.param


_SQUARE = [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]


def _probe(point, *, vertices=_SQUARE, faces=((0, 1, 2, 3),), **options) -> Model:
    """Unit masses, with all master coordinates prescribed."""
    model = Model("contact probe")
    nodes = model.add_nodes(vertices)
    slave = model.add_node(*point)
    model.add_point_mass(np.arange(model.num_nodes), 1.)
    model.add_bc(nodes, fix_x=True, fix_y=True, fix_z=True)
    params = dict(gap_min=.125, stiffness=128., vis_n=0., vis_t=0., penalty_law="linear")
    params.update(options)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=faces), slave_nodes=np.array([slave]), **params,
    ))
    return model


def _static(model: Model, device: str, precision: str) -> Solver:
    model.add_bc([model.num_nodes - 1], fix_x=True, fix_y=True, fix_z=True)
    model.output = OutputRequest(t_end=.001)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    assert solver.run().cycles == 1
    return solver


@pytest.mark.parametrize("law,force,k", [("linear", 8., 128.), ("hyperbolic_gap", 16., 512.)])
def test_normal_force_and_consistent_reactions(
    device: str, precision: str, law: str, force: float, k: float,
) -> None:
    model = _probe((.5, -.5, .0625), penalty_law=law)
    solver = _static(model, device, precision)
    weights = np.array([3., 9., 3., 1.]) / 16
    f = solver.f.numpy()
    np.testing.assert_allclose(f[:, 2], force * np.r_[-weights, 1.])
    np.testing.assert_allclose(solver.nodal_k_contact.numpy(), k * np.r_[weights, 1.])
    np.testing.assert_allclose(f.sum(axis=0), 0., atol=1e-6)
    np.testing.assert_allclose(np.cross(model.nodes, f).sum(axis=0), 0., atol=1e-6)


def test_contact_window_resets_stiffness_and_dt(device: str, precision: str) -> None:
    model = _probe((0, 0, .0625), t_start=.15, t_stop=.25)
    model.add_bc([4], fix_x=True, fix_y=True, fix_z=True)
    model.output = OutputRequest(t_end=.6, dt_max=.2, cfl=.9)
    solver = Solver(model, SolverConfig(device=device, precision=precision, energy_log_every=1))
    result = solver.run()
    # Split at both endpoints. The stop still carries the preceding half-kick.
    steps = [r.dt for r in result.energy_history.records[1:]]
    assert steps[:4] == pytest.approx([.15, .10, .9 * np.sqrt(2 / 128.), .2])
    np.testing.assert_array_equal(solver.nodal_k_contact.numpy(), 0.)
    np.testing.assert_array_equal(solver.f.numpy(), 0.)


def test_approach_limits_first_step(device: str, precision: str) -> None:
    model = _probe((0, 0, .0625), penalty_law="hyperbolic_gap")
    model.add_inivel([4], vz=-2.)
    model.output = OutputRequest(t_end=.1, cfl=1., max_cycles=1)
    result = Solver(model, SolverConfig(device=device, precision=precision)).run()
    assert result.final_time == pytest.approx(min(.5 * .0625 / 2., .1 / np.sqrt(512.)))
    assert result.x[4, 2] > 0.


@pytest.mark.parametrize("vz", [-.25, .25])
def test_damping_and_offset_friction_couple(device: str, precision: str, vz: float) -> None:
    model = _probe((0., 0., .0625), penalty_law="hyperbolic_gap",
                   vis_n=.05, vis_t=.5, friction_coeff=.4)
    model.add_inivel([4], vx=.1, vz=vz)
    dt = 1 / 1024
    model.output = OutputRequest(t_end=dt)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    result = solver.run()
    # Recover the initial force from the half-step velocity kick. Approach
    # uses the tangent stiffness and separation uses the secant stiffness.
    speed_scale = np.sqrt(2 * (512. if vz < 0 else 256.))
    cn = .05 * speed_scale + .32 * max(0., -vz) / .0625
    expected = np.array([-.5 * speed_scale * .1, 0., 16. - cn * vz])
    np.testing.assert_allclose(2 * (result.v[4] - [.1, 0., vz]) / dt, expected, atol=5e-5)
    record = result.energy_history.records[-1]
    assert record.contact_friction_work < 0.
    assert record.energy_balance_ratio == pytest.approx(
        1., abs=3e-7 if precision == "float32" else 1e-13,
    )
    f = solver.f.numpy()
    np.testing.assert_allclose(f.sum(axis=0), 0., atol=4e-6)
    # i7for3.F distributes the tangential reaction at the foot. There is
    # a physical offset couple even though the normal moment cancels.
    couple = np.cross(result.x, f).sum(axis=0)
    assert couple[1] < 0.
    np.testing.assert_allclose(couple, np.cross([0., 0., result.x[4, 2]], f[4]), atol=4e-6)


@pytest.mark.host
def test_own_segment_requires_self_contact() -> None:
    model = Model()
    nodes = model.add_nodes(_SQUARE)
    model.add_point_mass(nodes, 1.)
    # A linear spring at zero distance would apply its full force without the exclusion.
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=[tuple(nodes)]), slave_nodes=nodes,
        penalty_law="linear", gap_min=.125, stiffness=128.,
    ))
    model.output = OutputRequest(t_end=.1)
    with pytest.raises(ValueError, match="M10 self-contact"):
        model.validate()


def test_shifted_bvh_rounding_boundary(device: str) -> None:
    # In coordinates relative to the first node, the second sheet and the
    # slave straddle a float32 rounding boundary, despite a 1/16 separation.
    offset = np.array([2.**40, 2.**40, 2.**40])
    height = 2.**32 + 256. - 1 / 32
    model = Model()
    model.add_nodes(offset + _SQUARE)
    model.add_nodes(offset + _SQUARE + [0., 0., height])
    model.add_node(*(offset + [0., 0., height + .0625]))
    nodes = np.arange(9)
    model.add_point_mass(nodes, 1.)
    model.add_inivel(nodes, vx=16384.)
    model.add_bc(nodes, fix_y=True, fix_z=True)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=[(0, 1, 2, 3), (4, 5, 6, 7)]),
        slave_nodes=np.array([8]), gap_min=.125, stiffness=128., penalty_law="linear",
    ))
    model.output = OutputRequest(t_end=.125, dt_max=1 / 32)
    solver = Solver(model, SolverConfig(device=device, precision="float64"))
    result = solver.run()
    assert result.x[8, 0] - result.x0[8, 0] == 2048.
    np.testing.assert_array_equal(solver.f.numpy()[:, 2], [0., 0., 0., 0., -2., -2., -2., -2., 8.])


def test_incremental_history_released_after_separation(device: str, precision: str) -> None:
    model = _probe((.875, 0., .0625), friction_coeff=.25, friction_form="incremental")
    model.add_inivel([4], vx=4.)
    model.add_bc([4], fix_z=True)
    model.output = OutputRequest(t_end=.125, dt_max=1 / 512)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    result = solver.run()
    assert result.x[4, 0] > 1.125
    assert result.energy_history.records[-1].contact_friction_work < 0.
    state, = solver.contact_states
    np.testing.assert_array_equal(state.slot_seg_id.numpy(), -1)
    np.testing.assert_array_equal(state.slot_side.numpy(), 0)
    np.testing.assert_array_equal(state.slot_ft.numpy(), 0.)
    np.testing.assert_array_equal(solver.f.numpy(), 0.)


@pytest.mark.parametrize("feature", ["edge", "vertex", "corner"])
def test_shared_features(device: str, precision: str, feature: str) -> None:
    point = (0., 0., .0625)
    if feature == "edge":
        model = _probe(point, faces=((0, 1, 2), (0, 2, 3)))
    elif feature == "vertex":
        # More than four candidate faces, only one physical contact.
        angles = np.arange(32) * np.pi / 16
        ring = [(np.cos(a), np.sin(a), 0.) for a in angles]
        model = _probe(point, vertices=[(0., 0., 0.), *ring],
                       faces=[(0, i + 1, (i + 1) % len(ring) + 1) for i in range(len(ring))])
    else:
        vertices = [(0, -1, 0), (1, -1, 0), (1, 1, 0), (0, 1, 0), (0, -1, 1), (0, 1, 1)]
        model = _probe((.0625, 0., .0625), vertices=vertices, faces=((0, 1, 2, 3), (0, 3, 5, 4)))
    solver = _static(model, device, precision)
    forces = solver.f.numpy().copy()
    expected = [8., 0., 8.] if feature == "corner" else [0., 0., 8.]
    np.testing.assert_allclose(forces[-1], expected, atol=2e-6)
    np.testing.assert_allclose(forces.sum(axis=0), 0., atol=2e-6)
    if device.startswith("cuda"):
        cpu = _static(model, "cpu", precision)
        np.testing.assert_array_equal(forces, cpu.f.numpy())
        np.testing.assert_array_equal(solver.nodal_k_contact.numpy(), cpu.nodal_k_contact.numpy())


class _Samples:
    """Track minimum clearance and staggered sliding speed at output times."""

    def __init__(self) -> None:
        self.points: list[np.ndarray] = []
        self.velocities: list[np.ndarray] = []

    def write_frame(self, step_index, time, points, cell_blocks, point_data, cell_data) -> None:
        self.points.append(points)
        self.velocities.append(point_data["velocity"])

    def finalize(self, history):
        return None, None


@pytest.mark.parametrize("form", ["viscous", "incremental"])
@pytest.mark.parametrize("downhill", [.5, 3.])
def test_inclined_plane(device: str, precision: str, form: str, downhill: float) -> None:
    """Resolve gravity in the slope frame and start in normal equilibrium."""
    normal, mu, k = 4., .5, 4096.
    theta = np.arctan2(downhill, normal)
    gravity = np.hypot(downhill, normal)
    model = _probe((0., 0., .125 - normal / k), stiffness=k, friction_coeff=mu,
                   friction_form=form, vis_t=1.)
    model.add_load([4], fx=downhill, fz=-normal)
    sliding = np.tan(theta) > mu
    if sliding:
        model.add_inivel([4], vx=1.)
    dt = 1 / 512
    model.output = OutputRequest(t_end=128 * dt, dt_max=dt, dt_vtk=32 * dt)
    samples = _Samples()
    result = Solver(model, SolverConfig(device=device, precision=precision)).run(samples)
    assert result.cycles == 128
    assert result.x[4, 2] == pytest.approx(result.x0[4, 2], abs=1e-6)
    if sliding:
        # Compare two equal-phase staggered samples after the first friction update.
        acceleration = (result.v[4, 0] - samples.velocities[1][4, 0]) / (96 * dt)
        expected = gravity * (np.sin(theta) - mu * np.cos(theta))
        assert acceleration == pytest.approx(expected, rel=2e-4)
        assert result.energy_history.records[-1].contact_friction_work < 0.
        print(f"[M9 {device} {precision} {form}] sliding a={acceleration:.9g}, theory={expected:.9g}")
    elif form == "incremental":
        # Sticking stores elastic shear. The step response is bounded by twice
        # the static spring displacement and never reaches the Coulomb limit.
        assert 2 * downhill < mu * normal
        assert max(abs(x[4, 0]) for x in samples.points) <= 2.01 * downhill / k
    else:
        # A viscous regularization has finite subcritical creep, even at rest.
        terminal = downhill / np.sqrt(2 * k)
        assert result.v[4, 0] == pytest.approx(terminal, rel=2e-4)
        assert result.x[4, 0] < terminal * result.final_time


def _blocks() -> np.ndarray:
    return np.array([(r * x, r * y, z) for r, base in ((.5, -1.), (.4, .135))
                     for z in (base, base + 1) for x, y, _ in _SQUARE])


@pytest.mark.slow
@pytest.mark.parametrize("law", ["linear", "hyperbolic_gap"])
def test_two_block_impact(device: str, precision: str, law: str) -> None:
    model = Model("elastic anvil and yielding impactor")
    model.add_nodes(_blocks())
    model.add_material(ElasticMaterial(1, "elastic", 8., E=8e4, nu=.25))
    model.add_material(JohnsonCookMaterial(2, "plastic", 8., E=8e4, nu=.25, A=40., B=1e3, n=1.))
    model.add_property(SolidProperty(1))
    for pid, start in ((1, 0), (2, 8)):
        model.add_part(Part(pid, "block", pid, 1))
        model.add_elements("hex8", pid, [range(start, start + 8)])
    model.add_inivel(range(8, 16), vz=-1.)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=[(4, 5, 6, 7)]), slave_nodes=np.arange(8, 12),
        gap_min=.125, stiffness=1000., penalty_law=law,
    ))
    dt = .0004
    model.output = OutputRequest(t_end=.14, dt_max=dt, dt_vtk=dt, dt_history=10 * dt)
    samples = _Samples()
    result = Solver(model, SolverConfig(device=device, precision=precision)).run(samples)
    assert result.reached_t_end
    assert result.cell_fields["eff_plastic_strain"][1] > 0.
    # The two faces stay parallel by symmetry. Sample every step to catch crossing.
    clearance = min(x[8:12, 2].min() - x[4:8, 2].max() for x in samples.points)
    assert 0. < clearance < .125
    assert result.v[8:, 2].mean() > result.v[:8, 2].mean()
    p0 = result.mass[:, None] * samples.velocities[0]
    p1 = result.mass[:, None] * result.v
    dp = np.linalg.norm((p1 - p0).sum(axis=0))
    dl = np.linalg.norm((np.cross(result.x, p1) - np.cross(result.x0, p0)).sum(axis=0))
    tolerance = 2e-5 if precision == "float32" else 1e-11
    assert dp < tolerance and dl < tolerance
    final = result.energy_history.records[-1]
    assert final.contact_normal_work < 0.
    # KE is staggered by dt/2 while work uses the full displacement increment.
    assert final.energy_balance_ratio == pytest.approx(1., abs=.002)
    print(f"[M9 {device} {precision} {law}] dP={dp:.3g}, dL={dl:.3g}, "
          f"min clearance={clearance:.6g}, energy balance={final.energy_balance_ratio:.8g}")


def _unit_deck(source: str, work: str, *, inacti: int | None = None, start: float = .004) -> str:
    """Two elastic blocks with finite approach speed, slip and a timed interface."""
    scale = 1. if source == "kg m s" else 1000.  # kg, m, s expressed in g, mm, ms
    nodes = [f"{i} {x:.15g} {y:.15g} {z:.15g}" for i, (x, y, z) in enumerate(_blocks() * scale, 1)]
    if inacti is None:
        gap, velocity = .125, ".2 0 -1 1"
    else:
        gap, start, velocity = .25, 0., "0 0 0 1"
    return "\n".join([
        "/BEGIN", "impact", "2026 0", source, work,
        "/MAT/LAW1/1", "elastic", str(8 / scale**2), f"{8e4 / scale**2} .25",
        "/PROP/TYPE14/1", "solid", "24 2", "1.5 .06",
        "/PART/1", "blocks", "1 1", "/NODE", *nodes,
        "/BRICK/1", "1 1 2 3 4 5 6 7 8", "2 9 10 11 12 13 14 15 16",
        "/GRNOD/NODE/1", "moving", "9 10 11 12 13 14 15 16",
        "/INIVEL/TRA/1", "velocity", velocity,
        "/GRNOD/NODE/2", "slave", "9 10 11 12",
        "/SURF/SEG/3", "master", "1 5 6 7 8",
        "/INTER/TYPE7/4", "impact", "2 3 1 0 0 0 0 0 0 0", "0 0 0", "0 0 0 0 0 0",
        f"{1000 / scale} .25 {gap * scale} {start * scale} {.1 * scale}",
        f"0 {inacti or 0} .05 1 0", "0 0 0 1 0 0 0 0", "/END", "",
    ])


@pytest.mark.parametrize("inacti", [0, 1000])
def test_native_initial_overlap(tmp_path: Path, device: str, inacti: int) -> None:
    # starter/source/interfaces/interf1/definter.F maps 1000 to 0. Without
    # /DEFAULT both forms retain the initial overlap and apply a first kick.
    deck = _unit_deck("kg m s", "kg m s", inacti=inacti)
    path = tmp_path / "initial_0000.rad"
    path.write_text(deck, encoding="utf-8")
    model = load_rad(path)
    model.output = OutputRequest(t_end=1e-5)
    result = Solver(model, SolverConfig(device=device, precision="float64")).run()
    assert result.cycles == 1
    impulse = result.mass[8:12] * result.v[8:12, 2]
    np.testing.assert_allclose(impulse, .5e-5 * 1000 * (.25 - .135) * .25 / .135)


def test_contact_unit_invariance(tmp_path: Path, device: str) -> None:
    si, small = "kg m s", "g mm ms"
    states = []
    for source, work in ((si, si), (small, small), (si, small), (small, si)):
        path = tmp_path / "impact_0000.rad"
        path.write_text(_unit_deck(source, work), encoding="utf-8")
        model = load_rad(path)
        scale = 1. if work == si else 1000.
        model.output = OutputRequest(t_end=.03 * scale, dt_max=.0005 * scale)
        result = Solver(model, SolverConfig(device=device, precision="float64")).run()
        final = result.energy_history.records[-1]
        assert final.contact_normal_work < 0. and final.contact_friction_work < 0.
        states.append(np.r_[result.x.ravel() / scale, result.v.ravel(),
                            final.contact_normal_work / scale, final.contact_friction_work / scale])
    error = np.max(np.abs(np.array(states) - states[0]))
    assert error < 1e-10
    print(f"[M9 {device}] max normalized unit error={error:.3g}")


@pytest.mark.parametrize("first,start,end", [
    (.03, .3, .301), (.04, .3, .301), (.0003, .0008, .002), (.0007, .0017, .002),
])
def test_exact_activation_impulse(device: str, precision: str, first: float, start: float, end: float) -> None:
    m = _probe((0., 0., .0625), t_start=start)
    m.output = OutputRequest(t_end=end, dt_init=first, dt_max=end)
    r = Solver(m, SolverConfig(device=device, precision=precision, energy_log_every=1)).run()
    assert r.status_code == STATUS_OK
    assert r.energy_history.records[-2].time == start
    assert r.v[4, 2] == pytest.approx(4. * (end - start))


@pytest.mark.parametrize("first,stop", [(.0003, .0008), (.0007, .0017)])
def test_exact_stop_impulse(device: str, precision: str, first: float, stop: float) -> None:
    for boundary in (np.nextafter(stop, 0.), stop, np.nextafter(stop, 1.)):
        m = _probe((0., 0., .0625), t_stop=boundary)
        m.output = OutputRequest(t_end=.002, dt_init=first, dt_max=.002)
        r = Solver(m, SolverConfig(device=device, precision=precision, energy_log_every=1)).run()
        # Two drifts inside the window, then only the trailing half-kick.
        v1 = 4. * first
        p1 = .0625 - first * v1
        v2 = v1 + .5 * boundary * 128. * p1
        p2 = p1 - (boundary - first) * v2
        assert r.status_code == STATUS_OK
        assert r.energy_history.records[-2].time == boundary
        assert r.v[4, 2] == pytest.approx(v2 + .5 * (boundary - first) * 128. * p2)


@pytest.mark.parametrize("reverse", [False, True])
def test_contact_acceleration_reaches_second_interface(device: str, precision: str, reverse: bool) -> None:
    m = _probe((0., 0., .01), gap_min=.1, stiffness=100.)
    ids = m.add_nodes([(-1., -1., .03), (1., -1., .03), (0., 1., .03)])
    m.add_bc(ids, True, True, True)
    m.add_contact(PenaltyContact(ContactSurfaceSpec(segments=[ids]), [4], gap_min=.001, stiffness=1.e6))
    if reverse:
        m.contacts.reverse()
    m.output = OutputRequest(t_end=.1, dt_vtk=1.e-5)
    samples = _Samples()
    r = Solver(m, SolverConfig(device=device, precision=precision)).run(samples)
    assert r.status_code == STATUS_OK and not r.contact_deactivations
    assert .029 < max(x[4, 2] for x in samples.points) < .03
    # Only an upper reaction can reverse the upward velocity.
    assert min(v[4, 2] for v in samples.velocities) < 0.


def test_equilibrium_dt_independent_of_end_time(device: str, precision: str) -> None:
    for end in (.001, 1.):
        m = _probe((0., 0., .05), gap_min=.1, stiffness=1.e9)
        m.add_load([4], fz=-5.e7)
        m.output = OutputRequest(t_end=end, max_cycles=1)
        r = Solver(m, SolverConfig(device=device, precision=precision)).run()
        assert r.final_time == pytest.approx(1. / np.sqrt(1.e9))
        assert r.v[4, 2] == 0.


@pytest.mark.parametrize("mass,k,dt,damping", [
    (1.e20, 1.e20, .001, 0.), (1.e-20, 1.e20, 1.e-21, 0.), (1.e-50, 1.e-20, 1.e-16, 0.),
    (1.e24, 1.e24, .001, .2), (1.e-24, 1.e-24, .001, .2), (1.e-46, 1.e-20, 1.e-14, .2),
])
def test_mass_and_damping_range(
    device: str, precision: str, mass: float, k: float, dt: float, damping: float,
) -> None:
    m = _probe((0., 0., .124), stiffness=k, vis_n=damping)
    m.point_masses.clear()
    m.add_point_mass(range(5), mass)
    v = -.001 * np.sqrt(k / mass) if damping else 0.
    m.add_inivel([4], vz=v)
    m.output = OutputRequest(t_end=dt, dt_min_abort=1.e-25)
    r = Solver(m, SolverConfig(device=device, precision=precision)).run()
    assert r.status_code == STATUS_OK and r.cycles == 1
    assert np.isfinite(r.x).all() and np.isfinite(r.v).all()
    force = .001 * k - damping * np.sqrt(2 * mass * k) * v
    assert r.v[4, 2] == pytest.approx(v + .5 * dt * force / mass, rel=5.e-6, abs=0.)


def test_unrepresentable_contact_force_aborts(device: str) -> None:
    m = _probe((0., 0., .0625), gap_min=10., stiffness=1.e38)
    m.output = OutputRequest(t_end=.001)
    solver = Solver(m, SolverConfig(device=device, precision="float32"))
    with pytest.raises(RuntimeError, match="unrepresentable contact"):
        solver.run()
    assert solver.last_status_code == STATUS_CONTACT_NUMERICS


def test_singular_cutoff_reports_original_ids(device: str, precision: str) -> None:
    m = Model()
    m.add_nodes([*_SQUARE, (0., 0., 0.), (.25, .25, 0.)], node_ids=[10, 20, 30, 40, 71, 72])
    m.add_point_mass(range(6), 1.)
    m.add_contact(PenaltyContact(ContactSurfaceSpec(segments=[(0, 1, 2, 3)]), [5, 4],
                                 stiffness=100., gap_min=.1, interface_id=73))
    m.output = OutputRequest(t_end=.003, dt_max=.001)
    with pytest.warns(RuntimeWarning, match="interface 73.*2 slave.*node 71"):
        r = Solver(m, SolverConfig(device=device, precision=precision)).run()
    assert r.contact_deactivations == [ContactDeactivation(73, 2, 71)]


def test_hyperbolic_compression_and_release(device: str, precision: str) -> None:
    m = _probe((0., 0., .25), penalty_law="hyperbolic_gap", gap_min=.1, stiffness=100.)
    m.add_inivel([4], vz=-.25)
    m.output = OutputRequest(t_end=1.6, dt_vtk=.001)
    samples = _Samples()
    r = Solver(m, SolverConfig(device=device, precision=precision)).run(samples)
    assert r.status_code == STATUS_OK and r.x[4, 2] > .1 and r.v[4, 2] > 0.
    # The stored velocities are staggered. Compare the peak potential at
    # the sampled turning point and the two free-flight kinetic energies.
    ratio = min(x[4, 2] for x in samples.points) / .1
    peak = 100. * .1**2 * (ratio - 1. - np.log(ratio))
    initial = .5 * .25**2
    final = .5 * r.v[4, 2]**2
    print(f"Peak potential/KE0={peak / initial:.8f}, rebound KE/KE0={final / initial:.8f}")
    assert peak == pytest.approx(initial, rel=.01)
    assert final == pytest.approx(initial, rel=.01)


@pytest.mark.parametrize("vis_t", [0., 10.])
def test_explicit_visf_without_friction(device: str, precision: str, vis_t: float) -> None:
    m = _probe((0., 0., .0625), penalty_law="hyperbolic_gap", vis_n=.05, vis_t=vis_t)
    m.add_inivel([4], vx=.1)
    m.add_bc([4], fix_z=True)
    m.output = OutputRequest(t_end=.001)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    r = solver.run()
    scale = np.sqrt(2. * 256.)
    assert solver.nodal_k_contact.numpy()[4] == pytest.approx(max(512. + .05 * scale / .001, vis_t * scale / .001))
    assert r.v[4, 0] == pytest.approx(.1)
    np.testing.assert_array_equal(solver.contact_friction_force.numpy(), 0.)


@pytest.mark.parametrize("mu", [.25, .01])
def test_incremental_variable_dt12(device: str, precision: str, mu: float) -> None:
    m = _probe((0., 0., .0625), friction_form="incremental", friction_coeff=mu)
    m.add_bc([4], fix_z=True)
    m.add_inivel([4], vx=.5)
    dt1, dt2 = .001, .004
    m.output = OutputRequest(t_end=dt1 + dt2, dt_init=dt1, dt_max=dt2)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    r = solver.run()
    # The first kick spans dt1/2, the second spans (dt1+dt2)/2.
    first = -min(8. * mu, 128. * .5 * dt1 / 2)
    speed = .5 + first * (dt1 + dt2) / 2
    final = max(-8. * mu, first - 128. * speed * (dt1 + dt2) / 2)
    assert r.cycles == 2 and r.v[4, 0] == pytest.approx(speed)
    assert solver.contact_states[0].slot_ft.numpy()[0, 0, 0] == pytest.approx(final)


@pytest.mark.parametrize("accelerating", [False, True])
def test_rotating_master_approach(device: str, precision: str, accelerating: bool) -> None:
    m = _probe((0., 0., .05), gap_min=.001, stiffness=1.e6, penalty_law="hyperbolic_gap")
    m.bcs.clear()
    m.add_inivel([4], vx=1.)
    for nodes, sign in (([0, 3], -1.), ([1, 2], 1.)):
        if accelerating:
            m.add_load(nodes, fz=4. * sign)
        else:
            m.add_inivel(nodes, vz=sign)
    # Free flight intersects z=t*x (or z=2*t^2*x) despite zero initial
    # interpolated normal speed and acceleration at the center.
    m.output = OutputRequest(t_end=.5, dt_vtk=1.e-5)
    frames = _Samples()
    r = Solver(m, SolverConfig(device=device, precision=precision)).run(frames)
    assert r.status_code == STATUS_OK and not r.contact_deactivations
    assert r.v[4, 2] > 0.
    assert r.energy_history.records[-1].contact_normal_work != 0.
    for a, b, c, d, slave in frames.points:
        # Reflection symmetry in y keeps both master edges parallel.
        assert np.dot(slave - a, np.cross(b - a, d - a)) > 0.


def test_wall_deflects_slave_into_penalty_plane(device: str, precision: str) -> None:
    m = _probe((0., 0., .05), gap_min=.001, stiffness=1.e6, penalty_law="hyperbolic_gap")
    m.add_inivel([4], vx=1.)
    m.add_rwall((0., 0., .05), (-1., 0., -1.), node_indices=[4])
    m.output = OutputRequest(t_end=.2, dt_vtk=1.e-5)
    frames = _Samples()
    r = Solver(m, SolverConfig(device=device, precision=precision)).run(frames)
    assert r.status_code == STATUS_OK and not r.contact_deactivations
    assert min(x[4, 2] for x in frames.points) > 0.
    assert max(x[4, 0] + x[4, 2] for x in frames.points) <= .05 + 1.e-7
    assert r.rwall_impulses[1][0][2] < 0.
    assert r.v[4, 2] > 0.
    assert r.energy_history.records[-1].contact_normal_work != 0.
    # Only the wall has a horizontal impulse. Prediction must not add a second one.
    assert r.rwall_impulses[1][0][0] == pytest.approx(r.v[4, 0] - 1., abs=2.e-6)


def test_distant_wall_disk_preserves_equilibrium(device: str, precision: str) -> None:
    m = _probe((0., 0., .0625))
    m.add_load([4], fz=-8.)
    # The slave is behind the wall plane but cannot reach its finite disk.
    m.add_rwall((10., 0., 1.), (0., 0., 1.), radius=1., node_indices=[4])
    m.output = OutputRequest(t_end=.001)
    r = Solver(m, SolverConfig(device=device, precision=precision)).run()
    assert r.cycles == 1 and r.reached_t_end
    np.testing.assert_array_equal(r.v, 0.)
    np.testing.assert_array_equal(r.rwall_impulses[1], 0.)


@pytest.mark.parametrize("window", ["t_start", "t_stop"])
@pytest.mark.parametrize("cap,boundary", [(.0003, .0015), (1.e-6, 5.e-6)])
def test_repeated_cap_lands_on_event(
    device: str, precision: str, window: str, cap: float, boundary: float,
) -> None:
    m = _probe((0., 0., .0625), **{window: boundary})
    m.output = OutputRequest(t_end=boundary + cap, dt_max=cap)
    r = Solver(m, SolverConfig(device=device, precision=precision, energy_log_every=1)).run()
    assert r.cycles == 6 and r.reached_t_end
    assert r.energy_history.records[5].time == boundary
    assert r.v[4, 2] == pytest.approx((4. if window == "t_start" else 40.) * cap, rel=1.e-4)


@pytest.mark.parametrize("height", [.0625, .25], ids=["engaged", "outside-gap"])
def test_mixed_cap_lands_on_stop(device: str, precision: str, height: float) -> None:
    start, stop, cap = .000075, .000465, .00013
    m = _probe((0., 0., height), t_start=start, t_stop=stop)
    m.output = OutputRequest(t_end=.0006, dt_max=cap, dt_min_abort=1.e-18)
    r = Solver(m, SolverConfig(device=device, precision=precision, energy_log_every=1)).run()
    assert r.status_code == STATUS_OK and r.reached_t_end and r.cycles == 6
    records = r.energy_history.records
    assert records[1].time == start and records[4].time == stop
    assert [rec.dt for rec in records[1:5]] == [start, cap, cap, cap]
    if height < .125:
        assert r.v[4, 2] == pytest.approx(8. * (stop - start), rel=1.e-5)
    else:
        np.testing.assert_array_equal(r.v[4], 0.)


def test_converted_start_lands_after_three_caps(tmp_path: Path, device: str, precision: str) -> None:
    path = tmp_path / "impact_0000.rad"
    path.write_text(_unit_deck("g mm ms", "kg m s", start=.00039), encoding="utf-8")
    m = load_rad(path)
    assert m.contacts[0].t_start == .39 * .001
    m.output = OutputRequest(t_end=.0006, dt_max=.00013, dt_min_abort=1.e-18)
    r = Solver(m, SolverConfig(device=device, precision=precision, energy_log_every=1)).run()
    assert r.status_code == STATUS_OK and r.reached_t_end and r.cycles == 5
    assert r.energy_history.records[3].time == m.contacts[0].t_start


def test_distinct_adjacent_window_events(device: str, precision: str) -> None:
    start = .0008
    stop = np.nextafter(start, np.inf)
    m = _probe((0., 0., .0625), t_start=start, t_stop=stop)
    m.output = OutputRequest(t_end=.002, dt_min_abort=1.e-22)
    r = Solver(m, SolverConfig(device=device, precision=precision, energy_log_every=1)).run()
    assert [record.time for record in r.energy_history.records] == [0., start, stop, .002]
    assert r.v[4, 2] == pytest.approx(8. * (stop - start), abs=0.)


def test_adjacent_stability_limit_is_not_a_cap_landing(device: str) -> None:
    # The active normal mode limits dt to 1/sqrt(64) exactly, one ULP
    # before the stop. A true device reduction must keep its own clock.
    m = _probe((0., 0., .0625), stiffness=64., t_stop=np.nextafter(.125, np.inf))
    m.output = OutputRequest(t_end=.2, max_cycles=1)
    r = Solver(m, SolverConfig(device=device, precision="float64")).run()
    assert r.final_time == .125


@pytest.mark.parametrize("end", [.0010000000000005, .001 + 2.e-15])
def test_trailing_stop_kick_near_end(device: str, precision: str, end: float) -> None:
    m = _probe((0., 0., .0625), t_stop=.001)
    m.output = OutputRequest(t_end=end)
    r = Solver(m, SolverConfig(device=device, precision=precision)).run()
    assert r.cycles == 2 and r.final_time == end
    assert r.v[4, 2] == pytest.approx(.007999744)


@pytest.mark.parametrize("limit", [None, 2])
def test_terminal_activation_has_no_shear(device: str, precision: str, limit: int | None) -> None:
    m = _probe((0., 0., .0625), t_start=.005, friction_form="incremental", friction_coeff=.25)
    m.add_inivel([4], vx=.5)
    m.output = OutputRequest(t_end=.01 if limit else .005, dt_init=.001, dt_max=.004, max_cycles=limit)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    result = solver.run()
    assert result.final_time == .005 and result.cycles == 2
    state, = solver.contact_states
    assert state.slot_seg_id.numpy()[0, 0] == 0
    np.testing.assert_array_equal(state.slot_ft.numpy(), 0.)


def test_expired_history_cleared_after_trailing_kick(device: str, precision: str) -> None:
    m = _probe((0., 0., .0625), t_stop=.001, friction_form="incremental", friction_coeff=.25)
    m.add_inivel([4], vx=.5)
    m.output = OutputRequest(t_end=.002)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    result = solver.run()
    assert result.v[4, 0] == pytest.approx(.5 - .032 * .0005)
    state, = solver.contact_states
    np.testing.assert_array_equal(state.slot_seg_id.numpy(), -1)
    np.testing.assert_array_equal(state.slot_side.numpy(), 0)
    np.testing.assert_array_equal(state.slot_ft.numpy(), 0.)


@pytest.mark.parametrize("scale", [1.e160, 1.e200, 1.e-200])
@pytest.mark.parametrize("vis_n", [0., .5])
def test_damped_limit_is_scale_invariant(device: str, scale: float, vis_n: float) -> None:
    m = _probe((0., 0., .0625), stiffness=scale, vis_n=vis_n)
    m.point_masses.clear()
    m.add_point_mass(range(5), scale)
    # No free normal mode, so the nodal stability root sets the step.
    m.add_bc([4], fix_z=True)
    m.output = OutputRequest(t_end=2., max_cycles=1)
    r = Solver(m, SolverConfig(device=device, precision="float64")).run()
    assert r.final_time == pytest.approx(.9 * np.sqrt(2.) / (vis_n + np.hypot(1., vis_n)))


def test_impulse_before_dot_avoids_overflow(device: str) -> None:
    m = _probe((0., 0., .0625), stiffness=1.e250)
    m.output = OutputRequest(t_end=1.e-126, dt_min_abort=1.e-130)
    result = Solver(m, SolverConfig(device=device, precision="float64")).run()
    final = result.energy_history.records[-1]
    assert final.kinetic_energy == pytest.approx(4.8828125e244)
    assert final.contact_normal_work == pytest.approx(final.kinetic_energy)


def test_nonfinite_last_work_aborts(device: str) -> None:
    m = _probe((0., 0., .0625), stiffness=1.e288, gap_min=1.e14)
    m.point_masses.clear()
    m.add_point_mass(range(5), 1.e288)
    m.output = OutputRequest(t_end=.1)
    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    with pytest.raises(RuntimeError, match="unrepresentable contact"):
        solver.run()
    assert solver.last_status_code == STATUS_CONTACT_NUMERICS


def test_deactivation_ids_do_not_collide(device: str) -> None:
    m = _probe((0., 0., 0.), penalty_law="hyperbolic_gap", interface_id=2)
    m.add_contact(PenaltyContact(m.contacts[0].surface, [4], gap_min=.125, stiffness=128.))
    m.output = OutputRequest(t_end=.001)
    with pytest.warns(RuntimeWarning, match="deactivated"):
        r = Solver(m, SolverConfig(device=device)).run()
    assert [d.interface_id for d in r.contact_deactivations] == [2, 3]
