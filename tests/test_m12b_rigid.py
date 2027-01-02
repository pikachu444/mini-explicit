# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent lumped particle invariants for OpenCourant starter/source/constraints/general/rbody/inirby.F."""

import numpy as np
import pytest
import warp as wp

from m10_replay import ReplaySolver

from miniexp.model import ContactSurfaceSpec, PenaltyContact
from miniexp import ElasticMaterial, Model, OutputRequest, Part, Solver, SolverConfig, SolidProperty, estimate_model_memory


@pytest.fixture(params=["float32", "float64"])
def config(device: str, request: pytest.FixtureRequest) -> SolverConfig:
    return SolverConfig(device=device, precision=request.param, allow_cpu_fallback=False)


def _model(bricks: bool, scale: float = 1.) -> tuple[Model, np.ndarray, np.ndarray]:
    m = Model()
    m.add_node(9., -2., 6.)
    if bricks:
        nodes = np.array([(x, y, z) for z in (0., .5) for y in (0., 1.) for x in (0., .75, 2.)])
        nodes *= scale
        conn = np.array([[1, 2, 5, 4, 7, 8, 11, 10], [2, 3, 6, 5, 8, 9, 12, 11]])
        masses = np.tile([.75, 2., 1.25], 4) / 8.
        m.add_material(ElasticMaterial(mat_id=1, name="body", rho=2., E=1.e5, nu=.2))
        m.add_property(SolidProperty(1))
        m.add_part(Part(1, "body", 1, 1))
        m.add_elements("hex8", 1, conn)
    else:
        nodes = np.array([[0., 1., 0.], [1., .2, .1], [0., 0., 1.], [1., 0., -.5], [.7, .1, .6]])
        masses = np.array([1., .5, 2., 1., .25])
        m.add_point_mass(np.arange(1, 6), masses)
    members = m.add_nodes(nodes)
    m.add_rigid_body(1, 0, members)
    m.output = OutputRequest(t_end=.5, dt_max=1. / 256.)
    return m, nodes, masses


def _inertia(arms: np.ndarray, masses: np.ndarray) -> np.ndarray:
    return sum(m * (np.dot(r, r) * np.eye(3) - np.outer(r, r)) for r, m in zip(arms, masses, strict=True))


@pytest.mark.parametrize("bricks", [False, True])
def test_tumbling_rigid_body(bricks: bool, config: SolverConfig) -> None:
    m, nodes, mass = _model(bricks)
    translation = np.array([.3, -.2, .1])
    spin = np.array([.8, -.6, .4])
    m.add_inivel([0], *translation, *spin)
    solver = Solver(m, config)
    body = solver.rigid
    center = np.average(nodes, axis=0, weights=mass)
    arms = nodes - center
    inertia = _inertia(arms, mass)
    total = mass.sum()
    tol = 2.e-5 if config.precision == "float32" else 1.e-10
    np.testing.assert_allclose(body.mass.numpy(), [total], rtol=tol)
    np.testing.assert_allclose(body.center.numpy()[0], center, atol=tol, rtol=0.)
    np.testing.assert_allclose(body.inertia.numpy()[0], inertia, atol=tol, rtol=0.)
    momentum = total * translation
    angular = inertia @ spin
    energy = .5 * (translation @ momentum + spin @ angular)
    result = solver.run()
    assert result.reached_t_end and result.cycles == 128
    np.testing.assert_allclose(result.mass, np.r_[0., mass], rtol=tol)
    np.testing.assert_allclose(result.x0[0], center, atol=tol, rtol=0.)
    np.testing.assert_allclose(result.x[0], center + result.final_time * translation, atol=tol, rtol=0.)
    current = result.x[1:] - result.x[0]
    np.testing.assert_allclose(current @ current.T, arms @ arms.T, atol=tol, rtol=0.)
    np.testing.assert_allclose(solver.compute_effective_linear_momentum(), momentum, atol=tol, rtol=0.)
    linear = result.v[1:] * mass[:, None]
    np.testing.assert_allclose(linear.sum(0), momentum, atol=tol, rtol=0.)
    np.testing.assert_allclose(np.cross(current, linear).sum(0), angular, atol=tol, rtol=0.)
    assert solver.compute_kinetic_energy() == pytest.approx(energy, rel=tol)
    np.testing.assert_array_equal(result.omega[0], body.omega.numpy()[0])
    assert np.linalg.norm(result.omega[0] - spin) > .01
    assert result.energy_history.records[-1].internal_energy == 0.


def test_reference_spin_with_separate_shell(config: SolverConfig) -> None:
    from miniexp import ShellProperty

    m, _, _ = _model(False)
    shell = m.add_nodes([[0., 0., 3.], [1., 0., 3.], [1., 1., 3.], [0., 1., 3.]])
    m.add_material(ElasticMaterial(mat_id=1, name="sheet", rho=2., E=1.e5, nu=.2))
    m.add_property(ShellProperty(1, thickness=.01))
    m.add_part(Part(1, "sheet", 1, 1))
    m.add_elements("shell4", 1, [shell])
    m.add_inivel([0], wx=.8, wy=-.6, wz=.4)
    m.output = OutputRequest(t_end=.001, dt_max=.0001)
    solver = Solver(m, config)
    result = solver.run()
    np.testing.assert_array_equal(result.omega[0], solver.rigid.omega.numpy()[0])
    np.testing.assert_array_equal(result.omega[shell], 0.)
    assert np.linalg.norm(result.omega[0] - [.8, -.6, .4]) > 1.e-6


def test_eccentric_kicks(config: SolverConfig) -> None:
    m, points, mass = _model(True)
    load = np.array([.4, -.6, 2.])
    m.add_load([1], *load)
    m.output = OutputRequest(t_end=.25, dt_max=.01)
    config.energy_log_every = 1
    solver = ReplaySolver(m, config)
    points_at_kick = []
    torques = []
    times = []

    def observe(t: float, x: np.ndarray, moment: np.ndarray) -> None:
        times.append(t)
        points_at_kick.append(x[1])
        torques.append(moment[0])

    com = np.average(points, axis=0, weights=mass)
    torque = np.cross(points[0] - com, load)
    result = solver.replay(observe, x=solver.x, moment=solver.rigid.torque)
    tol = 5.e-5 if config.precision == "float32" else 1.e-9
    impulse = (.25 - .005) * load
    np.testing.assert_allclose(result.v[0] * mass.sum(), impulse, atol=tol, rtol=0.)
    # Moment about a fixed origin. A force along its own direction leaves
    # the lever arm unchanged when the entire body translates along F.
    linear = mass[:, None] * result.v[1:]
    angular = np.cross(result.x[1:] - com, linear).sum(0)
    arms = np.asarray(points_at_kick[:-1]) - com
    moments = np.cross(arms, load)
    steps = np.diff(times)
    intervals = .5 * (steps + np.r_[0., steps[:-1]])
    np.testing.assert_allclose(torques[1:], moments, atol=tol, rtol=0.)
    np.testing.assert_allclose(angular, intervals @ moments, atol=tol, rtol=0.)
    m.output = OutputRequest(t_end=.01, dt_max=.01)
    one = Solver(m, config)
    first = one.run()
    np.testing.assert_allclose(first.v[0] * mass.sum() / .005, load, atol=tol, rtol=0.)
    np.testing.assert_allclose(one.rigid.torque.numpy()[0], torque, atol=tol, rtol=0.)
    # The staggered kick precedes the finite rotation. Test angular
    # acceleration in that configuration before transporting the tensor.
    expected = np.linalg.solve(_inertia(points - com, mass), torque)
    impulse_spin = np.linalg.solve(one.rigid.inertia.numpy()[0], one.rigid.angular_momentum.numpy()[0])
    np.testing.assert_allclose(impulse_spin / .005, expected, atol=tol, rtol=0.)


@pytest.mark.host
def test_rigid_assembly_reserved_on_host_even_for_cuda() -> None:
    from miniexp.resources import DeviceMemoryInfo, HostMemoryInfo, plan_execution

    m, _, _ = _model(False)
    device = DeviceMemoryInfo("cuda:0", "cuda:0", True, 1 << 30, 1 << 30)
    with pytest.raises(MemoryError, match="host RAM"):
        plan_execution(m, [], device=device.device, _device_mem_override=device,
                       _host_mem_override=HostMemoryInfo(1, 1))


def test_rotating_member_work_uses_its_chord(config: SolverConfig) -> None:
    m = Model()
    m.add_nodes([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.]])
    m.add_point_mass([1, 2, 3, 4], 1.)
    m.add_rigid_body(1, 0, [1, 2, 3, 4])
    m.add_inivel([0], wz=1.)
    m.add_load([1], fx=1.)
    m.output = OutputRequest(t_end=.5, dt_max=.5)
    result = Solver(m, config).run()
    tol = 5.e-5 if config.precision == "float32" else 1.e-9
    dx = .03125 - 2. / 17.
    assert result.x[1, 0] - result.x0[1, 0] == pytest.approx(dx, abs=tol)
    assert result.energy_history.records[-1].external_work == pytest.approx(dx, abs=tol)


def _contact_probe(side: float, plane: float, gap: float, law: str, *, moving_main: bool = False) -> Model:
    m = Model()
    main = m.add_nodes([[-2., -2., plane], [2., -2., plane], [2., 2., plane], [-2., 2., plane]])
    z = plane + side * 1.1 * gap
    members = m.add_nodes([[1., 0., z], [-1., 0., z], [0., 1., z], [0., -1., z]])
    ref = m.add_node(0., 0., z)
    m.add_point_mass(np.r_[main, members], 1.)
    m.add_rigid_body(1, ref, members)
    m.add_bc(main, True, True, not moving_main)
    if moving_main:
        m.add_inivel(main, vz=1.)
    m.add_bc([ref], True, True, False, True, True, True)
    m.add_curve(1, [0., .02], [-side, -side])
    m.add_motion([ref], 2, 1, kind="velocity")
    m.add_contact(PenaltyContact(ContactSurfaceSpec(segments=[main]), [4], gap_min=gap,
                                 stiffness=1000., vis_n=0., vis_t=0., penalty_law=law))
    return m


@pytest.mark.parametrize("side", [-1., 1.])
def test_prescribed_sweep_approaches_both_sides(config: SolverConfig, side: float) -> None:
    m = _contact_probe(side, 0., .001, "linear")
    z = side * .0011
    m.output = OutputRequest(t_end=.02, dt_max=.02, max_cycles=1)
    solver = Solver(m, config)
    result = solver.run()
    assert .5 * abs(z) <= side * result.x[4, 2] + 1.e-9 < .001
    assert result.final_time == pytest.approx(.00055, rel=2.e-5)


def test_centroid_member_cancellation_keeps_geometry(config: SolverConfig) -> None:
    m = Model()
    ref = m.add_node(10., 10., 10.)
    nodes = m.add_nodes(.1 * np.vstack((np.eye(3), -np.eye(3), np.zeros(3))))
    m.add_point_mass(nodes, 1.)
    m.add_rigid_body(1, ref, nodes)
    m.add_inivel([ref], wz=.25)
    m.output = OutputRequest(t_end=.1, dt_max=.001)
    result = Solver(m, config).run()
    np.testing.assert_array_equal(result.x[ref], result.x[nodes[-1]])
    np.testing.assert_array_equal(result.v[ref], result.v[nodes[-1]])


@pytest.mark.parametrize("plane", [0., 16.])
@pytest.mark.parametrize("law, expected", [("linear", .00015), ("hyperbolic_gap", .00015 / .85)])
def test_microgap_requires_representable_positions(config: SolverConfig, plane: float, law: str, expected: float) -> None:
    m = _contact_probe(1., plane, 1.e-6, law)
    m.output = OutputRequest(t_end=.25e-6, dt_max=.05e-6)
    if plane and config.precision == "float32":
        with pytest.raises(ValueError, match="contact gap"):
            Solver(m, config)
        return
    solver = Solver(m, config)
    result = solver.run()
    assert result.reached_t_end
    assert solver.contact_normal_force.numpy()[4, 2] == pytest.approx(expected, rel=2.e-5)


@pytest.mark.parametrize("moving_main", [False, True])
def test_moving_surface_exhausts_gap_resolution(device: str, moving_main: bool) -> None:
    config = SolverConfig(device=device, precision="float32", allow_cpu_fallback=False)
    # Place the moving endpoint one 50 ns drift below the packing boundary.
    gap = 1.e-6
    limit = gap / (2048. * np.finfo(np.float32).eps)
    plane = limit - .025e-6
    if not moving_main:
        plane += 1.1 * gap
    m = _contact_probe(-1., plane, gap, "linear", moving_main=moving_main)
    m.output = OutputRequest(t_end=.05e-6, dt_max=.05e-6)
    solver = Solver(m, config)
    with pytest.raises(RuntimeError, match="lost geometry|gap precision"):
        solver.run()


def test_reject_unresolved_principal_spin(config: SolverConfig) -> None:
    m, _, _ = _model(True)
    m.add_inivel([0], wz=300.)
    m.output = OutputRequest(t_end=.01, dt_max=.01)
    with pytest.raises(RuntimeError, match="spin step"):
        Solver(m, config).run()


def test_rigid_memory(config: SolverConfig) -> None:
    m, _, _ = _model(False)
    solver = Solver(m, config)
    cost = sum(a.capacity for a in vars(solver.rigid).values() if isinstance(a, wp.array))
    baseline = Model()
    baseline.add_nodes(m.nodes)
    baseline.output = m.output
    extra = solver.resource_plan.estimate.nodal_bytes - estimate_model_memory(baseline, [], config.precision).nodal_bytes
    assert extra == cost == 12 * m.num_nodes + 32 * 5 + 484


@pytest.mark.host
@pytest.mark.parametrize("case, reason", [
    ("same", "overlap"), ("duplicate", "duplicates"), ("reference", "reference"),
    ("mass", "massless"), ("partial", "complete"), ("velocity", "initial velocity"),
    ("bc_group", "duplicate constraint"), ("bc_repeat", "duplicate constraint"),
    ("dependent", "dependent"), ("axis", "rotations fixed"), ("rotation", "entirely"),
])
def test_fail_before_device_allocation(case: str, reason: str) -> None:
    model, _, _ = _model(True)
    if case == "same":
        model.add_rigid_body(2, 0, [1, 2, 3])
    if case == "duplicate":
        model.rigid_bodies[0].node_indices[1] = 1
    if case == "reference":
        model.rigid_bodies[0].node_indices[0] = 0
    if case == "mass":
        model.add_point_mass([0], 1.)
    if case == "partial":
        model.rigid_bodies.clear()
        model.add_rigid_body(1, 0, [1, 2, 3])
    if case == "velocity":
        model.add_inivel([1], wz=.1)
    if case == "dependent":
        model.add_bc([2], fix_x=True)
    if case == "bc_group":
        model.add_bc([0, 0], fix_rx=True, fix_ry=True, fix_rz=True)
    if case == "bc_repeat":
        model.add_bc([0], fix_rx=True, fix_ry=True, fix_rz=True)
        model.add_bc([0], fix_ry=True)
    if case == "axis":
        model.add_bc([0], fix_y=True)
    if case == "rotation":
        model.add_bc([0], fix_rx=True)
    with pytest.raises(ValueError, match=reason):
        model.validate()


def test_large_absolute_origin_cannot_change_inertia(config: SolverConfig) -> None:
    from miniexp.model.rigid import mass_properties

    points = np.array([[0., 1., 0.], [2., 0., 0.], [0., -1., 0.], [2., 0., 1.]])
    points[:, 0] += 2. ** 53
    _, _, tensor, _ = mass_properties(points, np.ones(4))
    assert tensor[2, 2] == 6.
    m = Model()
    ref = m.add_node(0., 0., 0.)
    nodes = m.add_nodes(points)
    m.add_point_mass(nodes, 1.)
    m.add_rigid_body(1, ref, nodes)
    with pytest.raises(ValueError, match="geometry"):
        Solver(m, config)


def test_sub_ulp_tool_size_fails_on_last_drift(config: SolverConfig) -> None:
    m, _, _ = _model(True, scale=1.e-6)
    m.add_inivel([0], vx=4000.)
    m.output = OutputRequest(t_end=.01, dt_max=.01)
    with pytest.raises(RuntimeError, match="lost geometry"):
        Solver(m, config).run()


def test_reject_singular_inertia_or_massless_members(config: SolverConfig) -> None:
    m = Model()
    m.add_nodes([[0., 0., 0.], [0., 0., 0.], [0., 1., 0.], [0., 2., 0.]])
    m.add_point_mass([1, 2], 1.)
    m.add_rigid_body(1, 0, [1, 2, 3])
    with pytest.raises(ValueError, match="positive assembled masses"):
        Solver(m, config)
    m.add_point_mass([3], 1.)
    with pytest.raises(ValueError, match="singular"):
        Solver(m, config)
