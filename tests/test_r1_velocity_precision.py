# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Translational kicks, relative kinematics and work on the staggered grid.

OpenCourant engine/source/assembly/velocity.F, engine/source/engine/resol.F
and engine/source/constraints/general/rwall/rgwall.F.
"""

import numpy as np
import pytest
import warp as wp

from miniexp import Model, OutputRequest, Solver, SolverConfig, STATUS_LOAD_NUMERICS
from miniexp.model import ContactSurfaceSpec, PenaltyContact
from miniexp.solver import ENERGY_CONTACT_FRICTION, ENERGY_CONTACT_NORMAL

pytestmark = pytest.mark.parametrize("precision", ["float32", "float64"])


def _particle(mass: float, speed: float, height: float = 0.) -> Model:
    model = Model()
    model.add_node(0., 0., height)
    model.add_point_mass([0], mass)
    model.add_inivel([0], vz=speed)
    model.output = OutputRequest(t_end=1., dt_max=1.)
    return model


def _solver(model: Model, device: str, precision: str) -> Solver:
    return Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))


def test_massive_node_sub_ulp_kicks(device: str, precision: str) -> None:
    mass, dt, steps = 5.e5, 2.**-10, 2048
    force = mass * 2.**-16
    model = _particle(mass, 5.)
    model.add_load([0], fz=force)
    model.output = OutputRequest(t_end=steps * dt, dt_max=dt)
    result = _solver(model, device, precision).run()
    assert result.reached_t_end and result.cycles == steps
    # Each full kick is 1/32 of a float32 ulp at 5 m/s. The first is half.
    impulse = force * (steps - .5) * dt
    assert mass * (result.v[0, 2] - 5.) == impulse


@pytest.mark.parametrize("mass,speed,height,acceleration,impulse", [
    (5.e5, -5.0000002, 0., 0., 2500000.1),
    (2.**19, -5. - 2.**-23, 2.**-24, 10., .03125),
    (1., -3., 1., 2., 1.),
    (1., -.7, 0., 0., .7),
])
def test_wall_projection(device: str, precision: str, mass: float, speed: float,
                         height: float, acceleration: float, impulse: float) -> None:
    model = _particle(mass, speed, height)
    model.add_rwall((0., 0., 0.), (0., 0., 1.))
    if acceleration:
        model.add_load([0], fz=mass * acceleration)
    result = _solver(model, device, precision).run()
    assert result.cycles == 1 and result.reached_t_end
    assert result.x[0, 2] == 0.
    assert result.v[0, 2] == -height
    normal, friction = result.rwall_impulses[1]
    assert normal[2] == mass * (-height - (speed + .5 * acceleration))
    assert abs(normal[2] - impulse) <= np.spacing(impulse)
    np.testing.assert_array_equal(friction, 0.)
    first, last = result.energy_history.records
    # The first kick spans dt/2. Its load impulse and the wall impulse
    # share the same midpoint velocity. Recorded load work uses the full
    # drift dt*v_new, which differs by O(dt) on the staggered grid.
    load_work = (.5 * mass * acceleration) * (.5 * (speed + result.v[0, 2]))
    assert last.external_work == mass * acceleration * result.v[0, 2]
    balance = last.kinetic_energy - first.kinetic_energy - last.rwall_normal_work - load_work
    assert abs(balance) <= 2 * np.spacing(first.kinetic_energy)


def test_displacement_knot_is_integrated_once(device: str, precision: str) -> None:
    model = _particle(1., 0.)
    model.add_curve(1, [0., .1, .100000001, .2], [0., 0., 1., 1.])
    model.add_motion([0], 2, 1, kind="displacement")
    model.add_node_history([0], ("displacement_z",))
    model.output = OutputRequest(t_end=.2, dt_max=.1, dt_history=.1)
    result = _solver(model, device, precision).run()
    assert result.reached_t_end and result.cycles == 2
    np.testing.assert_array_equal([s.displacement[2] for s in result.node_history], [0., 0., 1.])


def test_balanced_force_across_window_event(device: str, precision: str) -> None:
    from test_m9_contact import _probe, _SQUARE

    model = _probe((0., 0., 0.), vertices=np.array(_SQUARE) - [0., 0., .0625])
    model.add_load([4], fz=-8.)
    main = model.add_nodes(np.array(_SQUARE) - [0., 0., 2.**-33])
    model.add_point_mass(main, 1.)
    model.add_bc(main, True, True, True)
    model.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=[main]), [4], gap_min=2.**-34, stiffness=128.,
        penalty_law="linear", vis_n=0., vis_t=0., t_start=.05,
    ))
    model.output = OutputRequest(t_end=.1, dt_max=.05)
    result = _solver(model, device, precision).run()
    assert result.reached_t_end and result.cycles == 2
    np.testing.assert_array_equal(result.v, 0.)
    assert result.x[4, 2] == 0. > result.x[main, 2].max()
    assert not result.contact_deactivations


@pytest.mark.parametrize("adjacent_events", [False, True])
def test_stationary_wall_residual(device: str, precision: str, adjacent_events: bool) -> None:
    from test_m9_contact import _probe

    if adjacent_events:
        start = .0008
        model = _probe((0., 0., 1.1), t_start=start, t_stop=np.nextafter(start, np.inf))
        model.output = OutputRequest(t_end=.002, dt_min_abort=1.e-22)
        node = 4
    else:
        model = _particle(1., 0., 1.1)
        model.output = OutputRequest(t_end=1.e-15)
        node = 0
    model.add_rwall((0., 0., 1.1), (0., 0., 1.), node_indices=[node])
    result = _solver(model, device, precision).run()
    assert result.reached_t_end and result.cycles == (3 if adjacent_events else 1)
    assert result.v[node, 2] == 0.
    assert result.x[node, 2] == np.dtype(precision).type(1.1)
    np.testing.assert_array_equal(result.rwall_impulses[1], 0.)
    assert result.energy_history.records[-1].rwall_normal_work == 0.


@pytest.mark.parametrize("mass,speed,height", [
    (1., -2.**-24, 2.**30),
    (2.**800, -2.**-600, 0.),
    (2.**-1022, -2.**513, 0.),
])
def test_touching_wall_impulse_and_work(
    device: str, precision: str, mass: float, speed: float, height: float,
) -> None:
    model = _particle(mass, speed, height)
    model.add_rwall((0., 0., height), (0., 0., 1.))
    result = _solver(model, device, precision).run()
    assert result.reached_t_end and result.cycles == 1
    assert result.x[0, 2] == height and result.v[0, 2] == 0.
    assert result.rwall_impulses[1][0][2] == -mass * speed
    first, last = result.energy_history.records
    assert last.rwall_normal_work == last.kinetic_energy - first.kinetic_energy == -.5 * (mass * speed) * speed


@pytest.mark.parametrize("support", ["driven", "fixed", "fixed_with_load"])
def test_rigid_window_resultant(device: str, precision: str, support: str) -> None:
    from test_m9_contact import _probe

    # The 8 N contact acts only over the following half interval, giving
    # 4 + 2^-23 N at the reference, below one float32 ulp at 4 N.
    kick = 1 / 128
    start, end = kick * (1. - 2.**-25), 2 * kick
    model = _probe((0., 0., .0625), t_start=start)
    members = model.add_nodes([(1., 0., .0625), (0., 1., .0625), (1., 1., .0625)])
    model.add_point_mass(members, 1.)
    ref = model.add_node(.5, .5, .0625)
    model.add_rigid_body(1, ref, [4, *members])
    driven = support == "driven"
    model.add_bc([ref], True, True, not driven, True, True, True)
    if driven:
        # Four unit masses accelerating at 1 m/s² require exactly 4 N.
        model.add_curve(1, [0., start, (start + end) / 2, end], [0., 0., kick, kick])
        model.add_motion([ref], 2, 1, kind="velocity")
    elif support == "fixed_with_load":
        model.add_curve(1, [0., start, end], [0., 1., 1.])
        model.add_load([ref], fz=-4., curve_id=1)
    model.add_node_history([ref], ("reaction_z",))
    model.output = OutputRequest(t_end=end)
    result = _solver(model, device, precision).run()
    assert result.reached_t_end and result.cycles == 2
    last = result.node_history[-1]
    reaction = -(4. + 2.**-23) if support == "fixed" else -2.**-23
    assert last.reaction[2] == reaction
    assert last.impulse[2] == reaction * kick
    assert last.work[2] == (reaction * kick * (end - start) if driven else 0.)


def test_opposite_contact_impulses(device: str, precision: str) -> None:
    mass, speed = 2.**23, 5. + 2.**-24
    model = Model()
    model.add_nodes([(0., 0., 0.), (1., 0., 0.)])
    model.add_point_mass([0, 1], mass)
    model.add_inivel([0, 1], vx=speed, vz=speed)
    model.output = OutputRequest(t_end=1.)
    solver = _solver(model, device, precision)
    normal = np.array([[0., 0., 1.], [0., 0., -1.]])
    tangent = normal[:, ::-1].copy()
    before = wp.clone(solver.v)
    solver.v.assign(before.numpy() + (normal + tangent) / mass)
    wp.launch(solver._kernels["accumulate_contact_work"], dim=2, device=device, inputs=[
        wp.array(normal, dtype=wp.vec3d, device=device), wp.array(tangent, dtype=wp.vec3d, device=device),
        solver.mass, before, solver.v, wp.float64(1.), solver.energy_buf, solver.x, solver.status_buf,
    ])
    energy = solver.energy_buf.numpy()
    assert energy[ENERGY_CONTACT_NORMAL] == energy[ENERGY_CONTACT_FRICTION] == 1. / mass


def test_unloaded_velocity_is_bitwise_stationary(device: str, precision: str) -> None:
    speed = 2.**-24 + 2.**-52
    model = _particle(1., speed)
    model.add_curve(1, [0., 1.], [1., 0.])
    model.add_load([0], fz=2., curve_id=1)
    model.add_node_history([0], ("velocity_z",))
    model.output = OutputRequest(t_end=5., dt_max=1., dt_history=1.)
    result = _solver(model, device, precision).run()
    velocities = np.array([s.velocity[2] for s in result.node_history])
    assert len(velocities) == 6 and velocities[0] == speed
    np.testing.assert_array_equal(velocities[1:].view(np.uint64), np.float64(1. + speed).view(np.uint64))


@pytest.mark.parametrize("origin,speed,steps", [(1.e5, 1.e-12, 1000), (2.**30, 2.**-24, 8)])
def test_compensated_drift_at_large_origin(
    device: str, precision: str, origin: float, speed: float, steps: int,
) -> None:
    model = _particle(1., speed, origin)
    model.add_curve(1, [0., steps], [speed, speed])
    model.add_motion([0], 2, 1, kind="velocity")
    model.add_node_history([0], ("displacement_z",))
    model.output = OutputRequest(t_end=float(steps), dt_max=1.)
    result = _solver(model, device, precision).run()
    assert result.reached_t_end and result.cycles == steps
    drift = result.node_history[-1].displacement[2]
    if steps == 8:
        assert drift == steps * speed
    else:
        # Each addition to the residual can round once at storage precision.
        assert drift == pytest.approx(steps * speed, rel=steps * float(np.finfo(precision).eps), abs=0.)


def test_stationary_component_preserves_packed_coordinate(device: str, precision: str) -> None:
    from m10_replay import ReplaySolver

    model = _particle(1., 0., 1.)
    model.add_inivel([0], vy=1.)
    # A single drift just over half an ulp leaves an odd float32 coordinate
    # with a residual that rounds to the midpoint. Repacking it flips a bit.
    speed = 2.**-24 + 2.**-51
    model.add_curve(1, [0., .5, 1.5, 3.], [speed, speed, 0., 0.])
    model.add_motion([0], 2, 1, kind="velocity")
    model.output = OutputRequest(t_end=3., dt_max=1.)
    solver = ReplaySolver(model, SolverConfig(
        device=device, precision=precision, allow_cpu_fallback=False, energy_log_every=1,
    ))
    samples = []

    def observe(t: float, x: np.ndarray, error: np.ndarray) -> None:
        if t > 0.:
            samples.append((x[0, 2].tobytes(), error[0, 2].tobytes()))

    result = solver.replay(observe, x=solver.x, error=solver._drift_error)
    assert result.reached_t_end and result.cycles == len(samples) == 3
    assert result.x[0, 1] == 3. and result.v[0, 2] == 0.
    assert samples[0] == samples[1] == samples[2]


@pytest.mark.parametrize("end", [1., 2.])
def test_bare_particle_overflow_at_final_or_intermediate_sync(
    device: str, precision: str, end: float,
) -> None:
    if precision == "float32":
        model = _particle(1., 1.e39)
    else:
        # Keep the initial kinetic energy finite while overflowing x + dt*v.
        model = _particle(1.e-307, 1.1e307, 1.7e308)
    model.output = OutputRequest(t_end=end, dt_max=1.)
    solver = _solver(model, device, precision)
    with pytest.raises(RuntimeError, match="Nonfinite"):
        solver.run()
    assert solver.last_status_code == STATUS_LOAD_NUMERICS


def test_extreme_mass_and_acceleration(device: str, precision: str) -> None:
    solver = _solver(_particle(1.e50, 1.e-50), device, precision)
    result = solver.run()
    # A float32 position cannot resolve this drift, but momentum remains finite.
    assert result.v[0, 2] == 1.e-50
    assert solver.compute_linear_momentum()[2] == 1.
    assert result.x[0, 2] == (0. if precision == "float32" else 1.e-50)

    model = _particle(2.**50, 0.)
    model.add_load([0], fz=2.**-110)
    model.output = OutputRequest(t_end=2.**40)
    solver = _solver(model, device, precision)
    result = solver.run()
    assert solver.a.numpy()[0, 2] == 2.**-160
    assert result.v[0, 2] == 2.**-121
    assert result.x[0, 2] == 2.**-81


def test_mixed_translation_and_spin_energy(device: str, precision: str) -> None:
    from test_m11_rotational import _shells

    model = _shells(0.)
    speed, spin = 5. + 2.**-23, 2.
    model.add_inivel(range(model.num_nodes), vx=speed, wy=spin)
    solver = _solver(model, device, precision)
    assert solver.omega.dtype == solver.prec.wp_vec3
    translation = .5 * solver.mass.numpy().sum() * speed**2
    rotation = .5 * solver.rot_mass.numpy().sum() * spin**2
    assert rotation > 0.
    assert solver.compute_kinetic_energy() == pytest.approx(translation + rotation, rel=2.e-15)


@pytest.mark.parametrize("height,quad_offset", [(2.**-23, 2.**-23), (2.**-24, 0.)])
def test_swept_sub_ulp_closing_speed(
    device: str, precision: str, height: float, quad_offset: float,
) -> None:
    from test_m9_contact import _probe

    model = _probe((0., 0., height), gap_min=height / 2)
    model.bcs.clear()
    model.add_inivel(range(4), vz=5. + quad_offset)
    model.add_inivel([4], vz=5. + quad_offset - 2. * height)
    # At H=1 the common half-kick removes 5 m/s. Losing the relative
    # speed in prediction would allow the slave to pass through the quad.
    model.add_load(range(5), fz=-10.)
    model.output = OutputRequest(t_end=1., max_cycles=1)
    solver = _solver(model, device, precision)
    result = solver.run()
    assert result.cycles == 1 and result.terminated_by_max_cycles
    assert 0. < result.final_time <= .25  # half-clearance limit in i7for3.F
    assert result.x[4, 2] > result.x[:4, 2].max()
    assert result.v[4, 2] - result.v[0, 2] == -2. * height
    assert not result.contact_deactivations

    model.output = OutputRequest(t_end=1.)
    result = _solver(model, device, precision).run()
    assert result.reached_t_end and result.final_time == 1.
    assert result.x[4, 2] > result.x[:4, 2].max()
    assert not result.contact_deactivations


@pytest.mark.parametrize("rotational", [False, True])
def test_uniform_translation_tied_work(device: str, precision: str, rotational: bool) -> None:
    from test_m11_rotational import _shells
    from test_m11_solver import _patch

    model = _shells(.125) if rotational else _patch()
    speed = 5. + 2.**-23
    model.add_inivel(range(model.num_nodes), vz=speed)
    # Oppose the secondary load at its interpolation weights. A force
    # parallel to the shell offset contributes no lever-arm moment.
    if rotational:
        model.add_load([4], fz=4.)
        model.add_load([1], fz=-3.)
        model.add_load([2], fz=-1.)
    else:
        model.add_load([10], fz=4.)
        model.add_load([4, 5, 6, 7], fz=-1.)
    model.output = OutputRequest(t_end=1 / 128, dt_max=1 / 128)
    result = _solver(model, device, precision).run()
    assert result.cycles == 1 and result.reached_t_end
    np.testing.assert_array_equal(result.v[:, 2], speed)
    record = result.energy_history.records[-1]
    assert record.tied_work == record.external_work == 0.
    assert record.effective_balance_error == 0.


def test_rigid_member_acceleration_every_kick(device: str, precision: str) -> None:
    from m10_replay import ReplaySolver
    from test_m12b_rigid import _model

    model, _, masses = _model(False)
    model.add_inivel([0], vx=5.)
    model.add_load([0], fx=masses.sum())
    dt = 2.**-22
    model.output = OutputRequest(t_end=8 * dt, dt_max=dt)
    solver = ReplaySolver(model, SolverConfig(
        device=device, precision=precision, allow_cpu_fallback=False, energy_log_every=1,
    ))
    samples = []

    def observe(t: float, a: np.ndarray) -> None:
        if t > 0.:
            samples.append(a[:, 0])

    result = solver.replay(observe, a=solver.a)
    assert result.reached_t_end and len(samples) == result.cycles == 8
    np.testing.assert_array_equal(samples, 1.)
    np.testing.assert_array_equal(result.v[:, 0], 5. + 7.5 * dt)


@pytest.mark.parametrize("translation", [0., 5.])
def test_sub_ulp_penalty_friction(device: str, precision: str, translation: float) -> None:
    from test_m9_contact import _probe

    model = _probe((0., 0., .0625), stiffness=128., vis_t=.5, friction_coeff=.4)
    model.bcs.clear()
    slip = 2.**-22
    model.add_inivel(range(4), vx=translation)
    model.add_inivel([4], vx=translation + slip)
    dt = 1 / 128
    model.output = OutputRequest(t_end=dt)
    result = _solver(model, device, precision).run()
    assert result.cycles == 1 and result.reached_t_end
    # Recover the initial traction from the first half-kick of the unit
    # mass. Final synchronization has already refreshed the force arrays.
    force = (result.v[4, 0] - (translation + slip)) / (.5 * dt)
    assert force == -.5 * np.sqrt(2. * 128.) * slip


@pytest.mark.parametrize("case", ["bare", "contact", "walls", "tied", "rigid"])
def test_resident_memory(device: str, precision: str, case: str) -> None:
    from test_m9_runtime import _plates
    from test_m11_solver import _patch
    from test_m12b_rigid import _model
    from warp._src import context

    if case == "contact":
        model = _plates(2, "viscous")
    elif case == "tied":
        model = _patch()
    elif case == "rigid":
        model, _, _ = _model(False)
    else:
        model = Model()
        model.add_node(0., 0., 0.)
        model.add_point_mass([0], 1.)
        model.output = OutputRequest(t_end=1., dt_max=1.)
        if case == "walls":
            model.add_rwall((0., 0., 0.), (0., 0., 1.))
            model.add_rwall((0., 0., 0.), (1., 0., 0.))

    solver = _solver(model, device, precision)
    assert solver.v.dtype == solver.a.dtype == wp.vec3d
    owners = [solver, solver.rigid, solver.tied, *solver.rwall_states]
    # Tied nodes need exterior elements. Solid blocks reserve the largest
    # material and failure structs even when this elastic pair uses less.
    reserved = 0
    for _, block in solver.block_states:
        owners.append(block)
        packed = block.mat_params_arr.capacity + block.fail_params_arr.capacity
        allowance = (31 + 6) * np.dtype(precision).itemsize * len(block.block.materials)
        assert packed <= allowance
        reserved += allowance - packed
    native = 0
    if case == "walls":
        assert solver._rwall_v_ref.dtype == wp.vec3d
    if case == "contact":
        assert solver._contact_v_start.dtype == wp.vec3d
        state, = solver.contact_states
        surface = state.surface
        owners.extend([state, surface])
        # Measure private BVH storage on a warmed stream. The device-neutral
        # planner reserves CUDA's int32 refit counter per tree node on CPU too.
        with wp.ScopedMemoryTracker("R1 BVH", print=False) as tracker:
            tracker.clear()
            tree = wp.Bvh(surface.lower, surface.upper)
            tree.rebuild()
            wp.synchronize_device(device)
            native = context.runtime.core.wp_alloc_tracker_get_current_bytes()
        assert native > 0
        if device == "cpu":
            native += 4 * (2 * surface.count - 1)

    # Effective masses and contact history can alias other live arrays.
    live = {a.ptr: a.capacity for obj in owners if obj is not None
            for a in vars(obj).values() if isinstance(a, wp.array)}
    plan = solver.resource_plan.estimate
    assert plan.total_bytes - plan.temp_init_bytes == sum(live.values()) + native + reserved
