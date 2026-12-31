# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Analytic TYPE24/25 force, energy, stability and ownership probes.

OpenCourant engine/source/interfaces/int24/i24cor3.F, int24/i24for3.F,
int25/i25cor3.F, int25/i25for3.F, int25/i25ass3.F and
starter/source/interfaces/inter3d1/remn_self24.F.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

from m10_replay import ReplaySolver
from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, PenaltyContact,
    ShellProperty, SolidProperty, Solver, SolverConfig, STATUS_CONTACT_NUMERICS, STATUS_OK,
)


@pytest.fixture(params=["type24", "type25"])
def formulation(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(params=["float32", "float64"])
def config(request: pytest.FixtureRequest, device: str) -> SolverConfig:
    return SolverConfig(device=device, precision=request.param, allow_cpu_fallback=False)


def _tol(config: SolverConfig) -> float:
    return 1.e-5 if config.precision == "float32" else 1.e-10


def _contact(formulation: str, main: int = 1, **options) -> PenaltyContact:
    return PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[main]), symmetric=True, formulation=formulation,
        penalty_law="linear", **options,
    )


def _probe(model: Model, config: SolverConfig, *, horizon: float = 0.) -> Solver:
    model.output = OutputRequest(t_end=1., cfl=1.)
    solver = Solver(model, config)
    solver.dt_min_buf.fill_(1.e4)
    solver._launch_contacts(0, 0., 0., horizon)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    for array in (solver.f, solver.contact_normal_force, solver.contact_friction_force,
                  solver.nodal_k_contact, solver._contact_kc, solver.dt_min_buf,
                  solver.contact_states[0].elastic_energy):
        assert np.isfinite(array.numpy()).all()
    return solver


def _square(z: float) -> np.ndarray:
    return np.array([[-1., -1., z], [1., -1., z], [1., 1., z], [-1., 1., z]])


def _plates(
    formulation: str, *, swap: bool = False, triangles: bool = False,
    opposing: bool = True, units: tuple[float, float, float] = (1., 1., 1.), **options,
) -> Model:
    """Unit multipliers convert SI numbers to the chosen working system."""
    m, length, t = units
    model = Model()
    model.add_property(ShellProperty(1, thickness=.125 * length, n_ipts=2))
    for pid, z, young in ((1, 0., 128.), (2, .09375, 384.)):
        model.add_material(ElasticMaterial(
            pid, "plate", 8. * pid * m / length**3, E=young * m / (length * t**2), nu=.25,
        ))
        model.add_part(Part(pid, "plate", pid, 1))
        nodes = model.add_nodes(_square(z) * length)
        rows = nodes[[[0, 1, 2], [0, 2, 3]]] if triangles else nodes[None, :]
        if pid == 2 and opposing:
            rows = rows[:, ::-1]
        model.add_elements("tri3" if triangles else "shell4", pid, rows)
    a, b = (2, 1) if swap else (1, 2)
    model.add_contact(_contact(formulation, a, secondary_surface=ContactSurfaceSpec(part_ids=[b]),
                               **options))
    return model


@pytest.mark.parametrize(("options", "k"), [
    ({"stiffness_mode": 0}, 32.), ({"stiffness_mode": 1}, 32.),
    ({"stiffness_mode": 2}, 32.), ({"stiffness_mode": 3}, 48.),
    ({"stiffness_mode": 4}, 16.), ({"stiffness_mode": 5}, 12.),
    ({"stiffness_mode": 5, "stiffness_min": 20.}, 20.),
    ({"stiffness_mode": 3, "stiffness_max": 40.}, 40.),
    ({"stiffness": 16.}, 32.),
])
def test_pair_stiffness_ownership_and_swap(
    config: SolverConfig, formulation: str, options: dict, k: float,
) -> None:
    # tE = 16, 48. Modes 0/1 apply a dimensionless live-node factor,
    # giving (16 + 48)/2, never 16*48. Absolute stiffness is per direction.
    p = .125 - .09375
    expected = np.repeat([-k * p, k * p], 4)
    for swap in (False, True):
        solver = _probe(_plates(formulation, swap=swap, vis_n=0., **options), config)
        fn = solver.contact_normal_force.numpy()
        np.testing.assert_allclose(fn[:, 2], expected, rtol=_tol(config))
        np.testing.assert_array_equal(fn[:, :2], 0.)
        np.testing.assert_allclose(fn.sum(axis=0), 0., atol=_tol(config))
        np.testing.assert_array_equal(solver.contact_friction_force.numpy(), 0.)
        np.testing.assert_allclose(solver.nodal_k_contact.numpy(), k, rtol=_tol(config))
        energy = solver.contact_states[0].elastic_energy.numpy().item()
        assert energy == pytest.approx(4 * .5 * k * p**2, rel=_tol(config))


@pytest.mark.parametrize("opposing", [True, False])
def test_shell_self_contact_owns_one_physical_side(
    config: SolverConfig, formulation: str, opposing: bool,
) -> None:
    model = _plates(formulation, opposing=opposing)
    model.contacts[0] = PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1, 2]), self_contact=True, formulation=formulation,
        symmetric=True, penalty_law="linear", vis_n=0.,
    )
    solver = _probe(model, config)
    # The same physical plates as the two-set probe. A single traversal
    # includes both node populations and chooses just one side per facet.
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[:, 2], np.repeat([-1., 1.], 4))
    np.testing.assert_allclose(solver.nodal_k_contact.numpy(), 32.)
    assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(.0625)


@pytest.mark.parametrize("units", [
    pytest.param((1., 1., 1.), id="kg-m-s"),
    pytest.param((1., 1.e3, 1.e3), id="kg-mm-ms"),
    pytest.param((1.e-3, 1.e3, 1.), id="Mg-mm-s"),
    pytest.param((1.e3, 1.e3, 1.e3), id="g-mm-ms"),
])
def test_reduced_mass_damping_and_units(
    config: SolverConfig, formulation: str, units: tuple[float, float, float],
) -> None:
    m, length, t = units
    model = _plates(formulation, units=units, stiffness_mode=5)
    model.add_inivel([4, 5, 6, 7], vz=-.25 * length / t)
    solver = _probe(model, config)
    # Corner masses are 1 kg and 2 kg. Each direction owns half of 12 N/m.
    c = 2 * .05 * math.sqrt(2 * 6 * (2 / 3))
    fn = solver.contact_normal_force.numpy()[:, 2] / (m * length / t**2)
    expected = 12. * .03125 + c * .25
    np.testing.assert_allclose(fn, np.repeat([-expected, expected], 4), rtol=_tol(config))
    kc = solver._contact_kc.numpy()
    np.testing.assert_allclose(kc[:, 0] / (m / t**2), 12., rtol=_tol(config))
    np.testing.assert_allclose(kc[:, 1] / (m / t), c, rtol=_tol(config))
    dt = solver.dt_min_buf.numpy().item() / t
    assert dt > 0.
    assert 12. * dt**2 + 2 * c * dt == pytest.approx(2., rel=_tol(config))
    energy = solver.contact_states[0].elastic_energy.numpy().item() / (m * length**2 / t**2)
    assert energy == pytest.approx(4 * .5 * 12. * .03125**2, rel=_tol(config))


@pytest.mark.parametrize(("mode", "k"), [(0, 8.), (1, 8.), (2, 16.)])
def test_node_group_owns_one_direction(
    config: SolverConfig, formulation: str, mode: int, k: float,
) -> None:
    # A two-way sum alone cannot distinguish mode 2 from modes 0/1.
    # Here the secondary has a different tE but contributes no reverse pass.
    model = _plates(formulation)
    model.contacts[0] = _contact(formulation, slave_nodes=[4, 5, 6, 7], stiffness_mode=mode, vis_n=0.)
    solver = _probe(model, config)
    expected = np.repeat([-1., 1.], 4) * k * .03125
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[:, 2], expected, rtol=_tol(config))
    np.testing.assert_allclose(solver.nodal_k_contact.numpy(), k, rtol=_tol(config))


def test_independent_sheets_sum_on_one_secondary(config: SolverConfig, formulation: str) -> None:
    model = _plates(formulation)
    point = model.add_node(0., 0., .046875)
    model.add_point_mass([point], 1.)
    model.contacts[0] = PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1, 2]), slave_nodes=[point], formulation=formulation,
        symmetric=True, penalty_law="linear", vis_n=0.,
    )
    solver = _probe(model, config)
    # Equal penetrations with opposing normals and unequal stiffnesses.
    expected = np.r_[np.repeat(-8. / 4, 4), np.repeat(24. / 4, 4), 8. - 24.] * .015625
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[:, 2], expected, rtol=_tol(config))
    assert solver.nodal_k_contact.numpy()[point] == pytest.approx(32.)
    assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(.5 * 32 * .015625**2)


@pytest.mark.parametrize("speed", [0., 16.])
def test_group_to_shell_interpolation_and_coulomb(
    config: SolverConfig, formulation: str, speed: float,
) -> None:
    model = Model()
    model.add_material(ElasticMaterial(1, "plate", 8., E=128., nu=.25))
    model.add_property(ShellProperty(1, thickness=.125))
    model.add_part(Part(1, "plate", 1, 1))
    model.add_elements("shell4", 1, [model.add_nodes(_square(0.))])
    point = model.add_node(0., 0., .03125)
    model.add_point_mass([1, 2, 3, point], [1., 2., 3., 5.])
    model.add_inivel([point], vx=speed, vz=-.5)
    model.add_contact(_contact(formulation, slave_nodes=[point], friction_coeff=.25, vis_n=.125))
    solver = _probe(model, config)
    # One direction, one centroid projection. Interpolate mass with H, not H^2.
    mr = 5. * 2.5 / (5. + 2.5)
    fn = 8. * .03125 + .5 * .125 * math.sqrt(2. * 8. * mr)
    ft = -.25 * fn if speed else 0.
    weights = np.array([-.25] * 4 + [1.])[:, None]
    np.testing.assert_allclose(solver.contact_normal_force.numpy(), weights * [0., 0., fn],
                               rtol=_tol(config), atol=_tol(config))
    np.testing.assert_allclose(solver.contact_friction_force.numpy(), weights * [ft, 0., 0.],
                               rtol=_tol(config), atol=_tol(config))
    assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(.5 * 8 * .03125**2)


def _delete_triangle(solver: Solver, nodes: list[int]) -> None:
    """Inject one deletion before the solver refreshes mass and contact owners."""
    for _, state in solver.block_states:
        active = state.active.numpy().copy()
        active[np.all(np.sort(state.block.conn, axis=1) == nodes, axis=1)] = 0
        state.active.assign(active)
    status = solver.status_buf.numpy().copy()
    status[2] = 1
    solver.status_buf.assign(status)
    solver.f.zero_()
    solver._launch_contacts(1, .001, .001, .001)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    assert solver._check_status_or_raise(1, .001, .001, .001) == STATUS_OK


def test_role_gap_caps_survive_swap_and_deletion(config: SolverConfig, formulation: str) -> None:
    # i24sti3.F:262-265,731-766 and i25sti3.F:309-316,1218 cap the
    # secondary node and main facet in their current traversal roles.
    for swap in (False, True):
        model = Model()
        model.add_material(ElasticMaterial(1, "plate", 8., E=128., nu=.25))
        for pid, z, thickness in ((1, 0., .0625), (2, .09375, .1875)):
            model.add_property(ShellProperty(pid, thickness=thickness))
            model.add_part(Part(pid, "plate", 1, pid))
            nodes = model.add_nodes(_square(z))
            triangles = nodes[[[0, 1, 2], [0, 2, 3]]]
            model.add_elements("tri3", pid, triangles if pid == 1 else triangles[:, ::-1])
        a, b = (2, 1) if swap else (1, 2)
        model.add_contact(_contact(
            formulation, a, secondary_surface=ContactSurfaceSpec(part_ids=[b]),
            gap_max_secondary=.03125, gap_max_main=.09375, vis_n=0., delete_segments_on_fail=True,
        ))
        solver = _probe(model, config)
        # Only the thick main face is loaded. Its half stiffness is 12 N/m.
        expected = np.zeros_like(model.nodes)
        expected[:, 2] = np.repeat([-.375, .375], 4)
        state = solver.contact_states[0]
        np.testing.assert_allclose(solver.contact_normal_force.numpy(), expected, atol=_tol(config))
        assert state.elastic_energy.numpy().item() == pytest.approx(4 * .5 * .375 * .03125)
        _delete_triangle(solver, [0, 1, 2])
        expected[[1, 5]] = 0.
        np.testing.assert_allclose(solver.contact_normal_force.numpy(), expected, atol=_tol(config))
        assert state.elastic_energy.numpy().item() == pytest.approx(3 * .5 * .375 * .03125)


def test_shared_diagonal_and_shell_deletion(config: SolverConfig, formulation: str) -> None:
    model = _plates(formulation, triangles=True, vis_n=0., delete_segments_on_fail=True,
                    friction_coeff=.25)
    model.add_inivel([4, 5, 6, 7], vx=16.)
    solver = _probe(model, config)
    # Both triangles see vertices 0 and 2 on the diagonal. Only one may own each.
    direction = np.repeat([-1., 1.], 4)
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[:, 2], direction)
    np.testing.assert_allclose(solver.contact_friction_force.numpy()[:, 0], -.25 * direction)
    _delete_triangle(solver, [0, 1, 2])
    assert solver.mass.numpy()[1] == 0.
    direction[[1, 5]] = 0.
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[:, 2], direction)
    np.testing.assert_allclose(solver.contact_friction_force.numpy()[:, 0], -.25 * direction)
    assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(3 * .5 * .03125)


def _assert_frictionless_balance(solver: Solver) -> None:
    force = solver.contact_normal_force.numpy()
    moment = np.cross(solver.x.numpy().astype(np.float64), force)
    if solver.moment is not None:
        moment += solver.moment.numpy()
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-12)
    np.testing.assert_allclose(moment.sum(axis=0), 0., atol=1.e-12)


def _shell_junction(
    position: tuple[float, float, float], *, formulation: str = "type24",
    thickness: tuple[float, float] = (.125, .250), bend: float = 0., **options,
) -> Model:
    """Two 2 m panels. The flat step is at x=1, the bent seams at x=0."""
    model = Model()
    if bend == 0.:
        model.add_nodes(np.vstack((_square(0.), [[3., -1., 0.], [3., 1., 0.]])))
    else:
        # Keep right angles exact so that the normal orientation does not
        # depend on rounding cos(pi/2). Tilt both panels for a vertical bisector.
        if abs(bend) == 90.:
            left, right = (-2., 0.), (0., math.copysign(2., bend))
        else:
            a = math.radians(bend / 2)
            right = (2 * math.cos(a), 2 * math.sin(a))
            left = (-right[0], right[1])
        model.add_nodes([[left[0], -1., left[1]], [0., -1., 0.], [0., 1., 0.],
                         [left[0], 1., left[1]], [right[0], -1., right[1]], [right[0], 1., right[1]]])
    model.add_material(ElasticMaterial(1, "plate", 8., E=128., nu=.25))
    for pid, row in enumerate(([0, 1, 2, 3], [1, 4, 5, 2]), start=1):
        model.add_property(ShellProperty(pid, thickness=thickness[pid - 1]))
        model.add_part(Part(pid, "plate", 1, pid))
        model.add_elements("shell4", pid, [row])
    if abs(bend) == 90.:
        # A selected corner of a secondary shell supplies the other .1 m
        # half-gap. Only this corner participates in the directed probe.
        model.add_part(Part(3, "secondary", 1, 1))
        nodes = model.add_nodes(np.asarray(position) + [[1., 0., 0.], [1., 1., 0.],
                                                       [0., 1., 0.], [0., 0., 0.]])
        model.add_elements("shell4", 3, [nodes])
        point = nodes[-1]
    else:
        point = model.add_node(*position)
        model.add_point_mass([point], 1.)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(part_ids=[1, 2]), slave_nodes=[point], formulation=formulation,
        symmetric=True, penalty_law="linear", vis_n=0., **options,
    ))
    return model


@pytest.mark.parametrize("z", [1 / 32, 95 / 1024])
def test_shell_offset_vs_interpolated_gap(config: SolverConfig, formulation: str, z: float) -> None:
    model = _shell_junction((0., 0., z), formulation=formulation, delete_segments_on_fail=True)
    point = model.num_nodes - 1
    solver = _probe(model, config)
    # At the shared edge the thicker shell supplies the larger vertex gap.
    # TYPE24 projects onto z = 3/32 + x/32. TYPE25 keeps the physical
    # normal and interpolates 3/32 at the center of the unshifted quad.
    slope = 1 / 32 if formulation == "type24" else 0.
    expected = 8. * (3 / 32 - z) * np.array([-slope, 0., 1.]) / (1 + slope**2)
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[point], expected,
                               atol=_tol(config), rtol=_tol(config))
    _assert_frictionless_balance(solver)
    # Between the old interpolated offset and the surviving thin face,
    # deletion must release the point even though its closest facet survives.
    positions = solver.x.numpy().copy()
    positions[point, 2] = .078125
    solver.x.assign(positions)
    for _, state in solver.block_states:
        active = state.active.numpy().copy()
        active[state.block.part_ids == 2] = 0
        state.active.assign(active)
    status = solver.status_buf.numpy().copy()
    status[2] = 1
    solver.status_buf.assign(status)
    solver.f.zero_()
    assert solver._check_status_or_raise(1, .001, .001, .001) == STATUS_OK
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    assert solver.contact_states[0].elastic_energy.numpy().item() == 0.


def test_offset_bisector_rebound(config: SolverConfig) -> None:
    # At 0.1 s the point reaches the crease. With k=64 N/m and m=1 kg,
    # the half-period is pi/8 s and peak compression is 0.005/8 m.
    model = _shell_junction((0., 0., .063), bend=5., thickness=(.125, .125), stiffness=64.)
    point = model.num_nodes - 1
    model.add_bc(np.arange(point), fix_x=True, fix_y=True, fix_z=True)
    model.add_inivel([point], vz=-.005)
    model.output = OutputRequest(t_end=.6, dt_max=.002)
    config.energy_log_every = 1
    solver = ReplaySolver(model, config)
    samples = []

    def observe(time: float, x: np.ndarray, normal: np.ndarray, potential: np.ndarray) -> None:
        samples.append((x[point, 2], normal[point, 2], potential[0]))

    result = solver.replay(observe, x=solver.x, normal=solver.contact_normal_force,
                           potential=solver.contact_states[0].elastic_energy)
    assert result.reached_t_end and result.status_code == STATUS_OK
    radius, force, energy = np.asarray(samples).T
    assert force.min() >= 0. and force[-1] == energy[-1] == 0.
    assert .0625 - radius.min() == pytest.approx(.005 / 8, rel=.01)
    assert force.max() == pytest.approx(.04, rel=.01)
    assert energy.max() == pytest.approx(.5 * .005**2, rel=.01)
    assert radius[-1] > .0625
    assert result.v[point, 2] == pytest.approx(.005, rel=.01)


def test_offset_step_outer_edge_continuity(config: SolverConfig) -> None:
    for x in (-1.000001, -.999999, -.999920):
        solver = _probe(_shell_junction((x, 0., .060)), config)
        _assert_frictionless_balance(solver)
        assert solver.contact_normal_force.numpy()[-1, 2] == pytest.approx(.020, rel=1.e-4)


def test_offset_step_clamps_missed_reaction(config: SolverConfig) -> None:
    solver = _probe(_shell_junction((.999, 0., .064)), config)
    _assert_frictionless_balance(solver)
    # The offset plane has slope 1/32. Its normal exits the thin panel,
    # so the force must pass through the shared edge while retaining k*p.
    x, _, z = solver.x.numpy()[-1].astype(float)
    p = (3 / 32 + x / 32 - z) / math.hypot(1., 1 / 32)
    direction = np.array([x - 1., 0., z])
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[-1],
                               8 * p * direction / np.linalg.norm(direction), atol=1.e-12)


def test_offset_concave_corner(config: SolverConfig) -> None:
    model = _shell_junction((-.08, 0., .08), bend=90., thickness=(.2, .2))
    solver = _probe(model, config)
    _assert_frictionless_balance(solver)
    force = solver.contact_normal_force.numpy()[-1]
    assert force[0] < 0. < force[2]
    assert solver.nodal_k_contact.numpy()[-1] > 0.
    assert solver.contact_states[0].elastic_energy.numpy().item() > 0.


def test_offset_convex_ridge_continuity(config: SolverConfig) -> None:
    forces, penetrations = [], []
    for x in (-1.e-7, 1.e-7):
        model = _shell_junction((x, 0., .130), bend=-90., thickness=(.2, .2))
        solver = _probe(model, config)
        _assert_frictionless_balance(solver)
        forces.append(solver.contact_normal_force.numpy()[-1].copy())
        k = solver.nodal_k_contact.numpy()[-1]
        assert k > 0. and forces[-1][2] > 0.
        penetrations.append(np.linalg.norm(forces[-1]) / k)
    assert abs(penetrations[0] - penetrations[1]) <= 2.e-7
    np.testing.assert_allclose(forces[0], forces[1], atol=1.e-5)


def test_uniform_frictionless_closed_path(config: SolverConfig, formulation: str) -> None:
    # Include the activation point on each vertical leg. Trapezoidal work
    # is then exact for linear contact, including a loaded ownership change.
    model = _shell_junction((0., 0., .125), formulation=formulation, thickness=(.125, .125),
                            stiffness=8.)
    solver = _probe(model, config)
    previous = solver.x.numpy().copy()
    force = solver.contact_normal_force.numpy().copy()
    work = []
    for x, z in [(0., .0625), (0., .03125), (1., .03125), (2., .03125),
                 (2., .0625), (2., .125), (0., .125)]:
        current = previous.copy()
        current[-1] = [x, 0., z]
        solver.x.assign(current)
        solver.f.zero_()
        solver._launch_contacts(0, 0., 0., 0.)
        assert solver.status_buf.numpy()[0] == STATUS_OK
        next_force = solver.contact_normal_force.numpy().copy()
        work.append(.5 * np.sum((force + next_force) * (current - previous)))
        if z == .03125:
            assert next_force[-1, 2] == pytest.approx(.25)
        previous, force = current, next_force
    assert min(work) == pytest.approx(-.5 * 8. * .03125**2)
    assert sum(work) == pytest.approx(0., abs=1.e-12)
    assert solver.contact_states[0].elastic_energy.numpy().item() == 0.


def _solid() -> Model:
    model = Model()
    model.add_material(ElasticMaterial(1, "solid", 8., E=96., nu=.25))
    model.add_property(SolidProperty(1))
    model.add_part(Part(1, "solid", 1, 1))
    return model


def _brick(model: Model, lower: float, upper: float) -> np.ndarray:
    nodes = model.add_nodes(np.vstack((_square(lower), _square(upper))))
    model.add_elements("hex8", 1, [nodes])
    return nodes


@pytest.mark.parametrize("levels", [(-.5, 0.), (-.5, -.25, 0.)])
def test_tapered_skin_cannot_accelerate_separated_point(
    config: SolverConfig, formulation: str, levels: tuple[float, ...],
) -> None:
    model = _solid()
    sections = [_square(z) * [1. + .75 * z, 1. + .75 * z, 1.] for z in levels]
    nodes = model.add_nodes(np.vstack(sections))
    model.add_elements("hex8", 1, [nodes[i:i + 8] for i in range(0, len(nodes) - 4, 4)])
    model.add_bc(nodes, fix_x=True, fix_y=True, fix_z=True)
    point = model.add_node(.4375, 0., 1 / 512)
    model.add_point_mass([point], 1.)
    model.add_contact(_contact(formulation, slave_nodes=[point], vis_n=0.))
    solver = _probe(model, config)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    assert solver.contact_states[0].elastic_energy.numpy().item() == 0.
    model.output = OutputRequest(t_end=1 / 256, dt_max=1 / 1024, dt_history=1 / 1024)
    result = Solver(model, config).run()
    assert result.reached_t_end and result.status_code == STATUS_OK
    assert result.energy_history.records[-1].time == 1 / 256
    assert all(r.kinetic_energy == 0. for r in result.energy_history.records)
    np.testing.assert_array_equal(result.x[point], model.nodes[point])


@pytest.mark.parametrize("upper_bottom", [-1 / 64, -3 / 64])
def test_disconnected_solid_skins_keep_independent_reactions(
    config: SolverConfig, formulation: str, upper_bottom: float,
) -> None:
    # Both skins belong to one part. A closer bottom face cannot mask the
    # lower brick's top, whether the point is outside or inside the upper brick.
    model = _solid()
    lower = _brick(model, -1., 0.)
    upper = _brick(model, upper_bottom, upper_bottom + 1.)
    point = model.add_node(0., 0., -1 / 32)
    model.add_point_mass([point], 1.)
    model.add_contact(_contact(formulation, slave_nodes=[point], vis_n=0.))
    solver = _probe(model, config)
    force = solver.contact_normal_force.numpy()
    p = max(0., -1 / 32 - upper_bottom)
    np.testing.assert_allclose(force[lower, 2].sum(), -4.)
    np.testing.assert_allclose(force[upper, 2].sum(), 128. * p)
    np.testing.assert_allclose(force[point], [0., 0., 4. - 128. * p])
    assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(
        64. * ((1 / 32)**2 + p**2),
    )


def test_dense_independent_skins_have_no_traversal_cap(config: SolverConfig, formulation: str) -> None:
    # More candidates than fit in a single local BVH batch. Every face
    # has distinct vertices and must receive its own reaction exactly once.
    model = _solid()
    faces = [_brick(model, z - 1., z)[4:] for z in np.arange(1, 36) / 1024]
    point = model.add_node(0., 0., 0.)
    model.add_point_mass([point], 1.)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=faces), symmetric=True, formulation=formulation,
        penalty_law="linear", slave_nodes=[point], vis_n=0.,
    ))
    solver = _probe(model, config)
    forces = solver.contact_normal_force.numpy()
    np.testing.assert_array_equal(forces[np.asarray(faces), 2].sum(axis=1), -np.arange(1, 36) / 8)
    _assert_frictionless_balance(solver)


def _warped_brick(formulation: str, position: tuple[float, float, float], rotation: int = 0) -> Model:
    model = _solid()
    top = _square(0.)
    top[:, 2] = [.125, -.125, .125, -.125]
    nodes = model.add_nodes(np.vstack((_square(-1.), top)))
    model.add_elements("hex8", 1, [nodes])
    point = model.add_node(*position)
    model.add_point_mass([point], 1.)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=[np.roll(nodes[4:], -rotation)]),
        symmetric=True, formulation=formulation, slave_nodes=[point],
        penalty_law="linear", stiffness=128., vis_n=0.,
    ))
    return model


def test_warped_fan_spoke_is_central_and_cyclic(config: SolverConfig, formulation: str) -> None:
    point = (.5, -.5, -.078125)
    spoke = np.array([1., -1., -.125])
    foot = spoke * (np.dot(point, spoke) / np.dot(spoke, spoke))
    forces = []
    for rotation in range(4):
        solver = _probe(_warped_brick(formulation, point, rotation), config)
        _assert_frictionless_balance(solver)
        forces.append(solver.contact_normal_force.numpy()[-1].copy())
        np.testing.assert_allclose(forces[-1], 128. * (foot - point), atol=1.e-12)
        np.testing.assert_array_equal(forces[-1], forces[0])


def test_warped_fan_equal_distance_is_cyclic(config: SolverConfig, formulation: str) -> None:
    # Two distinct normals are equally near. The edge with global IDs
    # (5, 6) precedes (6, 7) and belongs to the plane z=y/8.
    for rotation in range(4):
        model = _warped_brick(formulation, (.5, .5, .046875), rotation)
        solver = _probe(model, config)
        _assert_frictionless_balance(solver)
        force = solver.contact_normal_force.numpy().copy()
        np.testing.assert_allclose(force[-1], [0., -16 / 65, 128 / 65], atol=1.e-12)
        if rotation == 0:
            reference = force
        else:
            np.testing.assert_array_equal(force, reference)


@pytest.mark.parametrize("rotation", range(4))
def test_solid_packing_changes_warped_fan_normal(device: str, formulation: str, rotation: int) -> None:
    point = (.5 - 1.e-10, .5, .046875)
    model = _warped_brick(formulation, point, rotation)
    with pytest.raises(ValueError, match="float32 .*status=8"):
        Solver(model, SolverConfig(device=device, precision="float32", allow_cpu_fallback=False))
    solver = _probe(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    # The nearer triangle lies on z=x/8. Rounding x to y creates a tie
    # with the adjacent triangle whose normal has a different direction.
    expected = 128. * (point[0] / 8 - point[2]) * np.array([-.125, 0., 1.]) / (1 + .125**2)
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[-1], expected, atol=1.e-12)


@pytest.mark.parametrize(("family", "selection"), [
    ("hex8", "self"), ("tet4", "self"), ("hex8", "opposite_faces"),
    ("hex8", "opposite_nodes"), ("tet4", "opposite_nodes"),
])
def test_parent_exclusion_in_force_and_sweep(
    config: SolverConfig, formulation: str, family: str, selection: str,
) -> None:
    model = _solid()
    h = 1. / 1024.
    if family == "hex8":
        upper = _brick(model, 0., h)[4:]
    else:
        nodes = model.add_nodes([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.], [0., 0., h]])
        model.add_elements("tet4", 1, [nodes])
        upper = nodes[3:]
    if selection == "self":
        model.add_contact(_contact(formulation, self_contact=True, friction_coeff=.25))
    else:
        # Sets with no vertex in common can still share the same solid parent.
        lower = [0, 3, 2, 1] if family == "hex8" else [0, 2, 1]
        other = ({"secondary_surface": ContactSurfaceSpec(segments=[upper])}
                 if selection == "opposite_faces" else {"slave_nodes": upper})
        model.add_contact(PenaltyContact(
            surface=ContactSurfaceSpec(segments=[lower]), symmetric=True, formulation=formulation,
            penalty_law="linear", friction_coeff=.25, **other,
        ))
    model.add_inivel(upper, vx=1., vz=-1.)
    solver = _probe(model, config, horizon=1.)
    # Put the live opposite face well inside the reference search band.
    # All candidate pairs remain excluded even though their signed distance
    # and velocity would both trigger force and swept stability updates.
    compressed = solver.x.numpy().copy()
    compressed[upper, 2] = h / 16
    solver.x.assign(compressed)
    solver._launch_contacts(128, .01, .01, 1.)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    assert solver.dt_min_buf.numpy().item() == 1.e4
    for array in (solver.f, solver.contact_normal_force, solver.contact_friction_force,
                  solver.nodal_k_contact, solver._contact_kc, solver.contact_states[0].elastic_energy):
        np.testing.assert_array_equal(array.numpy(), 0.)


@pytest.mark.parametrize("penetration", [-.00390625, 0., .00390625])
def test_zero_gap_and_nonlocal_same_part_contact(
    config: SolverConfig, formulation: str, penetration: float,
) -> None:
    model = _solid()
    lower = _brick(model, -.125, 0.)
    upper = _brick(model, -penetration, .125 - penetration)
    model.add_contact(_contact(formulation, self_contact=True, vis_n=0.))
    solver = _probe(model, config)
    # Bulk modulus 64, A = 4, V = 1/2. Each opposing pair owns two halves
    # in one self traversal. The volume/area length is not a physical gap.
    k = 64. * 4**2 / .5
    p = max(0., penetration)
    expected = np.zeros_like(model.nodes)
    expected[lower[4:], 2] = -k * p
    expected[upper[:4], 2] = k * p
    np.testing.assert_allclose(solver.contact_normal_force.numpy(), expected,
                               atol=_tol(config), rtol=_tol(config))
    assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(4 * .5 * k * p**2)


@pytest.mark.parametrize("z", [.001, 0., -.001, -.15])
def test_offset_blocks_do_not_load_cooriented_sidewalls(
    config: SolverConfig, formulation: str, z: float,
) -> None:
    model = _solid()
    _brick(model, -1., 0.)
    upper = model.add_nodes(np.vstack((_square(z), _square(z + 1.))) + [.1, 0., 0.])
    model.add_elements("hex8", 1, [upper])
    model.add_contact(_contact(formulation, self_contact=True, vis_n=0.))
    solver = _probe(model, config)
    force = solver.contact_normal_force.numpy()
    # The in-plane offset places each leading edge behind the sidewall
    # plane of the other block, even when their axial gap is positive.
    np.testing.assert_array_equal(force[:, :2], 0.)
    if z >= 0.:
        np.testing.assert_array_equal(force, 0.)
        np.testing.assert_array_equal(solver.nodal_k_contact.numpy(), 0.)
    else:
        # Two corners from each block strike the other front face.
        # Each pair carries half the 256 N/m raw stiffness.
        assert force[upper, 2].sum() == pytest.approx(-4 * 128. * z, rel=_tol(config))


def test_disjoint_sloping_hex_skins(config: SolverConfig, formulation: str) -> None:
    # Both x and y separate the complete skins despite the inclined bottom.
    model = _solid()
    dx, dy = 1 / 128, 1 / 512
    top = _square(0.) - [1., 1., 0.]
    bot = _square(-1 / 32) + [1. + dx, 1. + dy, 0.]
    bot[:, 2] += .5 * (bot[:, 0] - dx) - .25 * (bot[:, 1] - dy)
    lower = model.add_nodes(np.vstack((top - [0., 0., 1.], top)))
    upper = model.add_nodes(np.vstack((bot, bot + [0., 0., 1.])))
    model.add_elements("hex8", 1, [lower, upper])
    model.add_contact(_contact(formulation, self_contact=True, gap_min=0., stiffness=128., vis_n=0.))
    solver = _probe(model, config)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    assert solver.contact_states[0].elastic_energy.numpy().item() == 0.
    model.output = OutputRequest(t_end=.001, dt_max=.00025)
    result = Solver(model, config).run()
    assert result.reached_t_end and result.status_code == STATUS_OK
    np.testing.assert_array_equal(result.v, 0.)
    np.testing.assert_array_equal(result.x, model.nodes)


def test_sloping_solid_closed_path(config: SolverConfig, formulation: str) -> None:
    model = _solid()
    slope = 1 / 32
    top = _square(0.)
    top[:, 2] += slope * (1. - top[:, 1])
    lower = model.add_nodes(np.vstack((top - [0., 0., 1.], top)))
    upper = model.add_nodes(np.vstack((top, top - [0., 0., 1.])) * [1., 1., -1.])
    model.add_elements("hex8", 1, [lower, upper])
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=[lower[4:], upper[:4][::-1]]),
        symmetric=True, self_contact=True, formulation=formulation,
        penalty_law="linear", stiffness=128., vis_n=0.,
    ))
    solver = _probe(model, config)
    # Both horizontal legs cross delta = slope * p, where a normal-cone
    # switch used to discard loaded springs. Integrate the actual reaction.
    path = np.array([[.00120, 1 / 64], [.00120, 1 / 32], [.00025, 1 / 32], [.00025, 1 / 64]])
    points = np.linspace(path, np.roll(path, -1, axis=0), 16, endpoint=False, axis=1).reshape(-1, 2)
    reaction = []
    for delta, penetration in points:
        xyz = model.nodes.copy()
        xyz[upper] += [delta, 0., -penetration]
        solver.x.assign(xyz)
        solver._launch_contacts(0, 0., 0., 0.)
        assert solver.status_buf.numpy()[0] == STATUS_OK
        force = solver.contact_normal_force.numpy()
        np.testing.assert_allclose(np.cross(solver.x.numpy(), force).sum(axis=0), 0., atol=_tol(config))
        reaction.append(force[upper].sum(axis=0)[[0, 2]])
    assert np.min(np.asarray(reaction)[:, 1]) > 0.
    dx = (np.roll(points, -1, axis=0) - points) * [1., -1.]
    work = np.sum(.5 * (reaction + np.roll(reaction, -1, axis=0)) * dx)
    assert abs(work) < _tol(config)


def test_overhanging_group_corners_are_exterior(config: SolverConfig, formulation: str) -> None:
    model = _solid()
    _brick(model, -1., 0.)
    model.add_part(Part(2, "offset", 1, 1))
    upper = model.add_nodes(np.vstack((_square(-.15), _square(.85))) + [.1, 0., 0.])
    model.add_elements("hex8", 2, [upper])
    # A single pass isolates the overhanging vertices from the legitimate
    # interpolated reaction they would receive in a reverse traversal.
    model.add_contact(_contact(formulation, slave_nodes=upper[:4], vis_n=0.))
    solver = _probe(model, config)
    force = solver.contact_normal_force.numpy()
    np.testing.assert_array_equal(force[:, :2], 0.)
    np.testing.assert_array_equal(force[upper[[1, 2]]], 0.)
    np.testing.assert_allclose(force[upper[[0, 3]], 2], 128. * .15, rtol=_tol(config))


@pytest.mark.parametrize("coplanar", [False, True])
def test_free_shell_edge_is_radial_and_continuous(
    config: SolverConfig, formulation: str, coplanar: bool,
) -> None:
    energies = []
    samples = ([(63 / 1024, z) for z in (-1.e-7, 0., 1.e-7)] if coplanar
               else [(.031249, .03125), (.031251, .03125)])
    for delta, z in samples:
        model = Model()
        model.add_material(ElasticMaterial(1, "plate", 8., E=128., nu=.25))
        model.add_property(ShellProperty(1, thickness=.125))
        model.add_part(Part(1, "plate", 1, 1))
        model.add_elements("shell4", 1, [model.add_nodes(_square(0.))])
        point = model.add_node(1. + delta, 0., z)
        model.add_point_mass([point], 1.)
        model.add_contact(_contact(formulation, slave_nodes=[point], vis_n=0.))
        solver = _probe(model, config)
        force = solver.contact_normal_force.numpy()
        x = solver.x.numpy().astype(np.float64)
        radius = x[point] - [1., 0., 0.]
        distance = np.linalg.norm(radius)
        p = .0625 - distance
        np.testing.assert_allclose(force[point], 8. * p * radius / distance, atol=1.e-12)
        np.testing.assert_allclose(np.cross(x, force).sum(axis=0), 0., atol=1.e-12)
        energies.append(solver.contact_states[0].elastic_energy.numpy().item())
        assert energies[-1] == pytest.approx(4. * p**2)
    if coplanar:
        np.testing.assert_allclose(energies, 4. / 1024**2, rtol=1.e-9)
    else:
        # Moving outward by 2 micrometres cannot release more than peak F times travel.
        assert 0. < energies[0] - energies[1] < .5 * 2.2e-6


def test_partial_solid_face_does_not_load_air(config: SolverConfig, formulation: str) -> None:
    model = _solid()
    main = _brick(model, -1., 0.)[4:]
    point = model.add_node(1.1, 0., -.2)
    model.add_point_mass([point], 1.)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=[main]), symmetric=True, formulation=formulation,
        penalty_law="linear", slave_nodes=[point], vis_n=0.,
    ))
    solver = _probe(model, config)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    np.testing.assert_array_equal(solver.nodal_k_contact.numpy(), 0.)


@pytest.mark.parametrize("guide_x", [False, True])
def test_constrained_projection_stays_in_current_footprint(
    config: SolverConfig, formulation: str, guide_x: bool,
) -> None:
    # On the sloping top z=(1-y)/8 a normal ray from the penetrating
    # rim exits the element. A ray in the common free plane reaches the
    # rim, but must still miss a point beyond it.
    model = _solid()
    xyz = np.vstack((_square(-1.), _square(0.)))
    xyz[:, 2] += (1. - xyz[:, 1]) / 8.
    brick = model.add_nodes(xyz)
    model.add_elements("hex8", 1, [brick])
    points = model.add_nodes([[0., 1., -.125], [0., 1.125, -.125]])
    model.add_point_mass(points, 1.)
    model.add_bc(np.r_[brick, points], fix_x=guide_x, fix_y=True)
    model.add_contact(PenaltyContact(
        surface=ContactSurfaceSpec(segments=[brick[4:]]), symmetric=True, formulation=formulation,
        penalty_law="linear", slave_nodes=points, stiffness=128., vis_n=0.,
    ))
    solver = _probe(model, config)
    force = solver.contact_normal_force.numpy()
    np.testing.assert_allclose(force[points], [[0., 0., 16.], [0., 0., 0.]], atol=_tol(config))
    np.testing.assert_allclose(np.cross(model.nodes, force).sum(axis=0), 0., atol=_tol(config))


@pytest.mark.parametrize("complete", [False, True])
def test_tapered_solid_and_clear_secondary_shell(
    config: SolverConfig, formulation: str, complete: bool,
) -> None:
    model = _solid()
    brick = model.add_nodes(np.vstack((_square(-1.) * [.75, .75, 1.], _square(0.))))
    model.add_elements("hex8", 1, [brick])
    model.add_property(ShellProperty(2, thickness=1 / 32))
    model.add_part(Part(2, "plate", 1, 2))
    nodes = model.add_nodes(_square(1 / 32) * [.5, .5, 1.])
    model.add_elements("shell4", 2, [nodes[::-1]])
    main = ContactSurfaceSpec(part_ids=[1]) if complete else ContactSurfaceSpec(segments=[brick[4:]])
    model.add_contact(PenaltyContact(
        surface=main, symmetric=True, formulation=formulation,
        penalty_law="linear", slave_nodes=nodes, vis_n=0.,
    ))
    solver = _probe(model, config)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    assert solver.contact_states[0].elastic_energy.numpy().item() == 0.


@pytest.mark.parametrize(("z", "complete"), [
    (.1, False), (-.1, False), (-.5, False), (.75, False), (-.1, True),
])
def test_solid_remains_one_sided_with_secondary_gap(
    config: SolverConfig, formulation: str, z: float, complete: bool,
) -> None:
    model = _solid()
    brick = _brick(model, -1., 0.)
    main = ContactSurfaceSpec(part_ids=[1]) if complete else ContactSurfaceSpec(segments=[brick[4:]])
    model.add_property(ShellProperty(2, thickness=2.))
    model.add_part(Part(2, "plate", 1, 2))
    nodes = model.add_nodes(_square(z) * [.5, .5, 1.])
    model.add_elements("shell4", 2, [nodes[::-1]])
    model.add_contact(PenaltyContact(
        surface=main, symmetric=True, formulation=formulation,
        penalty_law="linear", slave_nodes=nodes, vis_n=0.,
    ))
    solver = _probe(model, config)
    # Secondary half-thickness extends the front search but cannot move the
    # one-sided back limit at -0.45 V/A or reverse the main face normal.
    fn = 128. * (1. - z) if z >= -.45 else 0.
    force = solver.contact_normal_force.numpy()
    np.testing.assert_allclose(force[nodes, 2], fn, rtol=_tol(config))
    np.testing.assert_array_equal(force[:, :2], 0.)


def test_cancelled_interior_has_no_reaction(config: SolverConfig, formulation: str) -> None:
    model = _solid()
    model.add_nodes(np.vstack([_square(z) for z in (-1., 0., 1.)]))
    model.add_elements("hex8", 1, [np.arange(8), np.arange(4, 12)])
    # An interior point just below the cancelled z=0 facet would load it
    # if the shared face had survived as either a doublet or a single owner.
    point = model.add_node(0., 0., -.03125)
    model.add_point_mass([point], 1.)
    model.add_contact(_contact(formulation, slave_nodes=[point]))
    solver = _probe(model, config)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    np.testing.assert_array_equal(solver.nodal_k_contact.numpy(), 0.)


def test_swept_first_step_cannot_skip_solid(config: SolverConfig, formulation: str) -> None:
    model = _solid()
    _brick(model, -.125, 0.)
    point = model.add_node(0., 0., .25)
    model.add_point_mass([point], 1.)
    model.add_inivel([point], vz=-4.)
    model.add_contact(_contact(formulation, slave_nodes=[point], vis_n=0.))
    solver = _probe(model, config, horizon=1.)
    dt = solver.dt_min_buf.numpy().item()
    assert 0. < dt < 1.
    # Independent linear sweep over this force-free step. No body motion
    # or acceleration, so signed z(t) reaches its minimum at the endpoint.
    assert .25 - 4. * dt > -.125
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)


@pytest.mark.parametrize("speed", [.125, 4.])
def test_solid_rebound_or_explicit_capture_failure(
    config: SolverConfig, formulation: str, speed: float,
) -> None:
    model = _solid()
    nodes = _brick(model, -.125, 0.)
    model.add_bc(nodes, fix_x=True, fix_y=True, fix_z=True)
    point = model.add_node(0., 0., .25 if speed == 4. else 1 / 512)
    model.add_point_mass([point], 1.)
    model.add_inivel([point], vz=-speed)
    model.add_contact(_contact(formulation, slave_nodes=[point], vis_n=0.))
    # k = 1024 N/m, m = 1 kg. The oscillator solution has p_max = speed/32.
    # At 4 m/s that equals the full block thickness. A first-step bound
    # alone would let the particle disappear through the loaded skin later.
    if speed == 4.:
        model.output = OutputRequest(t_end=.15, cfl=.5)
        solver = Solver(model, config)
        with pytest.raises(RuntimeError, match="contact"):
            solver.run()
        assert solver.last_status_code == STATUS_CONTACT_NUMERICS
        assert solver.x.numpy()[point, 2] > -.125
        return
    # At 0.125 m/s the analytic peak p/h is 1/32. Resolve the half-period
    # with at least 50 steps, then check the separated side and restitution.
    model.output = OutputRequest(t_end=.125, cfl=.5, dt_max=1 / 512)
    solver = Solver(model, config)
    result = solver.run()
    assert result.reached_t_end and result.status_code == STATUS_OK
    assert result.x[point, 2] > 0.
    assert result.v[point, 2] == pytest.approx(speed, rel=.01)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)


def test_solid_packing_changes_nearest_owner(device: str, formulation: str) -> None:
    model = _solid()
    _brick(model, -1., 0.)
    point = model.add_node(1. - 1 / 64 - 1.e-10, 0., -1 / 64)
    model.add_point_mass([point], 1.)
    model.add_contact(_contact(formulation, slave_nodes=[point], vis_n=0.))
    with pytest.raises(ValueError, match="float32 .*status=8"):
        Solver(model, SolverConfig(device=device, precision="float32", allow_cpu_fallback=False))
    solver = _probe(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[point], [0., 0., 2.])


def test_solid_packing_lost_penetration(device: str, formulation: str) -> None:
    model = _solid()
    origin = 2.**16
    _brick(model, origin - 1., origin)
    point = model.add_node(0., 0., origin - 2.**-12)
    model.add_point_mass([point], 1.)
    model.add_contact(_contact(formulation, slave_nodes=[point], vis_n=0.))
    with pytest.raises(ValueError, match="float32"):
        Solver(model, SolverConfig(device=device, precision="float32", allow_cpu_fallback=False))
    solver = _probe(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    assert solver.contact_normal_force.numpy()[point, 2] == pytest.approx(128. * 2.**-12)


@pytest.mark.parametrize(("origin", "penetration", "xy"), [
    (1024., 9.e-5, (.125, .25)), (2.**16, 5 * 2.**-11, (0., 0.)),
])
def test_solid_packing_distorts_active_overlap(
    device: str, formulation: str, origin: float, penetration: float, xy: tuple[float, float],
) -> None:
    single = SolverConfig(device=device, precision="float32", allow_cpu_fallback=False)
    double = SolverConfig(device=device, precision="float64", allow_cpu_fallback=False)
    for top in (0., origin):
        model = _solid()
        _brick(model, top - 1., top)
        point = model.add_node(*xy, top - penetration)
        model.add_point_mass([point], 1.)
        model.add_contact(_contact(formulation, slave_nodes=[point], vis_n=0.))
        if top:
            with pytest.raises(ValueError, match="float32 .*status=8"):
                Solver(model, single)
        solver = _probe(model, double if top else single)
        assert solver.contact_normal_force.numpy()[point, 2] == pytest.approx(128 * penetration)


def test_unrepresentable_load_is_fatal(config: SolverConfig, formulation: str) -> None:
    # Stiffness and geometry can each be packed, but the product k*p cannot.
    k = 2.e38 if config.precision == "float32" else 1.e307
    model = _plates(formulation, units=(1., 1.e3, 1.e3), stiffness=k, vis_n=0.)
    solver = Solver(model, config)
    solver._launch_contacts(0, 0., 0., 0.)
    with pytest.raises(RuntimeError, match="Nonfinite|unrepresentable"):
        solver._check_status_or_raise(0, 0.)
    assert solver.last_status_code == STATUS_CONTACT_NUMERICS


def test_symmetric_device_readbacks(
    config: SolverConfig, formulation: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _plates(formulation)
    model.output = OutputRequest(t_end=.004, dt_max=.001)
    solver = Solver(model, config)
    reads = []
    numpy = wp.array.numpy

    def tracked(array):
        reads.append(id(array))
        return numpy(array)

    monkeypatch.setattr(wp.array, "numpy", tracked)
    result = solver.run()
    assert result.reached_t_end and result.status_code == STATUS_OK and result.cycles == 4
    start = reads.index(id(solver.ke_buf)) + 1
    stop = reads.index(id(solver.ke_buf), start)
    status, dt = id(solver.status_buf), id(solver.dt_min_buf)
    assert reads[start:stop] == [status, dt] * result.cycles + [status]


@pytest.mark.parametrize("y", [0., .9])
@pytest.mark.parametrize("z", [.001, 0., -.001])
def test_point_enters_nearest_face_of_convex_skin(
    config: SolverConfig, formulation: str, y: float, z: float,
) -> None:
    model = _solid()
    _brick(model, -1., 0.)
    point = model.add_node(.9, y, z)
    model.add_point_mass([point], 1.)
    model.add_contact(_contact(formulation, slave_nodes=[point], vis_n=0.))
    solver = _probe(model, config)
    # Entry through the top does not load either orthogonal sidewall,
    # even though their signed plane distances are already negative.
    p = max(0., -z)
    force = solver.contact_normal_force.numpy()
    np.testing.assert_allclose(force[point], [0., 0., 128. * p], rtol=_tol(config), atol=1.e-14)
    np.testing.assert_array_equal(force[:, :2], 0.)
    assert solver.nodal_k_contact.numpy()[point] == (128. if p else 0.)
    assert solver.contact_states[0].elastic_energy.numpy().item() == pytest.approx(
        64. * p**2, rel=_tol(config),
    )
