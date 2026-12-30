# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Isolated, non-midpoint edge reactions and history on deformable shells.

OpenCourant engine/source/interfaces/int11/i11cor3.F, int11/i11for3.F,
int11/i11ass3.F and intsort/i11trivox.F:556-597.
"""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from itertools import product
import math

import numpy as np
import pytest

from miniexp.model.edge_contact import EMPTY_EDGE_HISTORY
from m10_replay import ReplaySolver
from m105b_helpers import config, crossed, launch, tol
from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, ShellProperty, Solver, SolverConfig,
    PenaltyContact, STATUS_CONTACT_EDGE, STATUS_CONTACT_NUMERICS, STATUS_CONTACT_OVERFLOW,
    STATUS_OK, STATUS_ORPHAN_CONTACT,
)
from miniexp.io.units import resolve_unit_scale


# Signed secondary-minus-main weights from the specified geometry, independent
# of the kernel's choice of endpoint ordering or search direction.
WEIGHTS = np.array([-.75, -.25, 0., 0., .25, .75, 0., 0.])
P = .125 - .09375
G = .9 * .125
FAC = G / (G - P)


@pytest.mark.parametrize(("options", "pair"), [
    ({}, 12.), ({"stiffness": 40.}, 20.), ({"stiffness_scale": .5, "gap_min": 0.}, 6.),
    ({"stiffness_min": 14.}, 14.), ({"stiffness_max": 8.}, 8.),
])
def test_force_potential_tangent_and_stability(config: SolverConfig, options: dict, pair: float) -> None:
    # Shell edge stiffnesses tE = 16 and 48 N/m give a series pair of 12.
    # Absolute TYPE11 Stfac assigns the same value to each individual edge.
    force = .5 * pair * P * FAC
    energy = .5 * pair * G**2 * (-P / G - math.log1p(-P / G))
    # I11FOR3:1367 doubles the tangent before weighting by endpoint.
    stiffness = pair * FAC**2 * abs(WEIGHTS)
    for swap in (False, True):
        solver = Solver(crossed(swap=swap, **options), config)
        launch(solver)
        actual = solver.contact_normal_force.numpy()
        np.testing.assert_allclose(actual, WEIGHTS[:, None] * [0., 0., force],
                                   rtol=tol(config), atol=tol(config) * force)
        np.testing.assert_array_equal(solver.contact_friction_force.numpy(), 0.)
        np.testing.assert_allclose(actual.sum(axis=0), 0., atol=tol(config) * force)
        moment = np.cross(solver.x.numpy().astype(float), actual)
        np.testing.assert_allclose(moment.sum(axis=0), 0., atol=tol(config) * force)
        state = solver.contact_states[0]
        assert state.elastic_energy.numpy().item() == pytest.approx(energy, rel=tol(config))
        np.testing.assert_allclose(solver.nodal_k_contact.numpy(), stiffness, rtol=tol(config))
        # All eight masses are 1 kg, CFL = 1.
        assert solver.dt_min_buf.numpy().item() == pytest.approx(
            math.sqrt(2. / stiffness.max()), rel=tol(config),
        )


def test_approach_distance_limit_and_swept_capture(config: SolverConfig) -> None:
    model = crossed()
    model.add_inivel([4, 5, 6, 7], vz=-32.)
    solver = Solver(model, config)
    launch(solver)
    assert solver.dt_min_buf.numpy().item() == pytest.approx(.5 * (G - P) / 32., rel=tol(config))

    # Start outside even the current gap AABB. A single unrestricted drift
    # crosses the opposite segment. The swept pass limits dt without loading it.
    model = crossed(distance=.5)
    model.add_inivel([4, 5, 6, 7], vz=-32.)
    solver = Solver(model, config)
    launch(solver, horizon=.03125)
    assert 0. < solver.dt_min_buf.numpy().item() < .5 / 32.
    np.testing.assert_array_equal(solver.f.numpy(), 0.)
    np.testing.assert_array_equal(solver.nodal_k_contact.numpy(), 0.)


@pytest.mark.parametrize("vn", [-.25, .125, 8.])
def test_weighted_mass_damping_is_unilateral(config: SolverConfig, vn: float) -> None:
    model = crossed(vis_n=.125, friction_coeff=.25)
    # Interpolation with H (not H squared) gives 2 kg below and 4 kg above.
    model.add_point_mass([1, 5], 4.)
    model.add_inivel([4, 5, 6, 7], vz=vn, vx=1.)
    solver = Solver(model, config)
    launch(solver)
    c = .125 * math.sqrt(12. * 2. * FAC * (FAC if vn < 0. else 1.))
    c += .32 * 2. * max(0., -vn) / (G - P)
    elastic = 6. * FAC * P
    fn = max(0., elastic - c * vn)
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[:, 2], WEIGHTS * fn, rtol=tol(config))
    if not fn:
        np.testing.assert_array_equal(solver.contact_friction_force.numpy(), 0.)


def test_rotated_contact_force_parity(device: str) -> None:
    # Rotate and translate the active geometry after packing. Decimal
    # direction cosines exercise projection roundoff in all force components.
    rotation = np.array([[.8, 0., .6], [0., 1., 0.], [-.6, 0., .8]])
    target = WEIGHTS[:, None] * rotation[2] * (6. * P * FAC)

    def reaction(dev: str, precision: str) -> np.ndarray:
        model = crossed()
        solver = Solver(model, SolverConfig(device=dev, precision=precision, allow_cpu_fallback=False))
        x = model.nodes @ rotation + [1., .5, 1.]
        solver.x.assign(x.astype(precision))
        launch(solver)
        return solver.contact_normal_force.numpy().copy()

    by_precision = []
    for precision, limit in (("float32", 1.e-5), ("float64", 1.e-10)):
        force = reaction(device, precision)
        by_precision.append(force)
        assert np.linalg.norm(force - target) <= limit * np.linalg.norm(target)
        if device != "cpu":
            cpu = reaction("cpu", precision)
            assert np.linalg.norm(force - cpu) <= limit * np.linalg.norm(target)
    assert np.linalg.norm(by_precision[0] - by_precision[1]) <= 1.e-4 * np.linalg.norm(target)


def test_viscous_creep_sliding_and_reversal(config: SolverConfig) -> None:
    solver = Solver(crossed(friction_coeff=.25, vis_t=.5, friction_form="viscous"), config)
    cap = .25 * 6. * FAC * P
    for cycle, speed in enumerate((0., .0078125, 2., -.0078125, -2., 0.)):
        v = solver.v.numpy().copy()
        v[4:, 0] = speed
        solver.v.assign(v)
        launch(solver, cycle, .015625)
        ft = np.clip(-.5 * math.sqrt(12. * FAC) * speed, -cap, cap)
        shear = solver.contact_friction_force.numpy()
        np.testing.assert_allclose(shear, WEIGHTS[:, None] * [ft, 0., 0.], rtol=tol(config))
        assert np.sum(v * shear) <= 0.


@pytest.mark.parametrize("dt_min", [0., .047])
def test_tangential_slip_under_endpoint_reversal(config: SolverConfig, dt_min: float) -> None:
    for first, second in ((1, 2), (2, 1)):
        model = crossed(self_contact=True, vis_n=.05, vis_t=1., friction_coeff=.25, dt_min=dt_min)
        model._nodes[0][:, 0] = [-1.75, 3.75, 3.75, -1.75]
        model._node_ids = np.array([first, second, 3, 4, 5, 6, 7, 8])
        model.add_inivel([4, 5, 6, 7], vx=.01)
        solver = Solver(model, config)
        launch(solver, 2, .01)
        assert solver.contact_states[0].deactivations.numpy()[0] == 0
        np.testing.assert_array_equal(solver.contact_normal_force.numpy()[:, :2], 0.)
        shear = solver.contact_friction_force.numpy()[4:, 0].sum()
        assert shear == pytest.approx(-.01 * math.sqrt(12. * FAC), rel=tol(config))


def test_incremental_stick_slip_release_and_recontact(config: SolverConfig) -> None:
    solver = Solver(crossed(friction_coeff=.25, friction_form="incremental"), config)
    edges = solver.contact_states[0]
    cap = .25 * 6. * P * FAC
    kt = 6. * FAC**2
    dt = .015625
    ft = 0.
    for cycle, speed in enumerate((.125, .125, 0., 2., -.125, -2.)):
        v = solver.v.numpy().copy()
        v[4:, 0] = speed
        solver.v.assign(v)
        # The first staggered kick covers only half the first interval.
        dt12 = 0. if cycle == 0 else (.5 * dt if cycle == 1 else dt)
        solver.f.zero_()
        solver.dt_min_buf.fill_(1.e4)
        solver._launch_contacts(cycle, cycle * dt, dt if cycle else 0., dt, dt12=dt12)
        assert solver.status_buf.numpy()[0] == STATUS_OK
        ft = np.clip(ft - kt * speed * dt12, -cap, cap)
        shear = solver.contact_friction_force.numpy()
        np.testing.assert_allclose(shear, WEIGHTS[:, None] * [ft, 0., 0.], rtol=tol(config))
        np.testing.assert_allclose(shear.sum(axis=0), 0., atol=tol(config) * cap)
    assert np.count_nonzero(edges.history_ids.numpy() != EMPTY_EDGE_HISTORY) == 1
    x = solver.x.numpy().copy()
    away = x.copy()
    away[4:, 2] += .5
    solver.x.assign(away)
    launch(solver, 6, dt)
    np.testing.assert_array_equal(edges.history_ids.numpy(), EMPTY_EDGE_HISTORY)
    np.testing.assert_array_equal(edges.history_force.numpy(), 0.)
    np.testing.assert_array_equal(solver.f.numpy(), 0.)
    solver.x.assign(x)
    solver.v.zero_()
    launch(solver, 7, dt)
    assert solver.contact_normal_force.numpy()[5, 2] > 0.
    np.testing.assert_array_equal(solver.contact_friction_force.numpy(), 0.)


def _five_crossings() -> Model:
    model = crossed(friction_coeff=.25, friction_form="incremental")
    # Five independent main edges contact distinct points of one secondary.
    for y in (-1.25, -1., -.75, -.5):
        nodes = model.add_nodes(model.nodes[:4] + [0., y, 0.])
        model.add_elements("shell4", 1, [nodes])
    model.add_inivel([4, 5, 6, 7], vx=1.)
    return model


def test_history_capacity_is_a_fatal_error(config: SolverConfig) -> None:
    solver = Solver(_five_crossings(), config)
    solver._launch_contacts(2, .02, .01, 0., dt12=.01)
    assert solver.status_buf.numpy()[0] == STATUS_CONTACT_OVERFLOW
    with pytest.raises(RuntimeError, match="friction|history"):
        solver._check_status_or_raise(2, .02)


def test_starter_only_contact_and_split_kick(config: SolverConfig) -> None:
    model = crossed(t_start=.25, t_stop=.5)
    model.output = None
    assert Solver(model, config).output.t_end == 0.
    model.output = OutputRequest(t_end=1.)
    solver = Solver(model, config)
    launch(solver)
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    for cycle, t in enumerate((.25, .5), 1):
        solver._launch_contacts(cycle, t, .25, 0., event=t)
        before = solver._prior_n.numpy()
        after = solver.contact_normal_force.numpy()
        np.testing.assert_array_equal(before if cycle == 1 else after, 0.)
        np.testing.assert_allclose((after if cycle == 1 else before)[:, 2],
                                   WEIGHTS * 6. * FAC * P, rtol=tol(config))


def test_contact_work_and_paired_momentum(config: SolverConfig) -> None:
    model = crossed(friction_coeff=.25)
    model.add_inivel([4, 5, 6, 7], vx=.5, vz=-.25)
    model.output = OutputRequest(t_end=.00390625, dt_max=.0009765625)
    result = Solver(model, config).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert not result.contact_deactivations
    np.testing.assert_allclose(result.mass @ result.v, [2., 0., -1.], atol=tol(config), rtol=tol(config))
    final = result.energy_history.records[-1]
    assert final.contact_normal_work < 0. and final.contact_friction_work < 0.
    # KE is sampled at the prior half step. The contact impulse work uses
    # the two velocities of that kick, while element work includes the drift.
    assert abs(final.energy_balance_ratio - 1.) < 1.e-5


def test_frictionless_work_around_closed_loop(device: str) -> None:
    """Integrate the actual reaction around a loop crossing an edge endpoint."""
    model = crossed()
    solver = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    # Both edges incident to node 4 are independent springs. As y passes
    # zero, the closest point on 4-5 moves from its interior onto node 4.
    # Split there so each quadrature interval uses one smooth expression.
    y, z, h = .03125, .09375, .109375
    path = np.array([[-y, z], [0., z], [y, z], [y, h], [0., h], [-y, h], [-y, z]])
    nodes, weights = np.polynomial.legendre.leggauss(12)
    work = []
    for start, end in zip(path, path[1:]):
        half = .5 * (end - start)
        for node, weight in zip(nodes, weights):
            x = model.nodes.copy()
            x[4:, 1:] += start + (1. + node) * half - x[4, 1:]
            solver.x.assign(x)
            launch(solver)
            reaction = solver.contact_normal_force.numpy()[4:, 1:].sum(axis=0)
            work.append(weight * (reaction @ half))
    loop = math.fsum(work)
    print(f"{device} closed-loop work={loop:.9g} J")
    assert sum(map(abs, work)) > .01
    assert abs(loop) <= 1.e-12


def test_drift_across_endpoint_keeps_both_pair_forces(config: SolverConfig) -> None:
    dt = 2.**-13
    model = crossed()
    model._nodes[1][:, 1] += 1.5 - 2.**-12
    model.add_inivel([4, 5, 6, 7], vy=.5)
    model.output = OutputRequest(t_end=8 * dt, dt_max=dt)
    solver = ReplaySolver(model, replace(config, energy_log_every=1))
    samples = []

    def observe(time: float, x: np.ndarray, normal: np.ndarray) -> None:
        if time > 0.:
            samples.append((x[4, 1] - x[0, 1], normal[4:, 2].sum()))

    result = solver.replay(observe, x=solver.x, normal=solver.contact_normal_force)
    assert result.reached_t_end and result.cycles == len(samples) == 8
    y, reaction = np.asarray(samples).T
    assert y[0] < 0. < y[-1]
    # The offset is small relative to the normal separation. Both spring
    # forces should remain close to the value at exact coincidence in y.
    print(f"{config.device} {config.precision} drift reaction={reaction.min():.9g}..{reaction.max():.9g} N")
    np.testing.assert_allclose(reaction, 2. * 6. * FAC * P, rtol=1.e-3)


@pytest.mark.parametrize("cycle", [1, 128])
@pytest.mark.parametrize("end", [0, -1])
def test_same_row_crossing_has_priority_over_overflow(config: SolverConfig, cycle: int, end: int) -> None:
    # Six partners along one row, one with undefined normal. Reverse its
    # spatial position and exercise both BVH refit and rebuild.
    model = _five_crossings()
    model.add_elements("shell4", 1, [model.add_nodes(model.nodes[:4] + [0., .25, 0.])])
    solver = Solver(model, config)
    x = solver.x.numpy().copy()
    start = (8, len(x) - 4)[end]
    x[start:start + 4, 2] += x[4, 2]
    solver.x.assign(x)
    solver._launch_contacts(cycle, .02, .01, 0., dt12=.01)
    assert solver.status_buf.numpy()[0] == STATUS_CONTACT_EDGE
    np.testing.assert_array_equal(solver.f.numpy(), 0.)


def test_candidate_numerics_take_priority_over_full_history(config: SolverConfig) -> None:
    model = _five_crossings()
    model.contacts[0] = replace(model.contacts[0], vis_n=.05)
    # Visit each possible partner so the bad force occurs both before and
    # after saturation regardless of the device's traversal order.
    for start in (0, 8, 12, 16, 20):
        solver = Solver(model, config)
        v = solver.v.numpy().copy()
        v[start:start + 4, 2] = 1.e20 if config.precision == "float32" else 1.e160
        solver.v.assign(v)
        solver._launch_contacts(2, .02, .01, 0., dt12=.01)
        assert solver.status_buf.numpy()[0] == STATUS_CONTACT_NUMERICS


def _two_interfaces() -> Model:
    model = _five_crossings()
    for pid in (3, 4):
        model.add_part(Part(pid, "other", pid - 2, 1))
        panel = model.nodes[4 * (pid - 3):4 * (pid - 2)] + [8., 0., 0.]
        model.add_elements("shell4", pid, [model.add_nodes(panel)])
    model.add_contact(replace(model.contacts[0], surface=ContactSurfaceSpec(part_ids=[3]),
                              secondary_surface=ContactSurfaceSpec(part_ids=[4])))
    model.add_inivel(np.arange(model.num_nodes - 4, model.num_nodes), vx=.125)
    return model


@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_contact_errors_reduce_max(config: SolverConfig, reverse: bool) -> None:
    # The independent second interface develops an undefined normal after
    # packing, while the first exhausts its four traction slots.
    model = _two_interfaces()
    if reverse:
        model.contacts.reverse()
    solver = Solver(model, config)
    x = solver.x.numpy().copy()
    x[-4:, 2] -= x[-4, 2]
    solver.x.assign(x)
    solver._launch_contacts(2, .02, .01, 0., dt12=.01)
    assert solver.status_buf.numpy()[0] == STATUS_CONTACT_EDGE


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fixed,shift,expected", [
    (False, 0., STATUS_ORPHAN_CONTACT), (True, 0., STATUS_CONTACT_OVERFLOW),
    (False, 1.5, STATUS_CONTACT_OVERFLOW),
])
def test_orphan_priority_over_overflow(
    config: SolverConfig, reverse: bool, fixed: bool, shift: float, expected: int,
) -> None:
    model = _two_interfaces()
    # Moving the upper lip to the opposite endpoint gives the orphan zero weight.
    model._nodes[-1][:, 0] += shift
    model.add_bc([model.num_nodes - 8], fix_x=True, fix_y=True, fix_z=fixed)
    if reverse:
        model.contacts.reverse()
    solver = Solver(model, config)
    mass = solver.mass.numpy().copy()
    mass[-8] = 0.
    solver.mass.assign(mass)
    solver._launch_contacts(2, .02, .01, 0., dt12=.01)
    assert solver.status_buf.numpy()[0] == expected


def test_fatal_overflow_suppresses_subsequent_interface(config: SolverConfig) -> None:
    model = _two_interfaces()
    slave = model.add_nodes([[8., .1875, -1.]])
    model.add_point_mass(slave, 1.)
    model.add_inivel(slave, vy=-2.)
    model.add_contact(PenaltyContact(surface=ContactSurfaceSpec(part_ids=[3]), slave_nodes=slave,
                                     gap_min=.125, stiffness=16.))
    solver = Solver(model, config)
    solver.dt_min_buf.fill_(1.e4)
    solver._launch_contacts(2, .02, .01, .0625, dt12=.01)
    assert solver.status_buf.numpy()[0] == STATUS_CONTACT_OVERFLOW
    np.testing.assert_array_equal(solver.f.numpy(), 0.)
    for field in (solver.contact_normal_force, solver.contact_friction_force,
                  solver.nodal_k_contact, solver._contact_kc):
        np.testing.assert_array_equal(field.numpy()[-9:], 0.)
    assert solver.contact_states[1].elastic_energy.numpy().item() == 0.

    # Prove the second interface would otherwise have loaded these nodes.
    model.contacts.pop(0)
    control = Solver(model, config)
    launch(control, 2, .01, horizon=.0625)
    assert control.contact_normal_force.numpy()[-5:-1, 2].sum() > 0.
    assert control.contact_friction_force.numpy()[-5:-1, 0].sum() < 0.
    assert control.nodal_k_contact.numpy()[-1] == 0.
    assert control._contact_kc.numpy()[-1, 0] > 0.


@pytest.mark.parametrize("fraction", [.01, .25, .899])
def test_small_gap_unit_invariance(config: SolverConfig, fraction: float) -> None:
    gap = 1.e-7
    p = gap * fraction
    radius = .9 * gap
    factor = radius / (radius - p)
    expected = [6. * factor * p, 6. * factor**2,
                6. * radius**2 * (-p / radius - math.log1p(-p / radius))]
    source = crossed(distance=gap - p, gap_min=gap)
    for units in (("kg", "m", "s"), ("kg", "km", "s"), ("Mg", "mm", "s"), ("g", "mm", "ms")):
        scale = resolve_unit_scale(source.units, units)
        model = Model()
        model.units = units
        model.output = source.output
        model.add_property(ShellProperty(1, thickness=.125 * scale.length, n_ipts=2))
        for pid, xyz in enumerate(np.split(source.nodes, 2), 1):
            young = source.materials[pid].E
            model.add_material(ElasticMaterial(pid, "panel", 8. * scale.density, E=young * scale.stress, nu=.25))
            model.add_part(source.parts[pid])
            model.add_elements("shell4", pid, [model.add_nodes(xyz * scale.length)])
        model.add_contact(replace(source.contacts[0], gap_min=gap * scale.length))
        solver = Solver(model, config)
        state = solver.contact_states[0]
        launch(solver)
        force = solver.contact_normal_force.numpy()[4:, 2].sum() / scale.force
        tangent = solver.nodal_k_contact.numpy()[4:].sum() / (2. * scale.stiffness)
        energy = state.elastic_energy.numpy().item() / scale.energy
        limit = 1.e-4 if config.precision == "float32" else 1.e-10
        np.testing.assert_allclose([force, tangent, energy], expected, rtol=limit)
        # Separate input rounding amplified near the pole from kernel error.
        packed_gap = 2. * float(state.gap.numpy()[0]) / scale.length
        packed_p = packed_gap - float(solver.x.numpy()[4, 2]) / scale.length
        y = packed_p / (.9 * packed_gap)
        ks, km = np.unique(state.stiffness.numpy().astype(float)) / scale.stiffness
        half_pair = .5 * ks * km / (ks + km)
        packed = [half_pair * packed_p / (1. - y), half_pair / (1. - y)**2,
                  half_pair * (.9 * packed_gap)**2 * (-y - math.log1p(-y))]
        np.testing.assert_allclose([force, tangent, energy], packed, rtol=tol(config))
        # Differentiate the actual stored energy with the actual packed
        # displacements on either side of the sample (unequal increments).
        x = solver.x.numpy().copy()
        center = float(x[4, 2])
        slopes, steps = [], []
        for sign in (-1., 1.):
            x[4:6, 2] = center - sign * 1.e-4 * min(p, radius - p) * scale.length
            step = (center - float(x[4, 2])) / scale.length
            assert sign * step > 0.
            solver.x.assign(x)
            launch(solver)
            steps.append(step)
            slopes.append((state.elastic_energy.numpy().item() / scale.energy - energy) / step)
        derivative = (steps[1] * slopes[0] - steps[0] * slopes[1]) / (steps[1] - steps[0])
        assert derivative == pytest.approx(force, rel=1.e-7)


def test_cutoff_brackets_representable_distance(config: SolverConfig) -> None:
    scalar = np.dtype(config.precision).type
    threshold = 5.e-4 if scalar == np.float32 else 1.e-10
    gap = .125
    radius = .9 * gap
    boundary = scalar(gap - radius + threshold * radius)
    # Exercise a wider bracket in addition to the adjacent-ULP cases.
    for sign in (-1, 1):
        distance = float(boundary + scalar(sign * 16) * np.spacing(boundary))
        remaining = float(Fraction(distance) - Fraction(gap) / 10)
        assert (remaining / radius > threshold) == (sign > 0)
        solver = Solver(crossed(distance=distance), config)
        launch(solver)
        state = solver.contact_states[0]
        assert state.deactivations.numpy()[0] == int(sign < 0)
        force = solver.contact_normal_force.numpy()[4:, 2].sum()
        if sign < 0:
            assert force == state.elastic_energy.numpy().item() == 0.
        else:
            assert force == pytest.approx(6. * (gap - distance) * radius / remaining, rel=tol(config))
            assert state.elastic_energy.numpy().item() > 0.


@pytest.mark.parametrize("count", [4, 5])
def test_self_contact_history_counts_both_edges(config: SolverConfig, count: int) -> None:
    source = crossed(self_contact=True, friction_form="incremental", friction_coeff=.25)
    lower, upper = np.split(source.nodes, 2)
    # Vary both external IDs and dense indices so neither canonical ordering
    # can hide a one-sided allocation on the row with fewer partners.
    for upper_first, upper_low_id in product((True, False), repeat=2):
        model = Model()
        model.output = source.output
        model.add_property(source.properties[1])
        for pid in (1, 2):
            model.add_material(source.materials[pid])
            model.add_part(source.parts[pid])
        # All lower edges are mutually separated by more than one gap.
        panels = range(1, count + 1)
        for panel in ((0, *panels) if upper_first else (*panels, 0)):
            points = upper if panel == 0 else lower + [0., .25 * (1 - panel), 0.]
            group = panel if upper_low_id else count - panel
            nodes = model.add_nodes(points, node_ids=np.arange(1, 5) + 4 * group)
            model.add_elements("shell4", 2 if panel == 0 else 1, [nodes])
            if panel == 0:
                top = nodes
                model.add_inivel(nodes, vx=.125)
        model.add_contact(source.contacts[0])
        solver = Solver(model, config)
        solver._launch_contacts(2, .02, .01, 0., dt12=.01)
        status = solver.status_buf.numpy()[0]
        state = solver.contact_states[0]
        used = np.count_nonzero(state.history_ids.numpy() != EMPTY_EDGE_HISTORY, axis=1)
        if count == 5:
            assert status == STATUS_CONTACT_OVERFLOW
            with pytest.raises(RuntimeError, match="friction|history"):
                solver._check_status_or_raise(2, .02)
        else:
            assert status == STATUS_OK
            assert sorted(used[used > 0]) == [1] * count + [4]
            # Re-read the mirrored traction on a second kick with no slip.
            # Both rows reserve history, but each pair is assembled once.
            for cycle in (2, 3):
                if cycle == 3:
                    solver.v.zero_()
                    launch(solver, cycle, .01)
                keys, traction = state.history_ids.numpy(), state.history_force.numpy()
                for i, slot in zip(*np.nonzero(keys != EMPTY_EDGE_HISTORY)):
                    j = keys[i, slot]
                    assert 0 <= j < len(state.conn) and i != j
                    reverse, = np.flatnonzero(keys[j] == i)
                    np.testing.assert_array_equal(traction[i, slot], -traction[j, reverse])
                normal = solver.contact_normal_force.numpy()[top, 2].sum()
                shear = solver.contact_friction_force.numpy()[top, 0].sum()
                stiffness = solver.nodal_k_contact.numpy()[top].sum()
                energy = state.elastic_energy.numpy().item()
                assert normal == pytest.approx(count * 6. * FAC * P, rel=tol(config))
                assert shear == pytest.approx(-count * 6. * FAC**2 * .01 * .125, rel=tol(config))
                assert stiffness == pytest.approx(count * 12. * FAC**2, rel=tol(config))
                assert energy == pytest.approx(count * 6. * G**2 * (-P / G - math.log1p(-P / G)), rel=tol(config))
