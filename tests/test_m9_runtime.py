# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Contact lifecycle, memory planning and failure-path regressions."""

from __future__ import annotations

import re

import numpy as np
import pytest
import warp as wp

from miniexp import (
    ContactSurfaceSpec, JohnsonCookMaterial, Model, OutputRequest, Part, PenaltyContact,
    SolidProperty, Solver, SolverConfig, STATUS_CONTACT_OVERFLOW, estimate_model_memory,
    STATUS_CONTACT_BVH, STATUS_CONTACT_NUMERICS, STATUS_DT_COLLAPSE,
)


def _failing_master() -> Model:
    m = Model("deleting master and surviving point mass")
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    m.add_nodes([(x, y, z) for z in (0, 1) for x, y in square])
    m.add_material(JohnsonCookMaterial(1, "jc", 7800., E=200e9, A=200e6, eps_max=.001))
    m.add_property(SolidProperty(1))
    m.add_part(Part(1, "block", 1, 1))
    m.add_elements("hex8", 1, [range(8)])
    m.add_inivel(range(4, 8), vz=100.)
    m.add_bc(range(4), True, True, True)
    m.add_point_mass([0], .01)
    m.add_node(.5, .5, -.075)
    m.add_point_mass([8], 1.)
    m.add_contact(PenaltyContact(
        ContactSurfaceSpec(part_ids=[1]), [8], gap_min=.1, stiffness=1000.,
        delete_segments_on_fail=True, friction_form="incremental", friction_coeff=.2,
        penalty_law="linear", vis_n=0.,
    ))
    # A separate interface survives. Its secondary mass falls from 975.01
    # to .01 in the deletion step, reducing the allowed dt below dt_max.
    ids = m.add_nodes([(-1, -1, -.05), (1, -1, -.05), (0, 1, -.05)])
    m.add_point_mass(ids, 1000.)
    m.add_bc(ids, True, True, True)
    m.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=[ids]), [0], gap_min=.1, stiffness=1.e9,
        penalty_law="linear", vis_n=0.,
    ))
    m.output = OutputRequest(t_end=5.e-5, dt_max=2.e-5)
    return m


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_contact_deletion_reassembles_before_dt(device: str, precision: str) -> None:
    solver = Solver(_failing_master(), SolverConfig(device=device, precision=precision, energy_log_every=1))
    result = solver.run()
    assert result.reached_t_end
    assert result.cell_fields["active"][0] == 0
    np.testing.assert_array_equal(result.mass[:8], [.01] + [0.] * 7)
    dt1, dt2, dt3 = (r.dt for r in result.energy_history.records[1:4])
    assert dt1 == dt2 == pytest.approx(2.e-5)
    assert dt3 == pytest.approx(.9 * np.sqrt(2 * .01 / 1.e9))
    # The free point receives a half-kick and a full kick before failure.
    v_half = -25. * dt1 / 2
    assert result.v[8, 2] == pytest.approx(v_half - 1000. * (.025 + v_half * dt1) * dt2)
    np.testing.assert_array_equal(solver.f.numpy()[1:9], 0.)
    np.testing.assert_array_equal(solver.nodal_k_contact.numpy()[1:9], 0.)
    state = solver.contact_states[0]
    np.testing.assert_array_equal(state.slot_seg_id.numpy(), -1)
    np.testing.assert_array_equal(state.surface.seg_active.numpy(), 0)
    np.testing.assert_array_equal(state.surface.lower.numpy(), 0.)
    np.testing.assert_array_equal(state.surface.upper.numpy(), 0.)
    assert solver.status_buf.numpy()[2] == 0


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize("wall_count", [0, 1, 2])
@pytest.mark.parametrize("delete", [False, True])
@pytest.mark.parametrize("form", ["viscous", "incremental"])
def test_resident_contact_memory(
    device: str, precision: str, timed: bool, wall_count: int, delete: bool, form: str,
) -> None:
    m = _failing_master()
    m.contacts[0].delete_segments_on_fail = delete
    m.contacts[0].friction_form = form
    if timed:
        m.contacts[0].t_stop = 1.e-5
    for normal in [(1., 0., 0.), (0., 0., 1.)][:wall_count]:
        m.add_rwall((-1., 0., -1.), normal, node_indices=[8, 8])
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    estimate = estimate_model_memory(m, solver.element_blocks, precision).contact_bytes
    arrays = [solver.nodal_k_contact, solver._contact_kc, solver._contact_horizon, solver.contact_normal_force,
              solver.contact_friction_force, solver._contact_v_start, solver._wall_bounds]
    if timed:
        arrays.extend([solver._prior_n, solver._prior_t])
    if solver._rwall_v_ref is not None:
        arrays.append(solver._rwall_v_ref)
    for wall in solver.rwall_states:
        arrays.extend(a for a in vars(wall).values() if isinstance(a, wp.array))
    for state in solver.contact_states:
        for obj in (state, state.surface):
            arrays.extend(a for a in vars(obj).values() if isinstance(a, wp.array))
        arrays.extend(pairs for pairs, _ in state.surface.owners)
    # Isolate Warp's private resident allocations, excluding the shared sort
    # workspace. Rebuilding in place must preserve the handle and footprint.
    reports: list[str] = []
    with wp.ScopedMemoryTracker("contact", print=False, report_func=reports.append) as tracker:
        tracker.clear()
        trees = [wp.Bvh(s.surface.lower, s.surface.upper) for s in solver.contact_states]
        for tree in trees:
            handle = tree.id
            tree.rebuild()
            assert tree.id == handle
        tracker.report(max_items=100)
    native = sum(map(int, re.findall(r"(\d+) B : [^ ]+ : \(native:bvh\)", reports[0])))
    actual = sum(a.capacity for a in arrays) + native
    # CUDA also allocates an int refit count for each of the 2N-1 nodes.
    cpu_delta = sum(4 * (2 * s.surface.count - 1) for s in solver.contact_states)
    assert native > 0
    assert estimate == actual + (cpu_delta if device == "cpu" else 0)
    print(f"[M9 {device} {precision}] resident={actual} estimate={estimate} tree={native} bytes")


def _plates(count: int, form: str) -> Model:
    m = Model()
    for i in range(count):
        m.add_nodes([(x, y, -.001 * i) for x, y in [(-1, -1), (1, -1), (0, 1)]])
    slave = m.add_node(0, 0, .05)
    m.add_point_mass(range(m.num_nodes), 1.)
    m.add_bc(range(slave), True, True, True)
    m.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=np.arange(slave).reshape(-1, 3)), [slave],
        gap_min=.1, stiffness=100., friction_form=form, friction_coeff=.3,
        penalty_law="linear", vis_n=0.,
    ))
    m.output = OutputRequest(t_end=.001)
    return m


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_detached_slave_with_residual_point_mass(device: str, precision: str) -> None:
    model = _failing_master()
    survivor = model.add_node(0., -.25, 0.)
    model.add_point_mass([survivor], 1.)
    model.add_bc([survivor], True, True, True)
    contact = model.contacts[1]
    contact.slave_nodes = np.array([0, survivor], dtype=np.int32)
    contact.delete_segments_on_fail = True
    contact.friction_form = "incremental"
    contact.friction_coeff = .2
    contact.stiffness = 1.e5
    contact.t_stop = 4.5e-5
    model.bcs[1].fix_x = False
    model.add_inivel([9, 10, 11], vx=1.)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    result = solver.run()
    assert result.mass[0] == .01
    state = solver.contact_states[1]
    np.testing.assert_array_equal(state.slave_nodes.numpy(), [-1, survivor])
    assert solver.contact_states[0].slave_nodes.numpy()[0] == 8
    # The surviving row accumulates slip through the trailing kick at t_stop.
    # Its staggered increments are 10, 20 and 12.5 microseconds at nearly 1 m/s.
    prior = solver._prior_t.numpy()
    np.testing.assert_array_equal(prior[0], 0.)
    assert prior[survivor, 0] == pytest.approx(4.25, rel=1.e-5)
    np.testing.assert_array_equal(state.slot_seg_id.numpy(), -1)
    np.testing.assert_array_equal(state.slot_side.numpy(), 0)
    np.testing.assert_array_equal(state.slot_ft.numpy(), 0.)
    np.testing.assert_array_equal(solver.contact_friction_force.numpy(), 0.)
    np.testing.assert_array_equal(solver.f.numpy()[0], 0.)
    np.testing.assert_array_equal(solver.nodal_k_contact.numpy(), 0.)


@pytest.mark.host
@pytest.mark.parametrize("mode", ["symmetric", "self_contact"])
def test_unsupported_pairing(mode: str) -> None:
    model = _plates(1, "viscous")
    setattr(model.contacts[0], mode, True)
    with pytest.raises(ValueError, match=mode):
        Solver(model)


def test_incremental_history_overflow_is_explicit(device: str) -> None:
    solver = Solver(_plates(5, "incremental"), SolverConfig(device=device))
    with pytest.raises(RuntimeError, match="four simultaneous"):
        solver.run()
    assert solver.last_status_code == STATUS_CONTACT_OVERFLOW
    solver = Solver(_plates(5, "viscous"), SolverConfig(device=device))
    solver.run()
    # All five contribute the viscous stiffness bound at final synchronization.
    assert solver.nodal_k_contact.numpy()[-1] == pytest.approx(5 * np.sqrt(200.) / .001)


@pytest.mark.parametrize("reverse", [False, True])
def test_contact_error_precedence(device: str, reverse: bool) -> None:
    model = _plates(5, "incremental")
    far = model.add_node(1.e40, 0., 0.)
    model.add_point_mass([far], 1.)
    slaves = [far - 1, far]
    model.contacts[0].slave_nodes = slaves[::-1] if reverse else slaves
    solver = Solver(model, SolverConfig(device=device, precision="float64"))
    with pytest.raises(RuntimeError, match="BVH"):
        solver.run()
    assert solver.last_status_code == STATUS_CONTACT_BVH


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_contact_wall_readbacks(device: str, precision: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _plates(1, "incremental")
    model.contacts[0].t_start = .002
    model.contacts[0].t_stop = .012
    model.add_rwall((0., 0., 0.), (1., 0., 0.), node_indices=[3])
    model.output = OutputRequest(t_end=.013, dt_max=.0001)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    reads = []
    numpy = wp.array.numpy

    def tracked(array):
        reads.append(id(array))
        return numpy(array)

    monkeypatch.setattr(wp.array, "numpy", tracked)
    result = solver.run()
    assert result.cycles == 130
    # Exclude initial KE and final snapshots. Include the final status check.
    start = reads.index(id(solver.ke_buf)) + 1
    end = reads.index(id(solver.ke_buf), start)
    status, dt = id(solver.status_buf), id(solver.dt_min_buf)
    assert reads[start:end] == [status, dt] * result.cycles + [status]
    assert reads.count(id(solver.contact_states[0].deactivations)) == 1


@pytest.mark.parametrize("timed", [False, True])
def test_cancelling_forces_cannot_hide_channel_overflow(device: str, timed: bool) -> None:
    model = Model()
    slave = model.add_node(.0625, 0., .0625)
    for i in range(4):
        plane = [(x, y, 0.) for x, y in [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]]
        master = model.add_nodes(plane if i % 2 else [(z, y, x) for x, y, z in plane])
        model.add_bc(master, True, True, True)
        model.add_contact(PenaltyContact(
            ContactSurfaceSpec(segments=[master]), [slave], gap_min=1.0625, stiffness=2.e38,
            friction_coeff=1., vis_n=0., vis_t=2., penalty_law="linear",
            t_start=.001 if timed else 0.,
        ))
    model.add_inivel([slave], vx=1., vz=1.)
    model.add_point_mass(range(model.num_nodes), 1.e38)
    model.output = OutputRequest(t_end=.002 if timed else .001)
    # Normal and friction each sum to about 4e38 on two axes, but cancel
    # in the resultant. Each individual contribution fits in float32.
    solver = Solver(model, SolverConfig(device=device, precision="float32"))
    with pytest.raises(RuntimeError, match="unrepresentable contact"):
        solver.run()
    assert solver.last_status_code == STATUS_CONTACT_NUMERICS
    assert np.all(np.isfinite(solver.f.numpy()))
    reference = Solver(model, SolverConfig(device=device, precision="float64")).run()
    final = reference.energy_history.records[-1]
    assert final.contact_normal_work > 0.
    assert final.contact_friction_work == pytest.approx(-final.contact_normal_work)
    assert final.energy_balance_ratio == pytest.approx(1.)


@pytest.mark.parametrize("dt", [1.e-46, 1.e-45])
def test_unrepresentable_float32_drift_or_half_kick(device: str, dt: float) -> None:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1.)
    model.add_inivel([0], vx=1.e30)
    model.output = OutputRequest(t_end=dt, dt_min_abort=1.e-50)
    solver = Solver(model, SolverConfig(device=device, precision="float32"))
    with pytest.raises(RuntimeError, match="unrepresentable time step"):
        solver.run()
    assert solver.last_status_code == STATUS_DT_COLLAPSE
    np.testing.assert_array_equal(solver.x.numpy(), 0.)


@pytest.mark.parametrize("moving_master", [False, True])
def test_fast_swept_approach(device: str, moving_master: bool) -> None:
    m = _plates(1, "viscous")
    m.contacts[0].gap_min = .001
    m.bcs.clear()
    if moving_master:
        m.add_inivel(range(3), vz=100.)
    else:
        m.add_inivel([3], vz=-100.)
    m.output = OutputRequest(t_end=.002, max_cycles=1)
    result = Solver(m, SolverConfig(device=device)).run()
    assert result.final_time == pytest.approx(.00025)
    assert result.x[3, 2] - result.x[0, 2] == pytest.approx(.025)


def _free_pair(height: float, **options) -> Model:
    m = Model()
    m.add_nodes([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0), (0, 0, height)])
    m.add_point_mass(range(4), .25)
    m.add_point_mass([4], 1.)
    m.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=[(0, 1, 2, 3)]), [4], gap_min=.1, stiffness=100., **options,
    ))
    return m


@pytest.mark.parametrize("law", ["linear", "hyperbolic_gap"])
def test_free_viscous_pair_cannot_generate_energy(device: str, law: str) -> None:
    m = _free_pair(.09, friction_coeff=.5, penalty_law=law)
    m.add_bc(range(5), fix_y=True, fix_z=True)
    m.add_inivel([4], vx=.001)
    m.output = OutputRequest(t_end=1.)
    result = Solver(m, SolverConfig(device=device, energy_log_every=1)).run()
    history = result.energy_history.records
    assert history[-1].kinetic_energy < history[0].kinetic_energy
    assert max(np.diff([r.kinetic_energy for r in history])) <= 1.e-18
    assert max(np.diff([r.contact_friction_work for r in history])) <= 1.e-18


@pytest.mark.parametrize("form", ["viscous", "incremental"])
def test_inactive_time_excluded_from_contact_kick(device: str, form: str) -> None:
    m = _free_pair(.09, friction_coeff=.5, friction_form=form, t_start=.5)
    m.add_bc(range(5), fix_y=True, fix_z=True)
    m.add_inivel([4], vx=.001)
    m.output = OutputRequest(t_end=.501)
    result = Solver(m, SolverConfig(device=device)).run()
    assert result.cycles == 2
    impulse = .0005 * .001 * np.sqrt(2 * 100 * .1 / .09) if form == "viscous" else 0.
    assert result.v[4, 0] == pytest.approx(.001 - impulse)


def test_free_flight_into_stiff_contact(device: str) -> None:
    m = _free_pair(.15)
    m.add_inivel([4], vz=-.1)
    m.output = OutputRequest(t_end=.85)
    result = Solver(m, SolverConfig(device=device)).run()
    assert result.v[4, 2] > result.v[0, 2]
    assert result.energy_history.records[-1].kinetic_energy <= .005


@pytest.mark.parametrize("accelerated", [True, False])
def test_no_crossing_from_rest_or_delayed_start(device: str, accelerated: bool) -> None:
    m = _free_pair(.2, t_start=0. if accelerated else .1)
    m.add_bc(range(4), True, True, True)
    if accelerated:
        m.add_load([4], fz=-1.)
    else:
        m.add_inivel([4], vz=-.5)
    m.output = OutputRequest(t_end=1.)
    result = Solver(m, SolverConfig(device=device)).run()
    assert result.x[4, 2] > 0.
    assert result.energy_history.records[-1].contact_normal_work != 0.


@pytest.mark.parametrize("side", [0, 1])
def test_reject_free_massless_contact_nodes(side: int) -> None:
    m = _free_pair(.09)
    del m.point_masses[side]
    with pytest.raises(ValueError, match="positive mass"):
        Solver(m, SolverConfig(device="cpu"))


@pytest.mark.parametrize("field", ["stiffness", "gap_min", "vis_n", "vis_t", "friction_coeff"])
@pytest.mark.parametrize("value", [1.e-50, 1.e50])
def test_float32_contact_packing(field: str, value: float) -> None:
    m = _free_pair(.09)
    setattr(m.contacts[0], field, value)
    with pytest.raises(ValueError, match="float32"):
        Solver(m, SolverConfig(device="cpu", precision="float32"))


@pytest.mark.parametrize("law", ["linear", "hyperbolic_gap"])
def test_initial_separation_lost_in_float32(device: str, law: str) -> None:
    origin = 2.**21
    model = Model()
    model.add_nodes([(x, y, origin) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    model.add_node(0., 0., origin + .0625)
    model.add_point_mass(range(5), 1.)
    model.add_bc(range(5), True, True, True)
    model.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=[(0, 1, 2, 3)]), [4], gap_min=.125, stiffness=128., penalty_law=law,
    ))
    model.output = OutputRequest(t_end=.001)
    with pytest.raises(ValueError, match="separation.*float32"):
        Solver(model, SolverConfig(device=device, precision="float32"))
    solver = Solver(model, SolverConfig(device=device, precision="float64"))
    solver.run()
    assert solver.f.numpy()[4, 2] == pytest.approx(8. if law == "linear" else 16.)


@pytest.mark.parametrize("case", ["initial", "swept_master", "swept_slave"])
def test_float64_bvh_out_of_float32_range(device: str, case: str) -> None:
    model = Model()
    for z in (0., 1.e40 if case == "initial" else 1.):
        model.add_nodes([(-1., -1., z), (1., -1., z), (0., 1., z)])
    model.add_node(0., 0., -1.)
    model.add_point_mass(range(7), 1.)
    model.add_contact(PenaltyContact(
        ContactSurfaceSpec(segments=[(0, 1, 2), (3, 4, 5)]), [6], gap_min=.1, stiffness=100.,
    ))
    model.output = OutputRequest(t_end=1.)
    config = SolverConfig(device=device, precision="float64")
    if case == "initial":
        with pytest.raises(ValueError, match="BVH bounds.*float32"):
            Solver(model, config)
        return
    if case == "swept_master":
        model.add_inivel([3, 4, 5], vz=1.e40)
    else:
        model.add_inivel([6], vz=-1.e40)
    solver = Solver(model, config)
    with pytest.raises(RuntimeError, match="BVH"):
        solver.run()
    surface = solver.contact_states[0].surface
    assert np.isfinite(surface.lower.numpy()).all()
    assert np.isfinite(surface.upper.numpy()).all()


@pytest.mark.host
def test_planner_budgets_largest_tree_rebuild() -> None:
    from miniexp.resources import DeviceMemoryInfo, HostMemoryInfo, plan_execution

    m = _plates(16, "viscous")
    estimate = estimate_model_memory(m, [], "float32")
    assert estimate.temp_init_bytes >= 52 * 16 + 24
    free = estimate.total_bytes - 1
    with pytest.raises(MemoryError, match="Insufficient memory"):
        plan_execution(
            m, [], device="cuda:0", precision="float32", memory_buffer_frac=0.,
            _device_mem_override=DeviceMemoryInfo("cuda:0", "test", True, free, free),
            _host_mem_override=HostMemoryInfo(0, 0),
        )
