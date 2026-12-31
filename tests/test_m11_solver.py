# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Zero-offset tied force, mass and drift against analytic two-cell patches."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from miniexp.model import ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, SolidProperty
from miniexp.solver import Solver, SolverConfig


@pytest.mark.host
def test_public_tied_numerics_status() -> None:
    import miniexp
    from miniexp import STATUS_TIED_NUMERICS

    assert "STATUS_TIED_NUMERICS" in miniexp.__all__
    assert STATUS_TIED_NUMERICS == 12


def _patch(origin: float = 0.) -> Model:
    from miniexp.model import TiedContact

    m = Model()
    m.add_material(ElasticMaterial(1, "solid", 8., E=100., nu=.25))
    m.add_property(SolidProperty(1))
    for part, z, size in [(1, -1, 1.), (2, 0, .5)]:
        m.add_part(Part(part, "cell", 1, 1))
        ids = m.add_nodes([(origin + x * size, y * size, h) for h in (z, z+1)
                           for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))])
        m.add_elements("hex8", part, [ids])
    m.add_tie(TiedContact([8, 9, 10, 11], ContactSurfaceSpec(segments=[[4, 5, 6, 7]])))
    m.output = OutputRequest(t_end=.01, dt_max=.01)
    return m


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_tied_mass_kick_work_and_storage(device: str, precision: str) -> None:
    m = _patch()
    m.add_load([10], fz=8.)
    m.add_bc([4], fix_z=True)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    tied = solver.tied
    tol = 1.e-5 if precision == "float32" else 1.e-10
    effective = solver.effective_mass.numpy()
    physical = solver.mass.numpy().copy()
    expected = physical.copy()
    expected[4:8] += .25 * np.array([2.25, .75, .25, .75])
    expected[8:12] = 0.
    np.testing.assert_allclose(effective, expected, atol=0., rtol=1.e-12)
    assert effective.sum() == pytest.approx(physical.sum(), rel=1.e-12)
    result = solver.run()
    assert result.cycles == 1 and result.reached_t_end
    np.testing.assert_array_equal(result.mass, physical)
    a = np.zeros(16)
    a[5:8] = 2. / expected[5:8]
    a[8:12] = [0., a[5]/2, a[4:8].mean(), a[7]/2]
    np.testing.assert_allclose(solver.a.numpy()[:, 2], a, atol=tol, rtol=tol)
    np.testing.assert_allclose(result.v[:, 2], .005 * a, atol=0., rtol=tol)
    np.testing.assert_allclose(result.x[:, 2] - result.x0[:, 2], .00005 * a, atol=0., rtol=tol)
    assert result.energy_history.records[-1].external_work == pytest.approx(8.*.00005*a[10], rel=tol)
    assert solver.compute_kinetic_energy() == pytest.approx(.5 * (physical @ result.v[:, 2]**2), rel=tol)
    assert solver.compute_effective_kinetic_energy() == pytest.approx(.5 * (effective @ result.v[:, 2]**2), rel=tol)
    assert solver.compute_effective_kinetic_energy() > solver.compute_kinetic_energy()
    assert np.max(tied.residual.numpy()) <= tol
    assert abs(tied.work.numpy()[0]) <= tol * result.energy_history.records[-1].external_work
    arrays = [a for a in vars(tied).values() if isinstance(a, wp.array)]
    assert sum(a.capacity for a in arrays) == solver.resource_plan.estimate.contact_bytes
    nodal = [solver.x0, solver.x, solver.v, solver.a, solver.f, solver.mass,
             solver.base_point_mass, solver.node_elem_count, solver.bc_mask]
    if precision == "float32":
        nodal.append(solver._drift_error)
    else:
        assert solver._drift_error is None
    assert sum(a.capacity for a in nodal) == solver.resource_plan.estimate.nodal_bytes
    scalar = [solver.dt_min_buf, solver.energy_buf, solver.ke_buf, solver.mom_buf, solver.status_buf]
    plan = solver.resource_plan.estimate
    assert sum(a.capacity for a in scalar) == (plan.total_bytes - plan.nodal_bytes - plan.temp_init_bytes
                                              - plan.element_bytes - plan.contact_bytes - plan.load_bytes)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_tied_fixed_main_reaction(device: str, precision: str) -> None:
    m = _patch()
    m.add_bc([4, 5, 6, 7], fix_x=True, fix_y=True, fix_z=True)
    m.add_load([10], fx=8., fy=-12., fz=4.)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    result = solver.run()
    np.testing.assert_array_equal(result.x, result.x0)
    np.testing.assert_array_equal(result.v, np.zeros_like(result.v))
    np.testing.assert_array_equal(solver.f.numpy()[4:8], np.tile([2., -3., 1.], (4, 1)))
    assert result.energy_history.records[-1].external_work == 0.


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_tied_force_moment_and_virtual_work(device: str, precision: str) -> None:
    m = _patch()
    m.add_inivel(range(m.num_nodes), vx=1., vy=-.5, vz=.25)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    tol = 1.e-5 if precision == "float32" else 1.e-10
    force = np.zeros_like(m.nodes)
    force[8:12] = [[1., .5, -3.], [-1., 0., 4.], [5., 1., 2.], [-3., 2., 0.]]
    solver.f.assign(force.astype(solver.prec.np_float))
    solver.tied.transfer(solver.f, solver.status_buf)
    condensed = solver.f.numpy().astype(float)
    np.testing.assert_allclose(condensed.sum(axis=0), force.sum(axis=0), atol=tol)
    np.testing.assert_allclose(np.cross(m.nodes, condensed).sum(axis=0),
                               np.cross(m.nodes, force).sum(axis=0), atol=tol)
    variation = np.random.default_rng(42).normal(size=force.shape)
    p, q, r, s = variation[4:8]
    variation[8:12] = [p, (p+q)/2, (p+q+r+s)/4, (p+s)/2]
    assert np.sum(variation * condensed) == pytest.approx(np.sum(variation * force), abs=tol)
    result = solver.run()
    np.testing.assert_allclose(solver.compute_linear_momentum(), [10., -5., 2.5], atol=tol)
    angular = np.cross(result.x, result.mass[:, None] * result.v).sum(axis=0)
    expected = np.cross(m.nodes, result.mass[:, None] * [1., -.5, .25]).sum(axis=0)
    np.testing.assert_allclose(angular, expected, atol=tol)


def test_tied_rejects_packed_face_collapse(device: str) -> None:
    with pytest.raises(ValueError, match="collapsed after float32 packing"):
        Solver(_patch(origin=2.**25), SolverConfig(device=device, precision="float32"))


@pytest.mark.parametrize("shift,reason", [(.875, "collapsed"), (2.5, "parallelogram lost")])
def test_tied_rejects_packed_fourth_corner(device: str, shift: float, reason: str) -> None:
    from miniexp.model import TiedContact

    m = Model()
    m.add_material(ElasticMaterial(1, "solid", 8., E=100., nu=.25))
    m.add_property(SolidProperty(1))
    main = [(0., 0.), (.875, -1.), (.875+shift, -1.), (shift, 0.)]
    secondary = [(0., 0.), (2., 0.), (2., 1.), (0., 1.)]
    for part, base, z in [(1, main, -1), (2, secondary, 0)]:
        m.add_part(Part(part, "cell", 1, 1))
        ids = m.add_nodes([(2.**24+x, y, h) for h in (z, z+1) for x, y in base])
        m.add_elements("hex8", part, [ids])
    m.add_tie(TiedContact([8], ContactSurfaceSpec(segments=[[4, 5, 6, 7]])))
    m.validate()
    with pytest.raises(ValueError, match=reason):
        Solver(m, SolverConfig(device=device, precision="float32"))


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_tied_nonuniform_initial_ke_gap(device: str, precision: str) -> None:
    m = _patch()
    for i, x in enumerate(m.nodes[:, 0]):
        m.add_inivel([i], vz=x)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    records = solver.run().energy_history.records
    first, last = records
    assert first.lumping_energy_gap == pytest.approx(.0625)
    assert first.effective_balance_error == 0.
    assert last.effective_balance_error == pytest.approx(
        last.total_energy - first.kinetic_energy + last.lumping_energy_gap
        - first.lumping_energy_gap - last.tied_work
    )


def test_tied_lumping_and_staggered_balance(tmp_path: Path) -> None:
    """No applied moment about the origin. Distinguish mass lumping from drift."""
    errors = []
    for dt in (1.e-4, 1.e-5):
        model = _patch()
        model.add_load([4], fz=1.)
        model.output = OutputRequest(.01, dt_max=dt, dt_history=.002)
        solver = Solver(model, SolverConfig(device="cpu", precision="float64"))
        result = solver.run()
        history = result.energy_history
        assert len(history.records) == 6
        last = history.records[-1]
        physical_l = np.cross(result.x, result.mass[:, None] * result.v).sum(axis=0)
        effective_l = np.cross(result.x, solver.effective_mass.numpy()[:, None] * result.v).sum(axis=0)
        np.testing.assert_allclose(last.angular_momentum, physical_l, atol=1.e-16)
        np.testing.assert_allclose(last.effective_angular_momentum, effective_l, atol=1.e-16)
        np.testing.assert_allclose(last.angular_momentum_gap, effective_l - physical_l, atol=1.e-16)
        assert np.max(np.abs(effective_l)) < 1.e-10
        assert np.max(np.abs(physical_l)) > 5.e-4
        assert last.total_energy / last.external_work < -.1
        assert last.tied_work == 0.
        errors.append(abs(last.effective_balance_error / last.external_work))
        print(dt, last.total_energy / last.external_work, errors[-1], physical_l, effective_l)
        path = history.write_csv(tmp_path / "tied.csv")
        with path.open(encoding="utf8") as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == len(history.records)
        for row, rec in zip(rows, history.records):
            assert float(row["effective_kinetic_energy"]) == rec.effective_kinetic_energy
            assert float(row["effective_balance_error"]) == rec.effective_balance_error
            assert float(row["angular_momentum_gap_x"]) == rec.angular_momentum_gap[0]
    assert errors[0] <= .01
    assert errors[1] <= .11 * errors[0]


def test_compensated_drift_retains_sub_ulp_steps(device: str) -> None:
    m = Model()
    m.add_node(1., 0., 0.)
    m.add_point_mass([0], 1.)
    m.add_inivel([0], vx=.01)
    m.output = OutputRequest(t_end=.0002, dt_max=2.e-6)
    solver = Solver(m, SolverConfig(device=device, precision="float32"))
    result = solver.run()
    assert result.x[0, 0] == np.float32(1.000002)


@pytest.mark.parametrize("sign", [-1., 1.])
def test_initial_coordinate_rounding_in_compensated_drift(device: str, sign: float) -> None:
    """The first drift includes input rounding but a fixed node cannot move."""
    ulp = 2.**-23
    active = sign * (1. + .375 * ulp)
    fixed = sign * (1. + .500000001 * ulp)
    m = Model()
    m.add_nodes([[active, 0., 0.], [fixed, 0., 0.], [fixed, 0., 0.]])
    m.add_point_mass([0, 1, 2], 1.)
    m.add_inivel([0], vx=sign * .25 * ulp)
    m.add_inivel([1], vx=sign)
    m.add_bc([1], fix_x=True)
    m.output = OutputRequest(t_end=1., dt_max=1.)
    solver = Solver(m, SolverConfig(device=device, precision="float32"))
    packed = m.nodes.astype(np.float32)
    np.testing.assert_array_equal(solver.x.numpy(), packed)
    result = solver.run()
    np.testing.assert_array_equal(result.x0, m.nodes)
    np.testing.assert_array_equal(result.x[1:], packed[1:])
    assert result.x[0, 0] == np.float32(active + sign * .25 * ulp)
