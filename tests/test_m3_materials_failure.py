# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M3 constitutive, failure, Radioss reader and OpenCourant verification."""

from __future__ import annotations

import csv
from fractions import Fraction
import math
import os
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from miniexp import (
    STATUS_MATERIAL_NONCONVERGENCE,
    STATUS_OK,
    CowperSymondsMaterial,
    ElasticMaterial,
    FailureModel,
    JohnsonCookFailure,
    JohnsonCookMaterial,
    Material,
    Model,
    OutputRequest,
    Part,
    PlasticStrainFailure,
    RunResult,
    SolidProperty,
    Solver,
    SolverConfig,
    TabulatedPlasticMaterial,
    ZerilliArmstrongMaterial,
)
from miniexp.io.rad import _parse_mixed_row, _parse_row_floats, load_rad
from miniexp.io.rad.cards import _parse_id_list_lines


_FACE = [(0, 0), (1, 0), (1, 1), (0, 1)]


@pytest.fixture(scope="module", autouse=True)
def _register_m3_kernels() -> None:
    """Register the tested specializations before the first launch.

    Warp recompiles the entire Hex8 module each time another closure is added.
    Registering together keeps cold CPU and CUDA runs to one build per device.
    """
    from miniexp.elements.hex8 import _build_hex8_kernels
    from miniexp.precision import get_precision

    double = get_precision("float64")
    for law in ("law36_plas_tab", "law44_cowper_symonds", "law02_zerilli_armstrong"):
        _build_hex8_kernels(law, None, get_precision("float32"))
    for law in ("law36_plas_tab", "law44_cowper_symonds"):
        _build_hex8_kernels(law, None, double)
        _build_hex8_kernels(law, "fail_johnson_cook", double)
    _build_hex8_kernels("law02_zerilli_armstrong", None, double)
    _build_hex8_kernels("law02_johnson_cook", None, double)
    _build_hex8_kernels("law02_johnson_cook", "fail_johnson_cook", double)
    for prec in (double, get_precision("float32")):
        _build_hex8_kernels("law36_plas_tab", "fail_plastic_strain", prec)
        _build_hex8_kernels("law01_elastic", None, prec)
        _build_hex8_kernels("law02_johnson_cook", "fail_plastic_strain", prec)


def _cube(mat: Material) -> Model:
    model = Model("unit_cube")
    nodes = np.array([(x, y, z) for z in (0, 1) for x, y in _FACE], dtype=float)
    model.add_nodes(nodes)
    model.add_material(mat)
    model.add_property(SolidProperty(1, hg_visc=0, hg_stiff=0, q1_quad=0, q2_lin=0))
    model.add_part(Part(1, "cube", mat.mat_id, 1))
    model.add_elements("hex8", 1, [range(8)])
    model.add_bc(np.where(nodes[:, 0] == 0)[0], fix_x=True)
    model.add_bc(np.where(nodes[:, 1] == 0)[0], fix_y=True)
    model.add_bc(np.where(nodes[:, 2] == 0)[0], fix_z=True)
    return model


def _uniaxial(
    device: str,
    mat: TabulatedPlasticMaterial | CowperSymondsMaterial | ZerilliArmstrongMaterial | JohnsonCookMaterial,
    ep: float,
    rate: float,
    sigma_z: float,
    failure: FailureModel | None = None,
    label: str = "",
) -> RunResult:
    """Drive one exact uniaxial-stress increment through the full solver.

    Superpose elastic strains and the isochoric J2 plastic strain. For a unit
    edge the midpoint strain is dx/(1+dx/2). Invert it for the initial nodal
    velocities, which are unchanged on the first stress-free leapfrog step.
    """
    model = _cube(mat)
    if failure is not None:
        model.add_failure(failure)
    dt = ep / rate
    axial = math.copysign(ep, sigma_z)
    lateral = -0.5 * axial - mat.nu * sigma_z / mat.E
    strains = np.array([lateral, lateral, axial + sigma_z / mat.E])
    speed = strains / ((1.0 - 0.5 * strains) * dt)
    for i, xyz in enumerate(model.nodes):
        model.add_inivel([i], *(xyz * speed))
    model.output = OutputRequest(t_end=dt)
    solver = Solver(model, SolverConfig(device=device, precision="float64"))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.cycles == 1
    actual_ep, actual_rate, mat_rate = solver.block_states[0][1].state.numpy()[0]
    assert mat_rate == actual_rate
    fields = result.cell_fields
    if fields["active"][0]:
        vm = fields["von_mises"][0]
        error = abs(vm / abs(sigma_z) - 1)
        print(f"[M3 {label} {device}] ep={ep:g} rate={rate:g}/s "
              f"vm={vm/1e6:.6f} MPa ref={abs(sigma_z)/1e6:.6f} MPa err={error:.3e}")
        assert error < 1e-6
        assert -fields["pressure"][0] / vm == pytest.approx(math.copysign(1/3, sigma_z))
    else:
        assert failure is not None
    assert actual_ep == pytest.approx(ep, rel=1e-6)
    assert actual_rate == pytest.approx(rate, rel=1e-6)
    return result


def test_m3_law36_breakpoints_and_extrapolation(device: str) -> None:
    # Softening below the initial yield requires a wider bracket than
    # (trial stress - initial yield)/(3G), including in a single increment.
    x = np.array([0, 0.001, 0.002, 0.004])
    y = np.array([220, 240, 200, 260]) * 1e6
    mat = TabulatedPlasticMaterial(1, "table", 7800, E=200e9, curves=[(0, x, y)],
                                   log_rate_interp=True)
    for ep, stress_mpa in [(0.0005, 230), (0.001, 240), (0.0015, 220),
                           (0.002, 200), (0.003, 230), (0.004, 260), (0.005, 290)]:
        _uniaxial(device, mat, ep, 100, stress_mpa * 1e6, label="LAW36")


@pytest.mark.parametrize("log_rate", [False, True])
def test_m3_law36_two_rates(device: str, log_rate: bool) -> None:
    x = np.array([0, 0.004])
    curves = [(10, x, np.array([200e6, 240e6])), (1000, x, np.array([300e6, 420e6]))]
    mat = TabulatedPlasticMaterial(1, "rates", 7800, E=200e9, curves=curves,
                                   log_rate_interp=log_rate)
    # 100/s is the geometric mean. Both curves are sampled at mid-strain.
    weight = 0.5 if log_rate else (100 - 10) / (1000 - 10)
    _uniaxial(device, mat, 0.002, 100, 220e6 + weight * 140e6, label=f"LAW36 log={log_rate}")


@pytest.mark.parametrize("rate,icc", [(50, 0), (200, 0), (200, 1), (200, 2)])
def test_m3_law44(device: str, rate: int, icc: int) -> None:
    ep = 0.002
    mat = CowperSymondsMaterial(1, "cs", 7800, E=200e9, A=200e6, B=800e6, n=0.4,
                                C=5000, P=4, sigma_max=220e6 if icc else 0, icc=icc)
    rq = 1 + (rate / mat.C) ** (1 / mat.P)
    strength = mat.A + mat.B * ep**mat.n
    assert strength > mat.sigma_max
    expected = (strength if not icc else mat.sigma_max) * (1 if icc == 2 else rq)
    _uniaxial(device, mat, ep, rate, expected, label=f"LAW44 icc={icc}")


@pytest.mark.parametrize("rate,icc", [(50, 0), (200, 0), (200, 1), (200, 2)])
def test_m3_zerilli_armstrong(device: str, rate: int, icc: int) -> None:
    ep = 0.002
    mat = ZerilliArmstrongMaterial(1, "za", 7800, E=200e9, C0=180e6, C1=300e6, C3=0.004,
                                   C4=0.0003, C5=800e6, n=0.4, eps0_dot=2,
                                   sigma_max=200e6 if icc else 0, icc=icc)
    assert mat.temp_ref == 300
    thermal = mat.C1 * math.exp((-mat.C3 + mat.C4 * math.log(rate / mat.eps0_dot)) * mat.temp_ref)
    strength = mat.C0 + mat.C5 * ep**mat.n
    assert strength > mat.sigma_max
    expected = (strength if not icc else mat.sigma_max) + (0 if icc == 2 else thermal)
    _uniaxial(device, mat, ep, rate, expected, label=f"ZA icc={icc}")


@pytest.mark.parametrize("parameter", ["C3", "C4"])
def test_m3_zerilli_negative_parameter(device: str, parameter: str) -> None:
    mat = ZerilliArmstrongMaterial(1, "za", 7800, E=200e9, C0=180e6, **{parameter: -0.1})
    with pytest.raises(ValueError, match=parameter):
        Solver(_cube(mat), SolverConfig(device=device, precision="float64"))


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_m3_plastic_strain_deletion(device: str, precision: str, tmp_path: Path) -> None:
    model = _cube(JohnsonCookMaterial(1, "jc", 7800, E=200e9, A=200e6))
    model.add_failure(PlasticStrainFailure(1, 1, eps_p_max=0.001))
    model.add_inivel(range(4, 8), vz=100)
    model.output = OutputRequest(t_end=1e-4, dt_max=2e-5, output_dir=str(tmp_path))
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    fields = result.cell_fields
    assert fields["active"][0] == fields["von_mises"][0] == 0
    assert fields["damage"][0] == 1
    assert fields["eff_plastic_strain"][0] >= 0.001
    np.testing.assert_array_equal(result.mass, np.zeros(8))
    np.testing.assert_array_equal(solver.node_elem_count.numpy(), np.zeros(8))
    final = ET.parse(max(tmp_path.glob("*.vtu")))
    for name in ("active", "damage"):
        data = final.find(f".//CellData/DataArray[@Name='{name}']")
        assert data is not None and float(data.text) == fields[name][0]


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_m3_shared_mass_and_timestep(device: str, precision: str) -> None:
    # Pull the outer face of a thin layer. Its first increment crosses eps_max,
    # so the undisturbed unit cube alone determines the next Courant step.
    h, rho = 0.125, 7800
    model = Model()
    model.add_nodes([(x, y, z) for z in (0, 1, 1 + h) for x, y in _FACE])
    model.add_property(SolidProperty(1))
    model.add_material(JohnsonCookMaterial(1, "thin", rho, E=200e9, A=200e6, eps_max=0.001))
    model.add_material(ElasticMaterial(2, "base", rho, E=100e9))
    model.add_part(Part(1, "layer", 1, 1))
    model.add_part(Part(2, "cube", 2, 1))
    model.add_elements("hex8", 1, [range(4, 12)])
    model.add_elements("hex8", 2, [range(8)])
    model.add_inivel(range(8, 12), vz=100)
    model.output = OutputRequest(t_end=4e-4, cfl=0.5)
    solver = Solver(model, SolverConfig(device=device, precision=precision, energy_log_every=1))
    before = solver.mass.numpy().copy()
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    fields = result.cell_fields
    np.testing.assert_array_equal(fields["active"], [0, 1])
    np.testing.assert_array_equal(fields["von_mises"], [0, 0])
    assert fields["damage"][0] == 1
    np.testing.assert_array_equal(solver.node_elem_count.numpy(), [1] * 8 + [0] * 4)
    np.testing.assert_array_equal(result.x[:8], result.x0[:8])
    np.testing.assert_array_equal(result.mass[8:], np.zeros(4))
    drop = before[4:8] - result.mass[4:8]
    # Compare the mass change with the stored reference volume and the
    # surviving layer with the untouched opposite face.
    v_ref = float(solver.block_states[0][1].vol0.numpy()[0])
    tol = 1e-12 if precision == "float64" else float(np.spacing(before[4]))
    np.testing.assert_allclose(drop, rho * v_ref / 8, rtol=0, atol=tol)
    np.testing.assert_allclose(result.mass[4:8], before[:4], rtol=0, atol=tol)
    # Also verify the analytic volumes, including quadrature roundoff.
    geom_tol = 1e-12 if precision == "float64" else 4 * np.spacing(np.float32(rho / 8))
    np.testing.assert_allclose(drop, rho * h / 8, rtol=0, atol=geom_tol)
    np.testing.assert_allclose(result.mass[:8], rho / 8, rtol=0, atol=geom_tol)
    dt1, dt2 = (r.dt for r in result.energy_history.records[1:3])
    print(f"[M3 deletion {device} {precision}] dropped={drop[0]:.9g} kg/node "
          f"dt={dt1:.8e} -> {dt2:.8e} s ({dt2/dt1:.3f}x)")
    assert dt2 > 2 * dt1


def test_m3_delete_before_volume_limit(device: str) -> None:
    model = _cube(JohnsonCookMaterial(1, "jc", 7800, E=200e9, A=200e6, eps_max=.001))
    model.properties[1].vol_min_ratio = .05
    dt = 1e-5
    model.add_inivel(range(4, 8), vz=-.96 / dt)
    model.output = OutputRequest(t_end=dt)
    result = Solver(model, SolverConfig(device=device, precision="float64")).run()
    height = result.x[4, 2] - result.x[0, 2]
    assert height == pytest.approx(.04)
    assert result.status_code == STATUS_OK and result.cycles == 1
    assert result.cell_fields["active"][0] == 0
    assert result.cell_fields["damage"][0] == 1
    print(f"[M3 H07 {device}] Vmid/V0={(1+height)/2:.2f} V/V0={height:.2f} deleted")


def _mass_contrast_model(rho: float) -> Model:
    model = Model()
    model.add_nodes([(x, y, z) for z in (0, 1, 1001) for x, y in _FACE])
    model.add_property(SolidProperty(1))
    model.add_material(JohnsonCookMaterial(1, "heavy", rho, E=200e9, A=200e6, eps_max=.001))
    model.add_material(ElasticMaterial(2, "light", .1, E=1e6))
    model.add_part(Part(1, "heavy", 1, 1))
    model.add_part(Part(2, "light", 2, 1))
    model.add_elements("hex8", 1, [range(4, 12)])
    model.add_elements("hex8", 2, [range(8)])
    model.add_point_mass([4], .01)
    model.add_inivel(range(8, 12), vz=5e5)
    model.output = OutputRequest(t_end=1e-5)
    return model


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_m3_distorted_reference_mass(device: str, precision: str) -> None:
    # Independent 2x2x2 quadrature checks all mixed terms of the analytic
    # volume integral. Density and coordinates are supplied as doubles.
    from itertools import product

    signs = 2 * np.array([(x, y, z) for z in (0, 1) for x, y in _FACE]) - 1
    nodes = .5 * (signs + 1) + np.random.default_rng(36).uniform(-.12, .12, (8, 3))
    volume = 0.
    for point in product((-1 / math.sqrt(3), 1 / math.sqrt(3)), repeat=3):
        terms = 1 + signs * point
        grad = signs * np.roll(terms, 1, axis=1) * np.roll(terms, 2, axis=1) / 8
        volume += np.linalg.det(nodes.T @ grad)
    model = Model()
    model.add_nodes(nodes)
    model.add_material(ElasticMaterial(1, "light", .1, E=1e6))
    model.add_property(SolidProperty(1))
    model.add_part(Part(1, "solid", 1, 1))
    model.add_elements("hex8", 1, [range(8)])
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    np.testing.assert_allclose(solver.mass.numpy(), volume * .1 / 8, rtol=2e-15)


def test_m3_nonpositive_live_mass(device: str) -> None:
    import warp as wp

    solver = Solver(_mass_contrast_model(7800), SolverConfig(device=device))
    solver.mass.zero_()
    wp.launch(solver._kernels["clamp_orphaned_mass"], dim=solver.num_nodes, device=device,
              inputs=[solver.mass, solver.base_point_mass, solver.node_elem_count, solver.status_buf])
    assert solver.status_buf.numpy()[0] == 1


@pytest.mark.parametrize("rho", [7800, 1e12, 1e16])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_m3_mass_contrast(device: str, precision: str, rho: float) -> None:
    solver = Solver(_mass_contrast_model(rho), SolverConfig(device=device, precision=precision))
    # The opposite face carries just the same surviving element. This
    # reference includes the input density and geometry's precision exactly.
    expected = solver.mass.numpy()[:4].copy()
    expected[0] += .01
    assert expected.dtype == np.float64
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    np.testing.assert_array_equal(result.cell_fields["active"], [0, 1])
    np.testing.assert_array_equal(solver.node_elem_count.numpy()[4:8], np.ones(4))
    shared = result.mass[4:8]
    np.testing.assert_array_equal(shared, expected)
    np.testing.assert_array_equal(shared, [.0225, .0125, .0125, .0125])
    print(f"[M3 mass {device} {precision} rho={rho:g}] shared kg={shared[0]:.12g}, {shared[1]:.12g}")


@pytest.mark.parametrize("strength", [None, 2e19, 1e18])
def test_m3_float32_stress_work(device: str, strength: float | None) -> None:
    # Midpoint Dzz*dt = 1, final volume = 3. Stress power overflows
    # float32 before multiplication by dt on all three update paths.
    dt = 2.**-68
    if strength is None:
        mat = ElasticMaterial(1, "elastic", 7800, E=1e19, nu=0)
    else:
        mat = JohnsonCookMaterial(1, "jc", 7800, E=1e19, nu=0, A=strength, eps_max=2)
    model = _cube(mat)
    model.add_inivel(range(4, 8), vz=2 / dt)
    model.output = OutputRequest(t_end=dt, dt_min_abort=dt / 2)
    result = Solver(model, SolverConfig(device=device, precision="float32")).run()
    axial = 1e19 if strength is None else (1e19 + 2 * min(1e19, strength)) / 3
    work = result.energy_history.records[-1].internal_energy
    assert result.status_code == STATUS_OK and result.cycles == 1
    assert work == pytest.approx(1.5 * axial, rel=2e-6)
    print(f"[M3 M04 {device}] float32 stress work={work:.9g} J")


def test_m3_float32_load_work(device: str) -> None:
    model = Model()
    model.add_node(0., 0., 0.)
    model.add_point_mass([0], 1e10)
    model.add_inivel([0], vx=1e20)
    model.add_load([0], fx=1e20)
    model.output = OutputRequest(t_end=1e-6)
    result = Solver(model, SolverConfig(device=device, precision="float32")).run()
    work = result.energy_history.records[-1].external_work
    assert result.status_code == STATUS_OK and work == pytest.approx(1e34, rel=2e-7)
    print(f"[M3 M04 {device}] float32 load work={work:.9g} J")


def test_m3_orphan_load_work(device: str) -> None:
    model = _cube(JohnsonCookMaterial(1, "jc", 7800, E=200e9, A=10e6, eps_max=.0001))
    model.add_inivel(range(4, 8), vz=100)
    model.add_load([4], fz=5000)
    model.output = OutputRequest(t_end=4e-5, dt_max=1e-5)
    result = Solver(model, SolverConfig(device=device, precision="float64", energy_log_every=1)).run()
    assert result.status_code == STATUS_OK and result.cycles == 4
    assert result.mass[4] == 0 and result.cell_fields["active"][0] == 0
    work = [r.external_work for r in result.energy_history.records[1:]]
    assert work[0] == pytest.approx(5.)
    assert work == [work[0]] * 4
    print(f"[M3 M04 {device}] orphan work={work[0]:.8g} -> {work[-1]:.8g} J")


def test_m3_johnson_triaxiality(device: str) -> None:
    # OpenCourant engine/source/materials/fail/johnson_cook/fail_johnson.F
    # uses mean stress positive in tension, opposite to exported pressure.
    mat = JohnsonCookMaterial(1, "jc", 7800, E=200e9, A=200e6)
    fail = JohnsonCookFailure(1, 1, D1=0.001, D2=0.002, D3=-1.5)
    limit = fail.D1 + fail.D2 * math.exp(fail.D3 / 3)
    for sign, fraction in [(1, 0.99), (1, 1.01), (-1, 1.01)]:
        ep = fraction * limit
        eps_f = fail.D1 + fail.D2 * math.exp(sign * fail.D3 / 3)
        result = _uniaxial(device, mat, ep, 100, sign * mat.A, fail, "Johnson")
        fields = result.cell_fields
        assert fields["active"][0] == int(ep < eps_f)
        assert fields["damage"][0] == pytest.approx(min(1, ep / eps_f), rel=1e-6)
        if ep >= eps_f:
            assert fields["von_mises"][0] == 0


@pytest.mark.parametrize("law", [36, 44])
def test_m3_johnson_cumulative_deletion(device: str, law: int) -> None:
    if law == 36:
        curves = [(0, np.array([0, 0.01]), np.array([200e6, 250e6]))]
        mat = TabulatedPlasticMaterial(1, "tab", 7800, E=200e9, curves=curves)
    else:
        mat = CowperSymondsMaterial(1, "cs", 7800, E=200e9, A=200e6, C=5000, P=4)
    model = _cube(mat)
    limit, dt = 0.003, 1e-5
    model.add_failure(JohnsonCookFailure(1, 1, D1=limit))
    model.add_inivel(range(4, 8), vz=100)
    config = SolverConfig(device=device, precision="float64")
    for steps in (4, 10):
        model.output = OutputRequest(t_end=steps * dt, dt_max=dt)
        solver = Solver(model, config)
        fields = solver.run().cell_fields
        ep, rate, mat_rate = solver.block_states[0][1].state.numpy()[0]
        assert mat_rate == rate
        if steps == 4:
            assert fields["active"][0] == 1
            assert rate * dt < ep < limit
            assert fields["damage"][0] == pytest.approx(ep / limit)
        else:
            # Plastic state freezes at deletion. Only cumulative damage can
            # trigger here because the final increment alone is below limit.
            assert ep - rate * dt < limit <= ep
            assert rate * dt < limit
            assert fields["active"][0] == fields["von_mises"][0] == 0
            assert fields["damage"][0] == 1


@pytest.mark.host
@pytest.mark.parametrize("failure", [JohnsonCookFailure(1, 1, D1=0.1),
                                      PlasticStrainFailure(1, 1, eps_p_max=0.1)])
def test_m3_failure_compatibility(failure: FailureModel) -> None:
    elastic = _cube(ElasticMaterial(1, "el", 7800, E=200e9))
    elastic.add_failure(failure)
    with pytest.raises(ValueError):
        elastic.validate()
    conflict = _cube(JohnsonCookMaterial(1, "jc", 7800, E=200e9, A=200e6, eps_max=0.01))
    conflict.add_failure(failure)
    with pytest.raises(ValueError, match="eps_max"):
        conflict.validate()


def _axial_increment(
    device: str, mat: Material, dzz: float, dt: float = 1e-6,
    failure: FailureModel | None = None, *, abort: bool = True, steps: int = 1, precision: str = "float64",
) -> Solver:
    """Prescribe Dzz at the first midpoint with zero transverse strain."""
    model = _cube(mat)
    if failure is not None:
        model.add_failure(failure)
    model.add_inivel(range(4, 8), vz=dzz / (1 - 0.5 * dt * dzz))
    model.output = OutputRequest(t_end=steps * dt, dt_max=dt)
    return Solver(model, SolverConfig(device=device, precision=precision, abort_on_inversion=abort))


@pytest.mark.parametrize("case,n", [
    ("LAW44-P", .05), ("ZA-n", .05), ("LAW2-n", .05),
    *(("LAW44-n", n) for n in (.01, .02, .03, .04, .05)),
])
def test_m3_steep_return_residual(device: str, case: str, n: float) -> None:
    dzz, dt = 1500., 1e-6
    if case == "LAW44-P":
        mat = CowperSymondsMaterial(1, "cs", 7800, E=200e9, A=200e6, C=.1, P=.2)
        dzz, dt = 2e6, 1e-9
    elif case == "LAW44-n":
        mat = CowperSymondsMaterial(1, "cs", 7800, E=200e9, A=200e6, B=1e9, n=n)
    elif case == "ZA-n":
        mat = ZerilliArmstrongMaterial(1, "za", 7800, E=200e9, C0=200e6, C5=1e9, n=n)
    else:
        mat = JohnsonCookMaterial(1, "jc", 7800, E=200e9, A=200e6, B=1e9, n=n)
    solver = _axial_increment(device, mat, dzz, dt)
    result = solver.run()
    assert result.status_code == STATUS_OK and result.cycles == 1
    ep, rate, effective = solver.block_states[0][1].state.numpy()[0]
    assert ep > 0 and rate == pytest.approx(ep / dt, rel=1e-12, abs=0)
    assert effective == rate
    G = mat.E / (2 * (1 + mat.nu))
    trial = 2 * G * dzz * dt
    sy = 200e6 * (1 + (rate / .1)**5) if case == "LAW44-P" else 200e6 + 1e9 * ep**n
    residual = abs(trial - 3 * G * ep - sy) / trial
    print(f"[M3 return {device} {case} n={n}] ep={ep:.10e} rate={rate:.10e}/s residual={residual:.3e}")
    assert residual < 1e-10
    assert result.cell_fields["von_mises"][0] == pytest.approx(sy, rel=1e-10)


@pytest.mark.parametrize("icc", [0, 1, 2])
def test_m3_law2_rate_cap(device: str, icc: int, tmp_path: Path) -> None:
    cards = ["2e11 .3", "2e8 0 1 0 2.2e8", f".1 1 {icc}"]
    mat = _read_cards(tmp_path, _material_cards("LAW2", cards)).materials[1]
    assert mat.icc == (icc or 1)
    factor = 1 + .1 * math.log(3000)
    for hardening in (0., 1e11):
        mat.B = hardening
        result = _axial_increment(device, mat, 3000).run()
        ep = result.cell_fields["eff_plastic_strain"][0]
        cap = mat.sigma_max * (1 if icc == 2 else factor)
        expected = min((mat.A + hardening * ep) * factor, cap)
        vm = result.cell_fields["von_mises"][0]
        assert ep > 0 and vm == pytest.approx(expected, rel=1e-10)
        if hardening:
            assert expected == cap
        print(f"[M3 LAW2 {device} ICC={icc} B={hardening:g}] VM={vm/1e6:.6f} MPa")


def test_m3_law44_virgin_yield(device: str) -> None:
    from miniexp.materials import get_material_spec
    from miniexp.precision import get_precision

    mat = CowperSymondsMaterial(1, "cs", 7800, E=200e9, A=200e6, B=1e9, n=0)
    spec = get_material_spec(mat.law_type, get_precision("float64"))
    with pytest.raises(ValueError, match="n=0"):
        spec.pack_params(mat)
    with pytest.raises(ValueError, match="n=0"):
        _cube(mat).validate()
    mat.B = 0
    result = _axial_increment(device, mat, 1500).run()
    assert result.cell_fields["eff_plastic_strain"][0] > 0
    assert result.cell_fields["von_mises"][0] == pytest.approx(200e6)


def _law36_step(
    device: str, precision: str, mat: TabulatedPlasticMaterial, *, dzz: float = 5000., dt: float = 1e-6,
) -> tuple[int, float, float, int, float, np.ndarray]:
    solver = _axial_increment(device, mat, dzz, dt, precision=precision, abort=False)
    result = solver.run()
    block = solver.block_states[0][1]
    status = result.status_code
    assert status in (STATUS_OK, STATUS_MATERIAL_NONCONVERGENCE)
    sentinel = np.iinfo(np.int32).max
    np.testing.assert_array_equal(solver.status_buf.numpy(), [status, sentinel, 0, 1 if status else sentinel])
    ep, _, rate = map(float, block.state.numpy()[0])
    fields = result.cell_fields
    vm, active = float(fields["von_mises"][0]), int(fields["active"][0])
    if status:
        assert active == 1 and ep == vm == 0
        for array in (block.state, block.stress, block.fail_state):
            assert not np.any(array.numpy())
    return status, ep, vm, active, rate, block.aux_f.numpy()


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("log_rate", [False, True])
def test_m3_law36_coincident_knots(device: str, precision: str, log_rate: bool) -> None:
    # Opposing ramps blend to 800 MPa at equal weight, above the trial
    # deviator. A later plateau solution at .0029 would delete the brick.
    scalar = np.dtype(precision).type
    cases = [(float(r), n) for r in range(980, 990) for n in (2, 3, 4, 6, 8)]
    if precision == "float64":
        cases.append((989., 1))
    aborted = 0
    for r0, ulps in cases:
        r1 = r0 + ulps * float(np.spacing(scalar(r0)))
        a, b = r0 * 1e-6, r1 * 1e-6
        x = [0., a, b, .004]
        curves = [(r0, x, [1e8, 1e8, 1.5e9, 1.5e9]),
                  (r1, x, [1.5e9, 1.5e9, 1e8, 1e8]),
                  (3000., [0., .004], [1e8, 1e8])]
        mat = TabulatedPlasticMaterial(1, "crossing", 7800, E=2e11, curves=curves,
                                       rate_mode="plastic", log_rate_interp=log_rate, eps_max=.002)
        status, ep, vm, active, _, _ = _law36_step(device, precision, mat)
        assert active == 1, (r0, ulps, ep)
        if precision == "float64" and r0 == 980 and ulps == 2:
            assert np.nextafter(a, np.inf) == b
            assert status == STATUS_MATERIAL_NONCONVERGENCE
        if status:
            aborted += 1
        else:
            assert scalar(a) <= ep <= scalar(b)
            assert vm == pytest.approx(2e11 / 1.3 * .005 - 3e11 / 1.3 * ep, rel=2e-6)
    print(f"[M3 coincident {device} {precision} log={log_rate}] cases={len(cases)} "
          f"status4={aborted} later_roots=0 deleted=0")


@pytest.mark.parametrize("log_rate", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_m3_law36_rounded_rate_knot(device: str, log_rate: bool, parallel: bool) -> None:
    # The exact rate knots lie *inside* the adjacent strain coordinates.
    # Interpolating only between their rounded positions can hide a crossing.
    r0 = 989.
    r1 = float(np.nextafter(r0, np.inf))
    a, b = r0 * 1e-6, r1 * 1e-6
    assert np.nextafter(a, np.inf) == b
    x = [0., a, b, .004]
    # With parallel ramps the minimum occurs at the first exact rate
    # knot. There is no stationary point between the two rate knots.
    y0, y1 = ([4e8, 4e8, 8e8, 8e8], [1e8, 1e8, 5e8, 5e8]) if parallel else (
        [1e8, 1e8, 8e8, 8e8], [4e8, 4e8, 5.28e8, 5.28e8])
    curves = [(r0, x, y0), (r1, x, y1), (3000., [0., .004], [1e8, 1e8])]
    mat = TabulatedPlasticMaterial(1, "rounded", 7800, E=2e11, curves=curves,
                                   log_rate_interp=log_rate, eps_max=.002)
    status, *_ = _law36_step(device, "float64", mat)
    assert status == STATUS_MATERIAL_NONCONVERGENCE


@pytest.mark.parametrize("log_rate", [False, True])
def test_m3_law36_clear_adjacent_interval(device: str, log_rate: bool) -> None:
    # Both rate products are exact. The blend stays below 351 MPa, so
    # neither rate knot nor the interior minimum should stop the scan.
    dt = 2.**-20
    r0 = 990.
    r1 = float(np.nextafter(r0, np.inf))
    x = [0., r0 * dt, r1 * dt, .004]
    curves = [(r0, x, [1e8, 1e8, 6e8, 6e8]), (r1, x, [6e8, 6e8, 1e8, 1e8]),
              (3000., [0., .004], [1e8, 1e8])]
    mat = TabulatedPlasticMaterial(1, "clear", 7800, E=2e11, curves=curves, log_rate_interp=log_rate)
    status, ep, vm, active, _, _ = _law36_step(device, "float64", mat, dt=dt)
    assert status == STATUS_OK and active == 1
    assert ep == pytest.approx(.0027455810546875, rel=1e-10)
    assert vm == pytest.approx(1e8, rel=1e-10)


@pytest.mark.parametrize("exact", [False, True])
def test_m3_law36_compensated_minimum(device: str, exact: bool) -> None:
    x, y = (2.**-10, 402653184.) if exact else (.0008, 475452879.66719997)
    gap = Fraction(805306368) - Fraction(y) - (3 * 2**37) * Fraction(x)
    assert gap == (0 if exact else Fraction(1, 67108864))
    curve = (0., [0., x, .0011 if exact else .0009, .004], [y, y, 1e8, 1e8])
    mat = TabulatedPlasticMaterial(1, "minimum", 7800, E=2.**38, nu=0., curves=[curve], eps_max=.0015)
    status, ep, vm, active, _, _ = _law36_step(device, "float64", mat, dzz=-3072., dt=2.**-20)
    assert active == 1
    if exact:
        assert status == STATUS_OK and ep == x and vm == pytest.approx(y, rel=1e-14)
    else:
        assert status == STATUS_MATERIAL_NONCONVERGENCE
    print(f"[M3 compensated {device}] gap={gap} Pa status={status} ep={ep:.12g} VM={vm:.9g} Pa")


@pytest.mark.parametrize("log_rate", [False, True])
def test_m3_r5_wider_rate_knot(device: str, log_rate: bool) -> None:
    r0 = 981.0
    r1 = r0 + 3 * float(np.spacing(r0))
    dt = 1e-6
    a = r0 * dt
    b = r1 * dt
    x = [0., a, b, .004]
    mat = TabulatedPlasticMaterial(
        1, "parallel", 7800, E=2e11,
        curves=[
            (r0, x, [5e8, 5e8, 9e8, 9e8]),
            (r1, x, [1e8, 1e8, 5e8, 5e8]),
            (1100., [0., .004], [1e8, 1e8]),
            (3000., [0., .004], [1e8, 1e8]),
        ],
        rate_mode="plastic",
        log_rate_interp=log_rate,
        eps_max=.002,
    )
    status, _ep, _vm, active, _, _ = _law36_step(device, "float64", mat, dt=dt)
    assert status == STATUS_MATERIAL_NONCONVERGENCE and active == 1


@pytest.mark.parametrize("case", ["interp_yield", "seeded_old_ep"])
def test_m3_r5_compensated_yield_and_strain(device: str, case: str) -> None:
    if case == "interp_yield":
        x = [0., 2.**-10, .0011, .004]
        curves = [
            (2048., x, [300000000., 300000000., 1e8, 1e8]),
            (4096., x, [505306367.99999994, 505306367.99999994, 1e8, 1e8]),
        ]
        mat = TabulatedPlasticMaterial(1, "interp", 7800, E=2.**38, nu=0., curves=curves,
                                       rate_mode="total", eps_max=.0015)
        status, _ep, _vm, active, _, _ = _law36_step(device, "float64", mat, dzz=-3072., dt=2.**-20)
        assert status == STATUS_MATERIAL_NONCONVERGENCE and active == 1
    else:
        old_ep = math.nextafter(2.**-14, math.inf)
        curves = [(0., [0., .00103759765625, .0017, .004], [402653184., 402653184., 1e8, 1e8])]
        mat = TabulatedPlasticMaterial(1, "seeded", 7800, E=2.**38, nu=0., curves=curves, eps_max=.0015)
        solver = _axial_increment(device, mat, -3072., dt=2.**-20, abort=False)
        solver.block_states[0][1].state.assign(np.array([[old_ep, 0., 0.]], dtype=np.float64))
        result = solver.run()
        assert result.status_code == STATUS_MATERIAL_NONCONVERGENCE
        assert result.cell_fields["active"][0] == 1


@pytest.mark.parametrize("scale_exp", [426, 427])
def test_m3_r5_extreme_scale(device: str, scale_exp: int) -> None:
    scale = float(2.0**scale_exp)
    curve = (0., [0., .0008, .0009, .004], [475452879.66719997 * scale, 475452879.66719997 * scale, 1e8 * scale, 1e8 * scale])
    mat = TabulatedPlasticMaterial(1, "scaled", 7800. * scale, E=(2.**38) * scale, nu=0., curves=[curve], eps_max=.0015)
    status, _ep, _vm, active, _, _ = _law36_step(device, "float64", mat, dzz=-3072., dt=2.**-20)
    assert status == STATUS_MATERIAL_NONCONVERGENCE and active == 1


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_m3_law36_representable_endpoint(device: str, precision: str) -> None:
    rates = [1., 1023., 1024., 1025., 3000.]
    strengths = [1e8, 1e8, 532925000., 1e8, 1e8]
    curves = [(r, [0., .004], [y, y]) for r, y in zip(rates, strengths)]
    mat = TabulatedPlasticMaterial(1, "endpoint", 7800, E=2e11, curves=curves)
    status, ep, vm, active, rate, data = _law36_step(device, precision, mat)
    assert status == STATUS_OK and active == 1
    assert 1023. < rate <= 1024.
    peak = float(np.dtype(precision).type(strengths[2]))
    sy = 1e8 + (peak - 1e8) * (rate - float(data[1]))
    trial, modulus = 2e11 / 1.3 * .005, 3e11 / 1.3
    residual = abs(trial - modulus * ep - sy) / trial
    if precision == "float32":
        assert ep == float(np.float32(.001024)) and rate == 1024.
        assert residual < 1e-5
    else:
        assert ep == pytest.approx(.0010239999955603109, rel=1e-10)
        assert residual < 1e-10
    assert vm == pytest.approx(trial - modulus * ep, rel=1e-6)
    print(f"[M3 representable {device} {precision}] ep={ep:.17g} rate={rate:.12g} "
          f"VM={vm/1e6:.6f} MPa residual={residual:.6g}")


@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("width", ["audit", "2ulp", "4ulp", "8ulp", "wide", "unit"])
def test_m3_law36_rate_peak(device: str, precision: str, width: str) -> None:
    double = precision == "float64"
    center, h = (981., 9e-13) if double else (983., .0005)
    if width.endswith("ulp"):
        h = int(width[0]) * float(np.spacing(np.dtype(precision).type(center)))
    elif width in ("wide", "unit"):
        h = 1.
        if width == "wide":
            # At 990/s the width-one leading edge has a representable
            # first root in both precisions. Also exercise the audit centers.
            center = 990.
    rates = [1., center - h, center, center + h, 3000.]
    strengths = [1e8, 1e8, 6e8, 1e8, 1e8]
    curves = [(r, [0., .004], [y, y]) for r, y in zip(rates, strengths)]
    mat = TabulatedPlasticMaterial(1, "peak", 7800, E=2e11, curves=curves, eps_max=.002)
    status, ep, vm, active, rate, data = _law36_step(device, precision, mat)
    print(f"[M3 peak {device} {precision} {width}] center={center:g} h={h:.6g} "
          f"status={status} ep={ep:.12g} VM={vm/1e6:.6f} MPa active={active}")
    assert active == 1
    trial, modulus = 2e11 / 1.3 * .005, 3e11 / 1.3
    lo, hi = map(float, data[1:3])
    assert trial - modulus * lo * 1e-6 > 1e8 and trial - modulus * hi * 1e-6 < 6e8
    if width == "wide" or (width == "unit" and double):
        assert status == STATUS_OK
    if status == STATUS_OK:
        assert lo <= rate <= hi
        sy = 1e8 + 5e8 * (rate - lo) / (hi - lo)
        assert ep == pytest.approx(rate * 1e-6, rel=2e-7)
        assert vm == pytest.approx(sy, rel=2e-5 if not double else 2e-10)
    elif width == "unit":
        # At 983/s both neighboring float32 increments miss the residual
        # gate. A later root at 0.0029 would incorrectly delete the brick.
        root = (trial - 1e8 + 5e8 * lo) / (modulus + 5e14)
        x = np.float32(root)
        neighbors = [np.nextafter(x, np.float32(0)), x, np.nextafter(x, np.float32(1))]
        residuals = [trial - modulus * float(v) - 1e8 - 5e8 * (float(v / np.float32(1e-6)) - lo)
                     for v in neighbors]
        assert min(residuals) < 0 < max(residuals)
        assert min(map(abs, residuals)) > 1e-5 * trial


@pytest.mark.parametrize("precision,gap", [
    ("float64", 6000.), ("float32", 6000.), ("float64", .01),
    ("float64", 1e-7), ("float32", 100.),
])
def test_m3_law36_positive_minimum(device: str, precision: str, gap: float) -> None:
    curve = (0., [0., .0003, .0005, .004], [7e8, 7e8 - gap, 1e8, 1e8])
    unresolved = gap <= 8 * np.finfo(precision).eps * (2e11 / 1.3 * .005)
    for threshold in (0., .002):
        mat = TabulatedPlasticMaterial(1, "minimum", 7800, E=2e11, curves=[curve], eps_max=threshold)
        status, ep, vm, active, _, _ = _law36_step(device, precision, mat)
        print(f"[M3 minimum {device} {precision}] gap={gap:g} status={status} "
              f"ep={ep:.10g} VM={vm/1e6:.6f} MPa active={active}")
        if unresolved:
            assert status == STATUS_MATERIAL_NONCONVERGENCE
        else:
            assert status == STATUS_OK and ep == pytest.approx(.0029, rel=2e-7)
            assert active == int(threshold == 0.)
            assert vm == pytest.approx(1e8 * active, rel=1e-6)


@pytest.mark.parametrize("precision,gap", [("float64", 6e-7), ("float32", 400.)])
def test_m3_law36_minimum_before_hidden_turn(device: str, precision: str, gap: float) -> None:
    # At 300/s the residual is barely positive and turns upwards. By 700/s
    # it is negative, so endpoint comparison alone misses the local minimum.
    strengths = [[1e8, 1e8], [7e8 - gap] * 2, [2e7, 4.02e9], [7e8, 7e8]]
    curves = [(r, [0., .004], y) for r, y in zip([1., 300., 700., 3000.], strengths)]
    mat = TabulatedPlasticMaterial(1, "turn", 7800, E=2e11, curves=curves)
    status, *_ = _law36_step(device, precision, mat)
    assert status == STATUS_MATERIAL_NONCONVERGENCE


def test_m3_law36_close_log_rates(device: str) -> None:
    curves = [(4999.999, [0., .004], [1e8, 1e8]), (5000.001, [0., .004], [7e8, 7e8])]
    mat = TabulatedPlasticMaterial(1, "log", 7800, E=2e11, curves=curves,
                                   rate_mode="total", log_rate_interp=True)
    status, ep, vm, active, rate, data = _law36_step(device, "float32", mat)
    assert status == STATUS_OK and active == 1 and ep > 0
    r0, r1 = map(float, data[:2])
    fraction = math.log1p((rate - r0) / r0) / math.log1p((r1 - r0) / r0)
    sy = 1e8 + 6e8 * fraction
    trial = 2e11 / 1.3 * rate * 1e-6
    residual = abs(trial - 3e11 / 1.3 * ep - sy) / trial
    print(f"[M3 close log {device}] rate={rate:.12g} VM={vm/1e6:.6f} MPa "
          f"reference={sy/1e6:.6f} MPa ep={ep:.10g} residual={residual:.4e}")
    assert residual < 1e-6 and vm == pytest.approx(sy, rel=1e-6)
    assert sy == pytest.approx(250.000022e6, rel=1e-7)


@pytest.mark.parametrize("axis", ["strain", "rate"])
def test_m3_law36_narrow_interval(device: str, axis: str) -> None:
    # The trial stress is 210 MPa, 5% into a 200 to 400 MPa segment.
    curves = [(0., [0., 1e-31], [2e8, 4e8])]
    if axis == "rate":
        curves = [(0., [0., 1.], [2e8, 2e8]), (1e-31, [0., 1.], [4e8, 4e8])]
    mat = TabulatedPlasticMaterial(1, "table", 7800, E=2e11, curves=curves)
    result = _axial_increment(device, mat, 1365).run()
    expected = 5e-33 if axis == "strain" else 5e-39
    assert result.status_code == STATUS_OK
    assert result.cell_fields["eff_plastic_strain"][0] == pytest.approx(expected, rel=1e-10, abs=0)


@pytest.mark.parametrize("plateau", [600, 500, 300, 100])
def test_m3_law36_first_root(device: str, plateau: int) -> None:
    curve = (0., [0., .0005, .001, .004], [7e8, 7e8, plateau * 1e6, plateau * 1e6])
    mat = TabulatedPlasticMaterial(1, "table", 7800, E=2e11, curves=[curve], eps_max=.002)
    result = _axial_increment(device, mat, 5000).run()
    fields = result.cell_fields
    assert result.status_code == STATUS_OK and fields["active"][0] == 1
    assert fields["eff_plastic_strain"][0] == pytest.approx(.0003, rel=1e-12)
    assert fields["von_mises"][0] == pytest.approx(700e6, rel=1e-12)


@pytest.mark.parametrize("mode", ["total", "deviatoric", "plastic"])
def test_m3_law36_merged_intervals(device: str, mode: str) -> None:
    curves = [(0., [0., .0005, .001, .004], [7e8, 7e8, 1e8, 1e8]),
              (100., [0., .0004, .0009, .004], [7e8, 7e8, 1e8, 1e8])]
    mat = TabulatedPlasticMaterial(1, "table", 7800, E=2e11, curves=curves, rate_mode=mode)
    fields = _axial_increment(device, mat, 5000).run().cell_fields
    assert fields["eff_plastic_strain"][0] == pytest.approx(.0003, rel=1e-9)


@pytest.mark.parametrize("log_rate", [False, True])
def test_m3_law36_two_roots_in_one_interval(device: str, log_rate: bool) -> None:
    # Both endpoint residuals are positive. Independently bisect on the
    # descending branch before the interior minimum to select the first root.
    r0 = 1. if log_rate else 0.
    curves = [(r0, [0., .003], [1e8, 1e8]), (1000., [0., .001, .003], [11e8, 1e8, 1e8])]
    mat = TabulatedPlasticMaterial(1, "table", 7800, E=2e11, curves=curves, log_rate_interp=log_rate)
    lo, hi = r0, 500.
    for _ in range(60):
        rate = .5 * (lo + hi)
        frac = math.log(rate) / math.log(1000.) if log_rate else rate / 1000.
        sy = 100 + frac * (1000 - rate)
        if 400 - (3e5 / 1.3) * rate * 1e-6 > sy:
            lo = rate
        else:
            hi = rate
    fields = _axial_increment(device, mat, 2600).run().cell_fields
    ep = fields["eff_plastic_strain"][0]
    assert ep == pytest.approx(lo * 1e-6, rel=1e-8, abs=0)
    print(f"[M3 first root {device} log={log_rate}] ep={ep:.12g}")


def test_m3_decimal_endpoint(device: str) -> None:
    mat = JohnsonCookMaterial(1, "jc", 7800, E=2e11, A=2e8, B=1e9, n=.05, eps_max=2)
    rates = []
    for precision in ("float64", "float32"):
        solver = _axial_increment(device, mat, 8000, precision=precision)
        result = solver.run()
        assert result.status_code == STATUS_OK and result.cycles == 1
        assert result.final_time == 1e-6
        rates.append(float(solver.block_states[0][1].state.numpy()[0, 1]))
    assert rates[0] == pytest.approx(1352.2614, rel=1e-6)
    assert rates[1] == pytest.approx(rates[0], rel=1e-4)
    print(f"[M3 endpoint {device}] float64/float32={rates[0]:.6f}/{rates[1]:.6f} per s")


def test_m3_float32_short_remainder(device: str) -> None:
    model = _cube(ElasticMaterial(1, "elastic", 7800, E=2e11))
    model.output = OutputRequest(t_end=2.00001e-6, dt_max=1e-6)
    config = SolverConfig(device=device, precision="float32", energy_log_every=1)
    result = Solver(model, config).run()
    assert result.cycles == 3 and result.final_time == model.output.t_end
    np.testing.assert_allclose([r.dt for r in result.energy_history.records[1:]],
                               [1e-6, .500005e-6, .500005e-6], rtol=1e-12)


def test_m3_mixed_failure_ids_and_rollback(device: str) -> None:
    model = Model()
    model.add_property(SolidProperty(1, vol_min_ratio=.05, q1_quad=0, q2_lin=0))
    dt = 1e-6
    for i, n in enumerate((1., .001)):
        mid = i + 1
        model.add_nodes([(x + 2*i, y, z) for z in (0, 1) for x, y in _FACE])
        model.add_material(CowperSymondsMaterial(mid, "cs", 7800, E=2e11, A=2e8, B=1e9, n=n))
        model.add_failure(JohnsonCookFailure(mid, mid, D1=100))
        model.add_part(Part(mid, "brick", mid, 1))
        model.add_elements("hex8", mid, [range(8*i, 8*i+8)], elem_ids=[mid])
        # Zero bulk viscosity isolates the imposed one-step compression.
        vz = -.96 / dt if i == 0 else 1500 / (1 - .5 * dt * 1500)
        model.add_inivel(range(8*i+4, 8*i+8), vz=vz)
    model.output = OutputRequest(t_end=dt, dt_max=dt)
    solver = Solver(model, SolverConfig(device=device, precision="float64"))
    with pytest.raises(RuntimeError, match="Material nonconvergence.*elem_id=2"):
        solver.run()
    np.testing.assert_array_equal(solver.status_buf.numpy(), [4, 1, 0, 2])
    block = solver.block_states[0][1]
    for field in (block.state, block.fail_state, block.stress, solver.energy_buf):
        assert np.all(field.numpy() == 0)


@pytest.mark.parametrize("law", ["LAW36", "LAW44", "PLAS_ZERIL"])
def test_m3_compiled_single_precision(device: str, law: str) -> None:
    if law == "LAW36":
        curves = [(0., [0., .005], [2e8, 3e8]), (2000., [0., .005], [3e8, 4e8])]
        mat = TabulatedPlasticMaterial(1, "table", 7800, E=2e11, curves=curves)
    elif law == "LAW44":
        mat = CowperSymondsMaterial(1, "cs", 7800, E=2e11, A=2e8, B=1e9, C=1000, P=2)
    else:
        mat = ZerilliArmstrongMaterial(1, "za", 7800, E=2e11, C0=2e8, C1=1e8,
                                       C3=.004, C4=.0003, C5=1e9, n=.5)
    results = []
    for precision in ("float64", "float32"):
        solver = _axial_increment(device, mat, 5000, precision=precision)
        result = solver.run()
        assert result.status_code == STATUS_OK and result.cycles == 1
        ep, rate, effective = map(float, solver.block_states[0][1].state.numpy()[0])
        assert ep > 0 and rate == effective == pytest.approx(ep / 1e-6, rel=1e-6)
        if law == "LAW36":
            sy = 2e8 + 2e10 * ep + 5e4 * rate
        elif law == "LAW44":
            sy = (2e8 + 1e9 * ep) * (1 + math.sqrt(rate / 1000))
        else:
            sy = 2e8 + 1e8 * math.exp((-.004 + .0003 * math.log(rate)) * 300) + 1e9 * math.sqrt(ep)
        trial = 2e11 / 1.3 * .005
        residual = abs(trial - 3e11 / 1.3 * ep - sy) / trial
        assert residual < (1e-10 if precision == "float64" else 1e-5)
        vm = result.cell_fields["von_mises"][0]
        assert vm == pytest.approx(sy, rel=2e-5)
        results.append((ep, vm))
    np.testing.assert_allclose(results[0], results[1], rtol=2e-5)
    print(f"[M3 compiled {device} {law}] float32 residual={residual:.4e} VM={vm/1e6:.6f} MPa")


@pytest.mark.parametrize("steps", [1, 2])
def test_m3_return_nonconvergence(device: str, steps: int) -> None:
    # At a 230.769 MPa trial stress the required ep is smaller than
    # (30.77e6 / 1e9)**1000. No positive float64 can satisfy this residual.
    mat = CowperSymondsMaterial(1, "cs", 7800, E=200e9, A=200e6, B=1e9, n=.001)
    failure = JohnsonCookFailure(1, 1, D1=.01)
    solver = _axial_increment(device, mat, 1500, failure=failure, abort=False, steps=steps)
    result = solver.run()
    assert result.status_code == STATUS_MATERIAL_NONCONVERGENCE == 4
    assert result.termination_reason == "material_nonconvergence" and result.cycles == 1
    block = solver.block_states[0][1]
    for field in (block.state, block.stress, block.fail_state, solver.f, solver.energy_buf):
        assert np.all(field.numpy() == 0)
    assert result.cell_fields["active"][0] == 1
    with pytest.raises(RuntimeError, match="(?i)material"):
        _axial_increment(device, mat, 1500, failure=failure, steps=steps).run()


@pytest.mark.parametrize("law", ["LAW44", "ZA"])
@pytest.mark.parametrize("mode", ["total", "plastic", "deviatoric"])
def test_m3_rate_onset(device: str, law: str, mode: str) -> None:
    if law == "LAW44":
        mat = CowperSymondsMaterial(1, "cs", 7800, E=200e9, A=200e6, C=1000, P=1, rate_mode=mode)
        slope = 200e6 / 1000
    else:
        mat = ZerilliArmstrongMaterial(1, "za", 7800, E=200e9, C0=200e6, C1=100e6,
                                       C4=1/300, eps0_dot=1000, rate_mode=mode)
        slope = 100e6 / 1000
    solver = _axial_increment(device, mat, 1500)
    result = solver.run()
    assert result.status_code == STATUS_OK
    ep, rate, effective = solver.block_states[0][1].state.numpy()[0]
    G = mat.E / (2 * (1 + mat.nu))
    trial = 2 * G * .0015
    # Both plastic-rate laws reduce here to sy = 200 MPa + slope * ep_dot.
    ref_ep = (trial - 200e6) / (3 * G + slope / 1e-6) if mode == "plastic" else 0.
    ref_rate = {"total": 1500., "deviatoric": 1000., "plastic": ref_ep / 1e-6}[mode]
    vm = result.cell_fields["von_mises"][0]
    print(f"[M3 onset {device} {law} {mode}] vm={vm/1e6:.6f} MPa ep={ep:.9e} rate={effective:.6f}/s")
    assert ep == pytest.approx(ref_ep) and rate == pytest.approx(ref_ep / 1e-6)
    assert effective == pytest.approx(ref_rate)
    assert vm == pytest.approx(trial - 3 * G * ref_ep)


@pytest.mark.parametrize("dzz", [500., 3000.])
def test_m3_johnson_material_rate(device: str, dzz: float) -> None:
    mat = JohnsonCookMaterial(1, "jc", 7800, E=200e9, A=200e6, C=.02, eps0_dot=10, rate_mode="total")
    failure = JohnsonCookFailure(1, 1, D1=.01, D4=.2, eps0_dot=10)
    solver = _axial_increment(device, mat, dzz, failure=failure)
    result = solver.run()
    ep, rate, effective = solver.block_states[0][1].state.numpy()[0]
    assert result.status_code == STATUS_OK and effective == pytest.approx(dzz)
    assert rate == pytest.approx(ep / 1e-6)
    if dzz == 500:
        assert ep == rate == result.cell_fields["damage"][0] == 0
    else:
        factor = math.log(dzz / 10)
        assert ep > 0 and rate != pytest.approx(effective)
        assert result.cell_fields["von_mises"][0] == pytest.approx(mat.A * (1 + mat.C * factor))
        expected = ep / (failure.D1 * (1 + failure.D4 * factor))
        print(f"[M3 D4 {device}] plastic={rate:.6f}/s effective={effective:.6f}/s damage={expected:.9f}")
        assert result.cell_fields["damage"][0] == pytest.approx(expected)


@pytest.mark.parametrize("d1,d2", [(0, 0), (-.01, .02)])
def test_m3_johnson_nonpositive_fracture_strain(device: str, d1: float, d2: float) -> None:
    mat = JohnsonCookMaterial(1, "jc", 7800, E=200e9, A=200e6)
    failure = JohnsonCookFailure(1, 1, D1=d1, D2=d2, D3=-1)
    result = _axial_increment(device, mat, 1500, failure=failure).run()
    fields = result.cell_fields
    assert result.status_code == STATUS_OK and fields["eff_plastic_strain"][0] > 0
    assert fields["active"][0] == 1 and fields["damage"][0] == 0
    triax = -fields["pressure"][0] / fields["von_mises"][0]
    assert d1 + d2 * math.exp(-triax) <= 0


def test_m3_law36_extrapolation_limits(device: str) -> None:
    x = np.array([.002, .004])
    mat = TabulatedPlasticMaterial(1, "tab", 7800, E=200e9, curves=[(0, x, np.array([220e6, 240e6]))])
    _uniaxial(device, mat, .001, 100, 210e6, label="LAW36 below first strain")
    # Beyond 100/s use the final two rates, independently of the first curve.
    mat.curves = [(r, x, np.full(2, y)) for r, y in [(1, 180e6), (10, 200e6), (100, 220e6)]]
    _uniaxial(device, mat, .003, 190, 240e6, label="LAW36 linear extrapolation")
    mat.log_rate_interp = True
    _uniaxial(device, mat, .003, 1000, 240e6, label="LAW36 log extrapolation")


@pytest.mark.parametrize("terminal_zero", [False, True])
def test_m3_law36_softening_failure(device: str, terminal_zero: bool) -> None:
    # OpenCourant starter/source/materials/mat/mat036/law36_upd.F:99-114
    # uses the zero crossing of the first curve, even outside its tabulated range.
    x, y = (.010, 0.) if terminal_zero else (.002, 200e6)
    curves = [(0., np.array([0., x]), np.array([250e6, y]))]
    mat = TabulatedPlasticMaterial(1, "soft", 7800, E=200e9, curves=curves, eps_max=.02)
    _uniaxial(device, mat, .006, 100, 100e6, label="LAW36 falling segment")
    result = _axial_increment(device, mat, 18000).run()
    fields = result.cell_fields
    ep = fields["eff_plastic_strain"][0]
    print(f"[M3 softening {device}] terminal_zero={terminal_zero} ep={ep:.9f} active={fields['active'][0]}")
    assert result.status_code == STATUS_OK and ep == pytest.approx(.012)
    assert fields["active"][0] == fields["von_mises"][0] == 0 and fields["damage"][0] == 1
    mat.eps_max = .004
    assert _axial_increment(device, mat, 12000).run().cell_fields["active"][0] == 0
    mat.eps_max = 0
    conflict = _cube(mat)
    conflict.add_failure(JohnsonCookFailure(1, 1, D1=.1))
    with pytest.raises(ValueError):
        conflict.validate()


@pytest.mark.host
@pytest.mark.parametrize("mat", [
    JohnsonCookMaterial(1, "jc", 7800, E=200e9, A=200e6),
    CowperSymondsMaterial(1, "cs", 7800, E=200e9, A=200e6),
    ZerilliArmstrongMaterial(1, "za", 7800, E=200e9, C0=200e6),
    TabulatedPlasticMaterial(1, "tab", 7800, E=200e9, curves=[(0., [0., .01], [2e8, 3e8])]),
])
def test_m3_invalid_rate_mode(mat: Material) -> None:
    from miniexp.materials import get_material_spec
    from miniexp.precision import get_precision

    mat.rate_mode = "unknown"
    with pytest.raises(ValueError, match="rate_mode"):
        _cube(mat).validate()
    spec = get_material_spec(mat.law_type, get_precision("float64"))
    with pytest.raises(ValueError, match="rate_mode"):
        spec.pack_params(mat)


@pytest.mark.parametrize("axis", ["strain", "rate"])
def test_m3_law36_precision_collapse(axis: str) -> None:
    from miniexp.materials import get_material_spec
    from miniexp.precision import get_precision

    close = np.array([.001, .001 + 1e-12])
    x = close if axis == "strain" else np.array([0., .001])
    rates = close if axis == "rate" else [0.]
    curves = [(r, x, np.array([200e6, 250e6])) for r in rates]
    mat = TabulatedPlasticMaterial(1, "tab", 7800, E=200e9, curves=curves)
    for precision in ("float64", "float32"):
        prec = get_precision(precision)
        pack = get_material_spec(mat.law_type, prec).pack_block_params
        assert pack is not None
        if precision == "float64":
            pack([mat], "cpu", prec)
        else:
            with pytest.raises(ValueError):
                pack([mat], "cpu", prec)


_BEGIN = "/BEGIN\nm3\n2026 0\nkg m s\nkg m s\n/NODE\n1 0 0 0\n"
_MATERIAL_ROWS = {
    "LAW36": ["2e11 0.3 0 0 0", "1 0 0 0 0 0", "0 1 0 0 0", "7", "2", "0"],
    "LAW44": ["2e11 0.3 0", "2e8 1e9 1 0 3e8", "5000 4 2 0 0 0", "0.1 0 0"],
    "PLAS_ZERIL": ["2e11 0.3 0", "2e8 1e9 1 0 3e8", "1e8 1 1 0 0", "0.004 0 0 0"],
    "LAW2": ["2e11 0.3", "2e8 1e9 1 0.05 0", "0.01 2 0 0 0 0"],
    "JOHNSON": ["0.01 0.02 -1.5 0.01 0", "2 1 1 0.001 0 0", "1"],
}


def _read_cards(tmp_path: Path, body: str, dt: str | None = None) -> Model:
    sp = tmp_path / "sample.rad"
    sp.write_text(_BEGIN + body + "\n/END\n", encoding="ascii")
    if dt is None:
        return load_rad(sp)
    ep = tmp_path / "engine.rad"
    ep.write_text(f"/RUN/m3/1\n1e-5\n/DT\n{dt}\n/END\n", encoding="ascii")
    return load_rad(sp, ep)


def _material_cards(keyword: str, rows: list[str]) -> str:
    if keyword == "JOHNSON":
        header = "/MAT/LAW2/1\nsteel\n7800\n2e11 0.3\n2e8 1e9 1\n/FAIL/JOHNSON/1"
    else:
        header = f"/MAT/{keyword}/1\nsteel\n7800"
    lines = [header, *rows]
    if keyword in ("LAW36", "PLAS_TAB"):
        lines.extend(["/FUNCT/7", "hardening", "0 1e8", "0.1 2e8"])
    return "\n".join(lines)


@pytest.mark.host
@pytest.mark.parametrize("keyword", [*_MATERIAL_ROWS, "PLAS_TAB", "COWPER"])
@pytest.mark.parametrize("width", [0, 80])
def test_m3_rad_materials(tmp_path: Path, keyword: str, width: int) -> None:
    key = {"PLAS_TAB": "LAW36", "COWPER": "LAW44"}.get(keyword, keyword)
    cards = _material_cards(keyword, _MATERIAL_ROWS[key])
    model = _read_cards(tmp_path, "\n".join(line.ljust(width) for line in cards.splitlines()))
    mat = model.materials[1]
    assert mat.rho == 7800 and mat.E == 2e11 and mat.nu == 0.3
    assert mat.rate_mode == ("deviatoric" if key == "LAW36" else "total")
    if key == "LAW36":
        assert isinstance(mat, TabulatedPlasticMaterial) and not mat.log_rate_interp
        rate, x, y = mat.curves[0]
        assert rate == 0
        np.testing.assert_array_equal(x, [0, .1])
        np.testing.assert_array_equal(y, [2e8, 4e8])
        np.testing.assert_array_equal(model.curves[7].y, [1e8, 2e8])
    elif key == "LAW44":
        assert isinstance(mat, CowperSymondsMaterial)
        assert (mat.C, mat.P, mat.icc, mat.eps_max) == (5000, 4, 2, .1)
    elif key == "PLAS_ZERIL":
        assert isinstance(mat, ZerilliArmstrongMaterial)
        assert (mat.C3, mat.C4, mat.temp_ref) == (.004, 0., 300)
    elif key == "LAW2":
        assert (mat.C, mat.eps0_dot, mat.eps_max) == (.01, 2, .05)
    else:
        failure = model.failures[1]
        assert isinstance(failure, JohnsonCookFailure)
        assert (failure.D3, failure.D4, failure.eps0_dot, failure.eps_f_min) == (-1.5, .01, 2, .001)


@pytest.mark.host
@pytest.mark.parametrize("key,row,bad", [
    # A full ten-column integer can be packed against a twenty-column float.
    ("LAW44", 2, f"{5000:20g}{4:20g}{1:010d}{1:10d}"),
    ("LAW44", 0, f"{2e11:20g}{.3:20g}{1:010d}"),
    ("PLAS_ZERIL", 0, f"{2e11:20g}{.3:20g}{1:010d}{0:10d}"),
    ("LAW2", 2, f"{.01:20g}{2:20g}{3:010d}"),
    ("LAW2", 2, f"{.01:20g}{2:20g}{1:010d} 0 0"),
    ("LAW44", 2, f"{5000:20g}{4:20g}{3:010d} 0 0"),
    ("LAW44", 0, f"{2e11:20g}{.3:20g}{1:010d}0"),
    ("LAW44", 1, f"{200000000:20d}{0:020.13e}"),
    ("LAW44", 1, "2.1000000000000000e+08".rjust(40)),
    ("LAW44", 1, "2e8 1e9 0"), ("LAW44", 1, f"{2e8:20g}{1e9:20g}{0:20g}"),
    ("LAW2", 1, "0 0 1"), ("LAW2", 1, "2e8 0 1.5"),
    ("PLAS_ZERIL", 1, "0 0 1"), ("PLAS_ZERIL", 1, "2e8 0 1.5"),
    ("LAW36", 0, "2e11 -0.1"), ("LAW44", 0, "2e11 -0.1"),
    ("JOHNSON", 1, f"{1:20g}{1:010d}{2:010d}"),
    ("LAW36", 1, "1 2"), ("LAW36", 1, "101"),
    ("LAW2", 0, "2e11 0.3 1 0"), ("LAW2", 0, "2e11 0.3 0 1"),
    ("LAW2", 0, "2e11 0.3 0 0 -100"), ("LAW2", 2, "0.01 0"), ("LAW2", 2, "0 -1"),
    ("PLAS_ZERIL", 2, "1e8 0"), ("PLAS_ZERIL", 2, "0 -1"),
    ("JOHNSON", 1, "1 2 1"), ("JOHNSON", 1, "1 1 1 0 0.1"),
    ("LAW36", 0, "2e11 0.3 0 1"), ("LAW36", 0, "2e11 0.3 0 0 1"),
    ("LAW36", 1, "1 1"), ("LAW36", 1, "1 0 1"), ("LAW36", 1, "1 0 0 1"),
    ("LAW36", 1, "1 0 0 0 1"), ("LAW36", 1, "1 0 0 0 0 1"),
    ("LAW36", 2, "1"), ("LAW36", 2, "0 1 1"),
    ("LAW36", 2, "0 1 0 1"), ("LAW36", 2, "0 1 0 0 1"),
    ("LAW44", 0, "2e11 0.3 1"), ("LAW44", 1, "2e8 1e9 1 1"),
    ("LAW44", 2, "5000 4 1 1"), ("LAW44", 2, "5000 4 1 0 1"),
    ("LAW44", 2, "5000 4 1 0 0 1"), ("LAW44", 3, "0 1"),
    ("LAW44", 3, "0 0 1"), ("LAW44", 3, "-1"), ("LAW44", 0, "2e11"),
    ("PLAS_ZERIL", 0, "2e11 0.3 1"), ("PLAS_ZERIL", 0, "2e11"),
    ("PLAS_ZERIL", 1, "2e8 1e9 1 -1"), ("PLAS_ZERIL", 2, "1e8 1 1 1"),
    ("PLAS_ZERIL", 2, "1e8 1 1 0 1"), ("PLAS_ZERIL", 3, "0.004 0.0003 1"),
    ("JOHNSON", 0, "0.01 0.02 -1 0 1"), ("JOHNSON", 1, "1 1 1 0 0 1"),
    ("JOHNSON", 1, "1 1 2"), ("JOHNSON", 1, "1 1 1 -1"),
    ("JOHNSON", 1, "0 1 1"), ("JOHNSON", 1, "-1 1 1"), ("JOHNSON", 2, "2"),
    ("LAW2", 2, "0 1 3"), ("LAW2", 2, "0 1 0 1"),
    ("LAW2", 2, "0 1 0 0 1"), ("LAW2", 2, "0 1 0 0 0 1"),
])
def test_m3_rad_rejected_field(tmp_path: Path, key: str, row: int, bad: str) -> None:
    rows = _MATERIAL_ROWS[key].copy()
    rows[row] = bad.ljust(80)
    with pytest.raises(ValueError, match=key):
        _read_cards(tmp_path, _material_cards(key, rows))


@pytest.mark.host
@pytest.mark.parametrize("key,row,card", [
    ("LAW2", 0, f"{2e11:20g}{.3:20g}{0:10d}{2:10d}"),
    ("PLAS_ZERIL", 0, f"{2e11:20g}{.3:20g}{'':10}{2:10d}"),
    ("LAW44", 2, f"{5000:20g}{4:20g}{1:010d}{0:10d}{0:20g}{'':10}{2:10d}"),
])
def test_m3_rad_total_rate(tmp_path: Path, key: str, row: int, card: str) -> None:
    rows = _MATERIAL_ROWS[key].copy()
    rows[row] = card
    mat = _read_cards(tmp_path, _material_cards(key, rows)).materials[1]
    assert mat.rate_mode == "total"
    if key == "LAW44":
        assert mat.P == 4 and mat.icc == 1


@pytest.mark.host
def test_m3_rad_zeril_filter(tmp_path: Path) -> None:
    rows = _MATERIAL_ROWS["PLAS_ZERIL"].copy()
    rows[1] = "2e8 1e9 1"
    cards = _material_cards("PLAS_ZERIL", rows)
    assert _read_cards(tmp_path, cards).materials[1].C1 == 1e8
    failure = "/FAIL/JOHNSON/1\n.01 .02 -1 .1\n1 1 1"
    for body in (cards + "\n" + failure, failure + "\n" + cards):
        with pytest.raises(ValueError, match="filtering.*D4"):
            _read_cards(tmp_path, body)
    _read_cards(tmp_path, cards + "\n" + failure.replace("-1 .1", "-1 0"))
    rows[3] = "0.004 0.0003 0 300"
    with pytest.raises(ValueError, match="filtering.*C4"):
        _read_cards(tmp_path, _material_cards("PLAS_ZERIL", rows))
    rows[2] = "0 1 1"
    assert _read_cards(tmp_path, _material_cards("PLAS_ZERIL", rows)).materials[1].C4 == .0003


@pytest.mark.host
def test_m3_rad_multirate_filter(tmp_path: Path) -> None:
    rows = ["2e11 0.3", "2 0", "0", "7 8", "1 1", "0 10"]
    cards = _material_cards("LAW36", rows) + "\n/FUNCT/8\ndynamic\n0 2e8\n0.1 3e8"
    with pytest.raises(ValueError, match="10 kHz.*TabulatedPlasticMaterial"):
        _read_cards(tmp_path, cards)


@pytest.mark.host
@pytest.mark.parametrize("card,n", [
    ("2e8 0 0", 0), ("2e8 1e9", 1),
    (f"{2e8:20g}{0:20g}{0:20g}{0:20g}{3e8:20g}", 0),
    (f"{2e8:20g}{1e9:20g}{'':20}{0:20g}{3e8:20g}", 1),
])
def test_m3_rad_law44_exponent(tmp_path: Path, card: str, n: int) -> None:
    rows = _MATERIAL_ROWS["LAW44"].copy()
    rows[1] = card
    assert _read_cards(tmp_path, _material_cards("LAW44", rows)).materials[1].n == n


@pytest.mark.host
@pytest.mark.parametrize("dt", [
    "1.000000000000000e-10", "1." + "0" * 17 + "e-10",
])
def test_m3_rad_long_exponents(tmp_path: Path, dt: str) -> None:
    prop = "/PROP/SOLID/1\nsolid\n24 2\n1.500000000000000e-01"
    model = _read_cards(tmp_path, prop, dt)
    assert model.output.cfl == 1e-10
    assert (model.properties[1].q1_quad, model.properties[1].q2_lin) == (.15, .06)


@pytest.mark.host
def test_m3_rad_ambiguous_fields(tmp_path: Path) -> None:
    for literal in ("1.500000000000000e-01", "1.5000000000000000e-01", "1.50000000000000000000"):
        with pytest.raises(ValueError, match="Ambiguous"):
            _read_cards(tmp_path, "/PROP/SOLID/1\nsolid\n24 2\n" + literal.rjust(40))
    for dt in ("1.000000000000000e-10".rjust(35), "1.000000000000000e-10".rjust(40),
               f"{1:20d}" + "0.0000000000000e-10".ljust(20), "1." + "0" * 30 + "e-10",
               "1." + "0" * 34 + "e-10", f"{1:20d}" + "0.00000000000000e-10"):
        with pytest.raises(ValueError, match="Ambiguous"):
            _read_cards(tmp_path, "", dt)
    with pytest.raises(ValueError, match="Unexpected trailing fields"):
        _read_cards(tmp_path, "", f"{1:20d}" + "0.0000000000000e-10".ljust(20) + " 0")
    for law, index, row in [
        ("LAW44", 1, f"{200000000:20d}" + ".50000000000000D+09".ljust(20)),
        ("LAW44", 1, f"{200000000:20d}" + ".500000000000000D+09" + f"{.4:20g}"),
        ("LAW44", 1, f"{200000000:20d}{0:020.13e}"),
        ("LAW44", 1, f"{2e8:.14E}" + "1".ljust(20) + f"{.4:20g}"),
        ("LAW44", 2, f"{5000:20d}" + ".500000000000000E+01" + f"{3:10d}"),
        ("LAW44", 2, f"{5000:20d}" + ".500000000000000E+00" + f"{3:010d}"),
        ("LAW44", 2, f"{5000:.14E}" + "4".ljust(20) + f"{3:10d}"),
        ("LAW2", 2, f"{.01:.14E}" + "4".ljust(20) + f"{3:10d}"),
        ("PLAS_ZERIL", 3, f"{.004:.18f}" + "3E-4".ljust(20)),
    ]:
        rows = _MATERIAL_ROWS[law].copy()
        rows[index] = row
        with pytest.raises(ValueError, match="Ambiguous"):
            _read_cards(tmp_path, _material_cards(law, rows))


@pytest.mark.host
@pytest.mark.slow
def test_m3_r5_full_first_field_icc_sweep(tmp_path: Path) -> None:
    count = 0
    for law in ("LAW2", "LAW44"):
        rows = _MATERIAL_ROWS[law].copy()
        first_sci = f"{5000:.14E}" if law == "LAW44" else f"{.01:.14E}"
        first_dec = f"{5000:.15f}" if law == "LAW44" else f"{.01:.18f}"
        for first in (first_sci, first_dec):
            for second in range(1, 10):
                for icc in range(3, 10):
                    rows[2] = first + str(second).ljust(20) + f"{icc:10d}"
                    with pytest.raises(ValueError):
                        _read_cards(tmp_path, _material_cards(law, rows))
                    count += 1
    assert count == 252

    for row in ("10.300000000000000000".rjust(40), "20.300000000000000000".rjust(40)):
        with pytest.raises(ValueError, match="Ambiguous"):
            _parse_row_floats(row, 2)
        with pytest.raises(ValueError, match="Ambiguous"):
            _read_cards(tmp_path, _material_cards("LAW1", [row]))
    for law in ("LAW2", "LAW44"):
        rows = _MATERIAL_ROWS[law].copy()
        for row in (f"{5000:20d}" + ".50000000000000E+00".ljust(20) + f"{3:10d}",
                    f"{5000:20d}{4:20d}3"):
            rows[2] = row
            with pytest.raises(ValueError, match="Ambiguous"):
                _read_cards(tmp_path, _material_cards(law, rows))

    # Identical interpretations are safe only with identical defaults.
    pair = [("f", 20)] * 2
    zeros = "0" * 40
    assert _parse_mixed_row(zeros, pair) == [0., 0.]
    with pytest.raises(ValueError, match="Ambiguous"):
        _parse_mixed_row(zeros, pair, defaults={1: 1.})
    with pytest.raises(ValueError, match="Ambiguous"):
        _parse_mixed_row(f"{2:10d}{1:020d}", [("i", 10), ("f", 20)], required=2)
    for suffix in ("D-3", "e-3", ".001"):
        row = f"{1:20d}" + suffix
        assert _parse_mixed_row(row, [("f", 20)]) == [float(row.replace("D", "E"))]

    run = f"{1:10d}{2:010d} 3 4"
    with pytest.raises(ValueError, match="Ambiguous packed IDs"):
        _parse_id_list_lines([run], known={1, 2, 3, 4, 10000000002})
    assert _parse_id_list_lines([run], known={1, 2, 3, 4}) == [1, 2, 3, 4]
    assert _parse_id_list_lines([run], known={3, 4, 10000000002}) == [10000000002, 3, 4]


@pytest.mark.host
def test_m3_rad_explicit_float_layout() -> None:
    row = "10.300000000000000000".rjust(40)
    assert _parse_row_floats(row, 2, fixed_width=True) == [1., .3]
    assert _parse_row_floats(" " * 20 + "0", 2, defaults={0: 7., 1: 9.}, fixed_width=True) == [7., 0.]
    with pytest.raises(ValueError, match="Ambiguous"):
        _parse_row_floats("00000000000200000000" + ".50000000000000D+09".ljust(20), 2)
    for bad in (row + "0", row + " 1", "NaN", "-inf", "not-a-number", "1 2"):
        with pytest.raises(ValueError):
            _parse_row_floats(bad, 2, fixed_width=True)
    with pytest.raises(ValueError, match="Ambiguous"):
        _parse_row_floats(f"{1.5:20g}{.08:22g}", 5)


@pytest.mark.host
@pytest.mark.slow
def test_m3_partial_float_sweep() -> None:
    first = ("0", "1", "2", "5000", "200000000", "-2", "+3", ".4", "0.8", "-0.5", "2D+08", "3.1E-07")
    accepted = rejected = 0
    for left in first:
        for marker in ("D", "E", "d", "e"):
            for exponent in ("+09", "-10", "+00"):
                for mantissa in (".50000000000000", "0.0000000000000", "-.125", "+1.2"):
                    right = mantissa + marker + exponent
                    assert len(right) < 20
                    row = left.rjust(20) + right.ljust(20) + "\r\n"
                    expected = [float(v.upper().replace("D", "E")) for v in (left, right)]
                    try:
                        values = _parse_row_floats(row, 2)
                    except ValueError:
                        rejected += 1
                    else:
                        assert values == expected, row
                        accepted += 1
    assert accepted + rejected == 576 and min(accepted, rejected) > 0
    print(f"[M3 partial floats] correct={accepted} rejected={rejected} silent=0")


@pytest.mark.host
@pytest.mark.slow
def test_m3_partial_icc_sweep(tmp_path: Path) -> None:
    trailing = omitted = 0
    for law in ("LAW2", "LAW44"):
        rows = _MATERIAL_ROWS[law].copy()
        for prefix, suffix in (("5000".ljust(20), "3 0"), (" " * 20, "3")):
            rows[2] = prefix + "4".zfill(20) + suffix
            with pytest.raises(ValueError):
                _read_cards(tmp_path, _material_cards(law, rows))
        for icc in range(3, 10):
            for width in range(1, 11):
                flag = str(icc).zfill(width)
                for rest in (" 0", " 0 0", " 0 0 0", "  0", "   0 0"):
                    rows[2] = f"{5000:20d}{4:20d}" + flag + rest
                    with pytest.raises(ValueError):
                        _read_cards(tmp_path, _material_cards(law, rows))
                    trailing += 1
                if law == "LAW44":
                    rows[2] = " " * 20 + f"{4:20d}" + flag.ljust(10)
                    with pytest.raises(ValueError):
                        _read_cards(tmp_path, _material_cards(law, rows))
                    omitted += 1
    assert (trailing, omitted) == (700, 70)
    print(f"[M3 partial ICC] trailing={trailing} omitted_C={omitted} accepted=0")


@pytest.mark.host
@pytest.mark.slow
def test_m3_packed_float_sweep() -> None:
    left = ("0", "1", "20", "5000", "200000000", "-2", "+3", ".4", "0.8", "-0.5",
            "1.25", "2D+08", "3.1E-07", "-1.5000000000000e-05")
    right = []
    for n in range(1, 19):
        x = n if n % 2 else -n
        marker = "D" if n % 2 else "E"
        right.extend([f"{x:020d}", f"{x:020.5f}", f"{x:020.12E}".replace("E", marker),
                      f".{n:015d}{marker}+02"])
    accepted = rejected = 0
    for first in left:
        for second in right:
            assert len(first) <= 20 and len(second) == 20
            row = first.rjust(20) + second
            expected = [float(v.replace("D", "E")) for v in (first, second)]
            try:
                values = _parse_mixed_row(row, [("f", 20)] * 2)
            except ValueError:
                rejected += 1
            else:
                assert values == expected, row
                accepted += 1
    assert accepted + rejected == 1008 and min(accepted, rejected) > 0
    print(f"[M3 packed floats] correct={accepted} rejected={rejected} silent=0")


@pytest.mark.host
@pytest.mark.slow
def test_m3_invalid_packed_icc_sweep(tmp_path: Path) -> None:
    rejected = 0
    for law in ("LAW2", "LAW44"):
        rows = _MATERIAL_ROWS[law].copy()
        for icc in range(3, 10):
            for flag in (f"{icc:10d}", f"{icc:010d}"):
                for marker in ("D", "E"):
                    for power in range(5):
                        rows[2] = f"{5000:20d}.{500000000000000:015d}{marker}+0{power}{flag}"
                        with pytest.raises(ValueError):
                            _read_cards(tmp_path, _material_cards(law, rows))
                        rejected += 1
    assert rejected == 280
    print(f"[M3 invalid ICC] rejected={rejected} accepted=0")


@pytest.mark.host
@pytest.mark.parametrize("card", [
    "/PART/12345678901\npart\n1 1", "/PROP/SOLID/12345678901\nprop\n24 2",
    "/MAT/LAW1/12345678901\nsteel\n7800\n2e11 .3", "/FUNCT/12345678901\nf\n0 1\n1 2",
    "/FAIL/JOHNSON/12345678901\n.1\n1", "/RWALL/PLANE/12345678901\nwall\n0 0 1 0\n0 0 0\n0 0 0\n0 0 1",
])
def test_m3_rad_id_range(tmp_path: Path, card: str) -> None:
    with pytest.raises(ValueError, match="int32"):
        _read_cards(tmp_path, card)


@pytest.mark.host
@pytest.mark.parametrize("part,material,prop", [(2**31, 1, 1), (1, 2**31, 1), (1, 1, 2**31)])
def test_m3_block_id_range(part: int, material: int, prop: int) -> None:
    model = Model()
    model.add_material(ElasticMaterial(material, "steel", 7800, E=2e11))
    model.add_property(SolidProperty(prop))
    model.add_part(Part(part, "solid", material, prop))
    model.add_elements("hex8", part, [range(8)])
    with pytest.raises(ValueError, match="int32"):
        model.build_element_blocks()


@pytest.mark.host
def test_m3_rad_nodes_and_group_ids(tmp_path: Path) -> None:
    xyz = (-1.5e-5, -2.5e-5, -3.5e-5)
    for digits in (12, 13):
        packed = f"{2:10d}" + "".join(f"{v:20.{digits}e}" for v in xyz)
        model = _read_cards(tmp_path, "/NODE\n" + packed)
        np.testing.assert_array_equal(model.nodes[1], xyz)
    for record in ("2 1 2 3 4", packed + f"{4:10d}", "2 1 2", "2 1 2".ljust(69) + "35",
                   f"{2:10d}{1:20g}{2:20g}{3:20g}5"):
        with pytest.raises(ValueError, match="/NODE"):
            _read_cards(tmp_path, "/NODE\n" + record)
    for nid in (0, -1, 2**63):
        with pytest.raises(ValueError, match="int64 node ID"):
            _read_cards(tmp_path, f"/NODE\n{nid} 1 2 3")
    group = "/GRNOD/NODE/1\nface\n12345678901\n/BCS/1\nfix\n100 000 0 1"
    model = _read_cards(tmp_path, "/NODE\n12345678901 1 2 3\n" + group)
    np.testing.assert_array_equal(model.bcs[0].node_indices, [1])
    packed_group = group.replace("12345678901", "12345678901".rjust(20))
    for member, indices in [("12345678901", [1]), ("2345678901", [0, 1])]:
        model = _read_cards(tmp_path, f"/NODE\n{member} 1 2 3\n" + packed_group)
        np.testing.assert_array_equal(model.bcs[0].node_indices, indices)
    with pytest.raises(ValueError, match="Ambiguous packed IDs"):
        _read_cards(tmp_path, "/NODE\n2345678901 1 2 3\n12345678901 4 5 6\n" + packed_group)


@pytest.mark.host
@pytest.mark.parametrize("body,message", [
    ("/FUNCT/7\ncurve\n0 1\n0 2", "/FUNCT"),
    ("/FUNCT/7\ncurve\n1 1\n0 2", "/FUNCT"),
    ("/RWALL/PLANE/1\nwall\n0 0 1 0\n0 0 1\n0 0 0\n0 0 1", "diameter"),
    ("/TITLE\nfirst\nsecond", "/TITLE"),
    ("/END\n/TITLE\nlate", "Unexpected keyword after /END"),
])
def test_m3_rad_invalid_starter(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _read_cards(tmp_path, body)


@pytest.mark.host
def test_m3_rad_post_engine_end(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unexpected keyword after /END"):
        _read_cards(tmp_path, "", "0.8\n/end\n/PRINT/10")


@pytest.mark.host
@pytest.mark.parametrize("key", _MATERIAL_ROWS)
def test_m3_rad_extra_card(tmp_path: Path, key: str) -> None:
    with pytest.raises(ValueError, match=key):
        _read_cards(tmp_path, _material_cards(key, [*_MATERIAL_ROWS[key], "", "1"]))


@pytest.mark.host
@pytest.mark.parametrize("key,gap", [("LAW44", ""), ("PLAS_ZERIL", " " * 10)])
def test_m3_rad_elastic_pair(tmp_path: Path, key: str, gap: str) -> None:
    rows = _MATERIAL_ROWS[key].copy()
    for E, nu in [("", "0.3"), ("2e11", "")]:
        rows[0] = f"{E:>20}{nu:>20}{gap}{0:10d}"
        with pytest.raises(ValueError, match=key):
            _read_cards(tmp_path, _material_cards(key, rows))
    rows[0] = f"{2e11:20g}{0:20g}{gap}{0:10d}"
    assert _read_cards(tmp_path, _material_cards(key, rows)).materials[1].nu == 0


@pytest.mark.host
def test_m3_mixed_row() -> None:
    specs = [("f", 20), ("f", 20), ("blank", 10), ("i", 10)]
    assert list(map(type, _parse_mixed_row(" ", specs))) == [float, float, int]
    assert _parse_mixed_row(f"{1:20g}{0.3:20g}{'':10}{2:10d}", specs) == [1., .3, 2]
    with pytest.raises(ValueError, match="blank"):
        _parse_mixed_row(f"{1:20g}{0.3:20g}{1:10d}", specs)


@pytest.mark.host
@pytest.mark.parametrize("card", [
    f"{0:010d}{1:010d}", f"{0:010d}{1:010d}".ljust(79), f"{24:10d}{0:10d}{2:010d}",
    "         12".ljust(80), "         12".ljust(100), "1 2 0 0 0 0 0 0 0.1",
    f"{24:10d}{2:10d}" + f"{0:10d}" * 6 + f"{0:20d}{1:10d}",
])
def test_m3_r3_invalid_solid(tmp_path: Path, card: str) -> None:
    with pytest.raises(ValueError, match="PROP/SOLID"):
        _read_cards(tmp_path, "/PROP/SOLID/1\nsolid\n" + card)


@pytest.mark.host
@pytest.mark.parametrize("card,isolid", [
    (f"{24:10d}{2:010d}", 24), ("24 2".ljust(80), 24), ("1 2 0 0 0 0 0 0 0.0", 1),
])
@pytest.mark.parametrize("viscosity,qb", [
    ("1.500000 0.060000 0.050000", .06), ("   1.5   0.08   0.05", .08),
    (f"{1.5:20g}{0.08:020g}{0.05:020g}{0:020d}{0:020d}", .08),
])
def test_m3_r3_valid_solid(tmp_path: Path, card: str, isolid: int, viscosity: str, qb: float) -> None:
    prop = _read_cards(tmp_path, f"/PROP/SOLID/1\nsolid\n{card}\n{viscosity}").properties[1]
    assert (prop.isolid, prop.q1_quad, prop.q2_lin, prop.hg_visc) == (isolid, 1.5, qb, .05)


@pytest.mark.host
def test_m3_r3_dt_and_orphans(tmp_path: Path) -> None:
    for dt in ("0.800000000000000000000 0.0", "8.00000000000000000e-01",
               "   0.8   0.0"):
        assert _read_cards(tmp_path, "", dt).output.cfl == .8
    for dt in (f"{.8:20g}{0:20g}0", f"{.8:20g}{1e-7:020.0e}{0:20d}", f"{.8:20g}{0:20g}{0:20d}", f"{.8:20g}{0:20g}{0:020d}"):
        with pytest.raises(ValueError, match="Unexpected trailing fields"):
            _read_cards(tmp_path, "", dt)
    sp = tmp_path / "orphan.rad"
    for text in ("data\n" + _BEGIN + "/END\n", _BEGIN + "/END\ndata\n"):
        sp.write_text(text, encoding="ascii")
        with pytest.raises(ValueError, match="Unexpected"):
            load_rad(sp)


@pytest.mark.parametrize("slaves", [None, [0, 1]])
def test_m3_r3_wall_projection(slaves: list[int] | None) -> None:
    model = Model()
    model.add_nodes([[0., 0., 0.], [1., 0., 0.]])
    model.add_bc([0], fix_y=True)
    model.add_bc([1], fix_x=True)
    for normal in [(1, 1, 0), (1, -1, 0)]:
        model.add_rwall((0, 0, 0), normal, node_indices=slaves)
    with pytest.warns(UserWarning, match="Gauss-Seidel") as caught:
        Solver(model, SolverConfig(device="cpu"))
    assert len(caught) == 1


OC_ROOT = Path(r"C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant")


def _native_pull_deck(tmp_path: Path, law: str) -> tuple[Path, Path]:
    """Slender single brick with three symmetry planes and free lateral contraction."""

    def row(*values: float) -> str:
        return "".join(f"{v:20.10e}" for v in values)

    softening = law == "LAW36_softening"
    keyword = {"LAW36_softening": "LAW36", "LAW2_cap": "LAW2"}.get(law, law)
    material = {
        "LAW36": [
            f"{1:10d}", f"{0:10d}", f"{1:10d}", row(1), row(0),
            "/FUNCT/1", "yield curve", row(0, 200e6), row(.005, 240e6),
            row(.008, 0) if softening else row(.02, 300e6),
        ],
        # m2law.F:243-249,286-290. Hardening exceeds the scaled cap at ep=.001.
        "LAW2_cap": [row(200e6, 20e9, 1, 0, 220e6), row(.1, 1) + f"{1:10d}", ""],
        "LAW44": [row(200e6, 1e9, 1), row(1000, 2), row(0, 0, 0)],
        # Isolate BCC temperature dependence and hardening with C4=0.
        # OpenCourant starter/source/materials/mat/mat002/hm_read_mat02_zerilli.F90
        # sets israte=1 even at Fcut=0 for nonzero C1, freezing the native
        # rate in engine/source/materials/mat_share/mstrain_rate.F.
        "PLAS_ZERIL": [
            row(180e6, 800e6, .4), row(300e6, 2), row(.004, 0, 0, 300),
        ],
        "LAW2": [
            row(200e6, 1e9, 1), row(0, 1), "",
            "/FAIL/JOHNSON/1", row(.002, .005, -1.5, .03, 0),
            row(1) + f"{1:10d}{1:10d}", f"{1:10d}",
        ],
    }
    starter = [
        "#RADIOSS STARTER", "/BEGIN", "pull", "      2026         0",
        "                  kg                   m                   s",
        "                  kg                   m                   s",
        "/PART/1", "bar", "         1         1",
        "/PROP/SOLID/1", "brick", "        24         2", row(1.5, .06), "", "",
        f"/MAT/{keyword}/1", "steel", row(7800), row(200e9, .3), *material["LAW36" if softening else law], "/NODE",
    ]
    for z in (0, .1):
        for i, (x, y) in enumerate([(0, 0), (.005, 0), (.005, .005), (0, .005)], 5 if z else 1):
            starter.append(f"{i:10d}" + row(x, y, z))
    starter.extend(["/BRICK/1", f"{1:10d}" + "".join(f"{i:10d}" for i in range(1, 9))])
    for gid, nodes in enumerate([(1, 4, 5, 8), (1, 2, 5, 6), (1, 2, 3, 4), (5, 6, 7, 8)], 1):
        starter.extend([f"/GRNOD/NODE/{gid}", "face", "".join(f"{i:10d}" for i in nodes)])
    for gid, mask in enumerate(("100", "010", "001"), 1):
        starter.extend([f"/BCS/{gid}", "symmetry", f"   {mask} 000         0{gid:10d}"])
    starter.extend(["/INIVEL/TRA/1", "pull", row(0, 0, 100) + f"{4:10d}", "", "/END"])
    engine = [
        "/RUN/pull/1", row(1e-5), "/ANIM/DT", row(0, 1e-6),
        "/TFILE", row(5e-8), "/DT", row(.03, 0), "/PRINT/-10", "/END",
    ]
    sp, ep = tmp_path / "pull_0000.rad", tmp_path / "pull_0001.rad"
    sp.write_text("\n".join(starter) + "\n", encoding="ascii")
    ep.write_text("\n".join(engine) + "\n", encoding="ascii")
    return sp, ep


@pytest.mark.native
@pytest.mark.skipif(
    not all((OC_ROOT / "exec" / f"{tool}_win64.exe").is_file()
            for tool in ("starter", "engine", "th_to_csv", "anim_to_vtk")),
    reason="OpenCourant binary unavailable",
)
@pytest.mark.parametrize("law", ["LAW36", "LAW36_softening", "LAW44", "PLAS_ZERIL", "LAW2", "LAW2_cap"])
def test_m3_native_pull(tmp_path: Path, law: str) -> None:
    sp, ep = _native_pull_deck(tmp_path, law)
    exec_dir = OC_ROOT / "exec"
    env = os.environ.copy()
    env["OPENRADIOSS_PATH"] = str(OC_ROOT)
    env["RAD_CFG_PATH"] = str(OC_ROOT / "hm_cfg_files")
    env["PATH"] = os.pathsep.join([
        str(OC_ROOT / "extlib" / "intelOneAPI_runtime" / "win64"),
        str(OC_ROOT / "extlib" / "hm_reader" / "win64"),
        str(OC_ROOT / "extlib" / "h3d" / "lib" / "win64"),
        str(exec_dir), env.get("PATH", ""),
    ])

    def run_oc(tool: str, *args: str) -> str:
        result = subprocess.run(
            [str(exec_dir / f"{tool}_win64.exe"), *args], cwd=tmp_path, env=env,
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, result.stdout[-1000:] + result.stderr[-500:]
        return result.stdout

    run_oc("starter", "-i", sp.name)
    console = run_oc("engine", "-i", ep.name)
    log = (tmp_path / "pull_0001.out").read_text(errors="replace")
    assert "NORMAL TERMINATION" in log
    run_oc("th_to_csv", "pullT01")
    with (tmp_path / "pullT01.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    fields = ("time", "INTERNAL ENERGY", "KINETIC ENERGY", "HOURGLASS ENERGY",
              "Z-MOMENTUM", "PLASTIC WORK")
    history = np.array([[float(r[k]) for k in fields] for r in rows])
    assert len(history) > 1 and np.isfinite(history).all()
    times, ie, ke, _, momentum, work = history.T
    assert np.all(np.diff(times) > 0) and np.all(ke >= 0)

    model = load_rad(sp, ep)
    if law in ("LAW44", "PLAS_ZERIL", "LAW2", "LAW2_cap"):
        assert model.materials[1].rate_mode == "total"
    model.output.output_dir = str(tmp_path / "mini")
    config = SolverConfig(device="cpu", precision="float64", energy_log_every=1)
    res = Solver(model, config).run()
    assert res.status_code == STATUS_OK and res.reached_t_end
    assert res.vtk_pvd_path is not None
    frames = ET.parse(res.vtk_pvd_path).findall(".//DataSet")
    # Sample the terminal-zero table on its descending branch before erosion.
    sample_us = 8 if law == "LAW36_softening" else 6
    first, last = frames[2], frames[sample_us]
    t0, t1 = (float(f.attrib["timestep"]) for f in (first, last))
    assert times[0] <= t0 < t1 <= times[-1]
    assert 2e-6 <= t0 < 2.05e-6 and sample_us <= t1 * 1e6 < sample_us + .05
    oc_ie = np.interp(t1, times, ie)
    records = res.energy_history.records
    me_ie = np.interp(t1, [r.time for r in records], [r.internal_energy for r in records])

    # No stress field is requested by /ANIM/DT. The only external axial force
    # is the base reaction, so nominal tensile stress averages to -ΔPz/(A0 Δt).
    # Both solvers use staggered velocities. Average over many cycles to limit
    # the effect of the half-step offset and lateral elastic oscillations.
    area = .005 ** 2
    volume = area * .1

    def frame_data(frame: ET.Element) -> tuple[float, ET.ElementTree]:
        data = ET.parse(res.vtk_pvd_path.parent / frame.attrib["file"])
        vel = np.fromstring(data.findtext(".//DataArray[@Name='velocity']"), sep=" ")
        return 7800 * volume * vel[2::3].mean(), data

    p0, _ = frame_data(first)
    p1, sample = frame_data(last)
    me_stress = (p0 - p1) / ((t1 - t0) * area)
    q0, q1 = np.interp([t0, t1], times, momentum)
    oc_stress = (q0 - q1) / ((t1 - t0) * area)
    assert oc_ie > 0 and oc_stress > 0
    print(
        f"[M3 {law} OpenCourant vs miniexp] IE({t1*1e6:.4f} us)={oc_ie:.6f}/{me_ie:.6f} J "
        f"({abs(me_ie/oc_ie-1):.3%}), mean nominal stress ({t0*1e6:.4f} us to sample)="
        f"{oc_stress/1e6:.4f}/{me_stress/1e6:.4f} MPa ({abs(me_stress/oc_stress-1):.3%})"
    )
    assert abs(me_ie / oc_ie - 1) < .02
    assert abs(me_stress / oc_stress - 1) < .02

    deleted = law in ("LAW2", "LAW36_softening")
    anim = max(tmp_path.glob("pullA*"), key=lambda p: int(p.name[5:]))
    vtk = run_oc("anim_to_vtk", anim.name).splitlines()
    oc_active = int(vtk[vtk.index("SCALARS EROSION_STATUS int 1") + 2])
    assert oc_active == res.cell_fields["active"][0] == int(not deleted)
    if law == "LAW2_cap":
        mat = model.materials[1]
        ep_sample = float(sample.findtext(".//DataArray[@Name='eff_plastic_strain']"))
        assert mat.icc == 1 and mat.A + mat.B * ep_sample > mat.sigma_max
        assert float(sample.findtext(".//DataArray[@Name='von_mises']")) > mat.sigma_max
    if law == "LAW36_softening":
        assert .005 < float(sample.findtext(".//DataArray[@Name='eff_plastic_strain']")) < .008
        assert res.cell_fields["eff_plastic_strain"][0] >= .008
        print("[M3 LAW36] Both solvers eroded the terminal-zero curve element")
    if law == "LAW2":
        # For linear hardening, Wp/V0 ≈ A ep + B ep²/2 at small strains.
        # This estimates plastic strain. Damage also depends on the histories
        # of triaxiality and strain rate, so compare failure initiation directly.
        wp_density = np.interp(t1, times, work) / volume
        oc_ep = (np.sqrt((200e6)**2 + 2e9 * wp_density) - 200e6) / 1e9
        me_ep = float(sample.findtext(".//DataArray[@Name='eff_plastic_strain']"))
        assert oc_ep > 0 and abs(me_ep / oc_ep - 1) < .02
        me_damage = float(sample.findtext(".//DataArray[@Name='damage']"))
        assert 0 < me_damage < 1
        assert res.cell_fields["damage"][0] == 1.0
        # engine/source/materials/fail/johnson_cook/fail_johnson.F prints
        # initiation time to stdout. In this one-element mini-explicit run,
        # deleting the sole source of mass zeros KE at the same cycle.
        marker = "DELETE SOLID ELEMENT NUMBER 1"
        assert marker in " ".join(log.split())
        _, found, tail = " ".join(console.split()).partition(marker + " AT TIME :")
        assert found
        oc_time = float(tail.split()[0])
        me_time = next(r.time for r in records if r.kinetic_energy == 0)
        print(f"[M3 JOHNSON] ep (native work estimate/miniexp)={oc_ep:.6f}/{me_ep:.6f}, "
              f"miniexp D={me_damage:.5f}, initiation={oc_time*1e6:.4f}/{me_time*1e6:.4f} us "
              f"({abs(me_time/oc_time-1):.3%}), both deleted")
        assert t1 < min(oc_time, me_time)
        assert abs(me_time / oc_time - 1) < .02
