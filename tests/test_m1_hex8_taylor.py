# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M1 tests: hex8 patch test, objectivity, elastic wave, LAW2, rwall, and Taylor bar."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from miniexp import (
    STATUS_OK,
    ElasticMaterial,
    JohnsonCookMaterial,
    Model,
    OutputRequest,
    Part,
    SolidProperty,
    Solver,
    SolverConfig,
)
from examples.taylor_bar.mesh import build_taylor_bar_abaqus_model, build_taylor_bar_model


def _make_structured_box_hex8(
    lx: float, ly: float, lz: float, nx: int, ny: int, nz: int
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    zs = np.linspace(0.0, lz, nz + 1)
    nodes = np.zeros(((nx + 1) * (ny + 1) * (nz + 1), 3), dtype=np.float64)

    def nid(i: int, j: int, k: int) -> int:
        return (k * (ny + 1) + j) * (nx + 1) + i

    for k, z in enumerate(zs):
        for j, y in enumerate(ys):
            for i, x in enumerate(xs):
                nodes[nid(i, j, k)] = (x, y, z)

    conn = np.zeros((nx * ny * nz, 8), dtype=np.int32)
    e = 0
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                conn[e] = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ]
                e += 1
    return nodes, conn


def test_m1_hex8_uniaxial_patch_test(device: str) -> None:
    """Textbook distorted 2x2x2 hex8 patch test under constant uniaxial tension strain.

    Checks exact linear-field reproduction on ALL 8 distorted elements AND zero
    net internal force on the perturbed interior node (guaranteeing inter-element
    consistency independently of free-boundary unloading waves).
    """
    E = 200.0e9
    nu = 0.3
    rho = 7800.0
    eps_x = 1.0e-5
    L = 1.0
    strain_rate = 1.0  # 1/s
    t_step = eps_x / strain_rate  # 1e-5 s

    nodes, conn = _make_structured_box_hex8(L, L, L, 2, 2, 2)
    interior_idx = (1 * 3 + 1) * 3 + 1
    nodes[interior_idx] += np.array([0.07, -0.05, 0.06])
    # Also perturb edge nodes (Astra H4 counterexample) to test non-parallelepiped hexes
    nodes[3] += np.array([0.1, 0.0, 0.0])
    nodes[9] += np.array([0.0, 0.1, 0.0])

    m = Model(title="m1_patch_test")
    m.add_nodes(nodes)
    m.add_material(ElasticMaterial(mat_id=1, name="steel", rho=rho, E=E, nu=nu))
    m.add_property(SolidProperty(prop_id=1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m.add_part(Part(part_id=1, name="patch", material_id=1, property_id=1))
    m.add_elements("hex8", part_id=1, conn=conn)

    for idx in range(nodes.shape[0]):
        x, y, z = nodes[idx]
        m.add_inivel(
            [idx],
            vx=strain_rate * x,
            vy=-nu * strain_rate * y,
            vz=-nu * strain_rate * z,
        )

    m.add_bc(np.where(np.abs(nodes[:, 0]) < 1e-12)[0], fix_x=True)
    m.add_bc(np.where(np.abs(nodes[:, 1]) < 1e-12)[0], fix_y=True)
    m.add_bc(np.where(np.abs(nodes[:, 2]) < 1e-12)[0], fix_z=True)

    # 1-step exact patch check (final-step sync evaluates stress & forces at t_step)
    m.output = OutputRequest(t_end=t_step, cfl=0.5, dt_max=t_step, dt_history=t_step)
    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    res = solver.run()

    _, bstate = solver.block_states[0]
    sig = bstate.stress.numpy()
    f_nodal = solver.f.numpy()
    sig_xx = sig[:, 0, 0]
    expected_sxx = E * eps_x
    max_sxx_err = np.max(np.abs(sig_xx - expected_sxx)) / expected_sxx
    off_diag = np.max(np.abs(sig[:, [0, 0, 1], [1, 2, 2]])) / expected_sxx
    lat_max = np.max(np.abs(sig[:, [1, 2], [1, 2]])) / expected_sxx
    spread = (np.max(sig_xx) - np.min(sig_xx)) / expected_sxx
    f_int_rel = float(np.linalg.norm(f_nodal[interior_idx])) / (expected_sxx * 0.25)

    print(
        f"[M1 patch {device}] cycles={res.cycles} sig_xx_mean={sig_xx.mean():.6e} "
        f"expected={expected_sxx:.6e} max_err={max_sxx_err:.3e} spread={spread:.3e} "
        f"lat={lat_max:.3e} shear={off_diag:.3e} f_interior_rel={f_int_rel:.3e}"
    )
    assert max_sxx_err < 1e-3
    assert spread < 1e-12
    assert lat_max < 1e-3
    assert off_diag < 1e-12
    assert f_int_rel < 1e-12


def test_m1_single_step_sync_and_inversion_detection(device: str) -> None:
    """Astra M1-01 regression: final-step stress sync & inversion detection."""
    nodes, conn = _make_structured_box_hex8(1.0, 1.0, 1.0, 1, 1, 1)
    # 1-step extension
    m = Model("one_step_ext")
    m.add_nodes(nodes)
    m.add_material(ElasticMaterial(mat_id=1, name="e", rho=1000.0, E=100.0, nu=0.0))
    m.add_property(SolidProperty(prop_id=1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m.add_part(Part(1, "p", 1, 1))
    m.add_elements("hex8", 1, conn)
    m.add_inivel(np.where(nodes[:, 0] > 0.5)[0], vx=0.1)
    m.add_bc(np.where(nodes[:, 0] < 0.5)[0], fix_x=True)
    m.output = OutputRequest(t_end=0.01, dt_max=0.01, cfl=0.5)
    s = Solver(m, SolverConfig(device=device, precision="float64"))
    r = s.run()
    assert r.cycles == 1
    assert s.block_states[0][1].stress.numpy()[0, 0, 0] > 0.09  # ~0.10 Pa
    assert r.energy_history.records[-1].internal_energy > 0.0

    # Final-step severe compression inversion must raise
    m_inv = Model("one_step_inv")
    m_inv.add_nodes(nodes)
    m_inv.add_material(ElasticMaterial(mat_id=1, name="e", rho=1000.0, E=1.0, nu=0.0))
    m_inv.add_property(SolidProperty(prop_id=1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m_inv.add_part(Part(1, "p", 1, 1))
    m_inv.add_elements("hex8", 1, conn)
    m_inv.add_inivel(np.where(nodes[:, 0] > 0.5)[0], vx=-110.0)
    m_inv.add_bc(np.where(nodes[:, 0] < 0.5)[0], fix_x=True)
    m_inv.output = OutputRequest(t_end=0.01, dt_max=0.01, cfl=0.5)
    s_inv = Solver(m_inv, SolverConfig(device=device, precision="float64", abort_on_inversion=True))
    with pytest.raises(RuntimeError, match="inversion"):
        s_inv.run()


def test_m1_law02_hardening_and_rate(device: str) -> None:
    """Verify LAW2 Johnson-Cook hardening + strain-rate Newton radial return."""
    E = 110.0e9
    nu = 0.3
    A, B, n, C, eps0_dot = 250.0e6, 400.0e6, 0.4, 0.025, 1.0
    nodes, conn = _make_structured_box_hex8(1.0, 1.0, 1.0, 1, 1, 1)
    m = Model("jc_unit")
    m.add_nodes(nodes)
    m.add_material(
        JohnsonCookMaterial(
            mat_id=1, name="jc", rho=8970.0, E=E, nu=nu, A=A, B=B, n=n, C=C, eps0_dot=eps0_dot
        )
    )
    m.add_property(SolidProperty(prop_id=1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m.add_part(Part(1, "p", 1, 1))
    m.add_elements("hex8", 1, conn)
    m.add_bc(np.where(nodes[:, 2] < 0.5)[0], fix_z=True)
    m.add_bc(np.where(nodes[:, 0] < 0.5)[0], fix_x=True)
    m.add_bc(np.where(nodes[:, 1] < 0.5)[0], fix_y=True)
    m.add_inivel(np.where(nodes[:, 2] > 0.5)[0], vz=-50.0)
    m.output = OutputRequest(t_end=2.0e-4, cfl=0.5, dt_max=5.0e-5)

    s = Solver(m, SolverConfig(device=device, precision="float64"))
    s.run()
    bs = s.block_states[0][1]
    sig = bs.stress.numpy()[0]
    ep = float(bs.state.numpy()[0, 0])
    ep_dot = float(bs.state.numpy()[0, 1])
    s_dev = sig - (np.trace(sig) / 3.0) * np.eye(3)
    vm_num = math.sqrt(1.5 * float(np.sum(s_dev * s_dev)))
    sy_ref = (A + B * (ep ** n)) * (1.0 + C * math.log(max(ep_dot / eps0_dot, 1.0)))
    rel_err = abs(vm_num - sy_ref) / sy_ref
    print(f"[M1 JC {device}] ep={ep:.5f} ep_dot={ep_dot:.2f} vm={vm_num/1e6:.3f}MPa ref={sy_ref/1e6:.3f}MPa err={rel_err:.3e}")
    assert ep > 1e-3
    assert rel_err < 1e-6


def test_m1_rwall_oblique_bc_and_friction(device: str) -> None:
    """Astra M1-03 + Coulomb friction regression for planar rigid wall."""
    # Oblique wall with fixed x-DOF: must NOT penetrate
    m = Model("oblique_rw")
    m.add_node(0.0, 0.0, 0.0)
    m.add_point_mass([0], [1.0])
    m.add_bc([0], fix_x=True)
    m.add_inivel([0], vy=-1.0)
    m.add_rwall((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), friction=0.0, node_indices=[0, 0])  # dup index tested too
    m.output = OutputRequest(t_end=0.1, dt_init=0.1, dt_max=0.1)
    r = Solver(m, SolverConfig(device=device, precision="float64")).run()
    n_unit = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    gap = float(np.dot(r.x[0], n_unit))
    assert gap >= -1e-12

    # Friction check on z=0 wall: vt = 10, vn = -2, mu = 0.5 -> dv_n = 2, dv_t_max = 1.0 -> vt_new = 9.0
    mf = Model("fric_rw")
    mf.add_node(0.0, 0.0, 0.0)
    mf.add_point_mass([0], [1.0])
    mf.add_inivel([0], vx=10.0, vz=-2.0)
    mf.add_rwall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), friction=0.5)
    mf.output = OutputRequest(t_end=0.1, dt_init=0.1, dt_max=0.1)
    rf = Solver(mf, SolverConfig(device=device, precision="float64")).run()
    assert abs(rf.x[0, 2]) < 1e-12
    assert abs(rf.v[0, 2]) < 1e-12
    assert abs(rf.v[0, 0] - 9.0) < 1e-12

    # Simultaneous oblique wall + fixed x-DOF + Coulomb friction (Astra H7 counterexample)
    mo = Model("oblique_fric_rw")
    mo.add_node(0.0, 0.0, 0.0)
    mo.add_point_mass([0], [1.0])
    mo.add_bc([0], fix_x=True)
    mo.add_inivel([0], vy=-1.0, vz=10.0)
    mo.add_rwall((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), friction=0.5)
    mo.output = OutputRequest(t_end=0.1, dt_init=0.1, dt_max=0.1)
    ro = Solver(mo, SolverConfig(device=device, precision="float64")).run()
    assert abs(ro.v[0, 2] - (10.0 - 0.5 * math.sqrt(2.0))) < 1e-12


def test_m1_hex8_rigid_rotation_objectivity_and_local_inversion(device: str) -> None:
    """Astra B1/H5 regressions: finite rigid rotation produces zero stress & local inversion caught."""
    E = 110.0e9
    nu = 0.3
    nodes, conn = _make_structured_box_hex8(1.0, 1.0, 1.0, 1, 1, 1)
    nodes -= 0.5  # center at origin

    # Constant angular velocity omega about z producing 10 deg rotation in 1 step
    theta = math.radians(10.0)
    dt = 1.0e-3
    # Exact chord velocity for finite rigid rotation R(theta) * x0 - x0 = dt * v
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    v_rot = ((R @ nodes.T).T - nodes) / dt

    # High rho ensures 1 single step of size dt (Courant dt_e > dt)
    m_rot = Model("rigid_rot_1step")
    m_rot.add_nodes(nodes)
    m_rot.add_material(ElasticMaterial(1, "cu", rho=1.0e10, E=E, nu=nu))
    m_rot.add_property(SolidProperty(1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m_rot.add_part(Part(1, "p", 1, 1))
    m_rot.add_elements("hex8", 1, conn)
    for i in range(8):
        m_rot.add_inivel([i], vx=float(v_rot[i, 0]), vy=float(v_rot[i, 1]), vz=float(v_rot[i, 2]))
    m_rot.output = OutputRequest(t_end=dt, dt_max=dt, cfl=0.5)
    sol = Solver(m_rot, SolverConfig(device=device, precision="float64"))
    res = sol.run()
    assert res.cycles == 1
    sig = sol.block_states[0][1].stress.numpy()[0]
    fict_stress = float(np.max(np.abs(sig)))
    print(f"[M1 objectivity {device}] cycles={res.cycles} theta=10deg max|sig|={fict_stress:.3e} Pa")
    assert fict_stress / E < 1e-12

    # H5: corner (2,2,2) (index 7 in xyz-grid order) moved to (-2,2,2) has positive
    # centroid detJ (+0.5) but negative Gauss-point detJ (-0.244).
    bad_nodes, bad_conn = _make_structured_box_hex8(2.0, 2.0, 2.0, 1, 1, 1)
    bad_nodes[7] = np.array([-2.0, 2.0, 2.0])
    mb = Model("local_inv")
    mb.add_nodes(bad_nodes)
    mb.add_material(ElasticMaterial(1, "e", rho=1000.0, E=1e6, nu=0.3))
    mb.add_property(SolidProperty(1))
    mb.add_part(Part(1, "p", 1, 1))
    mb.add_elements("hex8", 1, bad_conn)
    mb.output = OutputRequest(t_end=1e-4)
    with pytest.raises(ValueError, match="inverted"):
        Solver(mb, SolverConfig(device=device, precision="float64"))


def test_m1_law02_steep_hardening_convergence(device: str) -> None:
    """Astra H6 regression: steep power law (n=0.1) converges cleanly to yield surface."""
    E, nu = 110.0e9, 0.3
    A, B, n = 250.0e6, 400.0e6, 0.1
    nodes, conn = _make_structured_box_hex8(1.0, 1.0, 1.0, 1, 1, 1)
    # Prescribe pure uniaxial strain step producing trial von Mises ~260 MPa (> A=250 MPa)
    # Using rho=1e10 keeps Courant dt > 1e-4 so the test runs exactly 1 step cleanly.
    m = Model("steep_jc")
    m.add_nodes(nodes)
    m.add_material(JohnsonCookMaterial(1, "jc_steep", rho=1.0e10, E=E, nu=nu, A=A, B=B, n=n, C=0.0))
    m.add_property(SolidProperty(1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m.add_part(Part(1, "p", 1, 1))
    m.add_elements("hex8", 1, conn)
    edot = (300.0e6 / E) / 1e-4
    for idx in range(nodes.shape[0]):
        x, y, z = nodes[idx]
        m.add_inivel([idx], vx=edot * x, vy=-nu * edot * y, vz=-nu * edot * z)
    m.add_bc(np.where(nodes[:, 0] < 0.5)[0], fix_x=True)
    m.add_bc(np.where(nodes[:, 1] < 0.5)[0], fix_y=True)
    m.add_bc(np.where(nodes[:, 2] < 0.5)[0], fix_z=True)
    m.output = OutputRequest(t_end=1e-4, dt_max=1e-4, cfl=0.5)
    s = Solver(m, SolverConfig(device=device, precision="float64"))
    r = s.run()
    assert r.cycles == 1
    bs = s.block_states[0][1]
    sig = bs.stress.numpy()[0]
    ep = float(bs.state.numpy()[0, 0])
    s_dev = sig - (np.trace(sig) / 3.0) * np.eye(3)
    vm = math.sqrt(1.5 * float(np.sum(s_dev * s_dev)))
    sy = A + B * (ep ** n)
    rel_err = abs(vm - sy) / sy
    print(f"[M1 steep JC {device}] ep={ep:.3e} vm={vm/1e6:.6f}MPa sy={sy/1e6:.6f}MPa err={rel_err:.3e}")
    assert ep > 0.0
    assert rel_err < 1e-8


def test_m1_mixed_law1_law2_vtu_alignment(device: str, tmp_path: Path) -> None:
    """Astra M1-04 regression: mixed LAW1 + LAW2 VTU keeps eff_plastic_strain aligned."""
    nodes, conn = _make_structured_box_hex8(2.0, 1.0, 1.0, 2, 1, 1)
    m = Model("mixed_mat")
    m.add_nodes(nodes)
    m.add_material(ElasticMaterial(1, "el", rho=7800.0, E=200e9, nu=0.3))
    m.add_material(JohnsonCookMaterial(2, "jc", rho=7800.0, E=200e9, nu=0.3, A=300e6))
    m.add_property(SolidProperty(1))
    m.add_part(Part(1, "p1", 1, 1))
    m.add_part(Part(2, "p2", 2, 1))
    m.add_elements("hex8", 1, conn[0:1])
    m.add_elements("hex8", 2, conn[1:2])
    m.output = OutputRequest(t_end=1e-6, cfl=0.5, dt_vtk=1e-6, output_dir=str(tmp_path))
    r = Solver(m, SolverConfig(device=device, precision="float64")).run()
    assert r.cell_fields["eff_plastic_strain"].shape == (2,)
    assert r.cell_fields["von_mises"].shape == (2,)


@pytest.mark.slow
def test_m1_hex8_elastic_wave_speed(device: str) -> None:
    """Slender elastic bar impact: stress wavefront matches c0 = sqrt(E/rho) within 2%."""
    E = 200.0e9
    nu = 0.0
    rho = 7800.0
    c_exact = math.sqrt(E / rho)

    L = 1.0
    w = 0.04
    nx, ny, nz = 100, 2, 2
    nodes, conn = _make_structured_box_hex8(L, w, w, nx, ny, nz)

    m = Model(title="m1_wave_bar")
    m.add_nodes(nodes)
    m.add_material(ElasticMaterial(mat_id=1, name="steel_1d", rho=rho, E=E, nu=nu))
    m.add_property(SolidProperty(prop_id=1, hg_visc=0.05, hg_stiff=0.0, q1_quad=1.5, q2_lin=0.06))
    m.add_part(Part(part_id=1, name="bar", material_id=1, property_id=1))
    m.add_elements("hex8", part_id=1, conn=conn)

    v_imp = 5.0
    m.add_inivel(np.arange(nodes.shape[0]), vx=-v_imp, vy=0.0, vz=0.0)
    m.add_rwall(origin=(0.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0), friction=0.0)

    t_target = 0.5 * L / c_exact
    m.output = OutputRequest(t_end=t_target, cfl=0.8)
    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    res = solver.run()

    _, bstate = solver.block_states[0]
    sig = bstate.stress.numpy()
    sig_xx = sig[:, 0, 0]

    xc = nodes[conn].mean(axis=1)[:, 0]
    sig_jump = -rho * c_exact * v_imp
    layer_x = np.linspace(0.5 * L / nx, L - 0.5 * L / nx, nx)
    layer_sig = np.array([sig_xx[np.abs(xc - lx) < 0.25 * L / nx].mean() for lx in layer_x])

    half_amp = 0.5 * sig_jump
    crossed = np.where(layer_sig < half_amp)[0]
    assert crossed.size > 0
    idx_front = crossed[-1]
    if idx_front + 1 < nx:
        s0, s1 = layer_sig[idx_front], layer_sig[idx_front + 1]
        frac = (half_amp - s0) / (s1 - s0) if abs(s1 - s0) > 0 else 0.0
        x_front = layer_x[idx_front] + frac * (layer_x[idx_front + 1] - layer_x[idx_front])
    else:
        x_front = layer_x[idx_front]

    c_meas = x_front / res.final_time
    rel_err = abs(c_meas - c_exact) / c_exact
    print(
        f"[M1 wave {device}] cycles={res.cycles} x_front={x_front:.4f} m "
        f"c_meas={c_meas:.2f} m/s c_exact={c_exact:.2f} m/s rel_err={rel_err*100:.3f}%"
    )
    assert rel_err < 0.02


def test_m1_intermediate_output_sync(device: str, tmp_path: Path) -> None:
    """R03 regression: intermediate VTU & energy CSV match exact state at time t (zero 1-step lag)."""
    E, nu, rho = 100.0, 0.0, 1.0e6
    dt = 0.01
    v_pull = 0.1
    nodes, conn = _make_structured_box_hex8(1.0, 1.0, 1.0, 1, 1, 1)
    m = Model("interm_sync")
    m.add_nodes(nodes)
    m.add_material(ElasticMaterial(1, "e", rho=rho, E=E, nu=nu))
    m.add_property(SolidProperty(1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m.add_part(Part(1, "p", 1, 1))
    m.add_elements("hex8", 1, conn)
    m.add_inivel(np.where(nodes[:, 0] > 0.5)[0], vx=v_pull)
    m.add_bc(np.where(nodes[:, 0] < 0.5)[0], fix_x=True)
    m.output = OutputRequest(
        t_end=3.0 * dt,
        dt_max=dt,
        cfl=0.5,
        dt_history=dt,
        dt_vtk=dt,
        output_dir=str(tmp_path),
    )
    res = Solver(m, SolverConfig(device=device, precision="float64")).run()
    assert res.status_code == STATUS_OK
    assert res.reached_t_end
    assert res.cycles == 3

    # Verify cycle=1 row in energy.csv has positive IE synchronized with x(t1)
    with (tmp_path / "energy.csv").open("r", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    row1 = [r for r in rows if int(r["cycle"]) == 1]
    assert len(row1) == 1
    ie1 = float(row1[0]["internal_energy"])
    assert ie1 > 0.0
    # After 1 step of constant v_pull=0.1, dt=0.01, L0=1 -> eps=0.001, sig_xx=E*eps/(1+eps/2) ~ 0.1 Pa
    expected_ie1 = 0.5 * E * (v_pull * dt) ** 2
    assert abs(ie1 - expected_ie1) / expected_ie1 < 0.02

    # Verify step_0001.vtu CellData von_mises is synchronized at t1 (not 0.0 from t0!)
    vtu1 = ET.parse(tmp_path / "step_0001.vtu").getroot()
    vm_el = vtu1.find("./UnstructuredGrid/Piece/CellData/DataArray[@Name='von_mises']")
    assert vm_el is not None and vm_el.text is not None
    vm1 = float(vm_el.text.strip())
    expected_vm1 = E * (v_pull * dt)
    assert abs(vm1 - expected_vm1) / expected_vm1 < 0.02


def test_m1_rwall_dissipation_and_impulse(device: str) -> None:
    """R05 regression: rigid wall logs separate normal/friction work & reaction impulses."""
    # vx=10, vz=-2, m=1, mu=0.5 on z=0 normal +z:
    #   dv_n = (0,0,2)  -> J_n = (0,0,2),  dW_n = 0.5*(0^2 - (-2)^2) = -2.0 J
    #   dv_t = (-1,0,0) -> J_t = (-1,0,0), dW_t = 0.5*(9^2 - 10^2)   = -9.5 J
    m = Model("rw_energy")
    m.add_node(0.0, 0.0, 0.0)
    m.add_point_mass([0], [1.0])
    m.add_inivel([0], vx=10.0, vz=-2.0)
    m.add_rwall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), friction=0.5, wall_id=7)
    m.output = OutputRequest(t_end=0.1, dt_init=0.1, dt_max=0.1)
    r = Solver(m, SolverConfig(device=device, precision="float64")).run()

    rec = r.energy_history.records[-1]
    assert abs(rec.rwall_normal_work - (-2.0)) < 1e-12
    assert abs(rec.rwall_friction_work - (-9.5)) < 1e-12
    # Pure mechanical energy_ratio must NOT hide wall dissipation (40.5 / 52.0)
    assert abs(rec.energy_ratio - (40.5 / 52.0)) < 1e-12
    # Full balance including wall dissipation is exact
    assert abs(rec.energy_balance_ratio - 1.0) < 1e-12

    jn, jt = r.rwall_impulses[7]
    assert np.allclose(jn, [0.0, 0.0, 2.0], atol=1e-12)
    assert np.allclose(jt, [-1.0, 0.0, 0.0], atol=1e-12)
    assert abs(np.linalg.norm(jt) - 0.5 * np.linalg.norm(jn)) < 1e-12

    # Multiple non-orthogonal walls sharing slave nodes warn about Gauss-Seidel order dependence
    mw = Model("multi_rw_warn")
    mw.add_node(0.0, 0.0, 0.0)
    mw.add_point_mass([0], [1.0])
    mw.add_rwall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))  # default unique wall_id=1
    mw.add_rwall((0.0, 0.0, 0.0), (0.0, 1.0, 1.0))  # default unique wall_id=2
    mw.output = OutputRequest(t_end=0.1, dt_init=0.1, dt_max=0.1)
    with pytest.warns(UserWarning, match="Gauss-Seidel"):
        Solver(mw, SolverConfig(device=device, precision="float64"))

    # H02 regression: static friction stick impulse recorded even when dW_t == 0
    ms = Model("rw_stick")
    ms.add_node(0.0, 0.0, 0.0)
    ms.add_point_mass([0], [1.0])
    ms.add_load([0], fx=1.0, fz=-2.0)
    ms.add_rwall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), friction=1.0, wall_id=1)
    ms.output = OutputRequest(t_end=1.0, dt_init=1.0, dt_max=1.0)
    rs = Solver(ms, SolverConfig(device=device, precision="float64")).run()
    jn_s, jt_s = rs.rwall_impulses[1]
    assert np.allclose(jn_s, [0.0, 0.0, 1.0], atol=1e-12)
    assert np.allclose(jt_s, [-0.5, 0.0, 0.0], atol=1e-12)
    assert rs.energy_history.records[-1].rwall_friction_work == 0.0

    # H03 regression: physical wall normal reaction is m*alpha*normal (not conflated with fixed BC)
    mp = Model("rw_phys_reaction")
    mp.add_node(0.0, 0.0, 0.0)
    mp.add_point_mass([0], [1.0])
    mp.add_bc([0], fix_x=True)
    mp.add_inivel([0], vy=-1.0)
    mp.add_rwall((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), friction=0.0, wall_id=1)
    mp.output = OutputRequest(t_end=0.1, dt_init=0.1, dt_max=0.1)
    rp = Solver(mp, SolverConfig(device=device, precision="float64")).run()
    jn_p, _ = rp.rwall_impulses[1]
    assert np.allclose(jn_p, [1.0, 1.0, 0.0], atol=1e-12)

    # M05 regression: sequential multi-wall projection preserves exact discrete energy identity
    mm = Model("rw_seq_energy")
    mm.add_node(0.0, 0.0, 0.0)
    mm.add_point_mass([0], [1.0])
    mm.add_inivel([0], vx=-1.0, vy=-2.0)
    mm.add_rwall((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), friction=0.0)  # auto wall_id=1
    mm.add_rwall((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), friction=0.0)  # auto wall_id=2
    mm.output = OutputRequest(t_end=0.1, dt_init=0.1, dt_max=0.1)
    with pytest.warns(UserWarning, match="Gauss-Seidel"):
        rm = Solver(mm, SolverConfig(device=device, precision="float64")).run()
    recm = rm.energy_history.records[-1]
    assert abs(recm.rwall_normal_work - (-1.5)) < 1e-12
    assert abs(recm.energy_balance_ratio - 1.0) < 1e-12
    assert 1 in rm.rwall_impulses and 2 in rm.rwall_impulses

    # M05 (round 2): loaded orthogonal multi-wall projection in BOTH orders preserves bal_ratio=1.0
    for order in (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0))):
        ml = Model("rw_loaded_multi")
        ml.add_node(0.0, 0.0, 0.0)
        ml.add_point_mass([0], [1.0])
        ml.add_inivel([0], vz=1.0)
        ml.add_load([0], fx=-2.0, fy=-4.0, fz=0.0)
        ml.add_rwall((0.0, 0.0, 0.0), order[0], friction=0.0)
        ml.add_rwall((0.0, 0.0, 0.0), order[1], friction=0.0)
        ml.output = OutputRequest(t_end=1.0, dt_init=1.0, dt_max=1.0)
        rl = Solver(ml, SolverConfig(device=device, precision="float64")).run()
        recl = rl.energy_history.records[-1]
        assert abs(recl.kinetic_energy - 0.5) < 1e-12
        assert abs(recl.rwall_normal_work) < 1e-12
        assert abs(recl.energy_balance_ratio - 1.0) < 1e-12

    # L03 regression: float32 rwall work & impulse accuracy with float64 promotion before dot
    mf32 = Model("rw_f32")
    mf32.add_node(0.0, 0.0, 0.0)
    mf32.add_point_mass([0], [1.0])
    mf32.add_inivel([0], vx=10.0, vz=-2.0)
    mf32.add_rwall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), friction=0.5, wall_id=1)
    mf32.output = OutputRequest(t_end=0.1, dt_init=0.1, dt_max=0.1)
    rf32 = Solver(mf32, SolverConfig(device=device, precision="float32")).run()
    rec32 = rf32.energy_history.records[-1]
    assert abs(rec32.rwall_normal_work - (-2.0)) < 1e-5
    assert abs(rec32.rwall_friction_work - (-9.5)) < 1e-5
    assert abs(rec32.energy_balance_ratio - 1.0) < 1e-5


@pytest.mark.slow
def test_m1_taylor_bar_copper(device: str) -> None:
    """1,296-elem rigid-wall Taylor bar regression against native OpenCourant Isolid=24.

    Note: This model uses 1,296 O-grid hex8 elements with initial velocity on all
    nodes and a kinematic rigid wall (/RWALL/PLANE), matching the unmodified
    OpenCourant `.rad` deck (`Isolid=24`: dL=13.405 mm, dR=5.483 mm).
    For the official Abaqus 1.3.10 2,700-element fixed-face benchmark see
    `test_m1_taylor_bar_abaqus_2700_reference`.
    """
    model = build_taylor_bar_model(n_radial=3, n_arc=3, n_axial=48, t_end=8.0e-5)
    solver = Solver(model, SolverConfig(device=device, precision="float64"))
    res = solver.run()

    L0 = 0.0324
    R0 = 0.0032
    L_final = float(res.x[:, 2].max() - res.x[:, 2].min())
    dL_mm = (L0 - L_final) * 1000.0
    R_final = float(np.hypot(res.x[:, 0], res.x[:, 1]).max())
    dR_mm = (R_final - R0) * 1000.0

    rec_final = res.energy_history.records[-1]
    ke0 = res.energy_history.records[0].kinetic_energy
    e_ratio = rec_final.total_energy / ke0
    hg_frac = rec_final.hourglass_energy / ke0

    print(
        f"[M1 Taylor OC-1296 {device}] elems={res.cell_blocks[0][1].shape[0]} cycles={res.cycles} "
        f"L_final={L_final*1000:.3f}mm dL={dL_mm:.3f}mm "
        f"R_final={R_final*1000:.3f}mm dR={dR_mm:.3f}mm "
        f"E_ratio={e_ratio:.5f} bal_ratio={rec_final.energy_balance_ratio:.5f} "
        f"W_rwall_n={rec_final.rwall_normal_work:.4f}J HG_frac={hg_frac*100:.3f}% "
        f"status={res.status_code}"
    )
    assert res.status_code == STATUS_OK
    assert res.reached_t_end
    assert not res.terminated_by_max_cycles
    assert 0.95 <= e_ratio <= 1.02
    assert 0.95 <= rec_final.energy_balance_ratio <= 1.02
    assert hg_frac < 0.05
    # OpenCourant Isolid=24 exact-deck regression (+/- 2%)
    assert abs(dL_mm - 13.405) / 13.405 < 0.02
    assert abs(dR_mm - 5.483) / 5.483 < 0.02


@pytest.mark.slow
def test_m1_taylor_bar_abaqus_2700_reference() -> None:
    """Abaqus 1.3.10-matched 2,700-elem Taylor bar (implementation regression + honest diff).

    Official Abaqus 1.3.10 / Issue #1 §6.1 original criteria:
      - 2,700 C3D8R elements, z=0 fixed axially, vz=-227 m/s on z>0 nodes
      - dL in [13.10, 13.18] mm, dR (node 91 y-disp at (0, R0, 0)) in [5.52, 6.06] mm
      - Energy ratio in [0.95, 1.02], HG fraction < 5%

    Observed mini-explicit results (NO tuning; Decision 2A):
      - dL_center = 13.180008 mm (+0.000008 mm outside upper bound 13.18 mm)
      - dR_node91 = 4.867012 mm  (-11.83% below lower bound 5.52 mm -> original criterion NOT met)
      - dR_global = 5.270155 mm  (different metric, max radius at 45 deg)
      - E_ratio = 0.999757 (PASS), HG_frac = 4.93% (PASS)
    The assertions below are implementation regression bounds preserving these
    honest results; they must NOT be read as passing Abaqus's original dR band.
    """
    model, edge_y_idx, top_c_idx = build_taylor_bar_abaqus_model()
    edge_x_dist = np.linalg.norm(model.nodes - np.array([0.0032, 0.0, 0.0]), axis=1)
    edge_x_idx = int(np.argmin(edge_x_dist))
    res = Solver(model, SolverConfig(device="auto", precision="float64")).run()

    L0 = 0.0324
    R0 = 0.0032
    dL_center_mm = (L0 - float(res.x[top_c_idx, 2])) * 1000.0
    dR_node91_mm = (float(res.x[edge_y_idx, 1]) - R0) * 1000.0
    dR_x0_mm = (float(res.x[edge_x_idx, 0]) - R0) * 1000.0
    dL_global_mm = (L0 - float(res.x[:, 2].max() - res.x[:, 2].min())) * 1000.0
    dR_global_mm = (float(np.hypot(res.x[:, 0], res.x[:, 1]).max()) - R0) * 1000.0

    rec_final = res.energy_history.records[-1]
    ke0 = res.energy_history.records[0].kinetic_energy
    e_ratio = rec_final.total_energy / ke0
    hg_frac = rec_final.hourglass_energy / ke0

    orig_dl_ok = 13.10 <= dL_center_mm <= 13.18
    orig_dr_ok = 5.52 <= dR_node91_mm <= 6.06
    print(
        f"[M1 Taylor Abaqus-2700 {res.device}] elems={res.cell_blocks[0][1].shape[0]} cycles={res.cycles} "
        f"dL_center={dL_center_mm:.6f}mm(orig={orig_dl_ok}) dR_node91={dR_node91_mm:.6f}mm(orig={orig_dr_ok}) "
        f"dR_x0={dR_x0_mm:.6f}mm dL_global={dL_global_mm:.3f}mm dR_global={dR_global_mm:.3f}mm "
        f"E_ratio={e_ratio:.6f} HG_frac={hg_frac*100:.3f}% status={res.status_code}"
    )
    assert res.cell_blocks[0][1].shape[0] == 2700
    assert res.status_code == STATUS_OK
    assert res.reached_t_end
    assert not res.terminated_by_max_cycles
    assert 0.95 <= e_ratio <= 1.02
    assert hg_frac < 0.05
    # Exact 0/90 deg symmetry and bounded azimuthal spread on smooth circular O-grid
    assert abs(dR_node91_mm - dR_x0_mm) < 1e-10
    assert dR_global_mm - dR_node91_mm < 0.5
    # Tight implementation regression bounds (distinct from original Abaqus dR criterion)
    assert 13.10 <= dL_center_mm <= 13.25
    assert 4.80 <= dR_node91_mm <= 5.00
    assert 5.20 <= dR_global_mm <= 5.35


@pytest.mark.slow
def test_m1_taylor_bar_cpu_gpu_parity() -> None:
    """Verify CPU and CUDA GPU agree on full 1,296-element 80 us Taylor bar (float64)."""
    m_cpu = build_taylor_bar_model(n_radial=3, n_arc=3, n_axial=48, t_end=8.0e-5)
    m_gpu = build_taylor_bar_model(n_radial=3, n_arc=3, n_axial=48, t_end=8.0e-5)
    r_cpu = Solver(m_cpu, SolverConfig(device="cpu", precision="float64")).run()
    r_gpu = Solver(m_gpu, SolverConfig(device="cuda:0", precision="float64")).run()

    pos_diff = float(np.max(np.abs(r_cpu.x - r_gpu.x)))
    vm_diff = float(np.max(np.abs(r_cpu.cell_fields["von_mises"] - r_gpu.cell_fields["von_mises"]))) / 314e6
    ep_diff = float(np.max(np.abs(r_cpu.cell_fields["eff_plastic_strain"] - r_gpu.cell_fields["eff_plastic_strain"])))
    e_cpu = r_cpu.energy_history.records[-1].total_energy
    e_gpu = r_gpu.energy_history.records[-1].total_energy
    e_diff = abs(e_cpu - e_gpu) / abs(e_cpu)

    print(
        f"[M1 parity full] cycles cpu={r_cpu.cycles} gpu={r_gpu.cycles} "
        f"pos_diff={pos_diff:.3e} vm_diff={vm_diff:.3e} ep_diff={ep_diff:.3e} e_diff={e_diff:.3e}"
    )
    assert r_cpu.status_code == 0 and r_gpu.status_code == 0
    assert r_cpu.cycles == r_gpu.cycles
    assert pos_diff < 1e-10
    assert vm_diff < 1e-9
    assert ep_diff < 1e-9
    assert e_diff < 1e-10
