# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M1 tests: hex8 patch test, objectivity, elastic wave, LAW2, rwall, and Taylor bar."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from miniexp import (
    ElasticMaterial,
    JohnsonCookMaterial,
    Model,
    OutputRequest,
    Part,
    SolidProperty,
    Solver,
    SolverConfig,
)
from examples.taylor_bar.mesh import build_taylor_bar_model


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
    omega = theta / dt
    # Exact chord velocity for finite rigid rotation R(theta) * x0 - x0 = dt * v
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    v_rot = ((R @ nodes.T).T - nodes) / dt

    m = Model("rigid_rot")
    m.add_nodes(nodes)
    m.add_material(ElasticMaterial(1, "cu", rho=8970.0, E=E, nu=nu))
    m.add_property(SolidProperty(1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m.add_part(Part(1, "p", 1, 1))
    m.add_elements("hex8", 1, conn)
    for i in range(8):
        m.add_inivel([i], vx=float(v_rot[i, 0]), vy=float(v_rot[i, 1]), vz=float(v_rot[i, 2]))
    m.output = OutputRequest(t_end=dt, dt_max=dt, cfl=0.5, max_cycles=1)
    sol = Solver(m, SolverConfig(device=device, precision="float64"))
    # Set high rho? Better: ensure 1 single step of size dt by setting rho so dt_e > dt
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


def test_m1_taylor_bar_copper(device: str) -> None:
    """Taylor bar copper rod impact benchmark (Issue #1 §6.1 + OpenCourant Isolid=24/14).

    Observed OpenCourant ground truth on this exact 1296-element quarter-symmetry mesh:
      - Isolid=24 (HEPH 1-pt + physical stiffness HG): dL=13.405 mm, dR=5.483 mm
      - Isolid=14 (HA8 8-pt full integration):         dL=13.498 mm, dR=5.470 mm
    Issue #1 §6.1 Abaqus reference band: dL in [13.10, 13.18] mm, dR in [5.52, 6.06] mm.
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
        f"[M1 Taylor {device}] elems={res.cell_blocks[0][1].shape[0]} cycles={res.cycles} "
        f"L_final={L_final*1000:.3f}mm dL={dL_mm:.3f}mm "
        f"R_final={R_final*1000:.3f}mm dR={dR_mm:.3f}mm "
        f"E_ratio={e_ratio:.5f} HG_frac={hg_frac*100:.3f}% status={res.status_code}"
    )
    assert res.status_code == 0
    assert 0.95 <= e_ratio <= 1.02
    assert hg_frac < 0.05
    # Verified within 2% of native OpenCourant Isolid=24 (dL=13.405mm, dR=5.483mm)
    assert abs(dL_mm - 13.405) / 13.405 < 0.02
    assert abs(dR_mm - 5.483) / 5.483 < 0.02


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
