# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M6 tests: 4-node Belytschko-Tsay shell4, 6-DOF solver, .rad I/O, and OpenCourant cross-check."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path
import subprocess
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
import pytest

from miniexp import (
    STATUS_MAX_CYCLES,
    STATUS_OK,
    ElasticMaterial,
    EnergyHistory,
    HyperelasticMaterial,
    JohnsonCookMaterial,
    Model,
    OutputRequest,
    Part,
    PlasticStrainFailure,
    ShellProperty,
    SolidProperty,
    Solver,
    SolverConfig,
)
from miniexp.io.rad import load_rad
from miniexp.io.units import resolve_unit_scale

OC_ROOT = Path(r"C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant")


def _build_plate_mesh(
    L: float, W: float, nx: int, ny: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (coords, conn, clamped_nodes, tip_nodes) for a flat plate in the z=0 plane."""
    xs = np.linspace(0.0, L, nx + 1)
    ys = np.linspace(0.0, W, ny + 1)
    coords = np.array([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    conn = []
    for j in range(ny):
        for i in range(nx):
            n0 = j * (nx + 1) + i
            n1 = n0 + 1
            n2 = n1 + (nx + 1)
            n3 = n0 + (nx + 1)
            conn.append([n0, n1, n2, n3])
    conn_arr = np.asarray(conn, dtype=np.int32)
    clamped = np.array([j * (nx + 1) for j in range(ny + 1)], dtype=np.int32)
    tip = np.array([j * (nx + 1) + nx for j in range(ny + 1)], dtype=np.int32)
    return coords, conn_arr, clamped, tip


class _TipSink:
    """In-memory OutputSink recording mean tip z-displacement history."""

    def __init__(self, tip_nodes: np.ndarray) -> None:
        self.tip_nodes = tip_nodes
        self.times: List[float] = []
        self.tip_z: List[float] = []

    def write_frame(
        self,
        step_index: int,
        time: float,
        points: np.ndarray,
        cell_blocks: Sequence[tuple[str, np.ndarray]] = (),
        point_data: Optional[Dict[str, np.ndarray]] = None,
        cell_data: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.times.append(float(time))
        self.tip_z.append(float(np.mean(points[self.tip_nodes, 2])))

    def finalize(self, history: EnergyHistory):
        return None, None


@pytest.mark.slow
@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_m6_cantilever_deflection_and_frequency(device: str, prec: str) -> None:
    """Dynamic step-loaded cantilever plate matches Euler-Bernoulli static deflection and f1 (< 5%)."""
    L, W, t = 0.20, 0.04, 0.01
    nx, ny = 10, 2
    E, nu, rho = 70.0e9, 0.0, 2700.0
    I_zz = W * t**3 / 12.0
    F_tot = 10.0

    # Analytical Euler-Bernoulli values (nu=0 matches 1D beam exactly)
    w_static = F_tot * L**3 / (3.0 * E * I_zz)
    beta1 = 1.875104068711961
    f1_theory = (beta1**2 / (2.0 * math.pi * L**2)) * math.sqrt(E * I_zz / (rho * W * t))
    T1_theory = 1.0 / f1_theory

    coords, conn, clamped, tip = _build_plate_mesh(L, W, nx, ny)
    m = Model("cantilever_shell4")
    m.add_nodes(coords)
    m.add_material(ElasticMaterial(mat_id=1, name="al", rho=rho, E=E, nu=nu))
    m.add_property(ShellProperty(prop_id=1, name="sh", thickness=t, n_ipts=5, ishell=1))
    m.add_part(Part(part_id=1, name="plate", material_id=1, property_id=1))
    m.add_elements("shell4", part_id=1, conn=conn)
    m.add_bc(clamped, fix_x=True, fix_y=True, fix_z=True, fix_rx=True, fix_ry=True, fix_rz=True)

    # Consistent nodal load weights [0.25, 0.5, 0.25] along tip edge
    weights = np.full(tip.size, 1.0 / max(1, tip.size - 1))
    weights[0] *= 0.5
    weights[-1] *= 0.5
    for nid, wt in zip(tip, weights):
        m.add_load([int(nid)], fz=float(F_tot * wt))

    t_end = 1.15 * T1_theory
    m.output = OutputRequest(t_end=t_end, cfl=0.8, dt_vtk=T1_theory / 80.0)
    sink = _TipSink(tip)
    res = Solver(m, SolverConfig(device=device, precision=prec)).run(output_sink=sink)
    assert res.status_code == STATUS_OK and res.reached_t_end

    ts = np.asarray(sink.times)
    zs = np.asarray(sink.tip_z)
    # Peak occurs at t = T1/2 with value ~= 2 * w_static (undamped step load)
    idx_peak = int(np.argmax(zs))
    t_peak = ts[idx_peak]
    w_peak = zs[idx_peak]
    f1_meas = 1.0 / (2.0 * t_peak)
    # Time average over [0, T1] isolates static deflection
    T1_meas = 2.0 * t_peak
    mask = ts <= T1_meas
    w_mean = float(np.trapezoid(zs[mask], ts[mask]) / ts[mask][-1])

    def_err = abs(w_mean - w_static) / w_static
    peak_err = abs(0.5 * w_peak - w_static) / w_static
    freq_err = abs(f1_meas - f1_theory) / f1_theory
    print(
        f"[M6 cantilever {device}/{prec}] cyc={res.cycles} "
        f"w_static={w_static:.4e} w_mean={w_mean:.4e} ({def_err*100:.2f}%) "
        f"w_peak/2={0.5*w_peak:.4e} ({peak_err*100:.2f}%) "
        f"f1={f1_meas:.2f}Hz vs {f1_theory:.2f}Hz ({freq_err*100:.2f}%)"
    )
    assert def_err < 0.05
    assert peak_err < 0.05
    assert freq_err < 0.05


def test_m6_membrane_patch_test_plane_stress(device: str) -> None:
    """Skewed 4-element patch test under uniaxial tension & pure shear enforces sigma_zz=0."""
    E, nu, rho = 200.0e9, 0.3, 7800.0
    G = E / (2.0 * (1.0 + nu))
    eps_rate = 10.0  # 1/s

    coords = np.array([
        [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0],
        [0.0, 0.5, 0.0], [0.53, 0.48, 0.0], [1.0, 0.5, 0.0],
        [0.0, 1.0, 0.0], [0.5, 1.0, 0.0], [1.0, 1.0, 0.0],
    ], dtype=np.float64)
    conn = np.array([
        [0, 1, 4, 3], [1, 2, 5, 4],
        [3, 4, 7, 6], [4, 5, 8, 7],
    ], dtype=np.int32)

    for mode in ("uniaxial", "shear"):
        m = Model(f"patch_{mode}")
        m.add_nodes(coords)
        m.add_material(ElasticMaterial(mat_id=1, name="st", rho=rho, E=E, nu=nu))
        m.add_property(ShellProperty(prop_id=1, name="sh", thickness=0.01, n_ipts=3, ishell=1))
        m.add_part(Part(part_id=1, name="p", material_id=1, property_id=1))
        m.add_elements("shell4", part_id=1, conn=conn)
        for i, (x, y, _z) in enumerate(coords):
            if mode == "uniaxial":
                m.add_inivel([i], vx=eps_rate * x, vy=-nu * eps_rate * y, vz=0.0)
            else:
                m.add_inivel([i], vx=eps_rate * y, vy=eps_rate * x, vz=0.0)
        # Shift x by +0.5*dt*v so kernel's midpoint x_mid = x - 0.5*dt*v lands EXACTLY on x_0.
        m.output = OutputRequest(t_end=1.0e-3, cfl=0.5)
        solver = Solver(m, SolverConfig(device=device, precision="float64"))
        dt = 1.0e-6
        import warp as wp
        x_shift = np.ascontiguousarray(coords + 0.5 * dt * np.asarray(solver.v.numpy(), dtype=np.float64))
        solver.x = wp.array(x_shift, dtype=solver.prec.wp_vec3, device=device)
        solver._launch_internal_forces(dt_old=dt, cfl=0.5)
        f_int = np.asarray(solver.f.numpy(), dtype=np.float64)
        bs = solver.block_states[0][1]
        sig = np.asarray(bs.stress.numpy(), dtype=np.float64).reshape(4, 3, 3, 3)
        # Stress tensor is stored in each element's convected local (e1, e2, e3) frame;
        # check frame-invariant stress quantities (tr, VM, det_2d, sig_zz) and global equilibrium.
        if mode == "uniaxial":
            sig_exp = E * eps_rate * dt
            tr_sig = np.trace(sig, axis1=2, axis2=3)
            s_dev = sig - (tr_sig / 3.0)[:, :, None, None] * np.eye(3)
            vm_sig = np.sqrt(1.5 * np.sum(s_dev * s_dev, axis=(2, 3)))
            det_2d = sig[:, :, 0, 0] * sig[:, :, 1, 1] - sig[:, :, 0, 1] * sig[:, :, 1, 0]
            rel_tr = float(np.max(np.abs(tr_sig - sig_exp))) / abs(sig_exp)
            rel_vm = float(np.max(np.abs(vm_sig - abs(sig_exp)))) / abs(sig_exp)
            rel_det = float(np.max(np.abs(det_2d))) / (sig_exp * sig_exp)
            rel_zz = float(np.max(np.abs(sig[:, :, 2, 2]))) / abs(sig_exp)
            assert rel_tr < 1e-11 and rel_vm < 1e-11 and rel_det < 1e-11
            assert rel_zz < 1e-11
            # Skewed interior node 4 equilibrium: tiny O(eps_rate * dt) residual from e_mid -> e_cur frame rotation.
            assert np.linalg.norm(f_int[4]) < 1e-6 * abs(sig_exp) * 0.01
        else:
            tau_exp = 2.0 * G * eps_rate * dt  # d_xy = 0.5*(dvx/dy + dvy/dx) = eps_rate -> sig_xy = 2*G*d_xy*dt
            tr_sig = np.trace(sig, axis1=2, axis2=3)
            s_dev = sig - (tr_sig / 3.0)[:, :, None, None] * np.eye(3)
            vm_sig = np.sqrt(1.5 * np.sum(s_dev * s_dev, axis=(2, 3)))
            vm_exp = math.sqrt(3.0) * abs(tau_exp)
            rel_tr = float(np.max(np.abs(tr_sig))) / abs(tau_exp)
            rel_vm = float(np.max(np.abs(vm_sig - vm_exp))) / vm_exp
            rel_zz = float(np.max(np.abs(sig[:, :, 2, 2]))) / abs(tau_exp)
            assert rel_tr < 1e-11 and rel_vm < 1e-11 and rel_zz < 1e-11
            assert np.linalg.norm(f_int[4]) < 1e-6 * abs(tau_exp) * 0.01


@pytest.mark.slow
def test_m6_elastoplastic_bending_law2(device: str) -> None:
    """LAW2 cantilever bending with n_ipts=5 yields outer fibers before midplane with energy balance."""
    L, W, t = 0.20, 0.04, 0.01
    coords, conn, clamped, tip = _build_plate_mesh(L, W, 10, 2)
    m = Model("ep_bend")
    m.add_nodes(coords)
    m.add_material(JohnsonCookMaterial(
        mat_id=1, name="al_ep", rho=2700.0, E=70.0e9, nu=0.3, A=200.0e6, B=300.0e6, n=0.4
    ))
    m.add_property(ShellProperty(prop_id=1, name="sh", thickness=t, n_ipts=5, ishell=1))
    m.add_part(Part(part_id=1, name="p", material_id=1, property_id=1))
    m.add_elements("shell4", part_id=1, conn=conn)
    m.add_bc(clamped, fix_x=True, fix_y=True, fix_z=True, fix_rx=True, fix_ry=True, fix_rz=True)
    m.add_inivel(tip, vz=-60.0)
    m.output = OutputRequest(t_end=4.0e-4, cfl=0.7)

    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    res = solver.run()
    assert res.status_code == STATUS_OK and res.reached_t_end

    bs = solver.block_states[0][1]
    st = np.asarray(bs.state.numpy(), dtype=np.float64).reshape(bs.n_elem, 5, -1)
    ep_outer = float(np.max(st[:, [0, 4], 0]))
    ep_mid = float(np.max(st[:, 2, 0]))
    assert ep_outer > 1.0e-3
    assert ep_mid < ep_outer

    e_last = res.energy_history.records[-1]
    e0 = res.energy_history.records[0].total_energy
    denom = max(abs(e0), abs(e_last.internal_energy), 1.0)
    drift = abs(e_last.total_energy - e0) / denom
    assert drift < 0.05


def test_m6_shell4_deletion_and_orphan_mass(device: str) -> None:
    """Element deletion triggers once all n_ipts fail, zeros stress/HG, and keeps masses valid."""
    coords = np.array([
        [0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.10, 0.0, 0.0],
        [0.0, 0.05, 0.0], [0.05, 0.05, 0.0], [0.10, 0.05, 0.0],
    ], dtype=np.float64)
    conn = np.array([[0, 1, 4, 3], [1, 2, 5, 4]], dtype=np.int32)
    m = Model("shell_del")
    m.add_nodes(coords)
    m.add_material(JohnsonCookMaterial(
        mat_id=1, name="duct", rho=7800.0, E=200.0e9, nu=0.3, A=200.0e6, B=100.0e6, n=0.3
    ))
    m.add_failure(PlasticStrainFailure(fail_id=1, mat_id=1, eps_p_max=0.01))
    m.add_property(ShellProperty(prop_id=1, name="sh", thickness=0.005, n_ipts=3, ishell=1))
    m.add_part(Part(part_id=1, name="p", material_id=1, property_id=1))
    m.add_elements("shell4", part_id=1, conn=conn)
    m.add_bc([0, 3], fix_x=True, fix_y=True, fix_z=True, fix_rx=True, fix_ry=True, fix_rz=True)
    m.add_inivel([2, 5], vx=150.0)
    m.output = OutputRequest(t_end=2.5e-5, cfl=0.6)

    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    res = solver.run()
    assert res.status_code == STATUS_OK
    active = res.cell_fields["active"]
    assert np.any(active == 0), "Expected at least one deleted shell element"

    bs = solver.block_states[0][1]
    dead_idx = np.where(active == 0)[0]
    sig = np.asarray(bs.stress.numpy(), dtype=np.float64).reshape(2, 3, 3, 3)
    hg = np.asarray(bs.hg_state.numpy(), dtype=np.float64)
    assert np.all(sig[dead_idx] == 0.0)
    assert np.all(hg[dead_idx] == 0.0)
    assert np.all(np.isfinite(res.mass)) and np.all(res.mass >= 0.0)
    rot_m = np.asarray(solver.rot_mass.numpy(), dtype=np.float64)
    assert np.all(np.isfinite(rot_m)) and np.all(rot_m >= 0.0)
    live_nodes = [0, 1, 3, 4]
    orphan_nodes = [2, 5]
    assert np.all(res.mass[live_nodes] > 0.0) and np.all(rot_m[live_nodes] > 0.0)
    assert np.all(res.mass[orphan_nodes] == 0.0) and np.all(rot_m[orphan_nodes] == 0.0)


def test_m6_partial_ip_failure_latches_zero_stress(device: str) -> None:
    """Under bending, failed outer fibers latch to zero stress while midplane stays active."""
    L, W, t = 0.10, 0.05, 0.01
    coords, conn, clamped, tip = _build_plate_mesh(L, W, 2, 1)
    m = Model("partial_ip_fail")
    m.add_nodes(coords)
    m.add_material(JohnsonCookMaterial(
        mat_id=1, name="al_ep", rho=2700.0, E=70.0e9, nu=0.3, A=150.0e6, B=100.0e6, n=0.3
    ))
    m.add_failure(PlasticStrainFailure(fail_id=1, mat_id=1, eps_p_max=0.0001))
    m.add_property(ShellProperty(prop_id=1, name="sh", thickness=t, n_ipts=5, ishell=1))
    m.add_part(Part(part_id=1, name="p", material_id=1, property_id=1))
    m.add_elements("shell4", part_id=1, conn=conn)
    m.add_bc(clamped, fix_x=True, fix_y=True, fix_z=True, fix_rx=True, fix_ry=True, fix_rz=True)
    # Apply pure curvature via tip rotation (outer fibers yield & fail; midplane stays intact)
    m.add_inivel(tip, wy=800.0)
    m.output = OutputRequest(t_end=1.0e-4, cfl=0.6)

    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    res = solver.run()
    assert res.status_code == STATUS_OK
    bs = solver.block_states[0][1]
    sig = np.asarray(bs.stress.numpy(), dtype=np.float64).reshape(bs.n_elem, 5, 3, 3)
    dmg = np.asarray(bs.fail_state.numpy(), dtype=np.float64).reshape(bs.n_elem, 5, -1)[:, :, 0]
    active = res.cell_fields["active"]
    partial = np.where((active == 1) & np.any(dmg >= 1.0, axis=1) & np.any(dmg < 1.0, axis=1))[0]
    assert partial.size > 0, f"Expected partial IP failure, got active={active}, dmg={dmg}"
    for e in partial:
        failed_ips = np.where(dmg[e] >= 1.0)[0]
        assert np.all(sig[e, failed_ips] == 0.0)


@pytest.mark.parametrize("omega_vec", [(0.0, 0.0, 50.0), (20.0, -30.0, 40.0)])
def test_m6_free_flight_energy_and_objectivity(device: str, omega_vec: tuple[float, float, float]) -> None:
    """Rigid-body translation + spin conserves translational + rotational KE with zero stress."""
    L, W, t = 0.2, 0.2, 0.01
    coords, conn, _c, _t = _build_plate_mesh(L, W, 2, 2)
    center = np.array([L / 2.0, W / 2.0, 0.0])
    v_c = np.array([10.0, -5.0, 3.0])
    w_vec = np.asarray(omega_vec, dtype=np.float64)

    m = Model("spin_plate")
    m.add_nodes(coords)
    m.add_material(ElasticMaterial(mat_id=1, name="al", rho=2700.0, E=70.0e9, nu=0.3))
    m.add_property(ShellProperty(prop_id=1, name="sh", thickness=t, n_ipts=3, ishell=1))
    m.add_part(Part(part_id=1, name="p", material_id=1, property_id=1))
    m.add_elements("shell4", part_id=1, conn=conn)
    for i, x in enumerate(coords):
        vi = v_c + np.cross(w_vec, x - center)
        m.add_inivel([i], vx=float(vi[0]), vy=float(vi[1]), vz=float(vi[2]),
                     wx=float(w_vec[0]), wy=float(w_vec[1]), wz=float(w_vec[2]))
    m.output = OutputRequest(t_end=2.0e-4, cfl=0.8)

    res = Solver(m, SolverConfig(device=device, precision="float64")).run()
    assert res.status_code == STATUS_OK
    ke0 = res.energy_history.records[0].kinetic_energy
    ke1 = res.energy_history.records[-1].kinetic_energy
    ie1 = res.energy_history.records[-1].internal_energy
    assert ke0 > 0.0
    assert abs(ke1 - ke0) / ke0 < 1.0e-3
    assert abs(ie1) / ke0 < 1.0e-4
    # Exact frame-objectivity check: a single internal-force evaluation on the unstretched
    # reference geometry with exact rigid-body velocity field must produce zero stress & force.
    if omega_vec[0] == 0.0 and omega_vec[1] == 0.0:
        m_obj = Model("spin_obj_step1")
        m_obj.add_nodes(coords)
        m_obj.add_material(ElasticMaterial(mat_id=1, name="al", rho=2700.0, E=70.0e9, nu=0.3))
        m_obj.add_property(ShellProperty(prop_id=1, name="sh", thickness=t, n_ipts=3, ishell=1))
        m_obj.add_part(Part(part_id=1, name="p", material_id=1, property_id=1))
        m_obj.add_elements("shell4", part_id=1, conn=conn)
        for i, x in enumerate(coords):
            vi = v_c + np.cross(w_vec, x - center)
            m_obj.add_inivel([i], vx=float(vi[0]), vy=float(vi[1]), vz=float(vi[2]),
                             wx=float(w_vec[0]), wy=float(w_vec[1]), wz=float(w_vec[2]))
        m_obj.output = OutputRequest(t_end=2.0e-4, cfl=0.8)
        s_obj = Solver(m_obj, SolverConfig(device=device, precision="float64"))
        import warp as wp
        dt_obj = 1.0e-6
        x_shift = np.ascontiguousarray(coords + 0.5 * dt_obj * np.asarray(s_obj.v.numpy(), dtype=np.float64))
        s_obj.x = wp.array(x_shift, dtype=s_obj.prec.wp_vec3, device=device)
        s_obj._launch_internal_forces(dt_old=dt_obj, cfl=0.8)
        bs_obj = s_obj.block_states[0][1]
        sig_obj = np.asarray(bs_obj.stress.numpy(), dtype=np.float64)
        f_obj = np.asarray(s_obj.f.numpy(), dtype=np.float64)
        m_obj_mom = np.asarray(s_obj.moment.numpy(), dtype=np.float64)
        assert float(np.max(np.abs(sig_obj))) < 1.0e-4
        assert float(np.max(np.abs(f_obj))) < 1.0e-6
        assert float(np.max(np.abs(m_obj_mom))) < 1.0e-8


def _split_triangles(quads: np.ndarray) -> np.ndarray:
    return np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))


def _shell_records(quads: np.ndarray, triangles: bool) -> list[str]:
    rows = _split_triangles(quads) if triangles else quads
    return ["/SH3N/1" if triangles else "/SHELL/1"] + [
        "".join(f"{int(v):10d}" for v in (eid, *row)) for eid, row in enumerate(rows, 1)
    ]


def _write_shell_rad_deck(
    tmp_path: Path,
    name: str,
    in_units: tuple[str, str, str],
    work_units: tuple[str, str, str],
    *,
    prop_kw: str = "PROP/SHELL",
    ishell: int = 1,
    ish3n: int = 0,
    iplas: int = 0,
    triangles: bool = False,
    t_end_si: float = 2.0e-5,
) -> tuple[Path, Path]:
    si_to_in = resolve_unit_scale(("kg", "m", "s"), in_units)
    si_to_wk = resolve_unit_scale(("kg", "m", "s"), work_units)

    L = 0.1 * si_to_in.length
    W = 0.05 * si_to_in.length
    thk = 0.005 * si_to_in.length
    rho = 2700.0 * si_to_in.density
    E = 70.0e9 * si_to_in.stress
    vx = 5.0 * si_to_in.velocity
    wy = 20.0 * si_to_in.strain_rate
    t_end = t_end_si * si_to_wk.time

    nodes = [
        (0.0, 0.0, 0.0), (0.5 * L, 0.0, 0.0), (L, 0.0, 0.0),
        (0.0, W, 0.0), (0.5 * L, W, 0.0), (L, W, 0.0),
    ]
    lines = [
        "#RADIOSS STARTER",
        "/BEGIN",
        name,
        "      2026         0",
        f"{in_units[0]:>20s}{in_units[1]:>20s}{in_units[2]:>20s}",
        f"{work_units[0]:>20s}{work_units[1]:>20s}{work_units[2]:>20s}",
        "/PART/1",
        "plate",
        "         1         1",
        f"/{prop_kw}/1",
        "shell_prop",
        f"{ishell:10d}{2:10d}{ish3n:10d}{0:10d}{0:10d}{'':10s}{0.0:20.6f}",
        f"{0.01:20.6f}{0.01:20.6f}{0.01:20.6f}{0.0:20.6f}{0.0:20.6f}",
        f"{5:10d}{'':10s}{thk:20.12e}{5.0/6.0:20.12e}{'':10s}{0:10d}{iplas:10d}{0:10d}",
        "/MAT/LAW1/1",
        "al",
        f"{rho:20.12e}",
        f"{E:20.12e}{0.3:20.12e}",
        "/NODE",
    ]
    for i, (x, y, z) in enumerate(nodes, start=1):
        lines.append(f"{i:10d}{x:20.12e}{y:20.12e}{z:20.12e}")
    quads = np.array([[1, 2, 5, 4], [2, 3, 6, 5]])
    lines.extend(_shell_records(quads, triangles))
    lines += [
        "/GRNOD/NODE/1",
        "clamp",
        "         1         4",
        "/GRNOD/NODE/2",
        "tip",
        "         3         6",
        "/BCS/1",
        "fix",
        "   111 111         0         1",
        "/INIVEL/TRA/1",
        "v_init",
        f"{vx:20.12e}{0.0:20.12e}{0.0:20.12e}{2:10d}",
        "/INIVEL/ROT/2",
        "w_init",
        f"{0.0:20.12e}{wy:20.12e}{0.0:20.12e}{2:10d}",
        "/END",
    ]
    sp = tmp_path / f"{name}_0000.rad"
    ep = tmp_path / f"{name}_0001.rad"
    sp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ep.write_text(f"/RUN/{name}/1\n{t_end:20.12e}\n/END\n", encoding="utf-8")
    return sp, ep


def test_m6_rad_unit_invariance_and_fail_fast(tmp_path: Path) -> None:
    """Verify /SHELL, /PROP/SHELL, /PROP/TYPE1, /BCS rot, /INIVEL/ROT unit invariance & fail-fast."""
    configs = [
        ("si", ("kg", "m", "s"), ("kg", "m", "s"), "PROP/SHELL", 1),
        ("si_type1", ("kg", "m", "s"), ("kg", "m", "s"), "PROP/TYPE1", 0),
        ("g_mm_ms", ("g", "mm", "ms"), ("g", "mm", "ms"), "PROP/SHELL", 1),
        ("kg_mm_ms", ("kg", "mm", "ms"), ("kg", "mm", "ms"), "PROP/SHELL", 1),
        ("conv_si_to_mg", ("kg", "m", "s"), ("Mg", "mm", "s"), "PROP/SHELL", 1),
    ]
    ref = None
    for name, in_u, wk_u, pkw, ishell in configs:
        sp, ep = _write_shell_rad_deck(tmp_path, name, in_u, wk_u, prop_kw=pkw, ishell=ishell)
        model = load_rad(sp, ep)
        solver = Solver(model, SolverConfig(device="cpu", precision="float64"))
        # [P0-1] Ensure sequential /INIVEL/TRA + /INIVEL/ROT on shared gid=2 preserve BOTH fields.
        to_si = resolve_unit_scale(wk_u, ("kg", "m", "s"))
        v0_tip = np.asarray(solver.v.numpy(), dtype=np.float64)[2] * to_si.velocity
        w0_tip = np.asarray(solver.omega.numpy(), dtype=np.float64)[2] * to_si.strain_rate
        assert abs(v0_tip[0] - 5.0) < 1e-11 and abs(w0_tip[1] - 20.0) < 1e-11
        res = solver.run()
        assert res.omega is not None and res.omega.shape == res.v.shape
        disp_si = (res.x - res.x0) * to_si.length
        vm_si = res.cell_fields["von_mises"] * to_si.stress
        ke_si = res.energy_history.records[-1].kinetic_energy * to_si.energy
        ie_si = res.energy_history.records[-1].internal_energy * to_si.energy
        cur = (res.cycles, disp_si, vm_si, ke_si, ie_si)
        if ref is None:
            ref = cur
            assert ke_si > 0.0 and ie_si > 0.0
        else:
            assert cur[0] == ref[0], f"{name}: cycles {cur[0]} vs {ref[0]}"
            assert np.max(np.abs(cur[1] - ref[1])) <= 1e-11 * max(1e-12, float(np.max(np.abs(ref[1]))))
            assert np.max(np.abs(cur[2] - ref[2])) <= 1e-11 * max(1.0, float(np.max(np.abs(ref[2]))))
            assert abs(cur[3] - ref[3]) <= 1e-11 * max(1.0, abs(ref[3]))
            assert abs(cur[4] - ref[4]) <= 1e-11 * max(1.0, abs(ref[4]))

    # Fail-fast: Ishell=12 rejected in .rad and Python API
    sp12, _ = _write_shell_rad_deck(tmp_path, "bad12", ("kg", "m", "s"), ("kg", "m", "s"), ishell=12)
    with pytest.raises(ValueError, match="Ishell=12"):
        load_rad(sp12)

    # Fail-fast: degenerate 3-node /SHELL (n3 == n4) rejected at parse time
    sp_tri, _ = _write_shell_rad_deck(tmp_path, "bad_tri", ("kg", "m", "s"), ("kg", "m", "s"))
    sp_tri.write_text(
        sp_tri.read_text(encoding="utf-8").replace(
            f"{1:10d}{1:10d}{2:10d}{5:10d}{4:10d}",
            f"{1:10d}{1:10d}{2:10d}{5:10d}{5:10d}",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Degenerate 3-node"):
        load_rad(sp_tri)

    # Fail-fast: /FAIL/JOHNSON FAILIP=1 rejected on multi-IP /SHELL
    sp_fip, _ = _write_shell_rad_deck(tmp_path, "bad_fip", ("kg", "m", "s"), ("kg", "m", "s"))
    txt = sp_fip.read_text(encoding="utf-8").replace(
        "\n/NODE\n",
        "\n/FAIL/JOHNSON/1\n0.1 0.1 -1.5 0.0 0.0\n1.0 0 0 0.0\n         1\n/NODE\n",
    )
    sp_fip.write_text(txt, encoding="utf-8")
    with pytest.raises(ValueError, match="FAILIP=1"):
        load_rad(sp_fip)

    # Fail-fast: LAW42 (needs_kinematics=True) rejected on shell4
    m_og = Model("ogden_shell")
    coords, conn, _c, _t = _build_plate_mesh(0.1, 0.1, 1, 1)
    m_og.add_nodes(coords)
    m_og.add_material(HyperelasticMaterial(1, "og", 1000.0, nu=0.45, ogden_terms=[(4e5, 2.0)]))
    m_og.add_property(ShellProperty(1, "sh", thickness=0.01))
    m_og.add_part(Part(1, "p", material_id=1, property_id=1))
    m_og.add_elements("shell4", 1, conn)
    with pytest.raises(ValueError, match="shell4"):
        Solver(m_og, SolverConfig(device="cpu"))

    # Fail-fast: invalid N=10
    with pytest.raises(ValueError, match="n_ipts"):
        m_badn = Model("bad_n")
        m_badn.add_nodes(coords)
        m_badn.add_material(ElasticMaterial(1, "el", 2700.0, 70e9, 0.3))
        m_badn.add_property(ShellProperty(1, "sh", thickness=0.01, n_ipts=10))
        m_badn.add_part(Part(1, "p", material_id=1, property_id=1))
        m_badn.add_elements("shell4", 1, conn)
        m_badn.validate()

    # Fail-fast: non-zero wx on pure solid model
    m_sol = Model("solid_wx")
    m_sol.add_nodes([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ])
    m_sol.add_material(ElasticMaterial(1, "el", 7800.0, 2e11, 0.3))
    m_sol.add_property(SolidProperty(1, "so"))
    m_sol.add_part(Part(1, "p", material_id=1, property_id=1))
    m_sol.add_elements("hex8", 1, [[0, 1, 2, 3, 4, 5, 6, 7]])
    m_sol.add_inivel([0], wx=1.0)
    with pytest.raises(ValueError, match="rotational velocity"):
        Solver(m_sol, SolverConfig(device="cpu"))

    # Mixed n_ipts mean pressure in extract_cell_fields
    m_mix = Model("mix_ipts")
    m_mix.add_nodes(np.array([
        [0, 0, 0], [0.1, 0, 0], [0.2, 0, 0],
        [0, 0.1, 0], [0.1, 0.1, 0], [0.2, 0.1, 0],
    ], dtype=np.float64))
    m_mix.add_material(ElasticMaterial(1, "el", 2700.0, 70e9, 0.3))
    m_mix.add_property(ShellProperty(1, "sh3", thickness=0.01, n_ipts=3))
    m_mix.add_property(ShellProperty(2, "sh5", thickness=0.01, n_ipts=5))
    m_mix.add_part(Part(1, "p1", material_id=1, property_id=1))
    m_mix.add_part(Part(2, "p2", material_id=1, property_id=2))
    m_mix.add_elements("shell4", 1, [[0, 1, 4, 3]])
    m_mix.add_elements("shell4", 2, [[1, 2, 5, 4]])
    for i in range(6):
        m_mix.add_inivel([i], vx=10.0 * m_mix.nodes[i, 0])
    m_mix.output = OutputRequest(t_end=1e-4, cfl=0.5, max_cycles=2)
    r_mix = Solver(m_mix, SolverConfig(device="cpu", precision="float64")).run()
    p_vals = r_mix.cell_fields["pressure"]
    assert abs(p_vals[0] - p_vals[1]) / max(abs(p_vals[1]), 1.0) < 1e-6


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.skipif(
    not (OC_ROOT / "exec" / "starter_win64.exe").exists()
    or not (OC_ROOT / "exec" / "engine_win64.exe").exists(),
    reason="OpenCourant binary unavailable",
)
def test_m6_shell4_opencourant_crosscheck(tmp_path: Path) -> None:
    """Compare identical /SHELL + /PROP/SHELL (Ishell=1) drop-shock cantilever against OpenCourant (< 5%)."""
    _native_shell_comparison(_run_native_shell(tmp_path))


@dataclass(frozen=True)
class _NativeShell:
    starter: Path
    engine: Path
    tip: tuple[int, ...]
    formulation: int
    triangles: bool
    cylindrical: bool
    nu: float
    damping: float | None
    time: float
    anim_time: float
    initial_energy: float
    internal_energy: float
    kinetic_energy: float
    hourglass_energy: float
    tip_z: float


def _run_native_shell(tmp_path: Path, *, ishell: int = 1, triangles: bool = False,
                      cylindrical: bool = False) -> _NativeShell:
    L, W, t = 0.20, 0.04, 0.01
    nx, ny = 10, 2
    t_end = 1.5e-3
    coords, conn, clamped, tip = _build_plate_mesh(L, W, nx, ny)
    free_nodes = [i for i in range(len(coords)) if i not in set(int(c) for c in clamped)]
    nu = 0.0 if cylindrical else 0.3  # Poisson-free cylindrical bending has no transverse coupling.
    lines = [
        "#RADIOSS STARTER",
        "/BEGIN",
        "shell_oc",
        "      2026         0",
        "                  kg                   m                   s",
        "                  kg                   m                   s",
        "/PART/1",
        "plate",
        "         1         1",
        "/PROP/SHELL/1",
        "shell",
        f"{ishell:10d}{2:10d}{2 if triangles else 0:10d}{0:10d}{0:10d}{'':10s}{0.0:20.6f}",
        f"{0.01:20.6f}{0.01:20.6f}{0.01:20.6f}{0.0:20.6f}{0.0:20.6f}",
        f"{5:10d}{'':10s}{t:20.12e}{5.0/6.0:20.12e}{'':10s}{0:10d}{0:10d}{0:10d}",
        "/MAT/LAW1/1",
        "al",
        f"{2700.0:20.12e}",
        f"{70.0e9:20.12e}{nu:20.12e}",
        "/NODE",
    ]
    for i, (x, y, z) in enumerate(coords, start=1):
        lines.append(f"{i:10d}{x:20.12e}{y:20.12e}{z:20.12e}")
    lines.extend(_shell_records(conn + 1, triangles))
    lines += ["/GRNOD/NODE/1", "clamp"]
    for n in clamped:
        lines.append(f"{int(n)+1:10d}")
    lines += ["/GRNOD/NODE/2", "free"]
    for n in free_nodes:
        lines.append(f"{int(n)+1:10d}")
    lines += [
        "/BCS/1",
        "fix_all",
        "   111 111         0         1",
        "/INIVEL/TRA/1",
        "drop_vz",
        f"{0.0:20.12e}{0.0:20.12e}{-5.0:20.12e}{2:10d}",
        "/END",
    ]
    sp = tmp_path / "shell_oc_0000.rad"
    ep = tmp_path / "shell_oc_0001.rad"
    sp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ep.write_text(
        f"/RUN/shell_oc/1\n{t_end:20.12e}\n"
        f"/TFILE\n{1.0e-5:20.12e}\n"
        f"/ANIM/DT\n{0.0:20.12e}{t_end:20.12e}\n"
        "/DT\n0.8 0.0\n/END\n",
        encoding="utf-8",
    )

    exec_dir = OC_ROOT / "exec"
    env = os.environ.copy()
    env["OPENRADIOSS_PATH"] = str(OC_ROOT)
    env["RAD_CFG_PATH"] = str(OC_ROOT / "hm_cfg_files")
    env["PATH"] = os.pathsep.join([
        str(OC_ROOT / "extlib" / "intelOneAPI_runtime" / "win64"),
        str(OC_ROOT / "extlib" / "hm_reader" / "win64"),
        str(OC_ROOT / "extlib" / "h3d" / "lib" / "win64"),
        str(exec_dir),
        env.get("PATH", ""),
    ])
    r1 = subprocess.run([str(exec_dir / "starter_win64.exe"), "-i", sp.name], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r1.returncode == 0, f"OC starter failed:\n{r1.stdout[-1000:]}"
    # Confirm the effective formulation in the native Starter diagnostics.
    report = (tmp_path / "shell_oc_0000.out").read_text(errors="replace").splitlines()
    flag = "3NODE SHELL FORMULATION FLAG" if triangles else "SHELL FORMULATION FLAG"
    formulation = 2 if triangles else ishell
    for label, value in ((flag, formulation), ("NUMBER OF INTEGRATION POINTS", 5)):
        line = next(row for row in report if row.strip().startswith(label) and "=" in row)
        assert int(line.split("=")[-1]) == value
    native_dn = None
    if ishell == 24:
        line = next(row for row in report if row.strip().startswith("SHELL NUMERICAL DAMPING"))
        native_dn = float(line.split("=")[-1])
        assert native_dn == pytest.approx(0.015)
    r2 = subprocess.run([str(exec_dir / "engine_win64.exe"), "-i", ep.name], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r2.returncode == 0, f"OC engine failed:\n{r2.stdout[-1000:]}"
    assert "NORMAL TERMINATION" in (tmp_path / "shell_oc_0001.out").read_text(errors="replace")

    r3 = subprocess.run([str(exec_dir / "th_to_csv_win64.exe"), "shell_ocT01"], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r3.returncode == 0, f"th_to_csv failed: {r3.stdout}"
    with (tmp_path / "shell_ocT01.csv").open("r", encoding="latin1") as fp:
        rows = list(csv.DictReader(fp))
    assert rows
    oc_t = float(rows[-1]["time"])
    oc_e0 = float(rows[0]["KINETIC ENERGY"])
    oc_ie = float(rows[-1]["INTERNAL ENERGY"])
    oc_ke_tot = float(rows[-1]["KINETIC ENERGY"]) + float(rows[-1]["ROTATION ENERGY"])

    def _read_anim_points(anim_path: Path) -> tuple[float, np.ndarray]:
        rr = subprocess.run([str(exec_dir / "anim_to_vtk_win64.exe"), anim_path.name], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert rr.returncode == 0
        vlines = rr.stdout.splitlines()
        anim_time = next(float(vlines[j + 1]) for j, line in enumerate(vlines) if line.startswith("TIME "))
        for i, ln in enumerate(vlines):
            if ln.startswith("POINTS"):
                npts = int(ln.split()[1])
                vals: List[float] = []
                j = i + 1
                while len(vals) < 3 * npts and j < len(vlines):
                    vals.extend(float(x) for x in vlines[j].split())
                    j += 1
                return anim_time, np.array(vals[: 3 * npts]).reshape(npts, 3)
        raise RuntimeError(f"No POINTS block found in {anim_path.name}")

    # anim_to_vtk reorders nodes relative to starter IDs, so match tip/clamp by reference x-coord.
    _, p0 = _read_anim_points(tmp_path / "shell_ocA001")
    anim_t, p1 = _read_anim_points(max(tmp_path.glob("shell_ocA*"), key=lambda p: int(p.name.rsplit("A", 1)[-1])))
    oc_clamp_z = float(np.mean(p1[np.abs(p0[:, 0]) < 1e-6, 2]))
    oc_tip_z = float(np.mean(p1[np.abs(p0[:, 0] - L) < 1e-6, 2]))
    assert abs(oc_clamp_z) < 1e-12

    assert abs(anim_t - t_end) < 2 * float(rows[-1]["TIME STEP"])
    return _NativeShell(
        starter=sp, engine=ep, tip=tuple(map(int, tip)), formulation=formulation,
        triangles=triangles, cylindrical=cylindrical, nu=nu, damping=native_dn,
        time=oc_t, anim_time=anim_t, initial_energy=oc_e0,
        internal_energy=oc_ie, kinetic_energy=oc_ke_tot,
        hourglass_energy=float(rows[-1]["HOURGLASS ENERGY"]), tip_z=oc_tip_z,
    )


def _native_shell_comparison(ref: _NativeShell, *, device: str = "cpu", precision: str = "float64") -> None:
    # Only the native reference is shared. Each comparison mutates its own model's stop time.
    m_me = load_rad(ref.starter, ref.engine)
    if ref.formulation == 24:
        prop = m_me.properties[1]
        assert (prop.hm, prop.hf, prop.hr) == pytest.approx((ref.damping,)*3)
    assert m_me.output is not None
    m_me.output.t_end = ref.time
    r_me = Solver(m_me, SolverConfig(device=device, precision=precision)).run()
    assert r_me.status_code == STATUS_OK
    me_rec = r_me.energy_history.records[-1]
    # T01 sampling stops before the last animation frame. Compare like times.
    m_me.output.t_end = ref.anim_time
    r_tip = Solver(m_me, SolverConfig(device=device, precision=precision)).run()
    assert r_tip.status_code == STATUS_OK
    me_tip_z = float(np.mean(r_tip.x[ref.tip, 2]))

    oc_e0, oc_ie, oc_ke_tot = ref.initial_energy, ref.internal_energy, ref.kinetic_energy
    oc_tip_z, oc_hg = ref.tip_z, ref.hourglass_energy
    ie_rel = abs(me_rec.internal_energy - oc_ie) / max(abs(oc_ie), 1e-12)
    ke_e0_rel = abs(me_rec.kinetic_energy - oc_ke_tot) / max(abs(oc_e0), 1e-12)
    z_rel = abs(me_tip_z - oc_tip_z) / max(abs(oc_tip_z), 1e-12)
    print(
        f"[OpenCourant {'SH3N' if ref.triangles else 'SHELL'} {ref.formulation} "
        f"{device}/{precision} nu={ref.nu}] t={ref.time:.8e} anim={ref.anim_time:.8e} "
        f"HG(OC,ME)=({oc_hg:.8e},{me_rec.hourglass_energy:.8e}) "
        f"OC: IE={oc_ie:.6f} KE_tot={oc_ke_tot:.6f} tip_z={oc_tip_z:.6e} | "
        f"ME: IE={me_rec.internal_energy:.6f} KE_tot={me_rec.kinetic_energy:.6f} tip_z={me_tip_z:.6e} | "
        f"rel: IE={ie_rel*100:.6f}% KE/E0={ke_e0_rel*100:.6f}% z={z_rel*100:.6f}%"
    )
    assert ie_rel < 0.05
    assert ke_e0_rel < 0.05
    assert z_rel < 0.05
    if ref.formulation == 24:
        assert abs(oc_hg) < 0.01 * oc_ie
        if ref.cylindrical:
            assert abs(me_rec.hourglass_energy) < 0.01 * me_rec.internal_energy
        else:
            # CZFINTN writes TESY into EVIS(8,part). Native global HG is zero
            # on this shock deck even though mechanical energy is dissipated.
            native_loss = oc_e0 - oc_ie - oc_ke_tot
            assert 0 < native_loss < 0.05 * oc_e0
            assert abs(me_rec.hourglass_energy - native_loss) < 0.01 * oc_e0
