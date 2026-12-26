# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M5-1 verification: LAW34 Boltzmann & multi-term Prony viscoelasticity."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
import warp as wp

from miniexp import (
    ElasticMaterial,
    Model,
    OutputRequest,
    Part,
    PlasticStrainFailure,
    STATUS_OK,
    SolidProperty,
    Solver,
    SolverConfig,
    ViscoelasticMaterial,
)
from miniexp.io.rad import load_rad

OC_ROOT = Path(r"C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant")

HEX_NODES = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
TET_NODES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _phi1(x: float) -> float:
    if abs(x) < 1e-6:
        return 1.0 - x * (0.5 - x * (1.0 / 6.0 - x / 24.0))
    return (1.0 - math.exp(-x)) / x


def _single_elem(elem_type: str, mat: ViscoelasticMaterial | ElasticMaterial) -> Model:
    m = Model(f"single_{elem_type}")
    nodes = HEX_NODES if elem_type == "hex8" else TET_NODES
    conn = [list(range(8))] if elem_type == "hex8" else [list(range(4))]
    m.add_nodes(nodes)
    m.add_property(SolidProperty(1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m.add_material(mat)
    m.add_part(Part(1, "p", material_id=mat.mat_id, property_id=1))
    m.add_elements(elem_type, part_id=1, conn=conn)
    return m


def _launch_step(solver: Solver, x: np.ndarray, v: np.ndarray, dt: float) -> np.ndarray:
    solver.x.assign(x.astype(solver.prec.np_float))
    solver.v.assign(v.astype(solver.prec.np_float))
    solver.f.zero_()
    solver.dt_min_buf.fill_(1.0)
    solver.energy_buf.zero_()
    solver.status_buf.assign(np.array([0, 2147483647, 0, 2147483647], dtype=np.int32))
    solver._launch_internal_forces(dt, 0.9)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    return np.asarray(solver.block_states[0][1].stress.numpy()[0], dtype=np.float64)


@pytest.mark.parametrize("elem_type", ["hex8", "tet4"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_m5_law34_boltzmann_shear_relaxation(
    device: str, elem_type: str, precision: str
) -> None:
    """Single-term Boltzmann shear relaxation matches closed-form Prony solution."""
    K, G0, G_inf, beta = 2.0e9, 5.0e8, 2.0e8, 100.0
    mat = ViscoelasticMaterial.from_boltzmann(1, "rubber", 1100.0, K=K, G0=G0, G_inf=G_inf, beta=beta)
    solver = Solver(_single_elem(elem_type, mat), SolverConfig(device=device, precision=precision))

    # Pure simple shear at midpoint: x = X + 0.5*dt_r*v gives exact gamma = gamma_dot * dt_r
    gamma_dot = 1.0
    dt_r = 1.0e-4
    gamma0 = gamma_dot * dt_r
    nodes = HEX_NODES if elem_type == "hex8" else TET_NODES
    v_ramp = np.zeros_like(nodes)
    v_ramp[:, 0] = gamma_dot * nodes[:, 2]
    x_mid = nodes.copy()
    x_mid[:, 0] += 0.5 * dt_r * v_ramp[:, 0]
    x_held = nodes.copy()
    x_held[:, 0] += dt_r * v_ramp[:, 0]

    sig = _launch_step(solver, x_mid, v_ramp, dt_r)
    h0 = (G0 - G_inf) * gamma0 * _phi1(beta * dt_r)
    ref0 = G_inf * gamma0 + h0
    tol = 1e-6 if precision == "float64" else 1e-4
    assert sig[0, 2] == pytest.approx(ref0, rel=tol)
    assert sig[2, 0] == pytest.approx(ref0, rel=tol)

    # Relax at constant deformed configuration across several relaxation times
    t_rel = 0.0
    v_zero = np.zeros_like(nodes)
    for dt in (2.0e-3, 5.0e-3, 1.0e-2, 2.0e-2):
        sig = _launch_step(solver, x_held, v_zero, dt)
        t_rel += dt
        ref = G_inf * gamma0 + h0 * math.exp(-beta * t_rel)
        assert sig[0, 2] == pytest.approx(ref, rel=tol)
        assert abs(sig[0, 0]) <= max(abs(ref), 1.0) * tol
        assert abs(sig[1, 1]) <= max(abs(ref), 1.0) * tol
        assert abs(sig[2, 2]) <= max(abs(ref), 1.0) * tol

    fields = solver.block_states[0][1]
    assert "eff_plastic_strain" not in solver.block_states[0][0].extract_cell_fields(fields)


@pytest.mark.parametrize("x_val", [1.0e-4, 1.0e-3, 1.0e-2, 5.0e-2, 1.0e-1])
def test_m5_law34_phi1_float32_cancellation_guard(device: str, x_val: float) -> None:
    """Ensure float32 viscous branch has no catastrophic cancellation for small beta*dt."""
    K, G0, G_inf, beta = 2.0e9, 5.0e8, 0.0, 1.0
    mat = ViscoelasticMaterial.from_boltzmann(1, "cancel", 1100.0, K=K, G0=G0, G_inf=G_inf, beta=beta)
    solver = Solver(_single_elem("tet4", mat), SolverConfig(device=device, precision="float32"))
    gamma_dot = 1.0e-3 / x_val
    dt = x_val / beta
    v = np.zeros_like(TET_NODES)
    v[:, 0] = gamma_dot * TET_NODES[:, 2]
    x_mid = TET_NODES + 0.5 * dt * v
    sig = _launch_step(solver, x_mid, v, dt)
    ref = G0 * (gamma_dot * dt) * _phi1(x_val)
    assert sig[0, 2] == pytest.approx(ref, rel=1e-6)


def test_m5_prony_multiterm_shear_and_bulk_relaxation(device: str) -> None:
    """3-term shear + bulk Prony relaxation matches exact pressure and deviatoric stress."""
    K_inf, G_inf = 1.5e9, 3.0e8
    prony_shear = [(2.0e8, 50.0), (1.5e8, 250.0), (1.0e8, 1200.0)]
    prony_bulk = [(8.0e8, 40.0), (5.0e8, 200.0), (3.0e8, 900.0)]
    mat = ViscoelasticMaterial(
        1, "prony3", 1200.0, K_inf=K_inf, G_inf=G_inf,
        prony_shear=prony_shear, prony_bulk=prony_bulk,
    )
    solver = Solver(_single_elem("hex8", mat), SolverConfig(device=device, precision="float64"))

    eps_dot = -2.0  # compression
    dt_r = 2.0e-4
    eps0 = eps_dot * dt_r
    v_ramp = np.zeros_like(HEX_NODES)
    v_ramp[:, 2] = eps_dot * HEX_NODES[:, 2]
    x_mid = HEX_NODES.copy()
    x_mid[:, 2] += 0.5 * dt_r * v_ramp[:, 2]
    x_held = HEX_NODES.copy()
    x_held[:, 2] += dt_r * v_ramp[:, 2]

    # Kernel evaluates B on midpoint x_mid - 0.5*dt_r*v_ramp == HEX_NODES (exact unit cube),
    # so the midpoint volumetric strain rate is exactly trD = eps_dot.
    trD = eps_dot
    de_zz = trD * (2.0 / 3.0)
    sig = _launch_step(solver, x_mid, v_ramp, dt_r)
    q0 = [kk * trD * dt_r * _phi1(bk * dt_r) for kk, bk in prony_bulk]
    h0 = [2.0 * gk * de_zz * dt_r * _phi1(bg * dt_r) for gk, bg in prony_shear]

    def _check(sig_mat: np.ndarray, t_rel: float) -> None:
        p_ref = -(K_inf * trD * dt_r + sum(q * math.exp(-bk * t_rel) for q, (_, bk) in zip(q0, prony_bulk)))
        szz_ref = 2.0 * G_inf * de_zz * dt_r + sum(h * math.exp(-bg * t_rel) for h, (_, bg) in zip(h0, prony_shear))
        p_got = -np.trace(sig_mat) / 3.0
        szz_got = sig_mat[2, 2] + p_got
        assert p_got == pytest.approx(p_ref, rel=1e-12)
        assert szz_got == pytest.approx(szz_ref, rel=1e-12)

    _check(sig, 0.0)
    t_rel = 0.0
    v_zero = np.zeros_like(HEX_NODES)
    for dt in (5.0e-4, 2.0e-3, 1.0e-2, 5.0e-2):
        sig = _launch_step(solver, x_held, v_zero, dt)
        t_rel += dt
        _check(sig, t_rel)


def test_m5_law34_finite_rotation_objectivity(device: str) -> None:
    """Rotating a pre-strained viscoelastic element preserves invariant stress relaxation."""
    mat = ViscoelasticMaterial(
        1, "rot", 1100.0, K_inf=2.0e9, G_inf=2.0e8,
        prony_shear=[(3.0e8, 80.0), (1.5e8, 400.0)],
        prony_bulk=[(4.0e8, 120.0)],
    )
    so_ref = Solver(_single_elem("hex8", mat), SolverConfig(device=device, precision="float64"))
    so_rot = Solver(_single_elem("hex8", mat), SolverConfig(device=device, precision="float64"))

    # Apply identical initial axial stretch step to both elements
    v_ramp = np.zeros_like(HEX_NODES)
    v_ramp[:, 2] = 10.0 * HEX_NODES[:, 2]
    dt_r = 1.0e-3
    x_held = HEX_NODES.copy()
    x_held[:, 2] += dt_r * v_ramp[:, 2]
    _launch_step(so_ref, HEX_NODES + 0.5 * dt_r * v_ramp, v_ramp, dt_r)
    _launch_step(so_rot, HEX_NODES + 0.5 * dt_r * v_ramp, v_ramp, dt_r)

    # Rotate so_rot rigidly by pi/2 about the y-axis across n_steps using exact midpoint chord velocity
    n_steps = 40
    dt = 2.0e-4
    dtheta = (0.5 * math.pi) / n_steps

    def _ry(ang: float) -> np.ndarray:
        c, s = math.cos(ang), math.sin(ang)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    xc = np.mean(x_held, axis=0)
    dx0 = x_held - xc
    v_zero = np.zeros_like(HEX_NODES)
    sig_ref = np.zeros((3, 3))
    sig_rot = np.zeros((3, 3))
    for k in range(n_steps):
        sig_ref = _launch_step(so_ref, x_held, v_zero, dt)
        x_prev = dx0 @ _ry(k * dtheta).T + xc
        x_next = dx0 @ _ry((k + 1) * dtheta).T + xc
        # Kernel evaluates midpoint at x_k - 0.5*dt*v_k, so passing x_next places
        # the midpoint at the exact chord midpoint 0.5*(x_prev + x_next) where D == 0.
        sig_rot = _launch_step(so_rot, x_next, (x_next - x_prev) / dt, dt)

    # Verify the rotated stress equals R_total @ sig_ref @ R_total^T
    R_tot = _ry(0.5 * math.pi)
    np.testing.assert_allclose(sig_rot, R_tot @ sig_ref @ R_tot.T, rtol=1e-11, atol=1e-4)


def test_m5_law34_elastic_limit_and_energy_conservation(device: str) -> None:
    """When G0 == G_inf (no viscous branches), LAW34 reproduces LAW1 energy & stress."""
    E, nu, rho = 1.0e8, 0.35, 1100.0
    K = E / (3.0 * (1.0 - 2.0 * nu))
    G = E / (2.0 * (1.0 + nu))
    m_el = _single_elem("hex8", ElasticMaterial(1, "el", rho, E=E, nu=nu))
    m_ve = _single_elem("hex8", ViscoelasticMaterial.from_boltzmann(1, "ve", rho, K=K, G0=G, G_inf=G, beta=10.0))
    for m in (m_el, m_ve):
        m.add_bc([0, 1, 2, 3], fix_z=True)
        m.add_inivel([4, 5, 6, 7], vz=2.0)
        m.output = OutputRequest(t_end=2.0e-3, cfl=0.5)

    r_el = Solver(m_el, SolverConfig(device=device, precision="float64")).run()
    r_ve = Solver(m_ve, SolverConfig(device=device, precision="float64")).run()
    assert r_ve.status_code == STATUS_OK and r_ve.cycles == r_el.cycles
    # LAW34 uses K*tr(D)*I + 2G*dev(D) whereas LAW1 uses lam*tr(D)*I + 2G*D;
    # allow ~1e-11 absolute rounding accumulation across the full time history.
    np.testing.assert_allclose(r_ve.x, r_el.x, rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(r_ve.cell_fields["von_mises"], r_el.cell_fields["von_mises"], rtol=1e-11)
    assert "eff_plastic_strain" not in r_ve.cell_fields

    # Dynamic viscoelastic damping must conserve total energy KE + IE within O(dt)
    m_damp = _single_elem(
        "hex8",
        ViscoelasticMaterial.from_boltzmann(1, "damp", rho, K=K, G0=2.0 * G, G_inf=G, beta=500.0),
    )
    m_damp.add_bc([0, 1, 2, 3], fix_z=True)
    m_damp.add_inivel([4, 5, 6, 7], vz=2.0)
    m_damp.output = OutputRequest(t_end=2.0e-3, cfl=0.05)
    r_damp = Solver(m_damp, SolverConfig(device=device, precision="float64")).run()
    assert r_damp.status_code == STATUS_OK
    ke0 = r_damp.energy_history.records[0].kinetic_energy
    last = r_damp.energy_history.records[-1]
    assert abs((last.kinetic_energy + last.internal_energy) / ke0 - 1.0) < 1e-2


@pytest.mark.host
def test_m5_law34_and_prony_rad_parser_units_and_fail_fast(tmp_path: Path) -> None:
    """Validate /MAT/LAW34, /MAT/BOLTZMAN, /VISC/PRONY parsing, units, and fail-fast rejections."""
    sp, ep = tmp_path / "m_0000.rad", tmp_path / "m_0001.rad"
    ep.write_text("/RUN/m/1\n1.0e-4\n/END\n", encoding="ascii")

    # 1. Both /MAT/LAW34 and /MAT/BOLTZMAN parse identically
    for kw in ("LAW34", "BOLTZMAN"):
        sp.write_text(
            f"/BEGIN\nm\n2026 0\nkg m s\nkg m s\n/PART/1\np\n1 1\n/PROP/SOLID/1\ns\n24 2\n"
            f"/MAT/{kw}/1\nvisco\n1100.0\n2.0e9\n5.0e8 2.0e8 100.0\n0.0 0.0 0.0\n"
            "/NODE\n" + "\n".join(f"{i+1} {x} {y} {z}" for i, (x, y, z) in enumerate(HEX_NODES)) + "\n"
            "/BRICK/1\n1 1 2 3 4 5 6 7 8\n/END\n",
            encoding="ascii",
        )
        m = load_rad(sp, ep)
        mat = m.materials[1]
        assert isinstance(mat, ViscoelasticMaterial)
        assert mat.K_inf == 2.0e9 and mat.G_inf == 2.0e8
        assert mat.prony_shear == [(3.0e8, 100.0)]

    # 2. /VISC/PRONY works both before and after /MAT/LAW1, plus unit conversion invariance
    prony_block = "/VISC/PRONY/1\n2 0.0 0 0\n1.0e8 50.0 2.0e8 40.0\n0.5e8 200.0 0.0 0.0\n"
    law1_block = "/MAT/LAW1/1\nrubber\n1100.0\n3.0e8 0.4\n"
    nodes_txt = "/NODE\n" + "\n".join(f"{i+1} {x} {y} {z}" for i, (x, y, z) in enumerate(HEX_NODES)) + "\n"
    ref_mat = None
    for order in (law1_block + prony_block, prony_block + law1_block):
        sp.write_text(
            "/BEGIN\nm\n2026 0\nkg m s\ng mm ms\n/PART/1\np\n1 1\n/PROP/SOLID/1\ns\n24 2\n"
            + order + nodes_txt + "/BRICK/1\n1 1 2 3 4 5 6 7 8\n/END\n",
            encoding="ascii",
        )
        m = load_rad(sp, ep)
        mat = m.materials[1]
        assert isinstance(mat, ViscoelasticMaterial)
        assert len(mat.prony_shear) == 2 and len(mat.prony_bulk) == 1
        # 1 Pa = 1e-6 g/(mm*ms^2); 1 (1/s) = 1e-3 (1/ms)
        assert mat.prony_shear[0][0] == pytest.approx(100.0, rel=1e-12)
        assert mat.prony_shear[0][1] == pytest.approx(0.05, rel=1e-12)
        assert mat.prony_bulk[0][0] == pytest.approx(200.0, rel=1e-12)
        assert mat.prony_bulk[0][1] == pytest.approx(0.04, rel=1e-12)
        if ref_mat is None:
            ref_mat = mat
        else:
            assert mat.K_inf == pytest.approx(ref_mat.K_inf, rel=1e-14)
            assert mat.G_inf == pytest.approx(ref_mat.G_inf, rel=1e-14)

    # 3. Fail-fast rejections
    bad_decks = [
        ("/MAT/LAW34/1\nbad\n1100\n2e9\n5e8 2e8 100\n1e5 0.1 0.0\n", "P0/Phi/Gamma0"),
        ("/MAT/LAW34/1\nbad\n1100\n2e9\n2e8 5e8 100\n", "Invalid LAW34"),
        (law1_block + "/VISC/PRONY/1\n7 0 0 0\n" + "1e8 10 0 0\n" * 7, "Prony order M=7"),
        (law1_block + "/VISC/PRONY/1\n1 0 1 0\n1e8 10 0 0\n", "K_v/Itab/Ishape"),
        (law1_block + "/VISC/PRONY/1\n1 100 0 0\n1e8 10 0 0\n", "K_v/Itab/Ishape"),
        ("/MAT/LAW2/1\nm\n7800\n2e11 .3\n2e8 0 1 0 0\n" + prony_block, "only supports /MAT/LAW1"),
    ]
    for body, msg in bad_decks:
        sp.write_text(
            "/BEGIN\nm\n2026 0\nkg m s\nkg m s\n/PART/1\np\n1 1\n/PROP/SOLID/1\ns\n24 2\n"
            + body + nodes_txt + "/BRICK/1\n1 1 2 3 4 5 6 7 8\n/END\n",
            encoding="ascii",
        )
        with pytest.raises(ValueError, match=msg):
            load_rad(sp, ep)

    # Plastic failure attached to viscoelastic material must fail fast
    m_fail = _single_elem("hex8", ViscoelasticMaterial.from_boltzmann(1, "v", 1100.0, 2e9, 5e8, 2e8, 100.0))
    m_fail.add_failure(PlasticStrainFailure(1, 1, eps_p_max=0.1))
    with pytest.raises(ValueError, match="provides 0"):
        Solver(m_fail, SolverConfig(device="cpu"))


def _run_native_and_compare(
    tmp_path: Path, name: str, mat_card: str, t_end: float, check_ie: bool = True
) -> None:
    nodes_lines = [
        f"{i+1:10d}{x:20.12e}{y:20.12e}{z:20.12e}"
        for i, (x, y, z) in enumerate(HEX_NODES)
    ]
    starter = [
        "#RADIOSS STARTER",
        "/BEGIN", name, "      2026         0",
        "                  kg                   m                   s",
        "                  kg                   m                   s",
        "/PART/1", "cube", "         1         1",
        "/PROP/SOLID/1", "solid", "        24         2",
        f"{1.0e-30:20.12e}{1.0e-30:20.12e}",
        mat_card.rstrip("\n"),
        "/NODE", *nodes_lines,
        "/BRICK/1",
        "         1         1         2         3         4         5         6         7         8",
        "/GRNOD/NODE/1", "bottom", "         1         2         3         4",
        "/GRNOD/NODE/2", "top", "         5         6         7         8",
        "/BCS/1", "fixz", "   001 000         0         1",
        "/INIVEL/TRA/1", "vel", f"{2.0:20.12e}{0.0:20.12e}{5.0:20.12e}{2:10d}",
        "/END",
    ]
    engine = [
        f"/RUN/{name}/1", f"{t_end:20.12e}",
        "/TFILE", f"{t_end / 40.0:20.12e}",
        "/DT", f"{0.02:20.12e}{0.0:20.12e}",
        "/END",
    ]
    sp = tmp_path / f"{name}_0000.rad"
    ep = tmp_path / f"{name}_0001.rad"
    sp.write_text("\n".join(starter) + "\n", encoding="ascii")
    ep.write_text("\n".join(engine) + "\n", encoding="ascii")

    env = dict(os.environ, OPENRADIOSS_PATH=str(OC_ROOT), RAD_CFG_PATH=str(OC_ROOT / "hm_cfg_files"))
    paths = ["extlib/intelOneAPI_runtime/win64", "extlib/hm_reader/win64", "extlib/h3d/lib/win64", "exec"]
    env["PATH"] = os.pathsep.join([*(str(OC_ROOT / p) for p in paths), env["PATH"]])

    def _run(tool: str, *args: str) -> None:
        proc = subprocess.run(
            [str(OC_ROOT / "exec" / f"{tool}_win64.exe"), *args], cwd=tmp_path, env=env,
            capture_output=True, text=True, errors="replace", timeout=60,
        )
        assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-500:]

    _run("starter", "-i", sp.name)
    _run("engine", "-i", ep.name)
    assert "NORMAL TERMINATION" in ep.with_suffix(".out").read_text(errors="replace")
    _run("th_to_csv", f"{name}T01")
    with (tmp_path / f"{name}T01.csv").open() as fp:
        keys = ("time", "INTERNAL ENERGY", "KINETIC ENERGY")
        oc_hist = np.array([[float(row[k]) for k in keys] for row in csv.DictReader(fp)])
    oc_t, oc_ie, oc_ke = oc_hist.T

    m = load_rad(sp, ep)
    m.properties[1].hg_visc = 0.0
    m.properties[1].hg_stiff = 0.0
    res = Solver(m, SolverConfig(device="cpu", precision="float64", energy_log_every=1)).run()
    assert res.status_code == STATUS_OK and res.reached_t_end
    recs = res.energy_history.records
    mt = np.array([r.time for r in recs])
    mie = np.array([r.internal_energy for r in recs])
    mke = np.array([r.kinetic_energy for r in recs])

    # Sample strictly inside OpenCourant's /TFILE output span (no end-step clamping)
    t_hi = min(float(oc_t[-1]), float(mt[-1]))
    samples = np.array([0.25 * t_hi, 0.50 * t_hi, 0.75 * t_hi])
    ke0 = float(oc_ke[0])
    ie_err = float(np.max(np.abs(np.interp(samples, mt, mie) - np.interp(samples, oc_t, oc_ie)))) / ke0
    ke_err = float(np.max(np.abs(np.interp(samples, mt, mke) - np.interp(samples, oc_t, oc_ke)))) / ke0
    print(f"[M5-1 native {name}] max_IE_err={ie_err:.4%} max_KE_err={ke_err:.4%}")
    assert ke_err < 0.01
    if check_ie:
        assert ie_err < 0.01
    else:
        # OpenCourant excludes /VISC/PRONY viscous stress SV1..SV6 work from
        # INTERNAL ENERGY (reporting only elastic LAW1 stress work), while
        # miniexp integrates total Cauchy stress work so KE + IE is conserved.
        tot_err = float(np.max(np.abs((np.interp(samples, mt, mie) + np.interp(samples, mt, mke)) / ke0 - 1.0)))
        assert tot_err < 0.01


@pytest.mark.native
@pytest.mark.skipif(not (OC_ROOT / "exec/starter_win64.exe").is_file(), reason="Native OpenCourant unavailable")
def test_m5_native_opencourant_law34(tmp_path: Path) -> None:
    """Cross-check /MAT/LAW34 Boltzmann viscoelastic cube against native OpenCourant."""
    mat_card = (
        "/MAT/LAW34/1\nboltzmann\n"
        f"{1100.0:20.12e}\n"
        f"{2.0e8:20.12e}\n"
        f"{8.0e7:20.12e}{3.0e7:20.12e}{500.0:20.12e}\n"
        f"{0.0:20.12e}{0.0:20.12e}{0.0:20.12e}"
    )
    _run_native_and_compare(tmp_path, "law34oc", mat_card, t_end=0.008, check_ie=True)


@pytest.mark.native
@pytest.mark.skipif(not (OC_ROOT / "exec/starter_win64.exe").is_file(), reason="Native OpenCourant unavailable")
def test_m5_native_opencourant_visc_prony(tmp_path: Path) -> None:
    """Cross-check /MAT/LAW1 + 2-term shear/bulk /VISC/PRONY against native OpenCourant."""
    mat_card = (
        "/MAT/LAW1/1\nelast_base\n"
        f"{1100.0:20.12e}\n"
        f"{8.0e7:20.12e}{0.35:20.12e}\n"
        "/VISC/PRONY/1\n"
        "         2          0.000000000000e+00         0         0\n"
        f"{3.0e7:20.12e}{400.0:20.12e}{4.0e7:20.12e}{300.0:20.12e}\n"
        f"{2.0e7:20.12e}{1200.0:20.12e}{2.0e7:20.12e}{900.0:20.12e}"
    )
    _run_native_and_compare(tmp_path, "pronyoc", mat_card, t_end=0.008, check_ie=False)
