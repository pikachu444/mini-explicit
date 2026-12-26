# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M5-2 verification: LAW70 (/MAT/FOAM_TAB) tabulated foam with unloading & hysteresis."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from miniexp import (
    Model,
    OutputRequest,
    Part,
    PlasticStrainFailure,
    STATUS_OK,
    SolidProperty,
    Solver,
    SolverConfig,
    TabulatedFoamMaterial,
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

LOAD_X = np.array([0.0, 0.1, 0.3, 0.5], dtype=np.float64)
LOAD_Y = np.array([0.0, 1.0e5, 1.4e5, 3.0e5], dtype=np.float64)
UNLOAD_X = np.array([0.0, 0.1, 0.3, 0.5], dtype=np.float64)
UNLOAD_Y = np.array([0.0, 0.4e5, 0.7e5, 2.0e5], dtype=np.float64)


def _single_elem(elem_type: str, mat: TabulatedFoamMaterial) -> Model:
    m = Model(f"foam_{elem_type}")
    nodes = HEX_NODES if elem_type == "hex8" else TET_NODES
    conn = [list(range(8))] if elem_type == "hex8" else [list(range(4))]
    m.add_nodes(nodes)
    m.add_property(SolidProperty(1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m.add_material(mat)
    m.add_part(Part(1, "foam", material_id=mat.mat_id, property_id=1))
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
def test_m5_law70_loading_and_lockup(device: str, elem_type: str, precision: str) -> None:
    """Monotonic uniaxial compression tracks loading curve including lock-up past eps_max."""
    E0, E_max, eps_max = 1.0e6, 2.0e6, 0.5
    mat = TabulatedFoamMaterial(
        1, "foam", 100.0, E0=E0, nu=0.0, E_max=E_max, eps_max=eps_max,
        load_curve=(LOAD_X, LOAD_Y), iflag=4, shape=2.0, hys=0.3,
    )
    solver = Solver(_single_elem(elem_type, mat), SolverConfig(device=device, precision=precision))
    nodes = HEX_NODES if elem_type == "hex8" else TET_NODES

    tol = 1e-6 if precision == "float64" else 1e-4
    # Step through small strain increments keeping exact midpoint rate D_zz = -rate
    rate = -10.0
    dt = 0.005  # d_eps = -0.05 per step
    eps_z = 0.0
    for step in range(12):  # goes to eps_z = -0.6 (past eps_max=0.5 lock-up!)
        v = np.zeros_like(nodes)
        v[:, 2] = rate * nodes[:, 2]
        x_mid = nodes + 0.5 * dt * v
        sig = _launch_step(solver, x_mid, v, dt)
        eps_z += rate * dt
        epst = abs(eps_z)
        if epst >= eps_max:
            ref = float(np.interp(eps_max, LOAD_X, LOAD_Y)) + E_max * (epst - eps_max)
        else:
            ref = float(np.interp(epst, LOAD_X, LOAD_Y))
        assert -sig[2, 2] == pytest.approx(ref, rel=tol)
        assert abs(sig[0, 0]) <= max(ref, 1.0) * tol
        assert abs(sig[1, 1]) <= max(ref, 1.0) * tol

    bs = solver.block_states[0][1]
    assert "eff_plastic_strain" not in solver.block_states[0][0].extract_cell_fields(bs)


@pytest.mark.parametrize("iflag", [0, 1, 2, 3, 4])
def test_m5_law70_unloading_modes(device: str, iflag: int) -> None:
    """Verify all 5 unloading formulations (explicit curve & hysteresis/shape modes)."""
    nu = 0.2 if iflag in (1, 3) else 0.0
    shape, hys = 2.0, 0.3
    mat = TabulatedFoamMaterial(
        1, f"foam_{iflag}", 100.0, E0=1.0e6, nu=nu, E_max=2.0e6, eps_max=0.5,
        load_curve=(LOAD_X, LOAD_Y), unload_curve=(UNLOAD_X, UNLOAD_Y),
        iflag=iflag, shape=shape, hys=hys,
    )
    solver = Solver(_single_elem("hex8", mat), SolverConfig(device=device, precision="float64"))

    # Compress in 6 steps to eps_z = -0.30, then unload in 3 steps to -0.15
    dt = 0.01
    rate_load = -5.0  # -0.05 per step
    w_hist = 0.0
    epst_prev = 0.0
    y_prev = 0.0
    sig = np.zeros((3, 3))
    for _ in range(6):
        v = np.zeros_like(HEX_NODES)
        v[:, 2] = rate_load * HEX_NODES[:, 2]
        sig = _launch_step(solver, HEX_NODES + 0.5 * dt * v, v, dt)
        epst = epst_prev + abs(rate_load) * dt
        y = float(np.interp(epst, LOAD_X, LOAD_Y))
        if iflag != 0:
            w_hist += 0.5 * (y + y_prev) * (epst - epst_prev)
        epst_prev, y_prev = epst, y
    w_max = w_hist

    # Record stress norm at peak before unloading
    norm_peak = float(np.linalg.norm(sig))
    assert norm_peak == pytest.approx(float(np.interp(0.3, LOAD_X, LOAD_Y)), rel=1e-12)

    # Unload step-by-step to eps_z = -0.15
    rate_unload = 5.0  # +0.05 per step
    for _ in range(3):
        v = np.zeros_like(HEX_NODES)
        v[:, 2] = rate_unload * HEX_NODES[:, 2]
        sig = _launch_step(solver, HEX_NODES + 0.5 * dt * v, v, dt)
        epst = epst_prev - rate_unload * dt
        y = float(np.interp(epst, LOAD_X, LOAD_Y))
        if iflag != 0:
            w_hist = max(0.0, w_hist + 0.5 * (y + y_prev) * (epst - epst_prev))
        epst_prev, y_prev = epst, y

    y_load_15 = float(np.interp(0.15, LOAD_X, LOAD_Y))
    y_unload_15 = float(np.interp(0.15, UNLOAD_X, UNLOAD_Y))
    if iflag == 0:
        assert float(np.linalg.norm(sig)) <= y_load_15 + 1e-6
        assert float(np.linalg.norm(sig)) >= y_unload_15 - 1e-6
    elif iflag == 2:
        assert float(np.linalg.norm(sig)) == pytest.approx(y_unload_15, rel=1e-12)
    elif iflag == 4:
        ratio = w_hist / w_max
        ru = 1.0 - (1.0 - hys) * (1.0 - ratio**shape)
        assert float(np.linalg.norm(sig)) == pytest.approx(y_load_15 * ru, rel=1e-12)
    elif iflag == 1:
        # Mean pressure preserved from loading curve; deviatoric scaled by y_unload/y_load
        ru = y_unload_15 / y_load_15
        lam = 1.0 * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        g = 0.5 / (1.0 + nu)
        s_dir = -np.diag([lam, lam, lam + 2.0 * g])
        s_unit = s_dir / np.linalg.norm(s_dir) * y_load_15
        pm = np.trace(s_unit) / 3.0
        expected = (s_unit - pm * np.eye(3)) * ru + pm * np.eye(3)
        np.testing.assert_allclose(sig, expected, rtol=1e-12)
    elif iflag == 3:
        ratio = w_hist / w_max
        ru = 1.0 - (1.0 - hys) * (1.0 - ratio**shape)
        lam = 1.0 * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        g = 0.5 / (1.0 + nu)
        s_dir = -np.diag([lam, lam, lam + 2.0 * g])
        s_unit = s_dir / np.linalg.norm(s_dir) * y_load_15
        pm = np.trace(s_unit) / 3.0
        expected = (s_unit - pm * np.eye(3)) * ru + pm * np.eye(3)
        np.testing.assert_allclose(sig, expected, rtol=1e-12)


def test_m5_law70_finite_rotation_objectivity(device: str) -> None:
    """Rotating a compressed foam element rigidly rotates its stress tensor."""
    mat = TabulatedFoamMaterial(
        1, "foam_rot", 100.0, E0=1.0e6, nu=0.1, E_max=2.0e6, eps_max=0.5,
        load_curve=(LOAD_X, LOAD_Y), iflag=4, shape=2.0, hys=0.3,
    )
    so_ref = Solver(_single_elem("hex8", mat), SolverConfig(device=device, precision="float64"))
    so_rot = Solver(_single_elem("hex8", mat), SolverConfig(device=device, precision="float64"))

    v_comp = np.zeros_like(HEX_NODES)
    v_comp[:, 2] = -20.0 * HEX_NODES[:, 2]
    dt_r = 0.01
    x_held = HEX_NODES + dt_r * v_comp
    _launch_step(so_ref, HEX_NODES + 0.5 * dt_r * v_comp, v_comp, dt_r)
    _launch_step(so_rot, HEX_NODES + 0.5 * dt_r * v_comp, v_comp, dt_r)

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
        sig_rot = _launch_step(so_rot, x_next, (x_next - x_prev) / dt, dt)

    R_tot = _ry(0.5 * math.pi)
    np.testing.assert_allclose(sig_rot, R_tot @ sig_ref @ R_tot.T, rtol=1e-11, atol=1e-6)


@pytest.mark.host
def test_m5_law70_rad_parser_units_and_fail_fast(tmp_path: Path) -> None:
    """Validate /MAT/LAW70 and /MAT/FOAM_TAB parsing, unit scaling, and fail-fast rejections."""
    sp, ep = tmp_path / "f_0000.rad", tmp_path / "f_0001.rad"
    ep.write_text("/RUN/f/1\n1.0e-4\n/END\n", encoding="ascii")
    nodes_txt = "/NODE\n" + "\n".join(f"{i+1} {x} {y} {z}" for i, (x, y, z) in enumerate(HEX_NODES)) + "\n"
    funct_txt = (
        "/FUNCT/1\nload\n0.0 0.0\n0.1 1.0e5\n0.5 3.0e5\n"
        "/FUNCT/2\nunload\n0.0 0.0\n0.1 0.4e5\n0.5 2.0e5\n"
    )
    for kw in ("LAW70", "FOAM_TAB"):
        sp.write_text(
            f"/BEGIN\nf\n2026 0\nkg m s\ng mm ms\n/PART/1\np\n1 1\n/PROP/SOLID/1\ns\n24 2\n"
            f"/MAT/{kw}/1\nfoam\n100.0\n1.0e6 0.1 2.0e6 0.5 0\n0.0 0 1 1 2 0.0 0.0\n"
            "1 0.0 1.0\n2 0.0 1.0\n" + funct_txt + nodes_txt + "/BRICK/1\n1 1 2 3 4 5 6 7 8\n/END\n",
            encoding="ascii",
        )
        m = load_rad(sp, ep)
        mat = m.materials[1]
        assert isinstance(mat, TabulatedFoamMaterial)
        # 1 Pa = 1e-6 g/(mm*ms^2)
        assert mat.E0 == pytest.approx(1.0, rel=1e-12)
        assert mat.E_max == pytest.approx(2.0, rel=1e-12)
        assert mat.iflag == 2
        assert mat.load_curve[1][-1] == pytest.approx(0.3, rel=1e-12)
        assert mat.unload_curve[1][-1] == pytest.approx(0.2, rel=1e-12)

    bad_cases = [
        ("/MAT/LAW70/1\nf\n100\n1e6 0 2e6 .5 1\n0 0 1 0 4 2 .3\n1 0 1\n", "Itens"),
        ("/MAT/LAW70/1\nf\n100\n1e6 0 2e6 .5 0\n0 0 2 0 4 2 .3\n1 0 1\n2 10 1\n", "Nload"),
        ("/MAT/LAW70/1\nf\n100\n1e6 0 2e6 .5 0\n0 0 1 0 2 0 0\n1 0 1\n", "requires Nunload=1"),
        ("/MAT/LAW70/1\nf\n100\n1e6 0 2e6 .5 0\n0 0 1 0 4 -1.0 .3\n1 0 1\n", "Shape"),
        ("/MAT/LAW70/1\nf\n100\n1e6 0 2e6 .5 0\n0 0 1 0 4 2.0 -0.2\n1 0 1\n", "Hys"),
        ("/MAT/LAW70/1\nf\n100\n1e6 0 2e6 .5 0\n0 0 1 0 4 2.0 1.5\n1 0 1\n", "Hys"),
        ("/MAT/LAW70/1\nf\n100\n1e6 0 2e6 .5 0\n0 0 1 0 4 2.0 .3\n1 0 -1.0\n", "load curve scale"),
        ("/MAT/LAW70/1\nf\n100\n1e6 0 2e6 .5 0\n0 0 1 1 2 0 0\n1 0 1\n2 0 -0.5\n", "unload curve scale"),
    ]
    for body, msg in bad_cases:
        sp.write_text(
            "/BEGIN\nf\n2026 0\nkg m s\nkg m s\n/PART/1\np\n1 1\n/PROP/SOLID/1\ns\n24 2\n"
            + body + funct_txt + nodes_txt + "/BRICK/1\n1 1 2 3 4 5 6 7 8\n/END\n",
            encoding="ascii",
        )
        with pytest.raises(ValueError, match=msg):
            load_rad(sp, ep)

    m_fail = _single_elem(
        "hex8", TabulatedFoamMaterial(1, "f", 100.0, E0=1e6, nu=0.0, load_curve=(LOAD_X, LOAD_Y))
    )
    m_fail.add_failure(PlasticStrainFailure(1, 1, eps_p_max=0.1))
    with pytest.raises(ValueError, match="provides 0"):
        Solver(m_fail, SolverConfig(device="cpu"))


def _run_native_foam(tmp_path: Path, name: str, iflag: int, nunload: int) -> None:
    # Use a nonlinear knee curve in the 0-10% strain range where OpenCourant's
    # SMALL_STRAIN LAW70 flag and miniexp's logarithmic update match closely.
    oc_lx = np.array([0.0, 0.02, 0.06, 0.10], dtype=np.float64)
    oc_ly = np.array([0.0, 2.0e4, 2.8e4, 6.0e4], dtype=np.float64)
    oc_ux = np.array([0.0, 0.02, 0.06, 0.10], dtype=np.float64)
    oc_uy = np.array([0.0, 0.8e4, 1.4e4, 4.0e4], dtype=np.float64)
    nodes_lines = [
        f"{i+1:10d}{x:20.12e}{y:20.12e}{z:20.12e}"
        for i, (x, y, z) in enumerate(HEX_NODES)
    ]
    unload_card = f"\n{2:10d}{0.0:20.12e}{1.0:20.12e}" if nunload == 1 else ""
    unload_funct = (
        "/FUNCT/2\nunload\n"
        + "\n".join(f"{x:20.12e}{y:20.12e}" for x, y in zip(oc_ux, oc_uy))
        + "\n"
        if nunload == 1 else ""
    )
    starter = [
        "#RADIOSS STARTER",
        "/BEGIN", name, "      2026         0",
        "                  kg                   m                   s",
        "                  kg                   m                   s",
        "/PART/1", "foam", "         1         1",
        "/PROP/SOLID/1", "solid", "        24         2",
        f"{1.0e-30:20.12e}{1.0e-30:20.12e}",
        f"/MAT/LAW70/1\nfoam\n{100.0:20.12e}",
        f"{1.0e6:20.12e}{0.0:20.12e}{2.0e6:20.12e}{0.1:20.12e}{0:10d}",
        f"{0.0:20.12e}{0:10d}{1:10d}{nunload:10d}{iflag:10d}{2.0:20.12e}{0.3:20.12e}",
        f"{1:10d}{0.0:20.12e}{1.0:20.12e}{unload_card}",
        "/FUNCT/1", "load",
        *[f"{x:20.12e}{y:20.12e}" for x, y in zip(oc_lx, oc_ly)],
        unload_funct.rstrip("\n"),
        "/NODE", *nodes_lines,
        "/BRICK/1",
        "         1         1         2         3         4         5         6         7         8",
        "/GRNOD/NODE/1", "bottom", "         1         2         3         4",
        "/GRNOD/NODE/2", "top", "         5         6         7         8",
        "/BCS/1", "fixz", "   001 000         0         1",
        "/INIVEL/TRA/1", "vel", f"{0.0:20.12e}{0.0:20.12e}{-3.5:20.12e}{2:10d}",
        "/END",
    ]
    t_end = 0.04
    engine = [
        f"/RUN/{name}/1", f"{t_end:20.12e}",
        "/TFILE", f"{t_end / 40.0:20.12e}",
        "/DT", f"{0.02:20.12e}{0.0:20.12e}",
        "/END",
    ]
    sp = tmp_path / f"{name}_0000.rad"
    ep = tmp_path / f"{name}_0001.rad"
    sp.write_text("\n".join(line for line in starter if line != "") + "\n", encoding="ascii")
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
        oc = np.array(
            [[float(r["time"]), float(r["INTERNAL ENERGY"]), float(r["KINETIC ENERGY"])] for r in csv.DictReader(fp)]
        )
    oc_t, oc_ie, oc_ke = oc.T

    m = load_rad(sp, ep)
    m.properties[1].hg_visc = 0.0
    m.properties[1].hg_stiff = 0.0
    res = Solver(m, SolverConfig(device="cpu", precision="float64", energy_log_every=1)).run()
    assert res.status_code == STATUS_OK and res.reached_t_end
    recs = res.energy_history.records
    mt = np.array([r.time for r in recs])
    mie = np.array([r.internal_energy for r in recs])
    mke = np.array([r.kinetic_energy for r in recs])

    t_hi = min(float(oc_t[-1]), float(mt[-1]))
    samples = np.array([0.25 * t_hi, 0.50 * t_hi, 0.75 * t_hi, 0.95 * t_hi])
    ke0 = float(oc_ke[0])
    ie_err = float(np.max(np.abs(np.interp(samples, mt, mie) - np.interp(samples, oc_t, oc_ie)))) / ke0
    ke_err = float(np.max(np.abs(np.interp(samples, mt, mke) - np.interp(samples, oc_t, oc_ke)))) / ke0
    print(f"[M5-2 native {name} iflag={iflag}] max_IE_err={ie_err:.4%} max_KE_err={ke_err:.4%}")
    assert ie_err < 0.01 and ke_err < 0.01


@pytest.mark.native
@pytest.mark.skipif(not (OC_ROOT / "exec/starter_win64.exe").is_file(), reason="Native OpenCourant unavailable")
def test_m5_native_opencourant_law70_curve_unload(tmp_path: Path) -> None:
    """Cross-check /MAT/LAW70 Iflag=0 (explicit loading/unloading curves) vs native OpenCourant."""
    _run_native_foam(tmp_path, "foam0oc", iflag=0, nunload=1)


@pytest.mark.native
@pytest.mark.skipif(not (OC_ROOT / "exec/starter_win64.exe").is_file(), reason="Native OpenCourant unavailable")
def test_m5_native_opencourant_law70_hysteretic(tmp_path: Path) -> None:
    """Cross-check /MAT/LAW70 Iflag=4 (hysteretic unloading Hys=0.3, Shape=2.0) vs native OpenCourant."""
    _run_native_foam(tmp_path, "foam4oc", iflag=4, nunload=0)
