# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M5-3 verification: LAW42 (/MAT/OGDEN, Mooney-Rivlin, Neo-Hookean) hyperelasticity."""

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
    HyperelasticMaterial,
    Model,
    Part,
    PlasticStrainFailure,
    STATUS_OK,
    SolidProperty,
    Solver,
    SolverConfig,
)
from miniexp.io.rad import load_rad

CUDA_AVAILABLE = wp.is_cuda_available()
DEVICES = ["cpu", "cuda:0"] if CUDA_AVAILABLE else ["cpu"]
OC_ROOT = Path(r"C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant")
OC_AVAILABLE = (
    (OC_ROOT / "exec/starter_win64.exe").is_file()
    and (OC_ROOT / "exec/engine_win64.exe").is_file()
)

HEX_NODES = np.array(
    [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
HEX_CONN = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
TET_NODES = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
TET_CONN = np.array([[0, 1, 2, 3]], dtype=np.int32)

# Classic 3-term Ogden rubber (Pa, dimensionless)
OGDEN_3TERM = [(6.3e5, 1.3), (0.012e5, 5.0), (-0.1e5, -2.0)]


def _ogden_cauchy(
    lams: tuple[float, float, float],
    terms: list[tuple[float, float]],
    K: float,
    iform: int = 1,
) -> np.ndarray:
    l1, l2, l3 = lams
    J = l1 * l2 * l3
    lbar = [l * (J ** (-1.0 / 3.0)) for l in lams]
    d = [sum(mu * (lb ** al) for mu, al in terms) for lb in lbar]
    dm = sum(d) / 3.0
    dw = K * (J - 1.0) if iform == 1 else K * (1.0 - 1.0 / J)
    return np.array([(dj - dm) / J + dw for dj in d], dtype=np.float64)


def _bulk_from_nu(terms: list[tuple[float, float]], nu: float) -> float:
    gmax = sum(mu * al for mu, al in terms)
    return gmax * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))


def _single_elem(elem_type: str, mat: HyperelasticMaterial) -> Model:
    m = Model(f"m5_law42_{elem_type}")
    nodes = TET_NODES if elem_type == "tet4" else HEX_NODES
    conn = TET_CONN if elem_type == "tet4" else HEX_CONN
    m.add_nodes(nodes)
    m.add_material(mat)
    m.add_property(SolidProperty(1, hg_visc=0.0, hg_stiff=0.0, q1_quad=0.0, q2_lin=0.0))
    m.add_part(Part(1, "rubber", material_id=mat.mat_id, property_id=1))
    m.add_elements(elem_type, part_id=1, conn=conn)
    return m


def _launch_step(solver: Solver, x: np.ndarray, v: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, float, int]:
    solver.x.assign(x.astype(solver.prec.np_float))
    solver.v.assign(v.astype(solver.prec.np_float))
    solver.f.zero_()
    solver.dt_min_buf.fill_(1.0e30)
    solver.energy_buf.zero_()
    solver.status_buf.assign(np.array([0, 2147483647, 0, 2147483647], dtype=np.int32))
    solver._launch_internal_forces(dt, 0.5)
    bs = solver.block_states[0][1]
    sig = np.array(bs.stress.numpy()[0], dtype=np.float64, copy=True)
    st = np.array(bs.state.numpy()[0], dtype=np.float64, copy=True)
    dt_e = float(solver.dt_min_buf.numpy()[0])
    status = int(solver.status_buf.numpy()[0])
    return sig, st, dt_e, status


def _drive_deformation(
    elem_type: str,
    mat: HyperelasticMaterial,
    device: str,
    precision: str,
    F_fn,
    n_steps: int = 120,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Drive a single element along exact prescribed deformation gradient F(s), s in [0, 1]."""
    X0 = TET_NODES if elem_type == "tet4" else HEX_NODES
    solver = Solver(_single_elem(elem_type, mat), SolverConfig(device=device, precision=precision))
    dt = 1.0 / n_steps
    x_prev = X0.copy()
    sig = np.zeros((3, 3), dtype=np.float64)
    st = np.zeros(11, dtype=np.float64)
    dt_e = 0.0
    status = 0
    for k in range(1, n_steps + 1):
        F_k = np.asarray(F_fn(k / n_steps), dtype=np.float64)
        x_next = (F_k @ X0.T).T
        v_k = (x_next - x_prev) / dt
        sig, st, dt_e, status = _launch_step(solver, x_next, v_k, dt)
        assert status == STATUS_OK, f"step {k} failed with status={status}"
        x_prev = x_next
    return sig, st, dt_e, status


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("elem_type", ["hex8", "tet4"])
def test_m5_law42_uniaxial_stretch3(device: str, precision: str, elem_type: str) -> None:
    """3-term Ogden uniaxial tension up to lambda = 3.0 matches exact closed-form (< 1%)."""
    mat = HyperelasticMaterial(1, "ogden3", rho=1000.0, nu=0.45, ogden_terms=OGDEN_3TERM, iform=1)
    lam_max = 3.0

    def F_uni(s: float) -> np.ndarray:
        l1 = math.exp(s * math.log(lam_max))
        l2 = l1 ** (-0.5)
        return np.diag([l1, l2, l2])

    sig, st, dt_e, status = _drive_deformation(elem_type, mat, device, precision, F_uni, n_steps=180)
    assert status == STATUS_OK
    assert np.isfinite(sig).all() and dt_e > 0.0
    assert st[9] > sum(mu * al for mu, al in OGDEN_3TERM)  # GTMAX stiffened at lambda=3

    K = _bulk_from_nu(OGDEN_3TERM, 0.45)
    ref = _ogden_cauchy((lam_max, lam_max ** -0.5, lam_max ** -0.5), OGDEN_3TERM, K, iform=1)
    # Incompressible Ogden uniaxial engineering/Cauchy difference: sig11 - sig22
    uni_ref = sum(mu * (lam_max ** al - lam_max ** (-0.5 * al)) for mu, al in OGDEN_3TERM)
    assert uni_ref > 1.0e6
    np.testing.assert_allclose(np.diag(sig), ref, rtol=0.01, atol=1e-4 * uni_ref)
    assert abs((sig[0, 0] - sig[1, 1]) - uni_ref) / uni_ref < 0.01
    assert np.max(np.abs([sig[0, 1], sig[0, 2], sig[1, 2]])) < 1e-4 * uni_ref


@pytest.mark.parametrize("device", DEVICES)
def test_m5_law42_equibiaxial_and_mooney_rivlin(device: str) -> None:
    """Equibiaxial tension up to lambda = 3.0 (Mooney-Rivlin) matches closed-form (< 1%)."""
    lam_max = 3.0

    def F_biax(s: float) -> np.ndarray:
        l = math.exp(s * math.log(lam_max))
        return np.diag([l, l, l ** (-2.0)])

    mr = HyperelasticMaterial.from_mooney_rivlin(1, rho=1000.0, C10=2.0e5, C01=0.5e5, nu=0.45)
    sig, _st, dt_e, status = _drive_deformation("hex8", mr, device, "float64", F_biax, n_steps=200)
    assert status == STATUS_OK and dt_e > 0.0
    K_mr = _bulk_from_nu(mr.ogden_terms, 0.45)
    ref_mr = _ogden_cauchy((lam_max, lam_max, lam_max ** -2.0), mr.ogden_terms, K_mr, iform=1)
    biax_ref = sum(mu * (lam_max ** al - lam_max ** (-2.0 * al)) for mu, al in mr.ogden_terms)
    np.testing.assert_allclose(np.diag(sig), ref_mr, rtol=0.01, atol=1e-4 * biax_ref)
    assert abs((sig[0, 0] - sig[2, 2]) - biax_ref) / biax_ref < 0.01


@pytest.mark.parametrize("device", DEVICES)
def test_m5_law42_volumetric_iform_and_cutoff(device: str) -> None:
    """Verify iform=1 vs iform=2 volumetric stress and Biot tension cutoff latching."""
    def F_iso(s: float) -> np.ndarray:
        l = (1.0 + 0.3 * s) ** (1.0 / 3.0)
        return np.diag([l, l, l])

    K = 1.0e6
    for iform in (1, 2):
        nh = HyperelasticMaterial.from_neo_hookean(1, rho=1000.0, mu=2.0e5, iform=iform, bulk_modulus=K)
        sig, _st, _dt, status = _drive_deformation("hex8", nh, device, "float64", F_iso, n_steps=60)
        assert status == STATUS_OK
        expected_p = K * (1.3 - 1.0) if iform == 1 else K * (1.0 - 1.0 / 1.3)
        np.testing.assert_allclose(np.diag(sig), expected_p, rtol=1e-3, atol=1e-3)

    # Tension cutoff: stretch past Biot threshold, then unload -> stays zero
    nh_cut = HyperelasticMaterial(
        1, "nh_cut", rho=1000.0, nu=0.45, ogden_terms=[(2.0e5, 2.0)], sigma_cut=1.0e5
    )

    def F_load_unload(s: float) -> np.ndarray:
        a = 2.0 * s if s <= 0.5 else 2.0 * (1.0 - s)
        l = 1.0 + 0.8 * a
        return np.diag([l, l ** -0.5, l ** -0.5])

    sig, st, _dt, status = _drive_deformation("hex8", nh_cut, device, "float64", F_load_unload, n_steps=80)
    assert status == STATUS_OK
    assert st[10] == 1.0
    np.testing.assert_allclose(sig, 0.0, atol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_m5_law42_finite_rotation_objectivity(device: str) -> None:
    """90-degree finite rotation of pre-stretched rubber preserves principal stresses."""
    def _ry(theta: float) -> np.ndarray:
        c, s = math.cos(theta), math.sin(theta)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)

    mat = HyperelasticMaterial.from_mooney_rivlin(1, rho=1000.0, C10=2.0e5, C01=0.5e5, nu=0.45)
    solver = Solver(_single_elem("hex8", mat), SolverConfig(device=device, precision="float64"))

    # Phase 1: stretch along x to lambda=1.8
    n1 = 60
    dt1 = 1.0 / n1
    x_prev = HEX_NODES.copy()
    sig_ref = np.zeros((3, 3), dtype=np.float64)
    for k in range(1, n1 + 1):
        l1 = math.exp((k / n1) * math.log(1.8))
        x_next = (np.diag([l1, l1 ** -0.5, l1 ** -0.5]) @ HEX_NODES.T).T
        v_k = (x_next - x_prev) / dt1
        sig_ref, _st, _dt, status = _launch_step(solver, x_next, v_k, dt1)
        assert status == STATUS_OK
        x_prev = x_next

    # Phase 2: pure 90-degree rigid rotation around y-axis
    n2 = 90
    dt2 = 1.0 / n2
    x_start = x_prev.copy()
    sig_rot = sig_ref.copy()
    for k in range(1, n2 + 1):
        R_k = _ry(0.5 * math.pi * (k / n2))
        x_next = (R_k @ x_start.T).T
        v_k = (x_next - x_prev) / dt2
        sig_rot, _st, _dt, status = _launch_step(solver, x_next, v_k, dt2)
        assert status == STATUS_OK
        x_prev = x_next

    R_tot = _ry(0.5 * math.pi)
    np.testing.assert_allclose(sig_rot, R_tot @ sig_ref @ R_tot.T, rtol=1e-10, atol=1e-4)


@pytest.mark.host
def test_m5_law42_rad_parser_units_and_fail_fast(tmp_path: Path) -> None:
    """Validate /MAT/LAW42 and /MAT/OGDEN parsing, unit scaling, and fail-fast rejections."""
    sp, ep = tmp_path / "r_0000.rad", tmp_path / "r_0001.rad"
    ep.write_text("/RUN/r/1\n1.0e-4\n/END\n", encoding="ascii")
    nodes_txt = "/NODE\n" + "\n".join(f"{i+1} {x} {y} {z}" for i, (x, y, z) in enumerate(HEX_NODES)) + "\n"
    for kw in ("LAW42", "OGDEN"):
        sp.write_text(
            f"/BEGIN\nr\n2026 0\nkg m s\ng mm ms\n/PART/1\np\n1 1\n/PROP/SOLID/1\ns\n24 2\n"
            f"/MAT/{kw}/1\nrubber\n1000.0\n0.45 1.0e6 0 0 0.0 0 2\n"
            "4.0e5 -1.0e5 0.0 0.0 0.0\n\n"
            "2.0 -2.0 0.0 0.0 0.0\n\n"
            + nodes_txt + "/BRICK/1\n1 1 2 3 4 5 6 7 8\n/END\n",
            encoding="ascii",
        )
        m = load_rad(sp, ep)
        mat = m.materials[1]
        assert isinstance(mat, HyperelasticMaterial)
        # 1 Pa = 1e-6 g/(mm*ms^2)
        assert mat.nu == pytest.approx(0.45, rel=1e-12)
        assert mat.iform == 2
        assert mat.sigma_cut == pytest.approx(1.0, rel=1e-12)
        np.testing.assert_allclose(mat.ogden_terms, [(0.4, 2.0), (-0.1, -2.0)], rtol=1e-12)

    bad_cases = [
        ("0.45 0 1 0 0 0 1\n4e5\n\n2.0\n\n", "Jstrain"),
        ("0.45 0 0 5 0 0 1\n4e5\n\n2.0\n\n", "funIDbulk"),
        ("0.45 0 0 0 0 2 1\n4e5\n\n2.0\n\n", "Prony"),
        ("0.45 0 0 0 0 0 3\n4e5\n\n2.0\n\n", "I_form"),
        ("0.45 0 0 0 0 0 1\n4e5\n\n0.0\n\n", "alpha cannot be 0"),
        ("0.45 0 0 0 0 0 1\n-4e5\n\n2.0\n\n", r"sum\(mu_i\*alpha_i\)"),
    ]
    for body, msg in bad_cases:
        sp.write_text(
            "/BEGIN\nr\n2026 0\nkg m s\nkg m s\n/PART/1\np\n1 1\n/PROP/SOLID/1\ns\n24 2\n"
            "/MAT/LAW42/1\nr\n1000.0\n" + body
            + nodes_txt + "/BRICK/1\n1 1 2 3 4 5 6 7 8\n/END\n",
            encoding="ascii",
        )
        with pytest.raises(ValueError, match=msg):
            load_rad(sp, ep)

    # Plastic failure is incompatible with LAW42 (0 plastic state columns)
    m_fail = _single_elem("hex8", HyperelasticMaterial.from_neo_hookean(1, 1000.0, 2e5, 0.45))
    m_fail.add_failure(PlasticStrainFailure(1, 1, eps_p_max=0.1))
    with pytest.raises(ValueError, match="provides 0"):
        Solver(m_fail, SolverConfig(device="cpu"))


@pytest.mark.native
@pytest.mark.skipif(not OC_AVAILABLE, reason="Native OpenCourant binaries not found")
def test_m5_native_opencourant_law42_ogden(tmp_path: Path) -> None:
    """Cross-check miniexp LAW42 Mooney-Rivlin/Ogden cube tension against native OpenCourant."""
    name = "ogden42"
    nodes_lines = [
        f"{i+1:10d}{x:20.12e}{y:20.12e}{z:20.12e}"
        for i, (x, y, z) in enumerate(HEX_NODES)
    ]
    starter = [
        "#RADIOSS STARTER",
        "/BEGIN", name, "      2026         0",
        "                  kg                   m                   s",
        "                  kg                   m                   s",
        "/PART/1", "rubber", "         1         1",
        "/PROP/SOLID/1", "solid", "        24         2",
        f"{1.0e-30:20.12e}{1.0e-30:20.12e}",
        "/MAT/LAW42/1", "ogden",
        f"{1000.0:20.12e}",
        f"{0.45:20.12e}{0.0:20.12e}{0:10d}{0:10d}{0.0:20.12e}{0:10d}{1:10d}",
        f"{4.0e5:20.12e}{-1.0e5:20.12e}{0.0:20.12e}{0.0:20.12e}{0.0:20.12e}",
        "",
        f"{2.0:20.12e}{-2.0:20.12e}{0.0:20.12e}{0.0:20.12e}{0.0:20.12e}",
        "",
        "/NODE", *nodes_lines,
        "/BRICK/1",
        "         1         1         2         3         4         5         6         7         8",
        "/GRNOD/NODE/1", "bottom", "         1         2         3         4",
        "/GRNOD/NODE/2", "top", "         5         6         7         8",
        "/BCS/1", "fixz", "   001 000         0         1",
        "/INIVEL/TRA/1", "vel", f"{0.0:20.12e}{0.0:20.12e}{10.0:20.12e}{2:10d}",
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
    print(f"[M5-3 native {name}] max_IE_err={ie_err:.4%} max_KE_err={ke_err:.4%}")
    assert ie_err < 0.01 and ke_err < 0.01
