# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M2 tests: strict Radioss .rad reader, adversarial cards, M1 parity, and OpenCourant cross-check."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest

from examples.taylor_bar.mesh import build_taylor_bar_model
from examples.taylor_bar.run_taylor_bar import write_taylor_bar_rad
from miniexp import STATUS_OK, ElasticMaterial, Solver, SolverConfig
from miniexp.io.rad import _parse_row_floats, _parse_row_ints, load_rad

OC_ROOT = Path(r"C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant")


@pytest.mark.host
def test_m2_rad_parser_keywords(tmp_path: Path) -> None:
    """Test /MAT/LAW1, /GRNOD/PART, /BCS, /INIVEL, /RWALL/PLANE friction, and engine cards."""
    starter = tmp_path / "unit_0000.rad"
    engine = tmp_path / "unit_0001.rad"
    starter.write_text(
        """#RADIOSS STARTER
/BEGIN
unit_deck
      2026         0
                  kg                   m                   s
                  kg                   m                   s
/TITLE
unit_law1_box
/PART/1
cube
         1         1
/PROP/TYPE14/1
solid
        24         2
                 1.5                0.06
/MAT/LAW1/1
steel
              7800.0
             2.0e+11                 0.3
/NODE
         1                 0.0                 0.0                 0.0
         2                 1.0                 0.0                 0.0
         3                 1.0                 1.0                 0.0
         4                 0.0                 1.0                 0.0
         5                 0.0                 0.0                 1.0
         6                 1.0                 0.0                 1.0
         7                 1.0                 1.0                 1.0
         8                 0.0                 1.0                 1.0
/BRICK/1
         1         1         2         3         4         5         6         7         8
/GRNOD/PART/1
part_nodes
         1
/GRNOD/NODE/2
bot_nodes
         1         2         3         4
/BCS/1
fix_z
   001 000         0         2
/INIVEL/TRA/1
init_v
                 0.0                 0.0                -5.0         1
/RWALL/PLANE/1
fric_wall
         0         2         1         0
                 0.0                 0.3                 0.0
                 0.0                 0.0                 0.0
                 0.0                 0.0                 1.0
/END
""",
        encoding="utf-8",
    )
    engine.write_text(
        """/RUN/unit_deck/1
               1.0e-5
/ANIM/DT
                 0.0               5.0e-6
/TFILE
               2.0e-6
/DT
                 0.8                 0.0
/END
""",
        encoding="utf-8",
    )
    model = load_rad(starter, engine)
    assert model.title == "unit_law1_box"
    assert isinstance(model.materials[1], ElasticMaterial)
    assert model.materials[1].E == 2.0e11
    assert model.output is not None
    assert abs(model.output.t_end - 1.0e-5) < 1e-18
    assert abs(model.output.cfl - 0.8) < 1e-12
    assert model.rigid_walls[0].friction == pytest.approx(0.3)
    assert len(model.bcs[0].node_indices) == 4
    assert len(model.initial_velocities[0].node_indices) == 8


@pytest.mark.host
def test_m2_rad_adversarial_parsing(tmp_path: Path) -> None:
    """Astra M2 blocker regressions: packed fixed-width, whitespace ints, fractional IDs, unsupported opts."""
    # Packed 20-char adjacent fields with no whitespace separator
    vals = _parse_row_floats("        1100000000000.300000000000000000", count=2, width=20, fixed_width=True)
    assert vals == pytest.approx([110.0e9, 0.3])
    vals = _parse_row_floats("   1.10000000000e+110.300000000000000000", count=2, width=20)
    assert vals[0] == pytest.approx(110.0e9)
    assert vals[1] == pytest.approx(0.3)

    # Unaligned whitespace-separated ints (must NOT split "12" into 1 and 2!)
    assert _parse_row_ints("         12         34", count=2, width=10) == [12, 34]

    # Reject fractional integer IDs
    with pytest.raises(ValueError, match="integer"):
        _parse_row_ints("       1.9         2", count=2, width=10)

    # Reject non-finite float values
    with pytest.raises(ValueError, match="Non-finite"):
        _parse_row_floats("NaN 0.3", count=2, width=20)

    # Reject /MAT/LAW2 with unit ID (/MAT/LAW2/1/9)
    bad = tmp_path / "bad_0000.rad"
    bad.write_text(
        "/BEGIN\nbad\n2026 0\nkg m s\nkg m s\n/MAT/LAW2/1/9\ncu\n8970\n110e9 0.3\n314e6 0 1 0 0\n/END\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unit IDs"):
        load_rad(bad)

    # Reject unsupported /INIVEL/AXIS
    bad_iv = tmp_path / "badiv_0000.rad"
    bad_iv.write_text(
        "/BEGIN\nbad\n2026 0\nkg m s\nkg m s\n/NODE\n1 0 0 0\n/INIVEL/AXIS/1\nr\n0 0 1 1\n/END\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="subtype"):
        load_rad(bad_iv)


@pytest.mark.host
def test_m2_rad_begin_units_strict(tmp_path: Path) -> None:
    """Commercial OpenRadioss/LS-DYNA /BEGIN unit policy: accept consistent & convertible, reject ambiguous/invalid."""
    base_body = "/NODE\n1 0 0 0\n/END\n"

    # Consistent unit systems propagate cleanly with identity scaling
    for label, unit_str, expected in (
        ("si_kg_m_s", "kg m s", ("kg", "m", "s")),
        ("g_mm_ms", "g mm ms", ("g", "mm", "ms")),
        ("Mg_mm_s", "Mg mm s", ("Mg", "mm", "s")),
        ("t_mm_s", "t mm s", ("t", "mm", "s")),
        ("kg_mm_ms", "kg mm ms", ("kg", "mm", "ms")),
    ):
        p_ok = tmp_path / f"{label}_0000.rad"
        p_ok.write_text(
            f"/BEGIN\n{label}\n      2026         0\n"
            f"{unit_str}\n{unit_str}\n"
            + base_body,
            encoding="utf-8",
        )
        m_ok = load_rad(p_ok)
        assert m_ok.units == expected
        assert m_ok.source_units == expected

    # Convertible in_units -> work_units
    p_conv = tmp_path / "conv_0000.rad"
    p_conv.write_text(
        "/BEGIN\nconv\n2026 0\nkg m s\nMg mm s\n/NODE\n1 1.0 2.0 3.0\n/END\n",
        encoding="utf-8",
    )
    m_conv = load_rad(p_conv)
    assert m_conv.source_units == ("kg", "m", "s")
    assert m_conv.units == ("Mg", "mm", "s")
    assert np.allclose(m_conv.nodes[0], [1000.0, 2000.0, 3000.0])

    # Ambiguous, wrong-case, unknown, non-positive, missing, or malformed /BEGIN still rejected
    for label, begin_block in (
        ("ambiguous_ton", "/BEGIN\nb\n2026 0\nton mm s\nton mm s\n"),
        ("wrong_case_KG", "/BEGIN\nb\n2026 0\nKG m s\nKG m s\n"),
        ("unknown_foo", "/BEGIN\nb\n2026 0\nfoo m s\nfoo m s\n"),
        ("zero_scale", "/BEGIN\nb\n2026 0\n0 m s\nkg m s\n"),
        ("missing_work_units", "/BEGIN\nb\n2026 0\nkg m s\n"),
        ("missing_begin", ""),
        ("double_slash_begin", "//BEGIN\nb\n2026 0\nkg m s\nkg m s\n"),
    ):
        p = tmp_path / f"{label}_0000.rad"
        p.write_text(begin_block + base_body, encoding="utf-8")
        with pytest.raises(ValueError, match="/BEGIN|unit"):
            load_rad(p)


@pytest.mark.host
def test_m2_rad_strict_prop_bcs_and_engine(tmp_path: Path) -> None:
    """R02 regression: reject unsupported /PROP/SOLID flags, /BCS rot DOFs, and engine cards."""
    def _write_deck(prop_lines: str, bcs_line: str = "   100 000         0         1", eng_text: str = "") -> tuple[Path, Path]:
        sp = tmp_path / "strict_0000.rad"
        ep = tmp_path / "strict_0001.rad"
        sp.write_text(
            "/BEGIN\ns\n2026 0\nkg m s\nkg m s\n"
            "/PART/1\np\n1 1\n"
            f"/PROP/SOLID/1\nsolid\n{prop_lines}\n"
            "/MAT/LAW1/1\nm\n7800\n2e11 0.3\n"
            "/NODE\n"
            "1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n"
            "5 0 0 1\n6 1 0 1\n7 1 1 1\n8 0 1 1\n"
            "/BRICK/1\n1 1 2 3 4 5 6 7 8\n"
            "/GRNOD/NODE/1\ng\n1 2 3 4\n"
            f"/BCS/1\nbc\n{bcs_line}\n"
            "/END\n",
            encoding="utf-8",
        )
        ep.write_text(eng_text or "/RUN/s/1\n1e-6\n/PRINT/-100\n/END\n", encoding="utf-8")
        return sp, ep

    # Valid Isolid=24, Ismstr=2, /PRINT/-100, /DT with Tmin=0
    sp_ok, ep_ok = _write_deck(
        "        24         2                                                           0\n                 1.5                0.06",
        eng_text="/RUN/s/1\n1e-6\n/DT\n0.8 0.0\n/PRINT/-100\n/END\n",
    )
    m_ok = load_rad(sp_ok, ep_ok)
    assert m_ok.output is not None and m_ok.output.cfl == pytest.approx(0.8)

    # Unsupported /PROP/SOLID options (including H01 explicit 0/blank Isolid bypass & M01 6th card-3 col)
    bad_props = [
        "         0         2",  # H01: explicit Isolid=0 must be rejected
        f"{0:010d}{1:010d}" + f"{0:10d}" * 6,  # H01/M01 round-2: packed zero-padded card 2
        "                    \n                 1.5                0.06",  # H01: blank card 2 rejected
        "        14         2",  # Isolid=14 (not supported)
        "        24         1",  # Ismstr=1 (small strain)
        "        24         2         1",  # Iale=1
        "        24         2                   1",  # Icpre=1
        "        24         2                             1",  # Itetra10=1
        "        24         2                                       222",  # Inpts=222
        "        24         2                                                 1",  # Itetra4=1
        "        24         2                                                           1",  # Iframe=1
        "        24         2                                                           0                 0.1",  # Dn=0.1
        "        24         2\n                -1.5                0.06",  # negative qa
        "        24         2\n" + "                 1.0" * 6,  # M01: 6th fixed-width card-3 field
        "        24         2\n                 1.5                0.06\n                 0.0         1         0",  # extra card 4
    ]
    for pl in bad_props:
        sp, _ = _write_deck(pl)
        with pytest.raises(ValueError):
            load_rad(sp)

    # /BCS rotational DOFs parse cleanly into IR, fail fast in Solver for solid-only decks; invalid codes rejected at parse time
    for bl in ("   100 001         0         1", "100   001          0         1"):
        sp, _ = _write_deck("        24         2", bcs_line=bl)
        m_rot = load_rad(sp)
        assert m_rot.bcs[0].fix_rz is True
        with pytest.raises(ValueError, match="Rotational boundary conditions"):
            Solver(m_rot, SolverConfig(device="cpu"))
    sp_bad_rot, _ = _write_deck("        24         2", bcs_line="   100 102         0         1")
    with pytest.raises(ValueError, match="rotational"):
        load_rad(sp_bad_rot)

    # Unsupported Engine keywords, /DT subtypes / trailing fields (M01), malformed headers (M02)
    bad_engines = [
        "/RUN/s/1\n1e-6\n/DT/NODA\n0.9 0.0\n/END\n",
        "/RUN/s/1\n1e-6\n/DT/NODA/CST\n0.9 1e-7\n/END\n",
        "/RUN/s/1\n1e-6\n/DT/AMS\n0.67 1e-7\n/END\n",
        "/RUN/s/1\n1e-6\n/DT/BRICK/DEL\n0.9 1e-7\n/END\n",
        "/RUN/s/1\n1e-6\n/DT\n0.9 1e-7\n/END\n",
        "/RUN/s/1\n1e-6\n/DT\n0.9" + " " * 38 + "1e-9\n/END\n",  # M01 trailing field
        f"/RUN/s/1\n1e-6\n/DT\n{0.8:20g}{1e-7:020.0e}{0:20d}\n/END\n",  # M01 round-2 packed /DT
        "//RUN/s/1\n1e-6\n/END\n",  # M02 round-2 double slash
        "/RUN/  /1\n1e-6\n/END\n",  # M02 round-2 whitespace-only name
        "/RUN/s/abc\n1e-6\n/END\n",  # M02 non-numeric run number
        "/RUN//1\n1e-6\n/END\n",  # M02 empty run name
        "/RUN/s/1\n1e-6\n/RUN/s/2\n2e-6\n/END\n",  # M02 duplicate /RUN
        "/RUN/s/1\n1e-6\nextra\n/END\n",  # M02 extra data line
        "/RUN/s/1\n1e-6\n/PRINT/-100\nextra\n/END\n",  # M02 data line on /PRINT
        "/RUN/s/1\n1e-6\n/\n/END\n",  # M02 bare '/'
        "/RUN/s/1\n1e-6\n/STOP/LSENSOR\n/END\n",
        "/RUN/s/1\n1e-6\n/ANIM/ELEM/EPSP\n/END\n",
        "/RUN/s/1\n1e-6\n/PRINT/BAD\n/END\n",
    ]
    for et in bad_engines:
        sp, ep = _write_deck("        24         2", eng_text=et)
        with pytest.raises(ValueError):
            load_rad(sp, ep)


@pytest.mark.slow
def test_m2_taylor_bar_rad_matches_m1(device: str, tmp_path: Path) -> None:
    """Taylor bar loaded from standard .rad (in tmp_path) matches M1 Python model identically."""
    sp, ep = write_taylor_bar_rad(tmp_path)
    m_rad = load_rad(sp, ep)
    m_py = build_taylor_bar_model(n_radial=3, n_arc=3, n_axial=48, t_end=8.0e-5)

    t0 = time.perf_counter()
    r_rad = Solver(m_rad, SolverConfig(device=device, precision="float64")).run()
    dt_rad = time.perf_counter() - t0
    r_py = Solver(m_py, SolverConfig(device=device, precision="float64")).run()

    pos_diff = float(np.max(np.abs(r_rad.x - r_py.x)))
    vm_rel = float(np.max(np.abs(r_rad.cell_fields["von_mises"] - r_py.cell_fields["von_mises"]))) / 314.0e6
    ep_rel = float(np.max(np.abs(r_rad.cell_fields["eff_plastic_strain"] - r_py.cell_fields["eff_plastic_strain"])))
    e_rad = r_rad.energy_history.records[-1]
    e_py = r_py.energy_history.records[-1]
    ie_rel = abs(e_rad.internal_energy - e_py.internal_energy) / max(abs(e_py.internal_energy), 1.0)
    ke_rel = abs(e_rad.kinetic_energy - e_py.kinetic_energy) / max(abs(e_py.kinetic_energy), 1.0)
    hg_rel = abs(e_rad.hourglass_energy - e_py.hourglass_energy) / max(abs(e_py.hourglass_energy), 1.0)

    Lf = float(r_rad.x[:, 2].max() - r_rad.x[:, 2].min()) * 1000.0
    Rf = float(np.hypot(r_rad.x[:, 0], r_rad.x[:, 1]).max()) * 1000.0
    print(
        f"[M2 .rad vs M1 {device}] cyc={r_rad.cycles} elapsed={dt_rad:.3f}s "
        f"Lf={Lf:.3f}mm Rf={Rf:.3f}mm pos_diff={pos_diff:.3e} ie_rel={ie_rel:.3e} "
        f"ke_rel={ke_rel:.3e} hg_rel={hg_rel:.3e} vm_rel={vm_rel:.3e} ep_rel={ep_rel:.3e}"
    )
    assert r_rad.status_code == STATUS_OK and r_py.status_code == STATUS_OK
    assert r_rad.reached_t_end and r_py.reached_t_end
    assert not r_rad.terminated_by_max_cycles
    assert abs(r_rad.final_time - 8.0e-5) < 1e-11
    assert r_rad.cycles == r_py.cycles
    assert pos_diff < 1e-10
    assert ie_rel < 1e-10
    assert ke_rel < 1e-10
    assert hg_rel < 1e-10
    assert vm_rel < 1e-10
    assert ep_rel < 1e-10


@pytest.mark.native
@pytest.mark.slow
@pytest.mark.skipif(
    not (OC_ROOT / "exec" / "starter_win64.exe").exists(),
    reason="OpenCourant binary unavailable",
)
def test_m2_taylor_bar_opencourant_crosscheck(tmp_path: Path) -> None:
    """Run the EXACT same UNMODIFIED Taylor bar .rad deck in native OpenCourant and miniexp."""
    sp, ep = write_taylor_bar_rad(tmp_path)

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

    r1 = subprocess.run(
        [str(exec_dir / "starter_win64.exe"), "-i", sp.name],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 0, f"OpenCourant starter failed:\n{r1.stdout[-1000:]}"

    t0 = time.perf_counter()
    r2 = subprocess.run(
        [str(exec_dir / "engine_win64.exe"), "-i", ep.name],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    oc_elapsed = time.perf_counter() - t0
    assert r2.returncode == 0, f"OpenCourant engine failed:\n{r2.stdout[-1000:]}"

    oc_out_text = (tmp_path / "taylor_bar_0001.out").read_text(errors="replace")
    assert "NORMAL TERMINATION" in oc_out_text, "OpenCourant did not terminate normally"

    anim_files = list(tmp_path.glob("taylor_barA*"))
    assert anim_files, "No OpenCourant ANIM files produced"
    anim = max(anim_files, key=lambda p: int(p.name.rsplit("A", 1)[-1]))
    r3 = subprocess.run(
        [str(exec_dir / "anim_to_vtk_win64.exe"), anim.name],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r3.returncode == 0
    vlines = r3.stdout.splitlines()
    oc_time = -1.0
    oc_Lf = oc_Rf = 0.0
    m_me = load_rad(sp, ep)
    n_rod = m_me.num_nodes
    for i, ln in enumerate(vlines):
        if ln.startswith("TIME ") and i + 1 < len(vlines):
            oc_time = float(vlines[i + 1].strip())
        if ln.startswith("POINTS"):
            npts = int(ln.split()[1])
            vals = []
            j = i + 1
            while len(vals) < 3 * npts and j < len(vlines):
                vals.extend(float(x) for x in vlines[j].split())
                j += 1
            pts = np.array(vals[: 3 * npts]).reshape(npts, 3)[:n_rod]
            oc_Lf = float(pts[:, 2].max() - pts[:, 2].min()) * 1000.0
            oc_Rf = float(np.hypot(pts[:, 0], pts[:, 1]).max()) * 1000.0
            break
    assert abs(oc_time - 8.0e-5) < 1.0e-6, f"Unexpected OpenCourant ANIM TIME={oc_time}"

    # Extract OpenCourant T01 energy history for cross-check
    r4 = subprocess.run(
        [str(exec_dir / "th_to_csv_win64.exe"), "taylor_barT01"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r4.returncode == 0, f"th_to_csv failed: {r4.stdout}\n{r4.stderr}"
    with (tmp_path / "taylor_barT01.csv").open("r", encoding="utf-8") as fp:
        t01_rows = list(csv.DictReader(fp))
    assert t01_rows
    oc_t_last = float(t01_rows[-1]["time"])
    oc_ie = float(t01_rows[-1]["INTERNAL ENERGY"])
    oc_ke = float(t01_rows[-1]["KINETIC ENERGY"])
    oc_hg = float(t01_rows[-1]["HOURGLASS ENERGY"])
    # M07: require finite T01 energies and time alignment within /TFILE cadence (2e-6 s)
    assert all(math.isfinite(v) for v in (oc_t_last, oc_ie, oc_ke, oc_hg))
    assert abs(oc_t_last - 8.0e-5) <= 2.5e-6, f"T01 last time misaligned: {oc_t_last}"
    assert oc_ie > 0.0 and oc_ke >= 0.0

    t1 = time.perf_counter()
    r_me = Solver(m_me, SolverConfig(device="auto", precision="float64")).run()
    me_elapsed = time.perf_counter() - t1
    assert r_me.status_code == STATUS_OK
    assert r_me.reached_t_end
    assert not r_me.terminated_by_max_cycles
    assert abs(r_me.final_time - 8.0e-5) < 1e-11
    assert abs(oc_time - r_me.final_time) < 1.0e-6

    me_Lf = float(r_me.x[:, 2].max() - r_me.x[:, 2].min()) * 1000.0
    me_Rf = float(np.hypot(r_me.x[:, 0], r_me.x[:, 1]).max()) * 1000.0
    me_rec = r_me.energy_history.records[-1]
    oc_dL, oc_dR = 32.4 - oc_Lf, oc_Rf - 3.2
    me_dL, me_dR = 32.4 - me_Lf, me_Rf - 3.2
    assert oc_dL > 0.0 and oc_dR > 0.0
    print(
        f"[M2 OpenCourant vs miniexp] "
        f"OC(Isolid=24, t_anim={oc_time:.3e}s, t_th={oc_t_last:.3e}s): "
        f"Lf={oc_Lf:.3f}mm dL={oc_dL:.3f}mm Rf={oc_Rf:.3f}mm dR={oc_dR:.3f}mm "
        f"IE={oc_ie:.2f}J KE={oc_ke:.2f}J HG={oc_hg:.2f}J t={oc_elapsed:.2f}s | "
        f"miniexp({r_me.device}, t={r_me.final_time:.3e}s): "
        f"Lf={me_Lf:.3f}mm dL={me_dL:.3f}mm Rf={me_Rf:.3f}mm dR={me_dR:.3f}mm "
        f"IE={me_rec.internal_energy:.2f}J KE={me_rec.kinetic_energy:.2f}J "
        f"HG={me_rec.hourglass_energy:.2f}J t={me_elapsed:.2f}s"
    )
    assert abs(me_dL - oc_dL) / oc_dL < 0.02
    assert abs(me_dR - oc_dR) / oc_dR < 0.02
    # Note: OC Isolid=24 HEPH stores 0 HG while miniexp combined FB shifts ~2.8J into HG
    assert abs((me_rec.internal_energy + me_rec.hourglass_energy) - (oc_ie + oc_hg)) / (oc_ie + oc_hg) < 0.05
    assert abs(me_rec.kinetic_energy - oc_ke) < 0.5
