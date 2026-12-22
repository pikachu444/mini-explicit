# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M2 tests: strict Radioss .rad reader, adversarial cards, M1 parity, and OpenCourant cross-check."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pytest

from examples.taylor_bar.mesh import build_taylor_bar_model
from examples.taylor_bar.run_taylor_bar import write_taylor_bar_rad
from miniexp import ElasticMaterial, Solver, SolverConfig
from miniexp.io.rad import _parse_row_floats, _parse_row_ints, load_rad

OC_ROOT = Path(r"C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant")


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


def test_m2_rad_adversarial_parsing(tmp_path: Path) -> None:
    """Astra M2 blocker regressions: packed fixed-width, whitespace ints, fractional IDs, unsupported opts."""
    # Packed 20-char adjacent fields with no whitespace separator
    vals = _parse_row_floats("        1100000000000.300000000000000000", count=2, width=20)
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

    # Reject unsupported /INIVEL/ROT
    bad_iv = tmp_path / "badiv_0000.rad"
    bad_iv.write_text(
        "/BEGIN\nbad\n2026 0\nkg m s\nkg m s\n/NODE\n1 0 0 0\n/INIVEL/ROT/1\nr\n0 0 1 1\n/END\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="subtype"):
        load_rad(bad_iv)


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
    e_rad = r_rad.energy_history.records[-1]
    e_py = r_py.energy_history.records[-1]
    ie_rel = abs(e_rad.internal_energy - e_py.internal_energy) / max(abs(e_py.internal_energy), 1.0)
    ke_rel = abs(e_rad.kinetic_energy - e_py.kinetic_energy) / max(abs(e_py.kinetic_energy), 1.0)

    Lf = float(r_rad.x[:, 2].max() - r_rad.x[:, 2].min()) * 1000.0
    Rf = float(np.hypot(r_rad.x[:, 0], r_rad.x[:, 1]).max()) * 1000.0
    print(
        f"[M2 .rad vs M1 {device}] cyc={r_rad.cycles} elapsed={dt_rad:.3f}s "
        f"Lf={Lf:.3f}mm Rf={Rf:.3f}mm pos_diff={pos_diff:.3e} ie_rel={ie_rel:.3e} ke_rel={ke_rel:.3e}"
    )
    assert r_rad.cycles == r_py.cycles
    assert pos_diff < 1e-10
    assert ie_rel < 1e-10
    assert ke_rel < 1e-10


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

    anim = sorted(tmp_path.glob("taylor_barA*"))[-1]
    r3 = subprocess.run(
        [str(exec_dir / "anim_to_vtk_win64.exe"), anim.name],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert r3.returncode == 0
    vlines = r3.stdout.splitlines()
    oc_Lf = oc_Rf = 0.0
    m_me = load_rad(sp, ep)
    n_rod = m_me.num_nodes
    for i, ln in enumerate(vlines):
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

    t1 = time.perf_counter()
    r_me = Solver(m_me, SolverConfig(device="auto", precision="float64")).run()
    me_elapsed = time.perf_counter() - t1
    me_Lf = float(r_me.x[:, 2].max() - r_me.x[:, 2].min()) * 1000.0
    me_Rf = float(np.hypot(r_me.x[:, 0], r_me.x[:, 1]).max()) * 1000.0
    oc_dL, oc_dR = 32.4 - oc_Lf, oc_Rf - 3.2
    me_dL, me_dR = 32.4 - me_Lf, me_Rf - 3.2
    assert oc_dL > 0.0 and oc_dR > 0.0
    print(
        f"[M2 OpenCourant vs miniexp] "
        f"OC(Isolid=24): Lf={oc_Lf:.3f}mm dL={oc_dL:.3f}mm Rf={oc_Rf:.3f}mm dR={oc_dR:.3f}mm t={oc_elapsed:.2f}s | "
        f"miniexp({r_me.device}): Lf={me_Lf:.3f}mm dL={me_dL:.3f}mm Rf={me_Rf:.3f}mm dR={me_dR:.3f}mm t={me_elapsed:.2f}s"
    )
    assert abs(me_dL - oc_dL) / oc_dL < 0.02
    assert abs(me_dR - oc_dR) / oc_dR < 0.02
