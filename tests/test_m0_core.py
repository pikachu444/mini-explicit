"""M0 tests: free-flight conservation, precision switch, VTK/energy output, and audit regressions."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import warp as wp

from miniexp import (
    STATUS_MAX_CYCLES,
    STATUS_OK,
    Model,
    OutputRequest,
    Solver,
    SolverConfig,
    get_precision,
)


def _make_free_flight_model(
    n: int = 100,
    v0: tuple[float, float, float] = (10.0, -5.0, 2.5),
    t_end: float = 0.1,
    dt: float = 1e-3,
    output_dir: Path | None = None,
) -> Model:
    rng = np.random.default_rng(42)
    coords = rng.uniform(-1.0, 1.0, size=(n, 3))
    masses = rng.uniform(0.5, 3.0, size=n)

    m = Model(title="m0_free_flight")
    nidx = m.add_nodes(coords)
    m.add_point_mass(nidx, masses)
    m.add_inivel(nidx, vx=v0[0], vy=v0[1], vz=v0[2])
    m.output = OutputRequest(
        t_end=t_end,
        dt_init=dt,
        dt_max=dt,
        dt_history=0.02,
        dt_vtk=0.05 if output_dir is not None else None,
        output_dir=str(output_dir) if output_dir is not None else None,
    )
    return m


def test_cuda_availability_optional() -> None:
    wp.init()
    if os.environ.get("MINIEXP_REQUIRE_CUDA") == "1":
        assert wp.is_cuda_available()
    assert "cpu" in [str(d) for d in wp.get_devices()]


def test_m0_free_flight_conservation(device: str, tmp_path: Path) -> None:
    v0 = (10.0, -5.0, 2.5)
    t_end = 0.1
    dt = 1e-3
    model = _make_free_flight_model(n=100, v0=v0, t_end=t_end, dt=dt, output_dir=tmp_path)
    solver = Solver(model, SolverConfig(device=device, precision="float64"))

    # Independent reference from model inputs (guards against aliased views)
    mass_ref = model.point_masses[0].masses
    p_ref = np.sum(mass_ref) * np.array(v0, dtype=np.float64)
    ke_ref = 0.5 * float(np.sum(mass_ref)) * float(np.dot(v0, v0))

    p0 = solver.compute_linear_momentum()
    ke0 = solver.compute_kinetic_energy()
    res = solver.run()
    p1 = solver.compute_linear_momentum()
    ke1 = res.energy_history.records[-1].kinetic_energy

    assert not np.shares_memory(p0, p1)
    assert res.device == device
    assert res.cycles == 100
    assert res.status_code == STATUS_OK
    assert res.reached_t_end
    assert res.termination_reason == "completed"
    assert not res.terminated_by_max_cycles
    assert abs(res.final_time - t_end) < 1e-12

    mom_rel_err = np.linalg.norm(p1 - p_ref) / np.linalg.norm(p_ref)
    ke_rel_err = abs(ke1 - ke_ref) / ke_ref
    expected_x = res.x0 + np.array(v0) * res.final_time
    pos_err = np.max(np.abs(res.x - expected_x))

    print(
        f"[M0 {device} f64] cycles={res.cycles} mom_err={mom_rel_err:.3e} "
        f"ke_err={ke_rel_err:.3e} pos_err={pos_err:.3e}"
    )
    assert mom_rel_err < 1e-12
    assert ke_rel_err < 1e-12
    assert pos_err < 1e-12
    assert abs(res.energy_history.records[-1].energy_ratio - 1.0) < 1e-12

    # Device residency check
    assert str(solver.x.device) == device
    assert str(solver.v.device) == device
    assert str(solver.f.device) == device
    assert str(solver.dt_min_buf.device) == device

    # VTK & CSV outputs
    assert res.vtk_pvd_path is not None and res.vtk_pvd_path.exists()
    assert res.energy_csv_path is not None and res.energy_csv_path.exists()
    pvd_root = ET.parse(res.vtk_pvd_path).getroot()
    datasets = pvd_root.findall("./Collection/DataSet")
    assert len(datasets) >= 3
    for ds in datasets:
        vtu_path = res.vtk_pvd_path.parent / ds.attrib["file"]
        assert vtu_path.exists()
        vtu_root = ET.parse(vtu_path).getroot()
        assert vtu_root.tag == "VTKFile"
        piece = vtu_root.find("./UnstructuredGrid/Piece")
        assert piece is not None
        assert piece.attrib["NumberOfPoints"] == "100"
        assert piece.attrib["NumberOfCells"] == "100"

    csv_lines = res.energy_csv_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(csv_lines) >= 6
    assert csv_lines[0].startswith("cycle,time,dt,kinetic_energy")


def test_m0_free_flight_float32(device: str) -> None:
    v0 = (10.0, -5.0, 2.5)
    model = _make_free_flight_model(n=64, v0=v0, t_end=0.1, dt=1e-3)
    solver = Solver(model, SolverConfig(device=device, precision="float32"))
    mass_ref = model.point_masses[0].masses
    p_ref = np.sum(mass_ref) * np.array(v0, dtype=np.float64)
    ke_ref = 0.5 * float(np.sum(mass_ref)) * float(np.dot(v0, v0))

    p0 = solver.compute_linear_momentum()
    res = solver.run()
    p1 = solver.compute_linear_momentum()
    ke1 = res.energy_history.records[-1].kinetic_energy

    assert not np.shares_memory(p0, p1)
    mom_rel_err = np.linalg.norm(p1 - p_ref) / np.linalg.norm(p_ref)
    ke_rel_err = abs(ke1 - ke_ref) / ke_ref
    expected_x = res.x0 + np.array(v0) * res.final_time
    pos_err = np.max(np.abs(res.x - expected_x))

    print(
        f"[M0 {device} f32] cycles={res.cycles} mom_err={mom_rel_err:.3e} "
        f"ke_err={ke_rel_err:.3e} pos_err={pos_err:.3e}"
    )
    assert res.precision == "float32"
    assert solver.x.dtype == wp.vec3f
    assert mom_rel_err < 1e-5
    assert ke_rel_err < 1e-5
    assert pos_err < 1e-4


def test_m0_constant_force_work_and_momentum_ownership(device: str) -> None:
    """Astra M0-02/M0-03 regression: independent momentum snapshots & external work."""
    m = Model("const_accel")
    m.add_node(0.0, 0.0, 0.0)
    m.add_point_mass([0], [1.0])
    m.add_inivel([0], vx=1.0)
    m.add_load([0], fx=2.0)
    m.output = OutputRequest(t_end=0.25, dt_init=0.1, dt_max=0.1)

    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    p0 = solver.compute_linear_momentum()
    p0_saved = p0.copy()
    res = solver.run()
    p1 = solver.compute_linear_momentum()

    # p0 must NOT have been mutated by second call on CPU
    assert np.allclose(p0, p0_saved, atol=0.0, rtol=0.0)
    assert np.allclose(p1, [1.45, 0.0, 0.0], atol=1e-12)  # v at staggered t=0.225
    assert abs(res.x[0, 0] - 0.3125) < 1e-12  # exact x(0.25) = 0 + 1*0.25 + 0.5*2*0.25^2
    rec = res.energy_history.records[-1]
    assert rec.external_work > 0.0
    assert abs(rec.external_work - 2.0 * 0.3125) < 1e-12


@pytest.mark.slow
def test_m0_large_f32_diagnostic_reduction(device: str) -> None:
    """Astra M0-07 regression: float64 diagnostic accumulators stay accurate in float32."""
    n = 100_000
    m = Model("diag_f32")
    nidx = np.arange(n, dtype=np.int32)
    m.add_nodes(np.zeros((n, 3), dtype=np.float64))
    m.add_point_mass(nidx, 1.0)
    m.add_inivel(nidx, vx=0.1)
    m.output = OutputRequest(t_end=0.0)

    solver = Solver(m, SolverConfig(device=device, precision="float32"))
    mom = solver.compute_linear_momentum()
    ke = solver.compute_kinetic_energy()
    v_np = np.array(solver.v.numpy(), dtype=np.float64, copy=True)
    mom_ref = np.sum(v_np, axis=0)
    ke_ref = 0.5 * np.sum(v_np * v_np)

    assert np.linalg.norm(mom - mom_ref) / np.linalg.norm(mom_ref) < 1e-10
    assert abs(ke - ke_ref) / ke_ref < 1e-10


def test_m0_validation_and_bc_projection() -> None:
    """Astra M0-01/M0-04/M0-05/M0-06/M0-08 regressions."""
    # Invalid load index
    m1 = Model("bad_load")
    m1.add_node(0.0, 0.0, 0.0)
    m1.add_point_mass([0], [1.0])
    m1.add_load([-1], fx=1.0)
    with pytest.raises(ValueError):
        m1.validate()

    # Invalid rwall index
    m2 = Model("bad_rwall")
    m2.add_node(0.0, 0.0, 0.0)
    m2.add_point_mass([0], [1.0])
    m2.add_rwall((0, 0, 0), (0, 0, 1), node_indices=[5])
    with pytest.raises(ValueError):
        m2.validate()

    # Negative mass
    m3 = Model("bad_mass")
    m3.add_node(0.0, 0.0, 0.0)
    m3.add_point_mass([0], [-1.0])
    with pytest.raises(ValueError):
        m3.validate()

    # Non-finite t_end & zero dt_init
    m4 = Model("bad_dt")
    m4.add_node(0.0, 0.0, 0.0)
    m4.add_point_mass([0], [1.0])
    m4.output = OutputRequest(t_end=float("nan"))
    with pytest.raises(ValueError):
        m4.validate()
    m4.output = OutputRequest(t_end=1.0, dt_init=0.0)
    with pytest.raises(ValueError):
        m4.validate()

    # Constrained initial velocity must be projected to zero BEFORE initial KE
    m5 = Model("bc_inivel")
    m5.add_node(0.0, 0.0, 0.0)
    m5.add_point_mass([0], [1.0])
    m5.add_bc([0], fix_x=True)
    m5.add_inivel([0], vx=1.0)
    m5.output = OutputRequest(t_end=0.1, dt_init=0.05)
    r5 = Solver(m5, SolverConfig(device="cpu")).run()
    assert r5.energy_history.records[0].kinetic_energy == 0.0
    assert r5.energy_history.records[-1].kinetic_energy == 0.0

    # dt_init > dt_max must respect dt_max
    m6 = Model("dt_cap")
    m6.add_node(0.0, 0.0, 0.0)
    m6.add_point_mass([0], [1.0])
    m6.output = OutputRequest(t_end=1.0, dt_init=1.0, dt_max=0.1, max_cycles=3)
    r6 = Solver(m6, SolverConfig(device="cpu")).run()
    assert r6.cycles == 3
    assert r6.status_code == STATUS_MAX_CYCLES
    assert r6.terminated_by_max_cycles
    assert not r6.reached_t_end
    assert r6.termination_reason == "max_cycles"
    assert abs(r6.final_time - 0.3) < 1e-12


def test_m0_cli_status_exit_codes(tmp_path: Path) -> None:
    """R04 regression: CLI distinguishes COMPLETED (exit 0) vs STOPPED max_cycles (exit 2)."""
    from examples.taylor_bar.run_taylor_bar import write_taylor_bar_rad

    sp, ep = write_taylor_bar_rad(tmp_path)
    # Override engine to very short run (5e-7 s -> ~8 cycles) for fast CLI test
    ep.write_text("/RUN/taylor_bar/1\n  5.000000000000e-07\n/PRINT/-100\n/END\n", encoding="utf-8")
    runner = Path(__file__).resolve().parent.parent / "examples" / "run_solver.py"

    p_ok = subprocess.run(
        [sys.executable, str(runner), str(sp), str(ep), "--device", "cpu"],
        capture_output=True,
        text=True,
    )
    assert p_ok.returncode == 0, f"CLI normal failed: {p_ok.stdout}\n{p_ok.stderr}"
    ok_lines = p_ok.stdout.splitlines()
    assert any(ln.startswith("COMPLETED |") for ln in ok_lines), p_ok.stdout
    assert "status=0 (completed)" in p_ok.stdout
    assert "W_rwall_n=" in p_ok.stdout
    assert "bal_ratio=" in p_ok.stdout

    p_stop = subprocess.run(
        [sys.executable, str(runner), str(sp), str(ep), "--device", "cpu", "--max-cycles", "2"],
        capture_output=True,
        text=True,
    )
    assert p_stop.returncode == 2, f"CLI max_cycles unexpected rc={p_stop.returncode}: {p_stop.stdout}\n{p_stop.stderr}"
    stop_lines = p_stop.stdout.splitlines()
    assert any(ln.startswith("STOPPED |") for ln in stop_lines), p_stop.stdout
    assert "status=3 (max_cycles)" in p_stop.stdout

    # M04 regression: invalid CLI arg (--max-cycles -1) emits FAILED banner without traceback
    p_bad = subprocess.run(
        [sys.executable, str(runner), str(sp), str(ep), "--device", "cpu", "--max-cycles", "-1"],
        capture_output=True,
        text=True,
    )
    assert p_bad.returncode == 1
    assert any(ln.startswith("FAILED |") for ln in p_bad.stderr.splitlines()), p_bad.stderr
    assert "Traceback" not in p_bad.stderr

    # L02 regression: tiny positive early-stop time still writes final VTU frame
    m_tiny = Model("tiny_stop")
    m_tiny.add_node(0.0, 0.0, 0.0)
    m_tiny.add_point_mass([0], [1.0])
    m_tiny.output = OutputRequest(
        t_end=1.0, dt_init=5e-13, dt_max=5e-13, max_cycles=1, dt_vtk=1e-13, output_dir=str(tmp_path / "tiny")
    )
    r_tiny = Solver(m_tiny, SolverConfig(device="cpu")).run()
    assert r_tiny.vtk_pvd_path is not None
    pvd_ds = ET.parse(r_tiny.vtk_pvd_path).getroot().findall("./Collection/DataSet")
    assert len(pvd_ds) == 2


@pytest.mark.host
def test_m0_precision_env_switch() -> None:
    env = os.environ.copy()
    env["MINIEXP_PRECISION"] = "float32"
    code = (
        "import warp as wp, numpy as np, miniexp; "
        "p = miniexp.get_precision(); "
        "assert p.name == 'float32' and p.wp_float == wp.float32 and p.np_float == np.float32; "
        "print('ENV_OK', p.name)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ENV_OK float32" in proc.stdout

    env["MINIEXP_PRECISION"] = "float64"
    code64 = (
        "import warp as wp, numpy as np, miniexp; "
        "p = miniexp.get_precision(); "
        "assert p.name == 'float64' and p.wp_float == wp.float64 and p.np_float == np.float64; "
        "print('ENV_OK', p.name)"
    )
    proc64 = subprocess.run(
        [sys.executable, "-c", code64],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ENV_OK float64" in proc64.stdout
    assert get_precision("float64").np_float == np.float64
