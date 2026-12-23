# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase C infrastructure tests: layering, Warp-free pre-check, resources, and commercial units."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import pytest

from miniexp import (
    ElasticMaterial,
    EnergyHistory,
    JohnsonCookFailure,
    JohnsonCookMaterial,
    Model,
    OutputRequest,
    Part,
    Property,
    SolidProperty,
    Solver,
    SolverConfig,
    estimate_model_memory,
    plan_execution,
)
from miniexp.elements import get_element_handler
from miniexp.io.rad import load_rad
from miniexp.io.units import resolve_unit_scale
from miniexp.resources import DeviceMemoryInfo, HostMemoryInfo, is_consumer_fp64_gpu

REPO_ROOT = Path(__file__).resolve().parent.parent


def _imports_in_file(path: Path) -> List[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
    return found


def test_phase_c_one_way_layering_and_warp_free_ir() -> None:
    """Enforce AGENTS.md §2 dependency order via AST inspection."""
    model_dir = REPO_ROOT / "miniexp" / "model"
    assert model_dir.is_dir()
    assert not (REPO_ROOT / "miniexp" / "model.py").exists()
    for py in model_dir.glob("*.py"):
        imports = _imports_in_file(py)
        for mod in imports:
            assert not mod.startswith("warp"), f"{py.name} must not import warp (got {mod})"
            for higher in ("miniexp.materials", "miniexp.elements", "miniexp.contact", "miniexp.solver", "miniexp.io"):
                assert not mod.startswith(higher), f"{py.name} violates layering by importing {mod}"

    solver_imports = _imports_in_file(REPO_ROOT / "miniexp" / "solver.py")
    assert not any(m.startswith("miniexp.io") for m in solver_imports), (
        f"solver.py must not import miniexp.io: {solver_imports}"
    )

    res_imports = _imports_in_file(REPO_ROOT / "miniexp" / "resources.py")
    top_level_tree = ast.parse((REPO_ROOT / "miniexp" / "resources.py").read_text(encoding="utf-8"))
    for node in top_level_tree.body:
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith("warp") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("warp")
    assert res_imports is not None


def test_phase_c_warp_free_import_guard() -> None:
    """Verify miniexp.model and miniexp.resources estimator import cleanly without Warp."""
    code = (
        "import sys; sys.modules['warp'] = None; "
        "from miniexp.model import Model, SolidProperty, Property, EnergyHistory; "
        "from miniexp.resources import estimate_model_memory, query_host_memory; "
        "m = Model('no_warp'); m.add_nodes([[0,0,0],[1,0,0]]); "
        "est = estimate_model_memory(m, [], 'float64'); "
        "assert est.total_bytes > 0; "
        "h = query_host_memory(); assert h.total_bytes > 0; "
        "print('OK', est.total_bytes, h.total_bytes)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "OK " in proc.stdout


def test_phase_c_handler_stateless_and_rot_bc_rejected() -> None:
    """Verify Hex8Handler leak fix, Property base class, OutputSink injection, and rot BC fail-fast."""
    prop = SolidProperty(prop_id=1, name="s")
    assert isinstance(prop, Property) and prop.prop_type == "solid" and prop.itetra4 == 0

    m = Model("single_hex")
    m.add_nodes([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ])
    m.add_property(prop)
    m.add_material(ElasticMaterial(mat_id=1, name="el", rho=7800.0, E=2e11, nu=0.3))
    m.add_part(Part(part_id=1, name="p", property_id=1, material_id=1))
    m.add_elements("hex8", part_id=1, conn=[[0, 1, 2, 3, 4, 5, 6, 7]])
    m.add_inivel([4, 5, 6, 7], vz=-1.0)
    m.output = OutputRequest(t_end=1e-4, dt_max=1e-5, dt_vtk=5e-5, max_cycles=5)

    class _MemorySink:
        def __init__(self) -> None:
            self.frames: List[float] = []
            self.finalized = False

        def write_frame(
            self,
            step_index: int,
            time: float,
            points: np.ndarray,
            cell_blocks: Sequence[tuple[str, np.ndarray]] = (),
            point_data: Optional[Dict[str, np.ndarray]] = None,
            cell_data: Optional[Dict[str, np.ndarray]] = None,
        ) -> None:
            self.frames.append(time)

        def finalize(self, history: EnergyHistory):
            self.finalized = True
            return None, None

    sink = _MemorySink()
    solver = Solver(m, SolverConfig(device="cpu", precision="float64"))
    handler = get_element_handler("hex8")
    assert not hasattr(handler, "_nodes_cache")
    assert handler.nodes_per_elem == 8
    assert handler.has_rotational_dofs is False
    assert all(bs._x0_init is None for _, bs in solver.block_states)
    res = solver.run(output_sink=sink)
    assert sink.finalized and len(sink.frames) >= 2 and res.cycles == 5

    # Rotational BC via Python API must fail fast (never silently ignored)
    m_rot = Model("rot_bc")
    m_rot.add_nodes([[0, 0, 0]])
    m_rot.add_point_mass([0], [1.0])
    m_rot.add_bc([0], fix_rx=True)
    with pytest.raises(ValueError, match="Rotational boundary conditions"):
        Solver(m_rot, SolverConfig(device="cpu"))


def test_phase_c_resource_planning_no_silent_downgrade() -> None:
    """Verify byte scaling, GPU->CPU fallback preserving precision, and explicit OOM errors."""
    m = Model("res_test")
    coords = np.zeros((1000, 3), dtype=np.float64)
    m.add_nodes(coords)
    m.add_point_mass(np.arange(1000), np.ones(1000))
    est64 = estimate_model_memory(m, [], "float64")
    est32 = estimate_model_memory(m, [], "float32")
    assert est64.total_bytes > est32.total_bytes

    assert is_consumer_fp64_gpu("NVIDIA GeForce RTX 3060 Laptop GPU")
    assert not is_consumer_fp64_gpu("NVIDIA A100-SXM4-80GB")

    tiny_gpu = DeviceMemoryInfo("cuda:0", "NVIDIA GeForce RTX 3060 Laptop GPU", True, 64_000, 64_000, 86, 30)
    big_host = HostMemoryInfo(total_bytes=16 * 1024**3, available_bytes=8 * 1024**3)
    tiny_host = HostMemoryInfo(total_bytes=32_000, available_bytes=32_000)

    # Auto mode falls back to CPU keeping exact float64 precision
    with pytest.warns(ResourceWarning, match="Falling back to CPU RAM"):
        plan = plan_execution(
            m, [], device="auto", precision="float64", memory_buffer_frac=0.15,
            _device_mem_override=tiny_gpu, _host_mem_override=big_host,
        )
    assert plan.selected_device == "cpu"
    assert plan.fell_back_to_cpu is True
    assert plan.precision == "float64"

    # Explicit cuda:0 raises MemoryError instead of silently falling back
    with pytest.raises(MemoryError, match="Insufficient memory"):
        plan_execution(
            m, [], device="cuda:0", precision="float64", memory_buffer_frac=0.15,
            _device_mem_override=tiny_gpu, _host_mem_override=big_host,
        )

    # Insufficient host RAM also raises MemoryError
    with pytest.raises(MemoryError, match="Insufficient"):
        plan_execution(
            m, [], device="auto", precision="float64", memory_buffer_frac=0.15,
            _device_mem_override=tiny_gpu, _host_mem_override=tiny_host,
        )

    # Consumer GPU advisory when model fits
    big_gpu = DeviceMemoryInfo("cuda:0", "NVIDIA GeForce RTX 3060 Laptop GPU", True, 6 * 1024**3, 5 * 1024**3, 86, 30)
    ok_plan = plan_execution(
        m, [], device="cuda:0", precision="float64",
        _device_mem_override=big_gpu, _host_mem_override=big_host,
    )
    assert ok_plan.selected_device == "cuda:0" and ok_plan.precision == "float64"
    assert any("consumer GPU" in a for a in ok_plan.advisories)


def _write_scaled_deck(
    tmp_path: Path,
    name: str,
    in_units: tuple[str, str, str],
    work_units: tuple[str, str, str],
) -> tuple[Path, Path]:
    """Generate an identical physical cube impact deck expressed in `in_units`."""
    # Base physical quantities in SI (kg, m, s)
    si_to_in = resolve_unit_scale(("kg", "m", "s"), in_units)
    si_to_wk = resolve_unit_scale(("kg", "m", "s"), work_units)

    L = 0.01 * si_to_in.length
    rho = 7800.0 * si_to_in.density
    E = 200e9 * si_to_in.stress
    A = 300e6 * si_to_in.stress
    B = 400e6 * si_to_in.stress
    C = 5000.0 * si_to_in.strain_rate
    eps0 = 1.0 * si_to_in.strain_rate
    vz = -120.0 * si_to_in.velocity
    t_end = 1.0e-5 * si_to_wk.time

    nodes = [
        (0, 0, 0), (L, 0, 0), (L, L, 0), (0, L, 0),
        (0, 0, L), (L, 0, L), (L, L, L), (0, L, L),
    ]
    lines = [
        "#RADIOSS STARTER",
        "/BEGIN",
        name,
        "      2026         0",
        f"{in_units[0]:>20s}{in_units[1]:>20s}{in_units[2]:>20s}",
        f"{work_units[0]:>20s}{work_units[1]:>20s}{work_units[2]:>20s}",
        "/PART/1",
        "cube",
        "         1         1",
        "/PROP/SOLID/1",
        "solid",
        "        24         2",
        f"{1.5:20.6f}{0.06:20.6f}",
        "/MAT/LAW44/1",
        "steel_cs",
        f"{rho:20.12e}",
        f"{E:20.12e}{0.3:20.12e}",
        f"{A:20.12e}{B:20.12e}{0.4:20.12e}{0.0:20.12e}{0.0:20.12e}",
        f"{C:20.12e}{5.0:20.12e}{1:10d}",
        "/FAIL/JOHNSON/1",
        f"{0.2:20.12e}{0.3:20.12e}{-1.5:20.12e}{0.01:20.12e}{0.0:20.12e}",
        f"{eps0:20.12e}{0:10d}{1:10d}{0.0:20.12e}",
        "/NODE",
    ]
    for i, (x, y, z) in enumerate(nodes, start=1):
        lines.append(f"{i:10d}{x:20.12e}{y:20.12e}{z:20.12e}")
    lines += [
        "/BRICK/1",
        "         1         1         2         3         4         5         6         7         8",
        "/GRNOD/NODE/1",
        "bottom",
        "         1         2         3         4",
        "/GRNOD/NODE/2",
        "all",
        "         1         2         3         4         5         6         7         8",
        "/BCS/1",
        "fix_z",
        "   001 000         0         1",
        "/INIVEL/TRA/1",
        "vel",
        f"{0.0:20.12e}{0.0:20.12e}{vz:20.12e}{2:10d}",
        "/RWALL/PLANE/1",
        "wall",
        "         0         0         2         0",
        f"{0.0:20.6f}{'':20s}{0.0:20.6f}",
        f"{0.0:20.12e}{0.0:20.12e}{0.0:20.12e}",
        f"{0.0:20.12e}{0.0:20.12e}{L:20.12e}",
        "/END",
    ]
    sp = tmp_path / f"{name}_0000.rad"
    ep = tmp_path / f"{name}_0001.rad"
    sp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ep.write_text(f"/RUN/{name}/1\n{t_end:20.12e}\n/END\n", encoding="utf-8")
    return sp, ep


def test_phase_c_commercial_unit_invariance(tmp_path: Path) -> None:
    """Identical physics in consistent & auto-converted units must agree to < 1e-11 (float64)."""
    configs = [
        ("si", ("kg", "m", "s"), ("kg", "m", "s")),
        ("mg_mm_s", ("Mg", "mm", "s"), ("Mg", "mm", "s")),
        ("g_mm_ms", ("g", "mm", "ms"), ("g", "mm", "ms")),
        ("conv_si_to_mg", ("kg", "m", "s"), ("Mg", "mm", "s")),
        ("conv_g_to_si", ("g", "mm", "ms"), ("kg", "m", "s")),
    ]
    ref = None
    for name, in_u, wk_u in configs:
        sp, ep = _write_scaled_deck(tmp_path, name, in_u, wk_u)
        model = load_rad(sp, ep)
        res = Solver(model, SolverConfig(device="cpu", precision="float64")).run()
        to_si = resolve_unit_scale(wk_u, ("kg", "m", "s"))
        disp_si = (res.x - res.x0) * to_si.length
        vm_si = res.cell_fields["von_mises"] * to_si.stress
        ep_val = res.cell_fields["eff_plastic_strain"]
        dmg = res.cell_fields["damage"]
        ie_si = res.energy_history.records[-1].internal_energy * to_si.energy
        cur = (res.cycles, disp_si, vm_si, ep_val, dmg, ie_si)
        if ref is None:
            ref = cur
            assert vm_si[0] > 0.0 and ep_val[0] > 0.0 and dmg[0] > 0.0
        else:
            assert cur[0] == ref[0], f"{name}: cycle mismatch {cur[0]} vs {ref[0]}"
            assert np.max(np.abs(cur[1] - ref[1])) <= 1e-11 * max(1e-12, float(np.max(np.abs(ref[1]))))
            assert np.max(np.abs(cur[2] - ref[2])) <= 1e-11 * max(1.0, float(np.max(np.abs(ref[2]))))
            assert np.max(np.abs(cur[3] - ref[3])) <= 1e-11
            assert np.max(np.abs(cur[4] - ref[4])) <= 1e-11
            assert abs(cur[5] - ref[5]) <= 1e-11 * max(1.0, abs(ref[5]))
