# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Phase C infrastructure tests: layering, Warp-free pre-check, resources, and commercial units."""

from __future__ import annotations

import ast
import importlib.util
import os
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


@pytest.mark.host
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
    solver_kernel_imports = _imports_in_file(REPO_ROOT / "miniexp" / "_solver_kernels.py")
    assert not any(m.startswith("miniexp.io") for m in solver_kernel_imports), (
        f"_solver_kernels.py must not import miniexp.io: {solver_kernel_imports}"
    )

    res_imports = _imports_in_file(REPO_ROOT / "miniexp" / "resources.py")
    top_level_tree = ast.parse((REPO_ROOT / "miniexp" / "resources.py").read_text(encoding="utf-8"))
    for node in top_level_tree.body:
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith("warp") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("warp")
    assert res_imports is not None


@pytest.mark.host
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


@pytest.mark.host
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


def _assert_forward_options(node: ast.expr, location: str) -> None:
    assert isinstance(node, ast.Dict), f"{location} needs explicit Warp options"
    options = ast.literal_eval(node)
    for key in ("fuse_fp", "enable_backward"):
        assert options.get(key) is False, f"{location} must set {key}=False"


@pytest.mark.host
def test_warp_module_conventions() -> None:
    """Guard shared modules and the separate options of each unique module."""
    warp_modules: List[Path] = []
    for py in sorted(p for root in ("miniexp", "tests") for p in (REPO_ROOT / root).rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        rel = py.relative_to(REPO_ROOT).as_posix()
        decorators = [
            (node, dec, ast.unparse(dec.func if isinstance(dec, ast.Call) else dec))
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            for dec in node.decorator_list
        ]
        if not any(name in ("wp.kernel", "wp.func", "wp.struct") for _, _, name in decorators):
            continue
        warp_modules.append(py)
        has_future_annotations = any(
            isinstance(node, ast.ImportFrom)
            and node.module == "__future__"
            and any(alias.name == "annotations" for alias in node.names)
            for node in tree.body
        )
        assert not has_future_annotations, f"{rel} must not use 'from __future__ import annotations'"
        calls = [
            node.value for node in tree.body
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "wp.set_module_options"
        ]
        assert calls, f"{rel} must call wp.set_module_options at module scope"
        for call in calls:
            assert call.args, f"{rel} needs explicit module options"
            _assert_forward_options(call.args[0], rel)
        for node, dec, name in decorators:
            if name != "wp.kernel":
                continue
            loc = f"{rel}:{dec.lineno}"
            assert isinstance(dec, ast.Call), f"{loc} needs kernel options"
            kw = {arg.arg: arg.value for arg in dec.keywords}
            backward = kw.get("enable_backward")
            assert isinstance(backward, ast.Constant) and backward.value is False, loc
            module = kw.get("module")
            unique = isinstance(module, ast.Constant) and module.value == "unique"
            if node not in tree.body:
                assert unique, f"{loc} must use a unique module for a kernel closure"
            if unique:
                assert "module_options" in kw, f"{loc} needs explicit unique module options"
                _assert_forward_options(kw["module_options"], loc)
    sources = [p for p in warp_modules if p.is_relative_to(REPO_ROOT / "miniexp")]
    assert len(sources) >= 14, f"Expected >= 14 Warp source modules, found {len(sources)}"

    # Host-only modules must stay free of @wp.* decorators so host edits never invalidate CUDA PTX cache.
    host_only = (
        "miniexp/elements/hex8.py",
        "miniexp/elements/tet4.py",
        "miniexp/elements/shell4.py",
        "miniexp/elements/tri3.py",
        "miniexp/elements/_common.py",
        "miniexp/solver.py",
    )
    warp_rels = {p.relative_to(REPO_ROOT).as_posix() for p in warp_modules}
    for rel in host_only:
        assert rel not in warp_rels, f"Host-only module {rel} must not contain @wp.* decorators"


@pytest.mark.host
def test_warp_cache_denied_probe_falls_back_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An existing version directory may deny file creation even if mkdir succeeds."""
    import conftest

    version_dir = tmp_path / ".warp_cache" / conftest.wp.config.version
    version_dir.mkdir(parents=True)
    monkeypatch.setattr(conftest, "__file__", str(tmp_path / "tests" / "conftest.py"))
    monkeypatch.delenv("WARP_CACHE_PATH", raising=False)
    attempts: list[Path] = []

    def deny_probe(path: str | Path, *args: object, **kwargs: object) -> int:
        attempts.append(Path(path).parent)
        assert len(attempts) == 1, "cache probe retried after PermissionError"
        raise PermissionError("cache is read-only")

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", deny_probe)
        conftest._configure_warp_cache()
    assert attempts == [version_dir]
    assert "WARP_CACHE_PATH" not in os.environ


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("family", ["hex8", "tet4", "shell4", "qeph", "tri3"])
def test_unique_element_modules(device: str, precision: str, family: str) -> None:
    """Load real specializations and verify that geometry and mass are shared."""
    import warp as wp

    from miniexp.elements._hex8_kernels import _build_hex8_kernels
    from miniexp.elements._shell4_kernels import _build_shell4_kernels
    from miniexp.elements._shell4_qeph_kernels import _build_shell4_qeph_kernels
    from miniexp.elements._tet4_kernels import _build_tet4_kernels
    from miniexp.elements._tri3_kernels import _build_tri3_kernels
    from miniexp.precision import get_precision

    factory = {
        "hex8": _build_hex8_kernels,
        "tet4": _build_tet4_kernels,
        "shell4": _build_shell4_kernels,
        "qeph": _build_shell4_qeph_kernels,
        "tri3": _build_tri3_kernels,
    }[family]
    prec = get_precision(precision)
    args = (2, prec) if family == "tri3" else (prec,)
    elastic = factory("law01_elastic", None, *args)
    plastic = factory("law02_johnson_cook", "fail_plastic_strain", *args)
    for name in ("init_geom", "reassemble_active_mass"):
        assert elastic[name] is plastic[name], name
    assert elastic["internal_forces"].module is not plastic["internal_forces"].module
    for name, kernel in (
        ("init_geom", elastic["init_geom"]),
        ("reassemble_active_mass", elastic["reassemble_active_mass"]),
        ("elastic internal_forces", elastic["internal_forces"]),
        ("plastic with failure internal_forces", plastic["internal_forces"]),
    ):
        wp.load_module(module=kernel.module, device=device)
        assert kernel.module.options["fuse_fp"] is False, name
        assert kernel.module.options["enable_backward"] is False, name
        assert kernel.options["enable_backward"] is False, name


@pytest.mark.host
def test_manual_html_in_sync(tmp_path: Path) -> None:
    """Verify committed docs/manual.html matches fresh output of docs/build_manual.py."""
    script_path = REPO_ROOT / "docs" / "build_manual.py"
    spec = importlib.util.spec_from_file_location("build_manual_check", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    generated_path = mod.build_manual(tmp_path / "manual.html")
    generated = generated_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    committed = (REPO_ROOT / "docs" / "manual.html").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert generated == committed, "docs/manual.html is out of sync; run docs/build_manual.py"


@pytest.mark.host
def test_memory_estimator_fail_fast_and_parity() -> None:
    """Verify unknown law/failure raise KeyError and default estimator matches handlers."""
    from miniexp.model.entities import ElementBlock
    from miniexp.precision import get_precision
    from miniexp.resources import _default_block_bytes

    def _make_block(
        elem_type: str,
        law_type: str,
        failure_type: Optional[str],
    ) -> ElementBlock:
        from miniexp.model import ShellProperty
        from miniexp.model.entities import ELEM_NODE_COUNTS
        npe = ELEM_NODE_COUNTS[elem_type]
        prop = SolidProperty(prop_id=1, name="s")
        if elem_type in ("shell4", "tri3"):
            prop = ShellProperty(1, thickness=0.01, n_ipts=7,
                                 ishell=formulation if elem_type == "shell4" else 1)
        return ElementBlock(
            elem_type=elem_type, formulation=formulation,
            law_type=law_type,
            failure_type=failure_type,
            conn=np.zeros((2, npe), dtype=np.int32),
            part_ids=np.ones(2, dtype=np.int32),
            mat_ids=np.ones(2, dtype=np.int32),
            prop_ids=np.ones(2, dtype=np.int32),
            materials={1: ElasticMaterial(mat_id=1, name="el", rho=7800.0, E=2e11, nu=0.3)},
            properties={1: prop},
            elem_ids=np.array([1, 2], dtype=np.int64),
            failures={},
        )

    for elem_type, formulation in (("shell4", 2), ("tri3", 24)):
        block = _make_block(elem_type, "law01_elastic", None)
        with pytest.raises(ValueError, match="formulation"):
            _default_block_bytes(block, "float64")
        with pytest.raises(ValueError, match="formulation"):
            get_element_handler(elem_type).estimate_block_bytes(block, get_precision("float64"))

    for elem_type, formulation in (("shell4", 24), ("tri3", 1)):
        block = _make_block(elem_type, "law01_elastic", None)
        block.properties[1].n_ipts = 1.9
        with pytest.raises(ValueError, match="n_ipts"):
            _default_block_bytes(block, "float64")
        with pytest.raises(ValueError, match="n_ipts"):
            get_element_handler(elem_type).estimate_block_bytes(block, get_precision("float64"))

    for elem_type, formulation in (("hex8", 0), ("tet4", 0), ("shell4", 1), ("shell4", 24), ("tri3", 2)):
        handler = get_element_handler(elem_type)
        for prec_name in ("float64", "float32"):
            prec = get_precision(prec_name)
            for fail_type in (None, "none", "fail_plastic_strain", "fail_johnson_cook"):
                for law_type in ("law01_elastic", "law34_viscoelastic", "law42_hyperelastic", "law70_foam"):
                    blk = _make_block(elem_type, law_type, fail_type)
                    if law_type == "law42_hyperelastic":
                        from miniexp.model import HyperelasticMaterial
                        blk.materials = {
                            1: HyperelasticMaterial(
                                1, "ogden", 1000.0, nu=0.45,
                                ogden_terms=[(4e5, 2.0), (-1e5, -2.0)],
                            )
                        }
                    elif law_type == "law70_foam":
                        from miniexp.model import TabulatedFoamMaterial
                        blk.materials = {
                            1: TabulatedFoamMaterial(
                                1, "f", 100.0, E0=1e6, nu=0.0,
                                load_curve=(np.array([0.0, 0.5]), np.array([0.0, 1e5])),
                                unload_curve=(np.array([0.0, 0.5]), np.array([0.0, 5e4])),
                            )
                        }
                    assert _default_block_bytes(blk, prec_name) == handler.estimate_block_bytes(blk, prec)

        bad_law = _make_block(elem_type, "law99_unknown", None)
        with pytest.raises(KeyError, match="law99_unknown"):
            _default_block_bytes(bad_law, "float64")
        with pytest.raises(KeyError, match="law99_unknown"):
            handler.estimate_block_bytes(bad_law, get_precision("float64"))

        bad_fail = _make_block(elem_type, "law01_elastic", "fail_unknown")
        with pytest.raises(KeyError, match="fail_unknown"):
            _default_block_bytes(bad_fail, "float64")
        with pytest.raises(KeyError, match="fail_unknown"):
            handler.estimate_block_bytes(bad_fail, get_precision("float64"))


@pytest.mark.host
def test_state_col_tables_match_registries() -> None:
    """Verify IR state-column tables stay in exact sync with material/failure specs."""
    from miniexp.materials import MATERIAL_FACTORIES, get_material_spec
    from miniexp.materials.failure import FAILURE_FACTORIES, get_failure_spec
    from miniexp.model.materials import FAILURE_STATE_COLS, LAW_PLASTIC_STATE_COLS, LAW_STATE_COLS
    from miniexp.precision import get_precision

    prec = get_precision("float64")
    assert set(LAW_STATE_COLS) == set(MATERIAL_FACTORIES)
    assert set(LAW_PLASTIC_STATE_COLS) == set(MATERIAL_FACTORIES)
    for law_type in MATERIAL_FACTORIES:
        spec = get_material_spec(law_type, prec)
        assert spec.n_state == LAW_STATE_COLS[law_type]
        assert spec.n_plastic_state == LAW_PLASTIC_STATE_COLS[law_type]
        assert 0 <= LAW_PLASTIC_STATE_COLS[law_type] <= LAW_STATE_COLS[law_type]

    assert set(FAILURE_STATE_COLS) == set(FAILURE_FACTORIES)
    for fail_type in FAILURE_FACTORIES:
        assert get_failure_spec(fail_type, prec).n_fail_state == FAILURE_STATE_COLS[fail_type]


def test_material_aux_bytes_estimate_covers_packed_buffers() -> None:
    """Verify single-source aux estimator covers actual packed aux_f bytes for LAW36/70/42."""
    from miniexp.materials import get_material_spec
    from miniexp.model import HyperelasticMaterial, TabulatedFoamMaterial, TabulatedPlasticMaterial
    from miniexp.model.materials import estimate_material_table_bytes
    from miniexp.precision import get_precision

    mats = [
        TabulatedPlasticMaterial(
            1, "t36", 7800.0, E=2e11, nu=0.3,
            curves=[
                (1.0, np.array([0.0, 0.1, 0.2]), np.array([3e8, 4e8, 5e8])),
                (10.0, np.array([0.0, 0.15, 0.3]), np.array([3.5e8, 4.5e8, 5.5e8])),
            ],
        ),
        TabulatedFoamMaterial(
            1, "f70", 100.0, E0=1e6, nu=0.1,
            load_curve=(np.array([0.0, 0.2, 0.5]), np.array([0.0, 1e5, 3e5])),
            unload_curve=(np.array([0.0, 0.2, 0.5]), np.array([0.0, 5e4, 2e5])),
        ),
        HyperelasticMaterial(
            1, "h42", 1000.0, nu=0.45,
            ogden_terms=[(4e5, 2.0), (-1e5, -2.0), (5e4, 4.0)],
        ),
    ]
    for prec_name, fsize in (("float64", 8), ("float32", 4)):
        prec = get_precision(prec_name)
        for mat in mats:
            spec = get_material_spec(mat.law_type, prec)
            assert spec.pack_block_params is not None
            _arr, aux_f, _aux_i = spec.pack_block_params([mat], "cpu", prec)
            est = estimate_material_table_bytes({1: mat}, fsize)
            actual = int(aux_f.size) * fsize
            assert est >= actual, f"{mat.law_type}/{prec_name}: est={est} < actual={actual}"


@pytest.mark.host
def test_element_registry_import_failure_does_not_stick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _LOADED_DEFAULTS stays False if default handler loading fails mid-way.

    By design (fail-fast), subsequent lookups retry loading until all default
    handlers succeed cleanly.
    """
    import builtins
    import miniexp.elements as elems

    saved_handlers = dict(elems._ELEMENT_HANDLERS)
    saved_loaded = elems._LOADED_DEFAULTS
    real_import = builtins.__import__

    def _failing_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "miniexp.elements.tet4":
            raise RuntimeError("simulated tet4 import failure")
        return real_import(name, globals, locals, fromlist, level)

    try:
        elems._ELEMENT_HANDLERS.clear()
        elems._LOADED_DEFAULTS = False
        monkeypatch.setattr(builtins, "__import__", _failing_import)
        with pytest.raises(RuntimeError, match="simulated tet4 import failure"):
            elems.get_element_handler("tet4")
        assert elems._LOADED_DEFAULTS is False

        monkeypatch.setattr(builtins, "__import__", real_import)
        assert elems.get_element_handler("tet4").elem_type == "tet4"
        assert elems.get_element_handler("hex8").elem_type == "hex8"
        assert elems._LOADED_DEFAULTS is True
    finally:
        elems._ELEMENT_HANDLERS.clear()
        elems._ELEMENT_HANDLERS.update(saved_handlers)
        elems._LOADED_DEFAULTS = saved_loaded
