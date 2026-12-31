# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
# OpenCourant references:
#   starter/source/properties/solid/hm_read_prop14.F
#   starter/source/elements/solid/solide4/s4mass3.F
#   engine/source/elements/solid/solide4/s4deri3.F

"""M4 tetrahedron mechanics, native deck comparison and solver integration."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import warp as wp

from examples.taylor_bar.mesh import (
    build_taylor_bar_model, build_taylor_bar_tet4_model, hex_layer_prism_to_tet4,
)
from miniexp import (
    STATUS_INVERSION, STATUS_MATERIAL_NONCONVERGENCE, STATUS_OK,
    CowperSymondsMaterial, ElasticMaterial, JohnsonCookFailure, JohnsonCookMaterial,
    Material, Model, OutputRequest, Part, Property, SolidProperty, Solver, SolverConfig,
    TabulatedPlasticMaterial, ZerilliArmstrongMaterial, estimate_model_memory, get_precision,
)
from miniexp.elements import get_element_handler
from miniexp.elements.tet4 import _build_tet4_kernels
from miniexp.io.rad import load_rad

OC_ROOT = Path(r"C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant")
UNIT_TET = np.vstack((np.zeros(3), np.eye(3)))
E, RHO = 200e9, 7800.0


@pytest.fixture(scope="module", autouse=True)
def _register_kernels() -> None:
    """Register closures together to avoid a full Warp module rebuild per law."""
    double = get_precision("float64")
    for precision in (double, get_precision("float32")):
        _build_tet4_kernels("law01_elastic", None, precision)
        _build_tet4_kernels("law02_johnson_cook", "fail_plastic_strain", precision)
    _build_tet4_kernels("law02_johnson_cook", None, double)
    for law in ("law02_johnson_cook", "law36_plas_tab", "law44_cowper_symonds", "law02_zerilli_armstrong"):
        _build_tet4_kernels(law, "fail_johnson_cook", double)


def _solid(nodes: np.ndarray = UNIT_TET, conn: np.ndarray | None = None,
           mat: Material | None = None, prop: Property | None = None) -> Model:
    m = Model()
    m.add_nodes(nodes.copy())
    m.add_material(mat or ElasticMaterial(1, "steel", RHO, E=E, nu=.3))
    m.add_property(prop or SolidProperty(1, q1_quad=0, q2_lin=0))
    m.add_part(Part(1, "solid", 1, 1))
    if conn is None:
        conn = np.array([[0, 1, 2, 3]])
    m.add_elements("tet4", 1, conn, elem_ids=np.arange(71, 71 + len(conn)))
    return m


def _box(nx: int, ny: int, nz: int, dx: float) -> tuple[np.ndarray, np.ndarray]:
    ids = np.arange((nz + 1) * (ny + 1) * (nx + 1)).reshape(nz + 1, ny + 1, nx + 1)
    nodes = np.indices(ids.shape)[::-1].reshape(3, -1).T * dx
    stride = nx + 1
    bottom = ids[:-1, :-1, :-1].reshape(-1, 1) + [0, 1, stride + 1, stride]
    hexes = np.hstack([bottom, bottom + stride * (ny + 1)])
    return nodes, hex_layer_prism_to_tet4(nodes, hexes)


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_patch(device: str, precision: str) -> None:
    nodes, conn = _box(2, 2, 2, .5)
    assert len(conn) == 48
    nodes[13] += [.07, -.05, .06]
    nodes[3] += [.1, 0, 0]
    nodes[9] += [0, .1, 0]
    m = _solid(nodes, conn)
    for i, (x, y, z) in enumerate(nodes):
        m.add_inivel([i], vx=x, vy=-.3*y, vz=-.3*z)
    dt = 1e-5
    m.output = OutputRequest(t_end=dt, dt_max=dt)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    result = solver.run()
    assert result.cycles == 1 and result.status_code == STATUS_OK
    stress = solver.block_states[0][1].stress.numpy() / (E * dt)
    axial = stress[:, 0, 0]
    err = np.max(np.abs(axial - 1))
    spread = np.ptp(axial)
    shear = np.max(np.abs(stress[:, [0, 0, 1], [1, 2, 2]]))
    residual = np.linalg.norm(solver.f.numpy()[13]) / (.25 * E * dt)
    print(f"[M4 patch {device} {precision}] max_err={err:.6e} spread={spread:.6e} "
          f"off_diag={shear:.6e} f_interior_rel={residual:.6e}")
    assert err < 1e-3 and np.max(np.abs(stress[:, [1, 2], [1, 2]])) < 1e-3
    assert max(spread, shear, residual) < (1e-12 if precision == "float64" else 3e-6)
    assert result.energy_history.records[-1].hourglass_energy == 0


def test_translation_float32(device: str) -> None:
    # Dyadic edges and increments are representable at both origins. This
    # separates cancellation in the element from input-coordinate quantization.
    nodes = np.array([[0., 0, 0], [16, 2, -1], [1, 12, 2], [3, 1, 16]])
    responses = []
    for offset in (np.zeros(3), np.array([1e5, -2e5, 3e5])):
        m = _solid(nodes + offset)
        m.add_inivel([1], vx=512, vy=256)
        m.add_inivel([3], vz=-256)
        m.output = OutputRequest(t_end=1/4096)
        solver = Solver(m, SolverConfig(device=device, precision="float32"))
        res = solver.run()
        assert res.cycles == 1 and res.status_code == STATUS_OK
        responses.append((solver.block_states[0][1].stress.numpy().copy(), solver.f.numpy().copy()))
    err = max(np.linalg.norm(a-b) / np.linalg.norm(a) for a, b in zip(*responses))
    print(f"[M4 translation {device} float32] relative_error={err:.6e}")
    assert err < 1e-6


def test_rigid_velocity_float32(device: str) -> None:
    nodes = np.array([[0., 0., 0.], [1.1, .14, 0.], [.17, .9, 0.], [.2, .36, .8]])
    m = _solid(nodes, prop=SolidProperty(1))
    m.add_inivel(np.arange(4), vx=137., vy=-35., vz=-227.)
    m.output = OutputRequest(t_end=5e-5, cfl=.8)
    result = Solver(m, SolverConfig(device=device, precision="float32")).run()
    assert result.reached_t_end and result.status_code == STATUS_OK
    vm, pressure = (result.cell_fields[k][0] for k in ("von_mises", "pressure"))
    ie = result.energy_history.records[-1].internal_energy
    print(f"[M4 rigid velocity {device}] {vm=} {pressure=} {ie=}")
    assert vm == pressure == ie == 0.


def test_tet4_shared_force_reduction(device: str) -> None:
    """Preserve small nodal loads between cancelling element contributions."""
    nodes = np.vstack((UNIT_TET, -UNIT_TET[2:]))
    cells = np.array([[0, 1, 2, 3], [0, 1, 3, 4], [0, 1, 4, 5]])
    solver = Solver(_solid(nodes, cells), SolverConfig(device=device, precision="float32"))
    _, block = solver.block_states[0]
    storage = (block.force_conn, block.force_nodes, block.force_sums)
    assert sum(a.capacity for a in storage) == 4 * cells.size + 28 * len(nodes)
    initial = np.zeros((len(nodes), 3), np.float32)
    initial[0, 0] = 4.  # Contribution already present from another block.
    solver.f.assign(initial)
    stress = np.zeros((len(cells), 3, 3), np.float32)
    stress[:, 0, 0] = [6 * 2**26, 6., -6 * 2**26]
    block.stress.assign(stress)
    solver.dt_min_buf.fill_(1.)
    solver._launch_internal_forces(0., .9)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    expected = initial.copy()
    expected[:2, 0] += [1., -1.]
    np.testing.assert_array_equal(solver.f.numpy(), expected)
    # An inactive element must never contribute a stale reduction on the next call.
    block.active.zero_()
    solver._launch_internal_forces(0., .9)
    np.testing.assert_array_equal(solver.f.numpy(), expected)


def test_tet4_sparse_force_merge(device: str) -> None:
    """Distinct material blocks share one node and use different local numbering."""
    model = _solid(np.vstack((UNIT_TET, -UNIT_TET[1:])))
    model.add_material(JohnsonCookMaterial(2, "plastic", RHO, E=E, A=2.e8, B=1.e9))
    model.add_part(Part(2, "second", 2, 1))
    model.add_elements("tet4", 2, [[0, 5, 4, 6]], elem_ids=[72])
    solver = Solver(model, SolverConfig(device=device, precision="float32"))
    assert len(solver.block_states) == 2
    for _, block in solver.block_states:
        assert len(block.force_nodes) == 4
        amplitude = 6. if 1 in block.block.conn else 18.
        block.stress.assign(np.diag([amplitude, 0., 0.]).astype(np.float32)[None])
    solver.dt_min_buf.fill_(1.)
    solver._launch_internal_forces(0., .9)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    expected = np.zeros((7, 3), np.float32)
    expected[[0, 1, 4], 0] = [-2., -1., 3.]
    np.testing.assert_array_equal(solver.f.numpy(), expected)


def test_tet4_force_cast_overflow(device: str) -> None:
    solver = Solver(_solid(), SolverConfig(device=device, precision="float32"))
    _, block = solver.block_states[0]
    initial = np.zeros((4, 3), np.float32)
    initial[0, 0] = np.finfo(np.float32).max
    solver.f.assign(initial)
    block.stress.assign(np.diag([1.e38, 0., 0.]).astype(np.float32)[None])
    solver.dt_min_buf.fill_(1.)
    solver._launch_internal_forces(0., .9)
    with pytest.raises(RuntimeError, match="Nonfinite assembled force"):
        solver._check_status_or_raise(1, 0.)


def test_failure_threshold_parity() -> None:
    m = _solid(mat=JohnsonCookMaterial(1, "steel", 7800., E=2e11, A=2e8, B=1e9, eps_max=.003))
    m.add_inivel([3], vx=20., vz=5836.45654296875)
    m.output = OutputRequest(t_end=1e-6, dt_max=1e-6)
    for device in ("cpu", "cuda:0") if wp.is_cuda_available() else ("cpu",):
        result = Solver(m, SolverConfig(device=device, precision="float32")).run()
        fields = result.cell_fields
        observed = (fields["eff_plastic_strain"][0], fields["active"][0], result.status_code, result.mass.sum())
        print(f"[M4 threshold {device}] ep={observed[0]:.15g} active={observed[1]} "
              f"status={observed[2]} mass={observed[3]}")
        assert result.reached_t_end and observed == (float(np.float32(.003)), 0, STATUS_OK, 0.)


@pytest.mark.slow
@pytest.mark.parametrize("precision,a,b", [
    ("float64", 2.1, 2.1000000000000036),
    ("float32", .699999988079071, .7000006437301636),
])
def test_near_coplanar_parity(precision: str, a: float, b: float) -> None:
    def accepted(device: str, x: float, y: float) -> bool:
        nodes = np.array([[0., 0., 0.], [x, x, 0.], [x, y, 0.], [0., 0., 1.]])
        try:
            Solver(_solid(nodes), SolverConfig(device=device, precision=precision))
        except ValueError as exc:
            assert "initial volume at element ID 71" in str(exc)
            return False
        return True

    dtype = np.dtype(precision).type
    pairs = [(a, b)]
    for x in map(dtype, (.3, .7, 1., 2.1)):
        pairs.extend((float(x), float(x + i*np.spacing(x))) for i in range(1, 21))
    cpu = [accepted("cpu", *pair) for pair in pairs]
    assert cpu[0] and not all(cpu)
    if wp.is_cuda_available():
        cuda = [accepted("cuda:0", *pair) for pair in pairs]
        mismatches = [pair for pair, u, v in zip(pairs, cpu, cuda) if u != v]
        print(f"[M4 orientation {precision}] exact={cpu[0]} mismatches={len(mismatches)}/{len(pairs)}")
        assert not mismatches


def test_objectivity(device: str) -> None:
    theta = math.radians(37)
    c, s = math.cos(theta), math.sin(theta)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    initial = 1e6 * np.array([[200., 24, 10], [24, -50, 0], [10, 0, 70]])
    solver = Solver(_solid(), SolverConfig(device=device, precision="float64"))
    block = solver.block_states[0][1]
    # Impose the exact finite chord directly to exclude acceleration due to prestress.
    rotated = UNIT_TET @ rotation.T
    dt = 1e-5
    block.stress.assign(initial[None])
    solver.x.assign(rotated)
    solver.v.assign((rotated - UNIT_TET) / dt)
    solver._launch_internal_forces(dt, .9)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    err = np.linalg.norm(block.stress.numpy()[0] - rotation @ initial @ rotation.T) / np.linalg.norm(initial)
    print(f"[M4 objectivity {device}] relative_error={err:.6e}")
    assert err < 1e-12


@pytest.mark.slow
def test_wave_speed(device: str) -> None:
    # nu=0 gives a longitudinal step of amplitude -rho*c*v in a free bar.
    n, speed = 120, math.sqrt(E / RHO)
    nodes, conn = _box(2, 2, n, 1/n)
    m = _solid(nodes, conn, ElasticMaterial(1, "bar", RHO, E=E, nu=0), SolidProperty(1))
    m.add_inivel(np.arange(len(nodes)), vz=-5)
    m.add_rwall(origin=(0., 0., 0.), normal=(0., 0., 1.), friction=0.)
    m.output = OutputRequest(t_end=.5/speed, cfl=.8)
    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    result = solver.run()
    assert result.reached_t_end and result.status_code == STATUS_OK
    # Equal-volume tetrahedra are emitted layer by layer.
    stress = solver.block_states[0][1].stress.numpy()[:, 2, 2].reshape(n, -1).mean(axis=1)
    half = -.5 * RHO * speed * 5
    i = np.flatnonzero(stress < half)[-1]
    assert i + 1 < n
    front = (i + .5 + (half - stress[i]) / (stress[i+1] - stress[i])) / n
    measured = front / result.final_time
    error = abs(measured / speed - 1)
    print(f"[M4 wave {device}] measured={measured:.6f} m/s exact={speed:.6f} m/s error={error:.6%}")
    assert error < .02


def _check_faces(nodes: np.ndarray, conn: np.ndarray) -> None:
    a, b, c, d = (nodes[col] for col in conn.T)
    assert np.all(np.einsum("ij,ij->i", b-a, np.cross(c-a, d-a)) > 0)
    faces = conn[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    i, j, k = faces.T
    parity = np.where((i > j) ^ (i > k) ^ (j > k), -1, 1)
    keys, inverse, counts = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    assert counts.max() == 2
    assert np.all(np.bincount(inverse.ravel(), weights=parity)[counts == 2] == 0)
    # A singly occurring face is legal only on a physical boundary. This
    # catches hanging diagonals that a multiplicity <= 2 check alone misses.
    x, y, z = nodes[keys[counts == 1]].transpose(2, 0, 1)
    exterior = np.logical_or.reduce([np.all(np.isclose(field, value, atol=1e-12, rtol=0), axis=1)
                                     for field, value in ((x, 0), (y, 0), (z, 0), (z, .0324),
                                                          (np.hypot(x, y), .0032))])
    print(f"[M4 faces] interior={sum(counts == 2)} exterior={len(x)} hanging={sum(~exterior)}")
    assert exterior.all()


def _taylor_pair(resolution: tuple[int, int, int]) -> tuple[tuple[float, float], tuple[float, float]]:
    tet = build_taylor_bar_tet4_model(*resolution)
    brick = build_taylor_bar_model(*resolution)
    print(f"[M4 Taylor] radial, arc, axial={resolution}")
    np.testing.assert_array_equal(tet.nodes, brick.nodes)
    _check_faces(tet.nodes, tet.element_meshes[0].conn)
    changes = []
    for m in (tet, brick):
        result = Solver(m, SolverConfig(device="auto", precision="float64")).run()
        assert result.status_code == STATUS_OK and result.reached_t_end
        x, y, z = result.x.T
        dl, dr = 32.4 - 1000*np.ptp(z), 1000*np.hypot(x, y).max() - 3.2
        records = result.energy_history.records
        ratio = records[-1].total_energy / records[0].kinetic_energy
        hg = records[-1].hourglass_energy
        print(f"[M4 Taylor {result.cell_blocks[0][0]}] dL={dl:.6f} mm dR={dr:.6f} mm "
              f"energy_ratio={ratio:.8f} hourglass_energy={hg:.8f} J")
        assert .95 <= ratio <= 1.02
        if m is tet:
            assert hg == 0
        changes.append((dl, dr))
    return changes[0], changes[1]


@pytest.mark.slow
def test_taylor_coarse_locking() -> None:
    # Envelope changes at 80 us are mesh-dependent. Check the requested
    # ordering on the coarse grid and also exercise the M1 grid below.
    (lt, rt), (lh, rh) = _taylor_pair((1, 1, 12))
    print(f"[M4 locking] dL_tet4 < dL_hex8: {lt < lh}, dR_tet4 < dR_hex8: {rt < rh}")
    assert 0 < lt < lh and 0 < rt < rh


@pytest.mark.slow
def test_taylor_m1_resolution() -> None:
    # At this resolution the tet shortens slightly more, despite the
    # smaller mushroom radius. Axial shortening alone cannot diagnose locking.
    (lt, rt), (lh, rh) = _taylor_pair((3, 3, 48))
    print(f"[M4 M1 resolution] dL_tet4 - dL_hex8={lt-lh:.6f} mm dR_tet4 - dR_hex8={rt-rh:.6f} mm")
    assert 0 < lt < 32.4 and 0 < lh < 32.4 and 0 < rt < rh


def _ints(*values: int) -> str:
    return "".join(f"{v:10d}" for v in values)


def _row(*values: float) -> str:
    return "".join(f"{v:20.10e}" for v in values)


def _axial_deck(tmp_path: Path, *, compression: bool = False) -> tuple[Path, Path]:
    """One axial mode. The base is fixed and the apex moves only along z."""
    # hm_read_prop14.F:349-353 replaces literal zeros with (1.1, .05).
    # Keep the native viscous stress below roundoff in this elastic comparison.
    viscosity = (1e-30, 1e-30) if compression else (1.5, .06)
    units = f"{'kg':>20}{'m':>20}{'s':>20}"
    starter = [
        "#RADIOSS STARTER", "/BEGIN", "tetpull", _ints(2026, 0), units, units,
        "/PART/1", "bar", _ints(1, 1),
        "/PROP/SOLID/1", "linear tet", _ints(0, 2, 0, 0, 0, 0, 1000, 0),
        _row(*viscosity), "", "",
        "/MAT/LAW1/1", "elastic", _row(1000), _row(1e6, .25), "/NODE",
        *[_ints(i) + _row(*xyz) for i, xyz in enumerate(UNIT_TET, 1)],
        "/TETRA4/1", _ints(71, 1, 2, 3, 4),
        "/GRNOD/NODE/1", "base", _ints(1, 2, 3),
        "/GRNOD/NODE/2", "apex", _ints(4),
        "/BCS/1", "fixed base", "   111 000" + _ints(0, 1),
        "/BCS/2", "axial guide", "   110 000" + _ints(0, 2),
        "/INIVEL/TRA/1", "axial", _row(0, 0, -.1 if compression else .1) + _ints(2), "", "/END",
    ]
    engine = [
        "/RUN/tetpull/1", _row(.015), "/TFILE", _row(.0001),
        "/DT", _row(.005, 0), "/PRINT/-10", "/END",
    ]
    sp, ep = tmp_path / "tetpull_0000.rad", tmp_path / "tetpull_0001.rad"
    sp.write_text("\n".join(starter) + "\n", encoding="ascii")
    ep.write_text("\n".join(engine) + "\n", encoding="ascii")
    return sp, ep


@pytest.mark.native
@pytest.mark.skipif(not (OC_ROOT / "exec/starter_win64.exe").is_file(), reason="Native OpenCourant unavailable")
@pytest.mark.parametrize("compression", [False, True], ids=["pull", "compression"])
def test_native_tetra4(tmp_path: Path, compression: bool) -> None:
    sp, ep = _axial_deck(tmp_path, compression=compression)
    m = load_rad(sp, ep)
    assert m.properties[1].itetra4 == 1000
    if compression:
        m.properties[1].q1_quad = m.properties[1].q2_lin = 0.0
    env = dict(os.environ, OPENRADIOSS_PATH=str(OC_ROOT), RAD_CFG_PATH=str(OC_ROOT / "hm_cfg_files"))
    paths = ["extlib/intelOneAPI_runtime/win64", "extlib/hm_reader/win64", "extlib/h3d/lib/win64", "exec"]
    env["PATH"] = os.pathsep.join([*(str(OC_ROOT / path) for path in paths), env["PATH"]])

    def run(tool: str, *args: str) -> None:
        process = subprocess.run(
            [str(OC_ROOT / "exec" / f"{tool}_win64.exe"), *args], cwd=tmp_path, env=env,
            capture_output=True, text=True, errors="replace", timeout=60,
        )
        assert process.returncode == 0, process.stdout[-1500:] + process.stderr[-500:]

    run("starter", "-i", sp.name)
    report = sp.with_suffix(".out").read_text(errors="replace")
    assert re.search(r"TETRA4 FORMULATION FLAG[^\n=]*=\s*1000\b", report)
    if compression:
        for key in ("QUADRATIC", "LINEAR"):
            value = re.search(rf"{key} BULK VISCOSITY[^\n=]*=\s*(\S+)", report)
            assert value and float(value[1]) == 1e-30
    run("engine", "-i", ep.name)
    assert "NORMAL TERMINATION" in ep.with_suffix(".out").read_text(errors="replace")
    run("th_to_csv", "tetpullT01")
    with (tmp_path / "tetpullT01.csv").open() as fp:
        keys = ("time", "INTERNAL ENERGY", "KINETIC ENERGY", "HOURGLASS ENERGY", "Z-MOMENTUM")
        history = np.array([[float(row[key]) for key in keys] for row in csv.DictReader(fp)])
    times, ie, ke, hg, pz = history.T
    assert pz[0] == pytest.approx(1000/24 * (-.1 if compression else .1), rel=1e-5)
    assert np.isfinite(history).all() and np.all(np.diff(times) > 0)
    assert times[0] == 0 and abs(times[-1] - .015) < .0002
    assert np.all(hg == 0) and np.all(ke >= 0)
    result = Solver(m, SolverConfig(device="cpu", precision="float64", energy_log_every=1)).run()
    assert result.reached_t_end and result.status_code == STATUS_OK
    records = result.energy_history.records
    # Compare at common times inside the history, avoiding end-step clipping.
    # Staggered velocities offset kinetic energy by O(dt) in both solvers.
    samples = np.array([.004, .008, .012])
    oc = np.array([np.interp(samples, times, channel) for channel in (ie, ke)])
    mini = np.array([np.interp(samples, [r.time for r in records], [getattr(r, field) for r in records])
                     for field in ("internal_energy", "kinetic_energy")])
    # Linear limit for a fixed base: k=(lambda+2G)*V/h^2 and m=rho*V/4.
    initial = 1000/24 * .1**2 / 2
    fraction = np.sin(2 * math.sqrt(1200) * samples)**2
    exact = initial * np.array([fraction, 1 - fraction])
    for i, t in enumerate(samples):
        print(f"[M4 native Itetra4=1000 t={t:.3f}s] OC IE={oc[0,i]:.8f} KE={oc[1,i]:.8f} J "
              f"mini IE={mini[0,i]:.8f} KE={mini[1,i]:.8f} J")
    assert ke[0] == pytest.approx(initial, rel=1e-5)
    assert records[0].kinetic_energy == pytest.approx(initial)
    discrepancy = np.max(np.abs(oc - mini)) / initial
    print(f"[M4 native {compression=}] samples={len(times)} pz0={pz[0]} max_error={discrepancy:.6%}")
    assert discrepancy < .01
    for response in (oc, mini):
        assert np.max(np.abs(response - exact)) / initial < .01


@pytest.mark.parametrize("material", [
    JohnsonCookMaterial(1, "LAW2", RHO, E=E, A=2e8, B=1e9),
    TabulatedPlasticMaterial(1, "LAW36", RHO, E=E, curves=[(0., [0., .01], [2e8, 2.1e8])]),
    CowperSymondsMaterial(1, "LAW44", RHO, E=E, A=2e8, B=1e9, C=5000, P=4),
    ZerilliArmstrongMaterial(1, "PLAS_ZERIL", RHO, E=E, C0=2e8, C1=1e8, C3=.004, C5=1e9),
], ids=lambda mat: mat.name)
def test_material_and_johnson_damage(device: str, material: Material) -> None:
    m = _solid(mat=material)
    m.add_failure(JohnsonCookFailure(1, 1, D1=.003))
    m.add_inivel([3], vz=1000)
    for steps in (4, 10):
        m.output = OutputRequest(t_end=steps * 1e-6, dt_max=1e-6)
        solver = Solver(m, SolverConfig(device=device, precision="float64"))
        result = solver.run()
        assert result.reached_t_end and result.status_code == STATUS_OK
        fields = result.cell_fields
        ep, rate, _ = solver.block_states[0][1].state.numpy()[0]
        assert fields["eff_plastic_strain"][0] == ep
        if steps == 4:
            assert fields["active"][0] == 1 and fields["von_mises"][0] >= 2e8
            assert 0 < ep < .003
            assert fields["damage"][0] == pytest.approx(ep / .003)
        else:
            assert ep - rate * 1e-6 < .003 <= ep
            assert fields["active"][0] == fields["von_mises"][0] == 0
            assert fields["damage"][0] == 1
            assert not np.any(result.mass) and not np.any(solver.f.numpy())


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_delete_before_inversion_and_reassemble(device: str, precision: str) -> None:
    # A heavy failing tetrahedron shares its base with a light elastic one.
    # The apex inverts in the first step but the midpoint is still valid.
    nodes = np.vstack([UNIT_TET, [0., 0., -1.]])
    m = _solid(nodes, mat=JohnsonCookMaterial(1, "heavy", 1e25, E=E, A=2e8, eps_max=.001))
    m.add_material(ElasticMaterial(2, "light", RHO, E=E))
    m.add_part(Part(2, "neighbor", 2, 1))
    m.add_elements("tet4", 2, [[0, 2, 1, 4]], elem_ids=[72])
    m.add_point_mass([3], .125)
    m.add_inivel([3], vz=-1.1e6)
    m.output = OutputRequest(t_end=3e-6, dt_max=1e-6)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.cycles == 3
    np.testing.assert_array_equal(result.cell_fields["active"], [0, 1])
    np.testing.assert_array_equal(result.cell_fields["damage"], [1, 0])
    np.testing.assert_array_equal(solver.node_elem_count.numpy(), [1, 1, 1, 0, 1])
    np.testing.assert_array_equal(result.mass, [325., 325., 325., .125, 325.])
    assert not np.any(solver.f.numpy()) and not np.any(solver.energy_buf.numpy())


@pytest.mark.parametrize("height", [-1., 0.])
def test_bad_initial_volume(device: str, height: float) -> None:
    nodes = UNIT_TET.copy()
    nodes[3, 2] = height
    with pytest.raises(ValueError, match="initial volume at element ID 71"):
        Solver(_solid(nodes), SolverConfig(device=device))


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_oblique_degeneracy(device: str, precision: str) -> None:
    # e2 = 2*e1 exactly, but a rounded dot with cross(e2,e3) can be positive.
    nodes = np.array([[0., 0., 0.], [.1, .1, .1], [.2, .2, .2], [.1, .2, .3]])
    config = SolverConfig(device=device, precision=precision)
    with pytest.raises(ValueError, match="initial volume at element ID 71"):
        Solver(_solid(nodes), config)
    # An absolute determinant cutoff would wrongly reject this scaled tet.
    assert Solver(_solid(UNIT_TET * 1e-7), config).mass.numpy().min() > 0


def test_reference_mass_and_float32_collapse(device: str) -> None:
    nodes = UNIT_TET.copy()
    nodes[3, 2] = 1.00000003
    solver = Solver(_solid(nodes), SolverConfig(device=device, precision="float32"))
    block = solver.block_states[0][1]
    assert block._x0_init is None and not hasattr(block, "hg_state")
    assert block.vol0.numpy()[0] == nodes[3, 2] / 6
    np.testing.assert_allclose(solver.mass.numpy(), RHO * nodes[3, 2] / 24, rtol=1e-15)
    with pytest.raises(ValueError, match="initial volume at element ID 71"):
        Solver(_solid(nodes + 1e9), SolverConfig(device=device, precision="float32"))


@pytest.mark.parametrize("status", [STATUS_INVERSION, STATUS_MATERIAL_NONCONVERGENCE])
def test_abort_rollback(device: str, status: int) -> None:
    # The steep LAW44 curve requires an unrepresentably small positive
    # plastic increment for a 230.769 MPa trial stress (M3 regression).
    inversion = status == STATUS_INVERSION
    mat = CowperSymondsMaterial(1, "cs", RHO, E=E, A=2e8, B=1e9, n=1. if inversion else .001)
    m = _solid(mat=mat)
    m.add_failure(JohnsonCookFailure(1, 1, D1=100))
    dt = 1e-6
    m.add_inivel([3], vz=-1.1/dt if inversion else 1500/(1 - .5*dt*1500))
    m.output = OutputRequest(t_end=dt)
    solver = Solver(m, SolverConfig(device=device, precision="float64", abort_on_inversion=False))
    block = solver.block_states[0][1]
    if inversion:
        block.state.assign(np.array([[.01, 2., 3.]]))
        block.fail_state.assign(np.array([[.25]]))
    before = [a.numpy().copy() for a in (block.state, block.fail_state, block.stress)]
    result = solver.run()
    assert result.status_code == status and result.cycles == 1
    assert solver.status_buf.numpy()[1 if inversion else 3] == 71
    assert result.cell_fields["active"][0] == 1
    for a, old in zip((block.state, block.fail_state, block.stress), before):
        np.testing.assert_array_equal(a.numpy(), old)
    assert not np.any(solver.f.numpy()) and not np.any(solver.energy_buf.numpy())


@pytest.mark.parametrize("precision,a,b", [("float32", 1e20, 1e-10), ("float64", 1e160, 1e-150)])
def test_overflowing_cofactors(device: str, precision: str, a: float, b: float) -> None:
    nodes = np.array([[0., 0., 0.], [a, 0., 0.], [0., a, 0.], [0., a, b]])
    m = _solid(nodes)
    m.add_bc(np.arange(4), fix_x=True, fix_y=True, fix_z=True)
    m.output = OutputRequest(t_end=1e-6)
    with pytest.raises(ValueError, match="initial volume at element ID 71"):
        Solver(m, SolverConfig(device=device, precision=precision))


@pytest.mark.parametrize("precision,a,h", [("float32", 2e-23, 1e20), ("float64", 1e-165, 1e160)])
def test_underflowed_face_gradient(device: str, precision: str, a: float, h: float) -> None:
    nodes = UNIT_TET * [a, a, h]
    with pytest.raises(ValueError, match="initial volume at element ID 71"):
        Solver(_solid(nodes), SolverConfig(device=device, precision=precision))


@pytest.mark.parametrize("precision,height", [("float32", 1e-25), ("float64", 1e-160)])
def test_tiny_height_step(device: str, precision: str, height: float) -> None:
    nodes = UNIT_TET.copy()
    nodes[3, 2] = height
    solver = Solver(_solid(nodes), SolverConfig(device=device, precision=precision))
    solver.dt_min_buf.fill_(1.)
    solver._launch_internal_forces(0., .9)
    dt = solver.dt_min_buf.numpy()[0]
    c = math.sqrt(E*.7/(1.3*.4*RHO))
    assert solver.status_buf.numpy()[0] == STATUS_OK
    assert dt == pytest.approx(.9*height/(math.sqrt(2)*c), rel=1e-6, abs=0.)


def test_invalid_step_rolls_back_plastic_history(device: str) -> None:
    # A finite pressure can still produce an unrepresentable damping factor.
    mat = JohnsonCookMaterial(1, "steel", RHO, E=E, A=2e8, B=1e9)
    m = _solid(mat=mat, prop=SolidProperty(1, q1_quad=1e200))
    m.add_failure(JohnsonCookFailure(1, 1, D1=1.))
    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    block = solver.block_states[0][1]
    solver.v.assign(np.array([[0., 0., 0.]] * 3 + [[0., 0., -5000.]]))
    solver.dt_min_buf.fill_(1.)
    solver._launch_internal_forces(1e-6, .9)
    np.testing.assert_array_equal(solver.status_buf.numpy()[:3], [STATUS_INVERSION, 71, 0])
    for buf in (block.state, block.fail_state, block.stress, solver.f, solver.energy_buf):
        assert not np.any(buf.numpy())
    assert solver.dt_min_buf.numpy()[0] == 1.


def test_zero_wave_speed(device: str) -> None:
    m = _solid(mat=ElasticMaterial(1, "soft", 1., E=1e-100))
    solver = Solver(m, SolverConfig(device=device, precision="float32"))
    solver.v.assign(-UNIT_TET)
    solver.dt_min_buf.fill_(1.)
    solver._launch_internal_forces(0., .9)
    np.testing.assert_array_equal(solver.status_buf.numpy()[:2], [STATUS_INVERSION, 71])
    assert not np.any(solver.f.numpy()) and solver.dt_min_buf.numpy()[0] == 1.


def test_mass_overflow(device: str) -> None:
    m = _solid(UNIT_TET * 1e102)
    m.output = OutputRequest(t_end=1e-6)
    with pytest.raises(ValueError, match="Assembled nodal masses"):
        Solver(m, SolverConfig(device=device, precision="float64"))


@pytest.mark.parametrize("live", [False, True])
def test_invalid_reassembled_mass(device: str, live: bool) -> None:
    solver = Solver(_solid(), SolverConfig(device=device, abort_on_inversion=False))
    block = solver.block_states[0][1]
    if live:
        block.density.fill_(float("inf"))
    else:
        block.active.zero_()
        solver.base_point_mass.fill_(float("nan"))
    solver.status_buf.assign(np.array([0, 2147483647, 1, 2147483647], dtype=np.int32))
    assert solver._check_status_or_raise(1, 1e-6) == STATUS_INVERSION


@pytest.mark.parametrize("nu", [0., -.5])
def test_dilated_courant(device: str, nu: float) -> None:
    m = _solid(mat=ElasticMaterial(1, "elastic", 1., E=1., nu=nu))
    m.add_bc([0, 1, 2], fix_x=True, fix_y=True, fix_z=True)
    m.add_bc([3], fix_x=True, fix_y=True)
    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    solver.x.assign(3. * UNIT_TET)
    solver.dt_min_buf.fill_(2.)
    solver._launch_internal_forces(0., .9)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    dt = solver.dt_min_buf.numpy()[0]
    # x = 3X gives J=27 and current sum |B|^2=6/9. For nu <= 0, 2G
    # bounds the longitudinal modulus. The kernel includes all four nodes.
    expected = .9 / (math.sqrt(27 / (1 + nu)) * math.sqrt(6 / 9))
    assert dt == pytest.approx(expected, rel=1e-12)
    if nu == 0.:
        # Only the guided apex participates in the exact constrained mode.
        k = (27 / 6) / 3**2
        critical = 2 * math.sqrt(solver.mass.numpy()[3] / k)
        print(f"[M4 dilation {device}] dt={dt:.12f} critical={critical:.12f} 0.9*critical={.9*critical:.12f}")
        assert .9 * critical == pytest.approx(.51961524227)
        assert dt < .577350 < critical


def test_damped_courant_and_pressure(device: str) -> None:
    prop = SolidProperty(1)
    solver = Solver(_solid(prop=prop), SolverConfig(device=device, precision="float64"))
    solver.dt_min_buf.fill_(1.)
    solver.v.assign(-100 * UNIT_TET)
    solver._launch_internal_forces(0., .8)
    h = 1/math.sqrt(6)
    c = math.sqrt(E*.7/(1.3*.4*RHO))
    b = prop.q2_lin + 2*prop.q1_quad*h*300/c
    dt = .8*h/(c*(math.sqrt(1+b*b)+b))
    pressure = RHO*h*300*(prop.q1_quad*h*300 + prop.q2_lin*c)
    assert solver.dt_min_buf.numpy()[0] == pytest.approx(dt, rel=1e-12)
    np.testing.assert_allclose(solver.f.numpy()[1:], np.eye(3)*pressure/6, rtol=1e-12)
    assert not np.any(solver.energy_buf.numpy())


# Element 71 shares the z=1 plane with a brick, with one unique apex.
_TET = "/TETRA4/1\n71 5 8 6 9"
_BRICK = "/BRICK/1\n72 1 2 3 4 5 6 7 8"


def _read(tmp_path: Path, elements: str = _TET, *, isolid: int = 0, itetra4: int = 1000,
          extra: str = "") -> Model:
    sp = tmp_path / "solid.rad"
    sp.write_text(
        "/BEGIN\nsolid\n2026 0\nkg m s\nkg m s\n"
        "/PART/1\nsolid\n1 1\n/PROP/SOLID/1\nsolid\n"
        f"{isolid} 2 0 0 0 0 {itetra4} 0\n"
        "/MAT/LAW1/1\nsteel\n7800\n2e11 .3\n/NODE\n"
        "1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n"
        "5 0 0 1\n6 1 0 1\n7 1 1 1\n8 0 1 1\n9 0 0 2\n"
        f"{elements}\n{extra}\n/END\n", encoding="ascii",
    )
    return load_rad(sp)


@pytest.mark.parametrize("itetra4", [0, 1000])
@pytest.mark.parametrize("mixed", [False, True])
def test_rad_winding_and_part_union(tmp_path: Path, itetra4: int, mixed: bool) -> None:
    group = "/GRNOD/PART/1\nall\n1\n/BCS/1\nsymmetry\n100 000 0 1"
    elements = _TET + "\n" + _BRICK if mixed else _TET
    m = _read(tmp_path, elements, isolid=24 if mixed else 0, itetra4=itetra4, extra=group)
    assert m.properties[1].itetra4 == itetra4
    tet = next(mesh for mesh in m.element_meshes if mesh.elem_type == "tet4")
    np.testing.assert_array_equal(tet.conn, [[4, 5, 7, 8]])
    np.testing.assert_array_equal(m.bcs[0].node_indices, np.arange(9) if mixed else [4, 5, 7, 8])
    assert Solver(m, SolverConfig(device="cpu")).block_states[-1][1].vol0.numpy()[0] > 0


@pytest.mark.host
@pytest.mark.parametrize("flag", [1, 2, 3, 10, -1])
def test_unsupported_itetra4(tmp_path: Path, flag: int) -> None:
    with pytest.raises(ValueError, match="Itetra4"):
        _read(tmp_path, itetra4=flag)


@pytest.mark.host
@pytest.mark.parametrize("elements, message", [
    ("/TETRA4/1/2\n71 5 6 8 9", "TETRA4"),
    ("/TETRA4/2\n71 5 6 8 9", "undefined part"),
    ("/TETRA4/1\n71 5 6 8 10", "undefined node"),
    ("/TETRA4/1\n71 5 6 8", "TETRA4"),
    ("/TETRA4/1\n" + _ints(71) + "5".ljust(10) + _ints(8, 6, 9, 2), "trailing fields"),
    ("/TETRA4/1\n0 5 6 8 9", "non-positive"),
    ("/TETRA4/1\n71 5 0 8 9", "non-positive"),
    ("/TETRA4/1\n2147483648 5 6 8 9", "int32"),
    (_TET + "\n71 1 2 4 5", "Duplicate element ID 71"),
    (_TET + "\n" + _BRICK.replace("72 ", "71 "), "Duplicate element ID 71"),
])
def test_invalid_records(tmp_path: Path, elements: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _read(tmp_path, elements, isolid=24)


@pytest.mark.host
@pytest.mark.parametrize("prefix, flag", [(" " * 60, 1), (_ints(0) + " " * 50, 2)])
def test_packed_iframe_dn_preserves_itetra4(tmp_path: Path, prefix: str, flag: int) -> None:
    sp, ep = _axial_deck(tmp_path)
    bad = prefix + _ints(flag, 0) + "0".ljust(20)
    sp.write_text(sp.read_text().replace(_ints(0, 2, 0, 0, 0, 0, 1000, 0), bad), encoding="ascii")
    with pytest.raises(ValueError, match="Itetra4|Ambiguous"):
        load_rad(sp, ep)


@pytest.mark.host
@pytest.mark.parametrize("suffix", ["0".ljust(20) + "0 0 0 0 0 0 0", " 0 0".ljust(20) + "0 0 0 0 0"])
def test_packed_extra_flags(tmp_path: Path, suffix: str) -> None:
    row = " " * 60 + f"{1:10d}{0:10d}" + suffix
    _read(tmp_path, _BRICK + "\n" + _TET, isolid=1)
    sp = tmp_path / "solid.rad"
    sp.write_text(sp.read_text().replace("1 2 0 0 0 0 1000 0", row), encoding="ascii")
    with pytest.raises(ValueError, match="trailing fields|mixed-width"):
        load_rad(sp)


@pytest.mark.host
def test_fixed_real_dn(tmp_path: Path) -> None:
    sp, ep = _axial_deck(tmp_path)
    text = sp.read_text()
    flags = _ints(0, 2, 0, 0, 0, 0, 1000, 0)
    for dn in ("0".ljust(20), "0.0".ljust(20), "0D+00".ljust(20), "0.0".rjust(20), _row(0.)):
        sp.write_text(text.replace(flags, flags + dn), encoding="ascii")
        assert load_rad(sp, ep).properties[1].itetra4 == 1000
    sp.write_text(text.replace(flags, flags + "1e-325".rjust(20)), encoding="ascii")
    with pytest.raises(ValueError, match="Float literal underflowed to zero"):
        load_rad(sp, ep)
    sp.write_text(text.replace(flags, flags + "\u0661e-325".rjust(20)), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid float token"):
        load_rad(sp, ep)
    sp.write_text(text.replace(flags, flags + _row(.01)), encoding="ascii")
    with pytest.raises(ValueError, match="Dn"):
        load_rad(sp, ep)


def test_rad_property_scope_and_degeneracy(tmp_path: Path) -> None:
    for elements in (_BRICK, _BRICK + "\n" + _TET):
        with pytest.raises(ValueError, match="Isolid"):
            _read(tmp_path, elements)
    for card in ("0 2", " " * 20):
        with pytest.raises(ValueError, match="Isolid"):
            _read(tmp_path, extra="/PROP/SOLID/2\norphan\n" + card + "\n1.5 .06")
    assert _read(tmp_path, "", itetra4=1000).properties[1].isolid == 0
    m = _read(tmp_path, "/TETRA4/1\n71 5 6 7 8")
    np.testing.assert_array_equal(m.element_meshes[0].conn, [[4, 5, 6, 7]])
    with pytest.raises(ValueError, match="initial volume at element ID 71"):
        Solver(m, SolverConfig(device="cpu"))


@pytest.mark.parametrize("name,value", [
    ("q1_quad", 1e40), ("q1_quad", 1e-60), ("q2_lin", 1e-60), ("vol_min_ratio", 1. - 1e-9),
])
def test_float32_property_narrowing(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Solver(_solid(prop=SolidProperty(1, **{name: value})), SolverConfig(device="cpu", precision="float32"))


@pytest.mark.host
def test_python_guards(tmp_path: Path) -> None:
    config = SolverConfig(device="cpu")
    for prop in (Property(1), SolidProperty(1, itetra4=1), SolidProperty(1, q1_quad=-1),
                 SolidProperty(1, q2_lin=np.nan), SolidProperty(1, vol_min_ratio=1.)):
        with pytest.raises(ValueError, match="SolidProperty"):
            Solver(_solid(prop=prop), config)
    for eid in (-1, 2**31):
        m = _solid()
        m.element_meshes[0].elem_ids[0] = eid
        with pytest.raises(ValueError, match="int32"):
            Solver(m, config)
    m = _read(tmp_path, _BRICK, isolid=1)
    for prop in (Property(1), SolidProperty(1, isolid=0)):
        m.properties[1] = prop
        with pytest.raises(ValueError, match="hex8"):
            Solver(m, config)


def test_mixed_vtu_and_memory(tmp_path: Path, device: str) -> None:
    m = _read(tmp_path, _TET + "\n" + _BRICK, isolid=24)
    m.add_inivel([8], vz=1.)
    m.output = OutputRequest(t_end=1e-6, output_dir=str(tmp_path / "mini"))
    solver = Solver(m, SolverConfig(device=device, precision="float64"))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.vtk_pvd_path
    data = ET.parse(max(result.vtk_pvd_path.parent.glob("*.vtu")))
    np.testing.assert_array_equal(np.fromstring(data.findtext(".//DataArray[@Name='types']"), sep=" "), [12, 10])
    assert set(result.cell_fields) == {"von_mises", "pressure", "active"}
    assert result.cell_fields["von_mises"][0] == 0 < result.cell_fields["von_mises"][1]
    for key, values in result.cell_fields.items():
        raw = data.findtext(f".//CellData/DataArray[@Name='{key}']")
        np.testing.assert_allclose(np.fromstring(raw, sep=" "), values, rtol=1e-14)
    blocks = solver.element_blocks
    for name, size in (("float32", 4), ("float64", 8)):
        prec = get_precision(name)
        tet_bytes = get_element_handler("tet4").estimate_block_bytes(blocks[1], prec)
        # Padded material and failure structs, float64 density and two auxiliary sentinels.
        fixed = (31 + 6) * size + 8 + size + 4
        force_scratch = 4 * 4 + 4 * (4 + 24) if size == 4 else 0
        assert tet_bytes == 40 + 11 * size + fixed + 3 * size + force_scratch
        expected = tet_bytes + get_element_handler("hex8").estimate_block_bytes(blocks[0], prec)
        # Both Warp-free fallback and handler-aware plan reserve three property
        # scalars for tet4 and five for hex8.
        assert estimate_model_memory(m, blocks, name).element_bytes == expected
        if name == solver.prec.name:
            assert solver.resource_plan.estimate.element_bytes == expected


def test_rad_johnson(tmp_path: Path, device: str) -> None:
    sp, ep = _axial_deck(tmp_path)
    text = sp.read_text(encoding="ascii")
    text = text[:text.index("/MAT/")] + (
        "/MAT/LAW2/1\nsteel\n7800\n2e11 .3\n2e8 1e9 1\n0 1\n"
        "/FAIL/JOHNSON/1\n.001 0 0 0 0\n1 1 1\n1\n"
    ) + text[text.index("/NODE\n"):]
    sp.write_text(text.replace(_row(0, 0, .1), _row(0, 0, 5000)), encoding="ascii")
    m = load_rad(sp, ep)
    m.output = OutputRequest(t_end=1e-6)
    result = Solver(m, SolverConfig(device=device, precision="float64")).run()
    assert result.status_code == STATUS_OK
    assert result.cell_fields["damage"][0] == 1 and result.cell_fields["active"][0] == 0


def test_rad_units_and_parity(tmp_path: Path) -> None:
    # Independent SI factors per work unit. Exercise identity and mixed-unit
    # decks, including the distinction between Starter and Engine quantities.
    systems = [
        ("kg m s", 1., 1., 1.), ("Mg mm s", 1e3, 1e-3, 1.), ("t mm s", 1e3, 1e-3, 1.),
        ("g mm ms", 1e-3, 1e-3, 1e-3), ("kg mm ms", 1., 1e-3, 1e-3),
    ]
    sp, ep = tmp_path / "units_0000.rad", tmp_path / "units_0001.rad"
    baseline = None
    for units, mass, length, time in systems:
        for source in (units, "kg m s") if units != "kg m s" else (units,):
            mi, li, ti = (mass, length, time) if source == units else (1., 1., 1.)
            sp.write_text(
                f"/BEGIN\nunits\n2026 0\n{source}\n{units}\n"
                "/PART/1\nbar\n1 1\n/PROP/SOLID/1\ntet\n0 2 0 0 0 0 1000 0\n"
                f"/MAT/LAW1/1\nsteel\n{RHO*li**3/mi:.15g}\n{E*li*ti**2/mi:.15g} .3\n"
                f"/NODE\n1 0 0 0\n2 {1/li:g} 0 0\n3 0 {1/li:g} 0\n4 0 0 {1/li:g}\n"
                "/TETRA4/1\n71 1 3 2 4\n/GRNOD/NODE/1\ntip\n4\n"
                f"/INIVEL/TRA/1\npull\n0 0 {100*ti/li:.15g} 1\n/END\n", encoding="ascii",
            )
            ep.write_text(f"/RUN/units/1\n{2e-5/time:g}\n/DT\n.1 0\n/END\n", encoding="ascii")
            m = load_rad(sp, ep)
            for device in ("cpu", "cuda:0") if wp.is_cuda_available() else ("cpu",):
                result = Solver(m, SolverConfig(device=device, precision="float64")).run()
                assert result.status_code == STATUS_OK and result.cycles > 1
                record = result.energy_history.records[-1]
                physical = [result.x*length, result.v*length/time, result.mass*mass,
                            result.cell_fields["von_mises"]*mass/(length*time**2),
                            np.array([record.internal_energy, record.kinetic_energy])*mass*(length/time)**2]
                if baseline is None:
                    baseline = physical
                for actual, ref in zip(physical, baseline):
                    assert np.linalg.norm(actual - ref) / np.linalg.norm(ref) < 1e-11


@pytest.mark.host
def test_r2_cards_indented_free_and_underflow_and_h04(tmp_path: Path) -> None:
    from miniexp.io.rad.cards import _parse_mixed_row, _parse_node_line, _parse_row_floats, _parse_row_ints

    assert _parse_node_line(" " * 10 + "1 2 3 4") == (1, 2.0, 3.0, 4.0)
    assert _parse_row_ints(" " * 10 + "72 1 2 3 4 5 6 7 8", 9) == [72, 1, 2, 3, 4, 5, 6, 7, 8]
    assert _parse_row_floats(" " * 20 + "2e11 .3", 2) == [2e11, 0.3]
    assert _parse_row_floats(" " * 20 + ".8 0", 2) == [0.8, 0.0]

    with pytest.raises(ValueError, match="Ambiguous|underflow"):
        _parse_mixed_row(f"{1:20d}" + "1e-324".ljust(20), [("f", 20), ("f", 20)])

    row = " " * 60 + f"{1:10d}{0:10d}" + " " * 19 + "-0 0 0 0 0 0 0"
    with pytest.raises(ValueError):
        _parse_mixed_row(row, [("i", 10)] * 8 + [("f", 20)])


def test_r2_tet4_h02_rho_underflow_h05_prestress_and_vm_scale(device: str) -> None:
    # H02: unrepresentable rho_cur underflow with active bulk viscosity must reject cleanly.
    m_rho = _solid(
        nodes=1e-50 * UNIT_TET,
        mat=ElasticMaterial(1, "u", 1e-30, E=1e34, nu=0.0),
        prop=SolidProperty(1, q1_quad=0.0, q2_lin=0.06),
    )
    so_rho = Solver(m_rho, SolverConfig(device=device, precision="float64"))
    so_rho.x.assign(1e50 * UNIT_TET)
    so_rho.v.assign(-1e50 * UNIT_TET)
    so_rho.dt_min_buf.fill_(1.0)
    so_rho._launch_internal_forces(0.0, 0.9)
    assert so_rho.status_buf.numpy()[0] == STATUS_INVERSION

    # H05: prestressed (sigma = 2I) dilated regular tet must stay below critical dt (0.471405 s).
    X = np.array([[1., 1., 1.], [-1., 1., -1.], [1., -1., -1.], [-1., -1., 1.]])
    m_pre = _solid(nodes=X, mat=ElasticMaterial(1, "pre", 1.0, E=1.0, nu=0.25))
    so_pre = Solver(m_pre, SolverConfig(device=device, precision="float64"))
    so_pre.x.assign(3.0 * X)
    so_pre.v.assign(np.zeros_like(X))
    so_pre.block_states[0][1].stress.assign(np.array([2.0 * np.eye(3)]))
    so_pre.dt_min_buf.fill_(1.0)
    so_pre._launch_internal_forces(0.0, 0.9)
    assert so_pre.status_buf.numpy()[0] == STATUS_OK
    assert float(so_pre.dt_min_buf.numpy()[0]) < 0.471404521

    # R2-H02: extreme finite stress scales must yield finite nonzero von Mises.
    for scale, expected in ((1e170, 1e162), (1e-170, 1e-178)):
        m_vm = _solid(mat=ElasticMaterial(1, "sc", scale, E=scale, nu=0.0))
        m_vm.add_inivel([3], vz=0.01)
        m_vm.output = OutputRequest(t_end=1e-6, dt_max=1e-6)
        r = Solver(m_vm, SolverConfig(device=device, precision="float64")).run()
        vm = float(r.cell_fields["von_mises"][0])
        assert math.isfinite(vm) and vm == pytest.approx(expected, rel=1e-5)
