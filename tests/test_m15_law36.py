# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M15 LAW36, starter/source/materials/mat/mat036/hm_read_mat36.F
and engine/source/materials/mat_share/mstrain_rate.F.
"""

import csv
import ctypes
import math
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import warp as wp

from miniexp import STATUS_OK, JohnsonCookFailure, OutputRequest, Solver, SolverConfig, TabulatedPlasticMaterial
from miniexp.io.rad import load_rad
from miniexp.materials.law36_plas_tab import make_law36_spec
from miniexp.model.materials import line_parameter_bytes
from miniexp.model.properties import ShellProperty, TrussProperty
from miniexp.precision import get_precision
from test_m3_materials_failure import _axial_increment, _material_cards, _read_cards
from test_m4_tet4 import _box, _solid
from test_m7_native import ROOT, _floats as f, _ints as i, _native

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


def _deck(cutoff: float, *, tet: bool = False) -> tuple[str, str]:
    units = "                  kg                   m                   s"
    if cutoff == 5e4:
        count = 6
        table = [i(1, 1, 1, 2, 2), i(2), f(1, 1.05, 1.1, .9, 1.), f(1.15),
                 f(0, 100, 200, 300, 400), f(1000)]
    else:
        count = 2
        table = [i(1, 2), f(1, 1), f(0, 1000)]
    if tet:
        # M4 uses the same x-fastest node ordering. Positive axis scaling
        # preserves the six tetrahedra and outward face orientation per brick.
        _, conn = _box(2, 1, 1, 1.)
        prop = ["linear tet", i(0, 2, 0, 0, 0, 0, 1000, 0)]
        elements = ["/TETRA4/1", *(i(eid, *(cell+1)) for eid, cell in enumerate(conn, 1))]
    else:
        prop = ["brick", i(24, 2)]
        elements = ["/BRICK/1", i(1, 1, 2, 5, 4, 7, 8, 11, 10), i(2, 2, 3, 6, 5, 8, 9, 12, 11)]
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2026, 0), units, units,
        "/PART/1", "bar", i(1, 1), "/PROP/SOLID/1", *prop, f(1.5, .06), "", "",
        "/MAT/LAW36/1", "steel", f(7800), f(200e9, .3),
        i(count, int(bool(cutoff))) + f(0, cutoff), i(0), *table,
        "/FUNCT/1", "static", f(0, 200e6), f(.02, 300e6),
        "/FUNCT/2", "dynamic", f(0, 300e6), f(.02, 400e6),
        "/NODE", *(i(n+1) + f((n%3)*.005, (n//3%2)*.005, (n//6)*.1) for n in range(12)),
        *elements,
    ]
    groups = [(1, 4, 7, 10), (1, 2, 3, 7, 8, 9), range(1, 7), range(7, 13)]
    for gid, nodes in enumerate(groups, 1):
        rows.extend([f"/GRNOD/NODE/{gid}", "face", i(*nodes)])
    for gid, mask in enumerate(("100", "010", "001"), 1):
        rows.extend([f"/BCS/{gid}", "symmetry", f"   {mask} 000" + i(0, gid)])
    rows.extend(["/INIVEL/TRA/1", "pull", f(0, 0, 100) + i(4), "", "/END", ""])
    engine = ["/RUN/xpull/1", f(1e-5), "/ANIM/DT", f(0, 1e-6),
              "/TFILE", f(5e-8), "/DT", f(.03, 0), "/PRINT/-10", "/END", ""]
    return "\n".join(rows), "\n".join(engine)


@pytest.fixture(scope="module", params=[
    pytest.param((0., False), id="hex8-default"), pytest.param((1e5, False), id="hex8-fast"),
    pytest.param((5e4, False), id="hex8-wrapped"), pytest.param((0., True), id="tet4-default"),
])
def reference(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
              ) -> tuple[float, bool, np.ndarray]:
    cutoff, tet = request.param
    folder = tmp_path_factory.mktemp("m15") / "native"
    starter, engine = _deck(cutoff, tet=tet)
    # starter/source/starter/contrl.F:1787 emits 1589 when the Engine
    # deck is written after Starter as in M10.5a. No /DT1/BRICK override.
    assert "/DT1/BRICK" not in engine
    raw, _, cycles = _native(folder, starter, engine, starter_warnings=(1589,) if tet else ())
    rows = csv.DictReader(raw.decode("latin1").splitlines())
    fields = ("time", "INTERNAL ENERGY", "Z-MOMENTUM")
    history = np.array([[float(row[k]) for k in fields] for row in rows])
    assert np.isfinite(history).all() and cycles >= len(history)-1
    assert np.all(np.diff(history[:, 0]) > 0)
    if tet:
        report = (folder / "xpull_0000.out").read_text(errors="replace")
        assert re.search(r"TETRA4 FORMULATION FLAG[^\n=]*=\s*1000\b", report)
        assert history[0, 2] == pytest.approx(1.95, rel=1e-5)
    return cutoff, tet, history.T


def _solve(folder: Path, cutoff: float, device: str, precision: str, *, tet: bool = False) -> tuple[float, ...]:
    folder.mkdir()
    sp, ep = folder / "xpull_0000.rad", folder / "xpull_0001.rad"
    starter, engine = _deck(cutoff, tet=tet)
    sp.write_text(starter, encoding="ascii")
    ep.write_text(engine, encoding="ascii")
    model = load_rad(sp, ep)
    if tet:
        assert model.properties[1].itetra4 == 1000
    model.output.output_dir = str(folder / "mini")
    solver = Solver(model, SolverConfig(device=device, precision=precision, energy_log_every=1,
                                        allow_cpu_fallback=False))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end and result.final_time == 1e-5
    assert np.isfinite(solver.block_states[0][1].state.numpy()).all()
    records = result.energy_history.records
    drift = max(abs(r.total_energy / records[0].total_energy - 1) for r in records)
    assert drift < .02
    frames = ET.parse(result.vtk_pvd_path).findall(".//DataSet")
    momenta = []
    times = []
    for index in (2, 6):
        frame = frames[index]
        file = ET.parse(result.vtk_pvd_path.parent / frame.attrib["file"])
        velocity = np.fromstring(file.findtext(".//DataArray[@Name='velocity']"), sep=" ")
        momenta.append(result.mass @ velocity[2::3])
        times.append(float(frame.attrib["timestep"]))
        assert index <= 1e6 * times[-1] < index + .05
    t0, t1 = times
    ie = np.interp(t1, [r.time for r in records], [r.internal_energy for r in records])
    # Staggered momenta have O(dt) offsets. Average over many cycles.
    stress = (momenta[0] - momenta[1]) / ((t1 - t0) * .005 * .01)
    print(cutoff, device, precision, "drift, IE, mean stress", drift, ie, stress)
    return t0, t1, ie, stress


@pytest.mark.slow
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_pulls(tmp_path: Path, device: str, precision: str) -> None:
    slow, fast = [_solve(tmp_path / str(c), c, device, precision) for c in (0., 1e5)]
    assert fast[3] > slow[3] > 0


@pytest.mark.native
@pytest.mark.skipif(not (ROOT / "exec/starter_win64.exe").is_file(), reason="OpenCourant unavailable")
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_native(tmp_path: Path, reference: tuple[float, bool, np.ndarray], device: str, precision: str) -> None:
    cutoff, tet, (times, ie, momentum) = reference
    t0, t1, energy, stress = _solve(tmp_path / "pull", cutoff, device, precision, tet=tet)
    assert times[0] <= t0 < t1 <= times[-1]
    p0, p1 = np.interp([t0, t1], times, momentum)
    target = [np.interp(t1, times, ie), (p0 - p1) / ((t1 - t0) * .005 * .01)]
    print("native IE, stress", target)
    np.testing.assert_allclose([energy, stress], target, rtol=.02)


@pytest.mark.host
@pytest.mark.parametrize("source,work,cut,expected", [
    ("s", "ms", 0, 10.), ("ms", "s", 0, 10000.), ("ms", "ms", 0, 10.),
    ("ms", "s", 4, 4000.), ("s", "ms", 5000, 5.),
])
def test_units_and_wrapping(tmp_path: Path, source: str, work: str, cut: int, expected: float) -> None:
    rows = ["2e11 .3", f"6 1 0 {cut}", "0", "7 7 7 7 7", "7",
            "0 2 3 4 5", "6", "1 2 3 4 5", "6"]
    body = _material_cards("PLAS_TAB", rows)
    path = tmp_path / "units.rad"
    path.write_text(f"/BEGIN\nrate\n2026 0\nkg m {source}\nkg m {work}\n/NODE\n1 0 0 0\n{body}\n/END\n")
    mat = load_rad(path).materials[1]
    assert mat.rate_cutoff == pytest.approx(expected)
    factor = {"s": 1., "ms": .001}[work] / {"s": 1., "ms": .001}[source]
    np.testing.assert_allclose([c[0] for c in mat.curves], np.arange(7)*factor)
    np.testing.assert_allclose([c[2][0] for c in mat.curves], np.array([1, 1, 2, 3, 4, 5, 6])*1e8*factor**2)
    for elem in ("shell4", "tri3", "truss"):
        prop = TrussProperty(1, area=1.) if elem == "truss" else ShellProperty(1, thickness=.001)
        with pytest.raises(ValueError, match="solid elements"):
            mat.validate_section(elem, prop)


@pytest.mark.host
@pytest.mark.parametrize("option,ids,scales,rates,exc", [
    ("2 2", "7 7", "1 2", "0 1", ValueError),
    ("2 0 0 -1", "7 7", "1 2", "0 1", ValueError),
    ("2 0 0 0 0 1", "7 7", "1 2", "0 1", ValueError),
    ("2", "7 8", "1 2", "0 1", KeyError),
    ("2", "7", "1 2", "0 1", ValueError),
    ("2", "7 7", "1 -1", "0 1", ValueError),
    ("2", "7 7", "1 2", "0 0", ValueError),
    ("2", "7 7", "1 2", "-1 1", ValueError),
    ("2", "7 7", "1 2", "0 1 2", ValueError),
])
def test_bad_table(tmp_path: Path, option: str, ids: str, scales: str, rates: str, exc: type) -> None:
    with pytest.raises(exc):
        _read_cards(tmp_path, _material_cards("LAW36", ["2e11 .3", option, "0", ids, scales, rates]))


def _material(cutoff: float) -> TabulatedPlasticMaterial:
    curves = [(0., [0., .1], [2e8, 2e8]), (5000., [0., .1], [3e8, 3e8])]
    return TabulatedPlasticMaterial(1, "steel", 7800, E=2e11, curves=curves,
                                    rate_mode="deviatoric", rate_cutoff=cutoff)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_rate_and_elastic_unloading(device: str, precision: str) -> None:
    prec = get_precision(precision)
    spec = make_law36_spec(prec)
    ft, mt = prec.wp_float, prec.wp_mat33
    params = spec.param_struct
    update = spec.update_stress

    @wp.kernel(module="unique", enable_backward=False,
               module_options={"fuse_fp": False, "enable_backward": False})
    def probe(p: wp.array(dtype=params), data: wp.array(dtype=ft), meta: wp.array(dtype=wp.int32),
              state: wp.array2d(dtype=ft), out: wp.array2d(dtype=ft)):
        j = wp.tid()
        d = mt()
        d[2, 2] = ft(5000.)
        dt = ft(1.e-6)
        stress, work, ok = update(mt(), d, dt, p[j], state, j, data, meta)
        out[j, 0] = stress[2, 2] - stress[0, 0]
        out[j, 1] = state[j, 2]
        out[j, 2] = state[j, 0]
        d[2, 2] = ft(-600.)
        unload, dw, ok2 = update(stress, d, dt, p[j], state, j, data, meta)
        out[j, 3] = unload[2, 2] - unload[0, 0]
        out[j, 4] = ft(ok + ok2)
        out[j, 5] = dw

    mats = [_material(value / (math.tau * 1e-6)) for value in (0., .25, 2.)]
    packed = spec.pack_block_params(mats, device, prec)
    state = wp.zeros((3, 3), dtype=ft, device=device)
    output = wp.zeros((3, 6), dtype=ft, device=device)
    wp.launch(probe, dim=3, inputs=[*packed, state, output], device=device)
    a = np.array([1., .25, 1.])
    rate = a * 5000 * 2/3
    vm = 2e8 + 2e4 * rate
    stress, first, ep, unload, flags, work = output.numpy().T
    rtol = 2e-5 if precision == "float32" else 1e-9
    assert np.all(flags == 2) and np.all(work < 0) and np.all(ep > 0)
    np.testing.assert_allclose(first, rate, rtol=rtol)
    np.testing.assert_allclose(stress, vm, rtol=rtol)
    np.testing.assert_allclose(unload, vm - 2e11 / 1.3 * .0006, rtol=rtol)
    np.testing.assert_allclose(state.numpy()[:, 2], a * 400 + (1-a) * rate, rtol=rtol)
    np.testing.assert_array_equal(state.numpy()[:, 0], ep)
    assert not np.any(state.numpy()[:, 1])


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_filtered_deletion(device: str, precision: str) -> None:
    mat = _material(10000.)
    mat.eps_max = .001
    solver = _axial_increment(device, mat, 5000., precision=precision)
    result = solver.run()
    assert result.status_code == STATUS_OK and result.cell_fields["active"][0] == 0
    assert not result.mass.any() and not solver.block_states[0][1].stress.numpy().any()


@pytest.mark.host
@pytest.mark.parametrize("first", [0, 1])
def test_max_table(tmp_path: Path, first: int) -> None:
    rows = ["2e11 .3", "100 0", "0", *([i(7, 7, 7, 7, 7)] * 20), *([f(1, 1, 1, 1, 1)] * 20),
            *(f(*range(j, j+5)) for j in range(first, 100+first, 5))]
    mat = _read_cards(tmp_path, _material_cards("LAW36", rows)).materials[1]
    assert [r for r, _, _ in mat.curves] == list(range(100+first))
    rows[1] = "101 0"
    with pytest.raises(ValueError, match="N_funct"):
        _read_cards(tmp_path, _material_cards("LAW36", rows))


@pytest.mark.host
@pytest.mark.parametrize("cut,rate,scale", [("5e-324", "1", "1"), ("1", "5e-324", "1"), ("1", "1", "5e-324")])
def test_unit_underflow(tmp_path: Path, cut: str, rate: str, scale: str) -> None:
    rows = ["2e11 .3", f"2 0 0 {cut}", "0", "7 7", f"1 {scale}", f"0 {rate}"]
    path = tmp_path / "units.rad"
    body = _material_cards("LAW36", rows)
    path.write_text(f"/BEGIN\nrate\n2026 0\nkg m s\nkg m us\n/NODE\n1 0 0 0\n{body}\n/END\n")
    with pytest.raises(ValueError, match="LAW36"):
        load_rad(path)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_filtered_johnson_damage(device: str, precision: str) -> None:
    mat = _material(10000.)
    failure = JohnsonCookFailure(1, 1, D1=.01, D4=.2, eps0_dot=10)
    solver = _axial_increment(device, mat, 5000., failure=failure, precision=precision)
    result = solver.run()
    assert result.status_code == STATUS_OK
    ep, plastic, rate = solver.block_states[0][1].state.numpy()[0]
    expected = math.tau * 1e4 * 1e-6 * 2/3 * 5000
    rtol = 2e-5 if precision == "float32" else 1e-9
    assert rate == pytest.approx(expected, rel=rtol) and plastic > rate
    damage = ep / (.01 * (1 + .2 * math.log(expected / 10)))
    assert result.cell_fields["damage"][0] == pytest.approx(damage, rel=rtol)


@pytest.mark.host
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_packed_sizes(precision: str) -> None:
    prec = get_precision(precision)
    size = np.dtype(prec.np_float).itemsize
    spec = make_law36_spec(prec)
    mat = _material(1e4)
    # Existing unfiltered trusses share this struct, plus fail-none and density.
    assert line_parameter_bytes(mat.law_type, None, 1, size) == ctypes.sizeof(spec.param_struct.ctype) + 4 + 8
    _, data, meta = spec.pack_block_params([mat], "cpu", prec)
    assert mat.estimate_table_bytes(size) == data.numpy().nbytes + meta.numpy().nbytes


@pytest.mark.host
@pytest.mark.parametrize("field", ["cutoff", "first_rate", "rate", "first_strain", "yield"])
def test_float32_underflow(field: str) -> None:
    mat = _material(1e4)
    if field == "cutoff":
        mat.rate_cutoff = 1e-55
    elif field in ("first_rate", "rate"):
        index = 0 if field == "first_rate" else -1
        mat.curves[index] = (1e-55, *mat.curves[index][1:])
    elif field == "first_strain":
        mat.curves[0][1][0] = 1e-55
    else:
        mat.curves[-1][2][1] = 1e-55
    prec = get_precision("float32")
    with pytest.raises(ValueError, match="LAW36"):
        make_law36_spec(prec).pack_block_params([mat], "cpu", prec)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_tet_filtered_patch(device: str, precision: str) -> None:
    nodes, conn = _box(2, 1, 1, .5)
    mat = _material(1e4)
    model = _solid(nodes, conn, mat)
    for j, xyz in enumerate(nodes):
        model.add_inivel([j], vz=xyz[2]*5000/(1-.0025))
    model.output = OutputRequest(t_end=1e-6)
    solver = Solver(model, SolverConfig(precision=precision, device=device, allow_cpu_fallback=False))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.cycles == 1
    rtol = 2e-5 if precision == "float32" else 1e-9
    rate = math.tau * mat.rate_cutoff * 1e-6 * 2/3 * 5000
    np.testing.assert_allclose(solver.block_states[0][1].state.numpy()[:, 2], rate, rtol=rtol)
    np.testing.assert_allclose(result.cell_fields["von_mises"], 2e8 + 2e4 * rate, rtol=rtol)


@pytest.mark.host
@pytest.mark.parametrize("values", [
    {"E": 1e-49}, {"E": 1e40}, {"rho": 1e-50}, {"rho": 1e40},
    {"nu": 1e-50}, {"nu": .5 - 1e-10}, {"nu": -1. + 1e-10},
    {"E": 1e35, "nu": .49999},  # Bulk modulus overflows.
    {"E": 3e38, "nu": -.9},    # Shear modulus overflows.
    {"E": 1e38, "nu": -.6},    # 3G overflows even though G fits.
    {"E": 1e-40, "nu": 1e-6},  # Nonzero lambda rounds to zero.
    {"E": 1e38, "rho": 1e-42},  # Dilatational wave speed overflows.
])
def test_filtered_elastic_precision(values: dict[str, float]) -> None:
    mat = _material(1e4)
    for name, value in values.items():
        setattr(mat, name, value)
    # The source is representable in double, but narrowing it would change physics.
    make_law36_spec(get_precision("float64")).pack_params(mat)
    prec = get_precision("float32")
    with pytest.raises(ValueError, match="LAW36"):
        make_law36_spec(prec).pack_block_params([mat], "cpu", prec)
