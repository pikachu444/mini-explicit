# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
# OpenCourant engine/source/materials/mat/mat034/sigeps34c.F
# OpenCourant engine/source/materials/mat/mat042/sigeps42c.F
"""BT prescribed strain, relaxation and reversal on a two-by-two panel."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from miniexp import Solver, SolverConfig, STATUS_OK
from miniexp.io.rad import load_rad
from miniexp.materials import get_material_spec
from miniexp.model import ElasticMaterial, Part, ShellProperty, SolidProperty
from miniexp.precision import get_precision
from miniexp.resources import estimate_model_memory
from test_m65_advanced_shells import _evaluate
from test_m7_native import ROOT, _floats as f, _ints as i, _native


def _patch(law: int, biaxial: bool, variable: bool = True, smooth: bool = True) -> str:
    units = "                  kg                   m                   s"
    rows = [
        "#RADIOSS STARTER", "/BEGIN", "xpull", i(2024, 0), units, units,
        "/PART/1", "patch", i(1, 1), "/PROP/SHELL/1", "BT",
        i(1, 2, 0, 0, 0) + " "*10 + f(0), f(.01, .01, .01, 0, 0),
        i(1 if variable else 3) + " "*10 + f(.001, 5/6) + " "*10 + i(int(variable), 1, 0),
        f"/MAT/LAW{law}/1", "polymer", f(1000),
    ]
    if law == 34:
        rows += [f(1e7), f(1e6, 5e5, 1000), f(0, 0, 0)]
    elif law == 42:
        rows += [f(.45, 0)+i(0, 0)+f(0)+i(0, 1), f(4e5, 0, 0, 0, 0), "", f(2, 0, 0, 0, 0), ""]
    else:
        raise ValueError(law)
    rows += ["/NODE", *(i(n+1) + f(n%3*.05, n//3*.05, 0) for n in range(9)),
             "/SHELL/1", *(i(e, n, n+1, n+4, n+3) for e, n in enumerate((1, 2, 4, 5), 1)),
             "/GRNOD/NODE/1", "all", i(*range(1, 10)), "/BCS/1", "planar",
             ("   001 111" if biaxial else "   011 111") + i(0, 1),
             "/FUNCT/1", "strain"]
    u = np.linspace(0, 1, 2049 if smooth else 2)
    ramp = .025 * (1 - np.cos(np.pi*u))
    rows.extend(f(.001*t, y) for t, y in zip(u, ramp))
    rows.extend(f(.002+.001*t, y) for t, y in zip(u, ramp[::-1]))
    rows.append(f(.004, 0))
    for axis, stride in (("X", 1), ("Y", 3)):
        if axis == "Y" and not biaxial:
            break
        for k in range(3):
            group = 2 + k + (3 if axis == "Y" else 0)
            rows += [f"/GRNOD/NODE/{group}", "line", i(*(1 + k*stride + j*(3//stride) for j in range(3)))]
            if k == 0:
                rows += [f"/BCS/{group}", "fixed", ("   100 000" if axis == "X" else "   010 000") + i(0, group)]
            else:
                rows += [f"/IMPDISP/{group}", "stretch", i(1) + axis.rjust(10) + i(0, 0, group, 0, 0),
                         f(1, .05*k, 0, 0)]
    return "\n".join([*rows, "/END", ""])


def _engine(stop: float, cfl: float) -> str:
    return "\n".join(["/RUN/xpull/1", f(stop), "/TFILE", f(1e-8), "/ANIM/DT", f(0, stop-3e-6),
                      "/DT", f(cfl, 0), "/END", ""])


def _model(folder: Path, starter: str, engine: str):
    (folder / "xpull_0000.rad").write_text(starter, encoding="ascii")
    (folder / "xpull_0001.rad").write_text(engine, encoding="ascii")
    return load_rad(folder / "xpull_0000.rad")


@pytest.fixture(scope="module", params=[
    (law, vary, biax) for law, vary in ((34, True), (34, False), (42, True)) for biax in (False, True)
], ids=["34-axial", "34-biaxial", "34-fixed-axial", "34-fixed-biaxial", "42-axial", "42-biaxial"])
def panel(request):
    law, variable, biaxial = request.param
    return _patch(law, biaxial, variable), law, variable, biaxial


@pytest.fixture(scope="module")
def native_panel(tmp_path_factory: pytest.TempPathFactory, panel) -> np.ndarray:
    if not (ROOT / "exec/starter_win64.exe").is_file():
        pytest.skip("OpenCourant unavailable")
    starter, law, variable, _ = panel
    folder = tmp_path_factory.mktemp("bt")
    values = []
    for milliseconds in (1, 2, 3):
        stop = milliseconds * .001
        engine = _engine(stop, .002 if law == 34 else .0002)
        raw, _, cycles = _native(folder / f"common{milliseconds}", starter, engine)
        # Output-only replay writes every cycle near the last sample. The input
        # solver deliberately rejects nonzero ANIM starts and extra field cards.
        output = "/ANIM/SHELL/TENS/STRESS/MEMB\n/ANIM/ELEM/THIC\n"
        extra = engine.replace(f(0, stop-3e-6), f(stop-3e-6, 1e-8)).replace("\n/DT\n", "\n"+output+"/DT\n")
        check, vtk, count = _native(folder / f"fields{milliseconds}", starter, extra)
        assert count == cycles and raw == check
        row = list(csv.DictReader(raw.decode("latin1").splitlines()))[-1]
        stress = np.array(vtk.split("TENSORS 2DELEM_Stress_(membrane) float\n")[1].split()[:36], float)[::9]
        thickness = np.array(vtk.split("SCALARS 2DELEM_Thickness float 1\nLOOKUP_TABLE default\n")[1].split()[:4], float)
        t = float(row["time"])
        assert 0 <= stop - t <= 1.01*float(row["TIME STEP"])
        np.testing.assert_allclose(stress, stress[0], rtol=1e-5)
        np.testing.assert_allclose(thickness, thickness[0], rtol=1e-5)
        assert np.all(thickness > 0)
        values.append([stress[0], thickness[0], float(row["INTERNAL ENERGY"])])
    assert np.isfinite(values).all()
    assert (values[0][1] < .99e-3) == variable
    if law == 34:
        assert 0 < values[1][0] < values[0][0]
    else:
        assert values[1][0] == pytest.approx(values[0][0], rel=.01)
    return np.array(values)


def _trace(folder: Path, panel, device: str, precision: str, cfl: float,
           stop: float, scale: np.ndarray) -> np.ndarray:
    starter, law, variable, _ = panel
    model = _model(folder, starter, _engine(stop, cfl))
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert abs(result.final_time - stop) < 1.e-12
    handler, b = solver.block_states[0]
    sig = b.stress.numpy()
    thickness = handler.extract_cell_fields(b)["thickness"]
    assert np.isfinite(sig).all() and np.isfinite(b.state.numpy()).all()
    assert np.all(thickness > 0)
    # At complete elastic unloading the exact fiber stress vanishes. Allow
    # one spacing of the bulk modulus (the scale multiplying J-1), and
    # separately check every fiber against the original peak stress scale.
    atol = 0.
    if law == 42 and stop == .003:
        bulk = model.materials[1].contact_bulk_modulus()
        atol = abs(np.spacing(sig.dtype.type(bulk)))
        assert np.max(abs(sig[:, 0, 0])) < 1e-4*scale[0]
    np.testing.assert_allclose(sig[:, 0, 0], sig[0, 0, 0], rtol=1e-4, atol=atol)
    np.testing.assert_allclose(thickness, thickness[0], rtol=1e-5)
    rec = result.energy_history.records[-1]
    axial = sig[:, 0, 0].astype(np.float64)
    if law == 42:
        axial += b.viscous.numpy()[:, 0]
    data = np.column_stack([axial, np.repeat(thickness, b.max_ipts),
                            np.full(len(axial), rec.internal_energy)])
    residual = np.max(abs(sig[:, 2, 2]))
    # The prescribed curve starts and ends each segment at rest. KE uses
    # the staggered half-step velocity and actuator work the full drift.
    balance = abs(rec.total_energy)
    assert np.isfinite(data).all()
    assert residual <= (1e-4 if precision == "float32" else 1e-8)*scale[0]
    peak = max(r.internal_energy for r in result.energy_history.records)
    assert balance < .02*peak
    if stop < .003:
        assert np.all((data[:, 1] < .99e-3) == variable)
    elif law == 34:
        assert np.all(axial < 0)
    assert rec.internal_energy > 0
    print("BT", panel[1:], device, precision, cfl, stop, data[0], balance/peak, residual)
    return data


@pytest.mark.slow
@pytest.mark.native
@pytest.mark.parametrize("precision", ["float64", "float32"])
@pytest.mark.parametrize("milliseconds", [1, 2, 3])
def test_native_panel(tmp_path: Path, panel, native_panel: np.ndarray, device: str,
                      precision: str, milliseconds: int) -> None:
    cfl = .002 if panel[1] == 34 else .0002
    scale = np.max(abs(native_panel), axis=0)
    stop = milliseconds * .001
    data = _trace(tmp_path, panel, device, precision, cfl, stop, scale)
    errors = abs(data - native_panel[milliseconds-1])/scale
    print("native", errors.max(axis=0))
    assert np.all(errors < .01)
    refined = _trace(tmp_path, panel, device, precision, .5*cfl, stop, scale)
    assert np.all(abs(data-refined) < .01*scale)


@pytest.mark.host
def test_bt_limits(tmp_path: Path) -> None:
    base = _patch(34, False, smooth=False)
    with pytest.raises(ValueError, match="Ithick=1"):
        _model(tmp_path, base.replace(i(1)+" "*10+f(.001), i(3)+" "*10+f(.001)), _engine(.001, .002))
    model = _model(tmp_path, base, _engine(.001, .002))
    model.add_rwall((0, 0, -1), (0, 0, 1))
    with pytest.raises(ValueError, match="Ithick=1"):
        model.validate()
    model.rigid_walls.clear()
    model.materials[1].prony_shear.append((1e4, 400))
    with pytest.raises(ValueError, match="single-branch"):
        model.validate()
    with pytest.raises(ValueError, match="single-branch"):
        _model(tmp_path, base.replace(i(1, 1, 0)+"\n/MAT", i(0, 1, 0)+"\n/MAT"), _engine(.001, .002))
    prony = (base.split("/MAT/")[0] + "/MAT/LAW1/1\nbase\n1000\n2e6 .4\n"
             "/VISC/PRONY/1\n1 0 0 0\n500000 1000 0 0\n/NODE\n" + base.split("/NODE\n", 1)[1])
    with pytest.raises(ValueError, match="VISC/PRONY"):
        _model(tmp_path, prony, _engine(.001, .002))
    rubber = _patch(42, False, smooth=False)
    with pytest.raises(ValueError, match="Neo-Hookean"):
        _model(tmp_path, rubber.replace(f(2, 0, 0, 0, 0), f(1.5, 0, 0, 0, 0)), _engine(.001, .002))
    with pytest.raises(ValueError, match="Neo-Hookean"):
        _model(tmp_path, _patch(42, False, False, False), _engine(.001, .002))


@pytest.mark.host
@pytest.mark.parametrize("law", [34, 42])
def test_bt_wrong_section(tmp_path: Path, law: int) -> None:
    model = _model(tmp_path, _patch(law, False, smooth=False), _engine(.001, .002))
    model.properties[1] = SolidProperty(1)
    with pytest.raises(ValueError, match="SolidProperty.*shell4"):
        model.validate()
    with pytest.raises(ValueError, match="SolidProperty.*shell4"):
        model.build_element_blocks()


@pytest.mark.host
@pytest.mark.parametrize("law, field", [(34, "Prony beta"), (42, "LAW42 sigma_cut")])
def test_bt_unit_underflow(tmp_path: Path, law: int, field: str) -> None:
    lines = _patch(law, False, smooth=False).splitlines()
    lines[5] = "                  kg                   m                  us"
    if law == 42:
        index = lines.index("/MAT/LAW42/1") + 3
        lines[index] = lines[index].replace(f(.45, 0), f(.45, 5e-324))
    else:
        index = lines.index("/MAT/LAW34/1") + 4
        lines[index] = f(1e6, 5e5, 5e-324)
    with pytest.raises(ValueError, match=field + " out of range after unit conversion"):
        _model(tmp_path, "\n".join(lines)+"\n", _engine(.001, .002))


@pytest.mark.host
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_bt_capability_contract(tmp_path: Path, precision: str) -> None:
    specs = {}
    for law in (34, 42):
        mat = _model(tmp_path, _patch(law, False, smooth=False), _engine(.001, .002)).materials[1]
        spec = get_material_spec(mat.law_type, get_precision(precision))
        assert mat.supports_variable_thickness and spec.bt_thickness_index == 7
        for invalid in (-1, True, spec.n_state):
            with pytest.raises(ValueError, match="thickness index"):
                replace(spec, bt_thickness_index=invalid)
        specs[law] = spec
    assert specs[34].bt_default_dm == 0
    assert specs[42].bt_default_dm == .03
    assert specs[42].bt_update is not None and specs[42].bt_wave_state is not None
    for invalid in (-1., np.inf, np.nan):
        with pytest.raises(ValueError, match="default Dm"):
            replace(specs[42], bt_default_dm=invalid)
    with pytest.raises(ValueError, match="wave speed"):
        replace(specs[42], bt_wave_state=None)
    with pytest.raises(ValueError, match="viscosity"):
        replace(specs[34], bt_default_dm=.03)


@pytest.mark.host
@pytest.mark.parametrize("law", [34, 42])
def test_bt_parameter_precision(tmp_path: Path, law: int) -> None:
    mat = _model(tmp_path, _patch(law, False, smooth=False), _engine(.001, .002)).materials[1]
    if law == 34:
        mat.prony_shear = [(5.e5, 1.e-60)]
    else:
        mat.ogden_terms = [(1.e-60, 2.)]
    get_material_spec(mat.law_type, get_precision("float64")).pack_params(mat)
    with pytest.raises(ValueError, match="not representable"):
        get_material_spec(mat.law_type, get_precision("float32")).pack_params(mat)


@pytest.mark.host
def test_thickness_block_separation(tmp_path: Path) -> None:
    model = _model(tmp_path, _patch(34, False, smooth=False), _engine(.001, .002))
    model.add_property(replace(model.properties[1], prop_id=2, variable_thickness=False, n_ipts=3))
    model.add_part(replace(model.parts[1], part_id=2, property_id=2))
    model.add_elements("shell4", 2, [[0, 1, 4, 3]])
    blocks = model.build_element_blocks()
    assert len(blocks) == 2
    assert {next(iter(block.properties.values())).variable_thickness for block in blocks} == {False, True}


@pytest.mark.parametrize("law", [34, 42])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_bt_mixed_thickness(tmp_path: Path, law: int, device: str, precision: str) -> None:
    model = _model(tmp_path, _patch(law, False, smooth=False), _engine(.001, .002))
    model.add_material(ElasticMaterial(2, "sheet", 1000., 2.e6, .3))
    for pid, family, nodes in ((2, "shell4", [0, 1, 4, 3]), (3, "tri3", [1, 2, 5])):
        model.add_property(ShellProperty(pid, thickness=pid*.001))
        model.add_part(Part(pid, family, material_id=2, property_id=pid))
        model.add_elements(family, pid, [nodes])
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    b = solver.block_states[0][1]
    state = b.state.numpy().copy()
    state[0, 7] = -.125
    b.state.assign(state)
    thickness = solver._collect_cell_fields()["thickness"]
    np.testing.assert_allclose(thickness, [.000875, .001, .001, .001, .002, .003], rtol=1.e-12)
    assert b.prop_params_arr.numpy()["dm"][0] == pytest.approx(.03 if law == 42 else 0.)


@pytest.mark.parametrize("law, variable", [(34, True), (34, False), (42, True)])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_bt_shear_and_memory(tmp_path: Path, law: int, variable: bool, device: str, precision: str) -> None:
    model = _model(tmp_path, _patch(law, False, variable=variable, smooth=False), _engine(.001, .002))
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    handler, b = solver.block_states[0]
    assert b.max_ipts == (1 if variable else 3)
    assert b.state.shape == (b.n_elem*b.max_ipts, b.n_state)
    estimated = estimate_model_memory(model, solver.element_blocks, precision).element_bytes
    assert estimated == handler.estimate_block_bytes(b.block, solver.prec)
    assert estimated >= sum(a.capacity for a in vars(b).values() if isinstance(a, wp.array))
    dt, gamma = 1.e-4, .04
    v = model.nodes[:, [1, 0, 2]] * (.5*gamma/dt)
    _evaluate(solver, model.nodes, v, np.zeros_like(v), dt)
    if law == 34:
        expected = gamma * (5.e5 + 5.e5*(-np.expm1(-1000*dt))/(1000*dt))
    else:
        # Principal log strains are ±gamma/2. Solve the transverse Cauchy
        # stress equation independently in stretch, not rate.
        lo, hi = .5, 2.
        k = model.materials[1].contact_bulk_modulus()
        for _ in range(64):
            j = (lo+hi)/2
            zz = 4.e5 * (2*j*j - 2*np.cosh(gamma))/(3*j**(5/3)) + k*(j-1)
            if zz > 0:
                hi = j
            else:
                lo = j
        expected = 4.e5 * np.sinh(gamma) / j**(5/3)
    stress = b.stress.numpy()
    tolerance = 1.e-4 if precision == "float32" else 1.e-8
    np.testing.assert_allclose(stress[:, 0, 1], expected, rtol=tolerance)
    assert max(abs(stress[:, 2, 2])) <= tolerance*expected


@pytest.mark.parametrize("law", [34, 42])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_bt_rollback(tmp_path: Path, law: int, device: str, precision: str) -> None:
    model = _model(tmp_path, _patch(law, False, smooth=False), _engine(.001, .002))
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    _, b = solver.block_states[0]
    # Corrupt the trial state at a single point. No other element shares
    # this point or its thickness even though all use the same property.
    state = b.state.numpy().copy()
    state[1, 7] = -1.
    state[:, 0] = 1.e4 if law == 34 else .01
    b.state.assign(state)
    solver._launch_internal_forces(1.e-6, .002)
    assert solver.status_buf.numpy()[0] == 4
    np.testing.assert_array_equal(b.state.numpy()[1], state[1])
    np.testing.assert_array_equal(b.stress.numpy()[1], 0.)
    assert np.any(b.state.numpy()[0] != state[0])
