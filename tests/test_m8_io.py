# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Mixed 1D Starter decks, dimensional response, geometry errors and VTK.

OpenCourant card layouts under hm_cfg_files/config/CFG/
radioss110/PROP/prop_p2_trus.cfg, radioss110/PROP/prop_p3_beam.cfg,
radioss140/PROP/prop_p4_spring.cfg, radioss2018/PROP/prop_p13_spr_beam.cfg.
Length normalization follows starter/source/elements/spring/rinit3.F.
"""

from __future__ import annotations

from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from miniexp import (
    BeamProperty, ElasticMaterial, Model, OutputRequest, Part, Solver, SolverConfig,
    SpringBeamProperty, SpringProperty, TrussProperty,
)
from miniexp.io.rad import load_rad
from miniexp.io.vtk import VtkWriter


# Numerical values of one kg, one metre and one second in each deck.
SI = "kg m s"
UNITS = {SI: (1., 1., 1.), "Mg mm s": (1e-3, 1e3, 1.), "g mm ms": (1e3, 1e3, 1e3)}


def _deck(source: str = SI, work: str = SI, fixed: bool = False, curve_mode: str = "normalized") -> str:
    """Seven independent node pairs, a shared orientation node and a forward curve."""
    mass, length, time = UNITS[source]
    force = mass * length / time**2

    def row(layout: str, *values: float) -> str:
        fields = iter(f"{v:.14g}" for v in values)
        if not fixed:
            return " ".join(fields)
        return "".join(" " * 10 if k == "_" else next(fields).rjust(10 if k == "i" else 20)
                       for k in layout)

    lines = [
        "/BEGIN", "bars", "2026 0", source, work,
        "/MAT/LAW1/1", "elastic", row("f", 8*mass/length**3), row("ff", 4000*force/length**2, .25),
        "/PROP/TYPE2/1", "rod", row("ff", .125*length**2, 0),
        "/PROP/TYPE3/2", "beam", row("_i", 4), row("ff", .025, 0),
        row("ffff", .25*length**2, .03125*length**4, .015625*length**4, .046875*length**4),
        "   000 000         1" if fixed else row("ii", 0, 1),
    ]
    for ileng in (0, 1):
        lam = length**ileng
        kt = force * lam / length
        kr = force * length * lam
        # Either put the length unit in AScale or in the abscissae.
        fid = 92 if not ileng and curve_mode == "dimensional" else 91
        a_scale = 2*length/lam if curve_mode == "normalized" else 2
        lines.extend([
            f"/PROP/TYPE4/{4+ileng}", "curve", row("f___iii", 8*mass/lam, 0, 0, ileng),
            row("fffff", 120*kt, 2*kt*time, 0, 0, 0),
            # Rupture at physical extensions -0.5 m and +1 m after applying AScale1.
            row("iiiii_ff", 0 if curve_mode == "linear" else fid, 0, 0, 0, 0,
                -.5*length/a_scale, length/a_scale),
            row("ffff", 0, 0, a_scale, 0),
            f"/PROP/TYPE13/{6+ileng}", "coupling",
            row("ffiiiiii", 6*mass/lam, .5*mass*length**2/lam, 0, 0, 0, 0, ileng, 0),
        ])
        # prop_p13_spr_beam.cfg emits ±1e30 for disabled limits.
        limits = (-1e30, 1e30) if fixed else (0, 0)
        for i, scale in enumerate((kt, kt, kt, kr, kr, kr), 1):
            lines.extend([row("fffff", 10*i*scale, .1*i*scale*time, 0, 0, 0),
                          row("iiiii_ff", 0, 0, 0, 0, 0, *limits), row("ffff", 0, 0, 0, 0)])
        lines.extend([row("fffi", 0, 0, 0, 0)] + [row("ffff", 0, 0, 0, 0)] * 6)
    if curve_mode != "linear":
        lines.extend(["/FUNCT/91", "hardening", row("ff", 0, 0), row("ff", .004, 4*force),
                      row("ff", .01, 16*force)])
    if curve_mode == "dimensional":
        lines.extend(["/FUNCT/92", "hardening", row("ff", 0, 0), row("ff", .004*length, 4*force),
                      row("ff", .01*length, 16*force)])
    lines.append("/NODE")
    for pid in range(1, 8):
        lines.extend([row("ifff", pid*10+1, .5*length, 0, 0),
                      row("ifff", pid*10+2, 2.5*length, 0, 0)])
    lines.append(row("ifff", 999, .5*length, 0, 2*length))
    for pid, family in enumerate(("TRUSS", "BEAM", "BEAM") + ("SPRING",)*4, 1):
        lines.extend([f"/PART/{pid}", "line", row("ii", 2 if pid == 3 else pid, int(pid <= 3)),
                      f"/{family}/{pid}"])
        nodes = (pid, pid*10+1, pid*10+2)
        if family == "BEAM":
            lines.append(row("iiiifff", *nodes, 999, 0, length if pid == 3 else 0, 0))
        elif family == "SPRING":
            lines.append(row("iiiiiii__i", *nodes, 999 if pid >= 6 else 0, 0, 0, 0, 0))
        else:
            lines.append(row("iii", *nodes))
    return "\n".join([*lines, "/END", ""])


def _read(tmp_path: Path, deck: str) -> Model:
    path = tmp_path / "bars_0000.rad"
    path.write_text(deck, encoding="utf-8")
    return load_rad(path)


@pytest.mark.host
@pytest.mark.parametrize("source,work", list(product(UNITS, repeat=2)))
@pytest.mark.parametrize("fixed", (True, False))
def test_sections_and_orientation(tmp_path: Path, source: str, work: str, fixed: bool) -> None:
    deck = _deck(source, work, fixed)
    if fixed:
        for number, alias in [(2, "TRUS"), (3, "BEAM"), (4, "SPRING"), (13, "SPR_BEAM")]:
            deck = deck.replace(f"/TYPE{number}/", f"/{alias}/")
    model = _read(tmp_path, deck)
    assert model.source_units == tuple(source.split()) and model.units == tuple(work.split())
    mass, length, time = UNITS[work]
    force = mass * length / time**2
    rod, beam = model.properties[1], model.properties[2]
    assert (beam.ismstr, beam.ishear, beam.dm, beam.df) == (4, 1, .025, .01)
    np.testing.assert_allclose([rod.area, beam.area], np.array([.125, .25])*length**2)
    np.testing.assert_allclose([beam.iyy, beam.izz, beam.ixx], np.array([2, 1, 3])*length**4/64)
    for ileng in (0, 1):
        lam = length**ileng
        axial, six = model.properties[4+ileng], model.properties[6+ileng]
        assert axial.ileng == six.ileng == ileng
        assert model.parts[4+ileng].material_id is model.parts[6+ileng].material_id is None
        np.testing.assert_allclose([axial.mass, six.mass, six.inertia],
                                   np.array([8, 6, .5*length**2])*mass/lam, rtol=1e-12, atol=0)
        np.testing.assert_allclose([axial.delta_min, axial.delta_max], [-.5*length, length])
        np.testing.assert_allclose([axial.k, axial.c], np.array([120, 2*time])*force*lam/length)
        x_scale = (length / UNITS[source][1])**(1-ileng)
        assert axial.a_scale == pytest.approx(2*length/lam)
        np.testing.assert_allclose(axial.force_curve[0], np.array([0, .004, .01])*x_scale)
        np.testing.assert_allclose(axial.force_curve[1], np.array([0, 4, 16])*force)
        units = np.array([1/length]*3 + [length]*3) * force * lam
        np.testing.assert_allclose(six.k, np.arange(1, 7)*10*units, rtol=1e-12, atol=0)
        np.testing.assert_allclose(six.c, np.arange(1, 7)*.1*units*time, rtol=1e-12, atol=0)
    meshes = {mesh.part_id: mesh for mesh in model.element_meshes}
    for pid in (2, 6, 7):
        np.testing.assert_allclose(meshes[pid].orientations, [[0, 0, 2*length]])
    np.testing.assert_allclose(meshes[3].orientations, [[0, length, 0]])  # Explicit vector wins over N3.
    assert all(mesh.conn.shape == (1, 2) for mesh in meshes.values())


@pytest.mark.parametrize("precision", ("float32", "float64"))
@pytest.mark.parametrize("limit", (-.5, 1.))
@pytest.mark.parametrize("curve_mode", ("linear", "normalized"))
def test_type4_rupture_limits(tmp_path: Path, device: str, precision: str,
                              limit: float, curve_mode: str) -> None:
    model = _read(tmp_path, _deck(SI, "g mm ms", curve_mode=curve_mode))
    sol = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False))
    # Both members have L0=2 m. Ileng changes the response but not the rupture test.
    tips = [7, 9]
    for factor, active in [(1., True), (1.125, False)]:
        x = model.nodes.copy()
        x[tips, 0] += 1000 * limit * factor
        sol.x.assign(x.astype(sol.prec.np_float))
        sol.f.zero_()
        sol.dt_min_buf.fill_(1e20)
        sol._launch_internal_forces(1., .6)
        assert sol._check_status_or_raise(1, 1.) == 0
        np.testing.assert_array_equal(sol.mass.numpy()[tips] > 0, [active, active])


@pytest.mark.host
@pytest.mark.parametrize("row", [
    "     0 001", "   000  10", "   000 100         1", "     1 000",
    "    1  000", "   100 000", "   0001000", "000 001", "0 001",
])
def test_reject_beam_rotation_releases(tmp_path: Path, row: str) -> None:
    deck = _deck(fixed=True).replace("   000 000         1", row)
    with pytest.raises(ValueError, match="Wdof|blank column"):
        _read(tmp_path, deck)


@pytest.mark.host
@pytest.mark.parametrize("alias", ("TYPE02", "TRUSS"))
def test_alternate_names_and_blank_df(tmp_path: Path, alias: str) -> None:
    deck = (_deck(SI, "Mg mm s").replace("/TYPE2/", f"/{alias}/").replace("/TYPE3/", "/TYPE03/")
            .replace("/TYPE4/", "/TYPE04/").replace("0.025 0\n", "0.025\n")
            .replace("0.125 0\n", "0.125 0.01\n"))
    model = _read(tmp_path, deck)
    assert model.properties[1].gap_ini == pytest.approx(10.)
    assert model.properties[2].df == .01


def _response(model: Model, device: str) -> np.ndarray:
    """Exercise independent DOFs of each member and convert the assembled response to SI."""
    mass, length, time = UNITS[" ".join(model.units)]
    force = mass * length / time**2
    dt = .125 * time
    sol = Solver(model, SolverConfig(device=device, precision="float64", allow_cpu_fallback=False))
    v, w = np.zeros_like(model.nodes), np.zeros_like(model.nodes)
    v[1::2, 0] = .125 * length / time
    for end in (3, 5, 11, 13):
        v[end, 1:] = np.array([.0625, .03125]) * length / time
        w[end] = np.array([.125, .25, .375]) / time
    sol.v.assign(v)
    sol.omega.assign(w)
    sol.x.assign(model.nodes + dt*v)
    sol.f.zero_()
    sol.moment.zero_()
    sol.dt_min_buf.fill_(1e20)
    sol._launch_internal_forces(dt, .6)
    assert sol._check_status_or_raise(1, dt) == 0
    forces = sol.f.numpy() / force
    assert np.all(forces[0:14:2, 0] > 0)
    # Extension 1/64 m, AScale=2, lengths 2 m. The two evaluations straddle the knot.
    elastic = [120/64, 120/128] if model.properties[4].force_curve is None else [11.625, 3.90625]
    np.testing.assert_allclose(forces[[6, 8], 0], np.add(elastic, [.25, .125]), rtol=1e-10)
    return np.concatenate([forces.ravel(), sol.moment.numpy().ravel() / (force*length),
                           sol.mass.numpy() / mass, sol.rot_mass.numpy() / (mass*length**2),
                           sol.energy_buf.numpy()[:1] / (force*length), sol.dt_min_buf.numpy()/time])


@pytest.mark.parametrize("curve_mode", ("linear", "normalized", "dimensional"))
def test_mixed_1d_unit_invariance(tmp_path: Path, device: str, curve_mode: str) -> None:
    ref = _response(_read(tmp_path, _deck(curve_mode=curve_mode)), device)
    nonzero = ref != 0
    maximum = 0.
    for source, work in product(UNITS, repeat=2):
        if source == work == SI:
            continue
        actual = _response(_read(tmp_path, _deck(source, work, curve_mode=curve_mode)), device)
        np.testing.assert_allclose(actual, ref, rtol=1e-10, atol=0, err_msg=f"{source} -> {work}")
        maximum = max(maximum, np.max(np.abs((actual[nonzero]-ref[nonzero])/ref[nonzero])))
    print(f"[M8 1D {device}/float64 {curve_mode}] maximum componentwise relative unit error = {maximum:.12g}")


def test_vtk_mixed_lines(tmp_path: Path) -> None:
    model = _read(tmp_path, _deck())
    model.add_inivel([1, 3, 5, 7, 9, 11, 13], vx=.125)
    model.output = OutputRequest(t_end=1e-3)
    result = Solver(model, SolverConfig(device="cpu", precision="float64")).run(VtkWriter(tmp_path))
    frames = ET.parse(result.vtk_pvd_path).findall(".//DataSet")
    assert [float(f.attrib["timestep"]) for f in frames] == [0., 1e-3]
    piece = ET.parse(tmp_path / frames[-1].attrib["file"]).find(".//Piece")
    assert piece.attrib["NumberOfCells"] == "7"
    arrays = {a.attrib["Name"]: np.fromstring(a.text, sep=" ") for a in piece.findall("Cells/DataArray")}
    np.testing.assert_array_equal(arrays["types"], [3]*7)
    np.testing.assert_array_equal(arrays["offsets"], np.arange(2, 15, 2))
    np.testing.assert_array_equal(arrays["connectivity"], np.concatenate([c.ravel() for _, c in result.cell_blocks]))
    fields = {a.attrib["Name"]: np.fromstring(a.text, sep=" ") for a in piece.findall("CellData/DataArray")}
    assert {"axial_force", "area", "torque", "moment_mag", "elongation", "active"} <= fields.keys()
    assert np.all(fields["axial_force"] > 0)
    for name, values in fields.items():
        np.testing.assert_array_equal(values, result.cell_fields[name])


@pytest.mark.host
@pytest.mark.parametrize("original,invalid", [
    ("0.125 0", "0 0"), ("0.125 0", "0.125 0\n7"),
    ("0 1\n/PROP/TYPE4/4", "100 1\n/PROP/TYPE4/4"),
    ("8 0 0 0", "8 1 0 0"), ("8 0 0 0", "8 0 1 0"), ("8 0 0 0", "8 0 0 2"),
    ("120 2 0 0 0", "120 2 1 0 0"), ("120 2 0 0 0", "120 2 0 1 0"),
    ("120 2 0 0 0", "120 2 0 0 1"),
    *[("0 0 2 0", bad) for bad in ("2 0 2 0", "0 2 2 0", "0 0 2 2")],
    *[("91 0 0 0 0 -0.25 0.5", f"{bad} -0.25 0.5")
      for bad in ("92 0 0 0 0", "91 1 0 0 0", "91 0 1 0 0", "91 0 0 1 0", "91 0 0 0 1")],
    *[("6 0.5 0 0 0 0 0 0", "6 0.5 " + " ".join("1" if j == i else "0" for j in range(6)))
      for i in (0, 1, 2, 3, 5)],
    ("10 0.1 0 0 0", "10 0.1 0 0 1"), ("0 0 0 0 0 0 0", "91 0 0 0 0 0 0"),
    ("0 0 0 0 0 0 0", "0 0 0 0 0 -1 1"),
    ("0 0 0 0\n20 0.2 0 0 0", "0 0 2 0\n20 0.2 0 0 0"),
    ("0 0 0 0\n/PROP/TYPE4/5", "0 0 1 0\n/PROP/TYPE4/5"),
    ("2 21 22 999 0 0 0", "2 21 22 21 0 0 0"),
    ("2 21 22 999 0 0 0", "2 21 22 888 0 0 0"),
    ("3 31 32 999 0 1 0", "3 31 32 888 0 1 0"),
    ("999 0.5 0 2", "999 0.5 0 0"),
    ("6 61 62 999 0 0 0 0", "6 61 62 62 0 0 0 0"),
    ("6 61 62 999 0 0 0 0", "6 61 62 888 0 0 0 0"),
    ("4 41 42 0 0 0 0 0", "4 41 42 999 0 0 0 0"),
    *[("6 61 62 999 0 0 0 0", f"6 61 62 999 {flags}")
      for flags in ("1 0 0 0", "0 1 0 0", "0 0 1 0", "0 0 0 1")],
    ("4 0\n/SPRING/4", "4 1\n/SPRING/4"), ("6 0\n/SPRING/6", "6 1\n/SPRING/6"),
    ("1 1\n/TRUSS/1", "1 0\n/TRUSS/1"), ("1 1\n/TRUSS/1", "2 1\n/TRUSS/1"),
    ("2 1\n/BEAM/2", "1 1\n/BEAM/2"),
    ("/MAT/LAW1/1\nelastic\n8\n4000 0.25", "/MAT/LAW34/1\nviscoelastic\n8\n4000\n800 400 1"),
])
def test_reject_invalid_1d_cards(tmp_path: Path, original: str, invalid: str) -> None:
    deck = _deck()
    assert f"\n{original}\n" in deck
    with pytest.raises(ValueError):
        _read(tmp_path, deck.replace(f"\n{original}\n", f"\n{invalid}\n", 1))


def _member(kind: str, *, length: float = 1., orientation=None) -> Model:
    prop = {
        "truss": TrussProperty(1, area=.1),
        "beam": BeamProperty(1, area=.1, iyy=.01, izz=.02, ixx=.03),
        "type4": SpringProperty(1, mass=1, k=1),
        "type13": SpringBeamProperty(1, mass=1, inertia=1, k=(1.,)*6),
    }[kind]
    model = Model()
    model.add_nodes([[0, 0, 0], [length, 0, 0]])
    if prop.requires_material:
        model.add_material(ElasticMaterial(1, "elastic", 1, E=100))
    model.add_property(prop)
    model.add_part(Part(1, kind, 1 if prop.requires_material else None, 1))
    model.add_elements("spring" if kind.startswith("type") else kind, 1, [[0, 1]],
                       elem_ids=[177], orientations=orientation)
    return model


@pytest.mark.parametrize("kind", ("truss", "beam", "type4", "type13"))
@pytest.mark.parametrize("precision", ("float32", "float64"))
def test_invalid_initial_geometry(device: str, precision: str, kind: str) -> None:
    config = SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)
    with pytest.raises(ValueError, match="177"):
        Solver(_member(kind, length=0.), config)
    if kind in ("beam", "type13"):
        with pytest.raises(ValueError, match="177"):
            Solver(_member(kind, orientation=[[1, .0005, 0]]), config)


@pytest.mark.host
@pytest.mark.parametrize("kind", ("truss", "type4"))
def test_no_rotational_boundary_on_axial_model(kind: str) -> None:
    model = _member(kind)
    model.add_bc([0], fix_rz=True)
    with pytest.raises(ValueError, match="Rotational boundary"):
        Solver(model, SolverConfig(device="cpu"))
