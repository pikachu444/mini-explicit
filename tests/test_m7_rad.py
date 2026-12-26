# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""M7 Starter cards, unit conversion, validation and memory planning.

Card layouts under OpenCourant hm_cfg_files/config/CFG/:
radioss140/MAT/matl32_hill.cfg, radioss2021/MAT/matl43_HILL_TAB.cfg,
radioss2019/MAT/matl25_compsh.cfg, radioss2024/PROP/prop_p9_sh_orth.cfg,
radioss2024/PROP/prop_p10_sh_comp.cfg, radioss2026/PROP/prop_p11_sh_sandw.cfg.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from miniexp.io.rad import load_rad
from miniexp.model import (
    CompositeShellMaterial, HillMaterial, HillTabMaterial, Model, Part,
    ShellPly, ShellProperty, SolidProperty, estimate_material_table_bytes,
)


# Independent SI -> deck conversion factors for density, stress, length, rate.
SI = "kg m s"
SCALES = {
    SI: (1., 1., 1., 1.),
    "Mg mm s": (1.e-12, 1.e-6, 1.e3, 1.),
    "g mm ms": (1.e-6, 1.e-6, 1.e3, 1.e-3),
}


def _starter(source: str = SI, work: str = SI, fixed: bool = False) -> str:
    """The same physical sheet in each unit system. Curve 7 is forward referenced twice."""
    density, pressure, length, rate = SCALES[source]

    def row(layout: str, *values: float) -> str:
        fields = iter(f"{val:.12g}" for val in values)
        if not fixed:
            return " ".join(fields)
        return "".join(" " * 10 if k == "_" else next(fields).rjust(10 if k == "i" else 20)
                       for k in layout)

    rows = [
        "/BEGIN", "oriented", "2026 0", source, work,
        "/MAT/LAW32/32", "sheet", row("f", 7800*density),
        row("ff", 2e11*pressure, .3),
        row("fffff", 6e8*pressure, .02, .25, 0, 4e8*pressure),
        row("ff", 0, 0), row("fff__i", 1.6, 1.2, 1.8, 1),
        "/MAT/LAW43/43", "table", row("f", 2700*density),
        row("ff", 7e10*pressure, .28), row("i_ff", 0, 0, 0),
        row("ffffi", .9, 1.1, 1.4, 0, 1), row("ffffi", 0, 0, 0, 0, 0),
        row("i_ff", 7, 1, 0), row("i_ff", 7, 1.5, 100*rate),
        "/FUNCT/7", "hardening", row("ff", 0, 2e8*pressure), row("ff", .1, 3e8*pressure),
        "/MAT/LAW25/25", "ply", row("f", 1600*density),
        row("fffi_f", 1.3e11*pressure, 1e10*pressure, .24, 0, 0),
        row("fffff", 5e9*pressure, 3e9*pressure, 4e9*pressure, .03, .04),
        row("fffff", .01, .02, .015, .025, .999),
        row("ffi_f", 4e7*pressure, 1e6*pressure, 6, 0), row("fff", .2, .5, 2),
        row("fffff", 1e9*pressure, 5e7*pressure, 8e8*pressure, 1e8*pressure, 1),
        row("ffffi", 6e7*pressure, 7e7*pressure, 0, 0, 0),
        row("fff", 0, 0, 0), row("if", 0, 0),
    ]
    for prop, n in ((9, 3), (10, 6), (11, 2)):
        layout = "iiffiii" if prop == 9 else "iiff_ii"
        flags = (0, 2, 1) if prop == 9 else (0, 1)
        rows.extend([
            f"/PROP/TYPE{prop}/{prop}", "section", row("iiii__f", 1, 2, 2, 0, 0),
            row("fffff", .01, .01, .01, 0, 0), row(layout, n, 0, .003*length, 0, *flags),
        ])
        if prop == 9:
            rows.append(row("ffffii", 0, 1, 0, -30, 0, 0))
        elif prop == 10:
            rows.extend([row("fffi_ii", 1, 0, 0, 0, 0, 0),
                         row("fffff", 0, 45, -45, -45, 45), row("f", 0)])
        else:
            rows.extend([row("fffiiii", 1, 0, 0, 0, 0, 1, 0),
                         row("fffiif", 15, .001*length, -.001*length, 25, 1, 1),
                         row("fffiif", 90, .002*length, .0005*length, 25, 1, 1)])
    rows.extend(["/NODE", "1 0 0 0", f"2 {length} 0 0", f"3 {length} {length} 0", f"4 0 {length} 0"])
    for pid, mid, prop in ((1, 32, 9), (2, 43, 9), (3, 25, 10), (4, 25, 11)):
        rows.extend([f"/PART/{pid}", "coupon", f"{prop} {mid}"])
        if pid == 2:
            rows.extend(["/SH3N/2", "2 1 2 3"])
        else:
            rows.extend([f"/SHELL/{pid}", f"{pid} 1 2 3 4"])
    rows.append("/END")
    return "\n".join(rows) + "\n"


def _read(tmp_path: Path, deck: str) -> Model:
    path = tmp_path / "coupon_0000.rad"
    path.write_text(deck, encoding="utf-8")
    try:
        return load_rad(path)
    finally:
        path.unlink()


@pytest.mark.host
@pytest.mark.parametrize("source,work", [
    (SI, SI), ("Mg mm s", "Mg mm s"), ("g mm ms", "g mm ms"),
    (SI, "Mg mm s"), (SI, "g mm ms"), ("g mm ms", SI),
])
@pytest.mark.parametrize("fixed", [False, True])
def test_card_units_and_aliases(tmp_path: Path, source: str, work: str, fixed: bool) -> None:
    deck = _starter(source, work, fixed)
    if fixed:
        for number, alias in (("LAW32", "HILL"), ("LAW43", "HILL_TAB"), ("LAW25", "COMPSH"),
                              ("TYPE9", "SH_ORTH"), ("TYPE10", "SH_COMP"), ("TYPE11", "SH_SANDW")):
            deck = deck.replace(f"/{number}/", f"/{alias}/")
    model = _read(tmp_path, deck)
    assert model.units == tuple(work.split())
    assert model.source_units == tuple(source.split())
    d, p, length, rate = SCALES[work]
    h, t, c = (model.materials[mid] for mid in (32, 43, 25))
    assert isinstance(h, HillMaterial) and isinstance(t, HillTabMaterial)
    assert isinstance(c, CompositeShellMaterial)
    np.testing.assert_allclose([h.rho, t.rho, c.rho], np.array([7800, 2700, 1600])*d)
    assert (h.r00, h.r45, h.r90, h.iyield, h.eps0, h.n) == (1.6, 1.2, 1.8, 1, .02, .25)
    assert (t.r00, t.r45, t.r90, t.iyield) == (.9, 1.1, 1.4, 1)
    np.testing.assert_allclose([h.E, h.A, h.sigma_max, t.E], np.array([2e11, 6e8, 4e8, 7e10])*p)
    assert len(t.curves) == 2
    for (r, x, y), scale, speed in zip(t.curves, (1., 1.5), (0., 100.)):
        assert r == pytest.approx(speed*rate)
        np.testing.assert_allclose(x, [0, .1])
        np.testing.assert_allclose(y, np.array([2e8, 3e8])*scale*p)
    assert (c.nu12, c.b, c.n, c.fmax, c.alpha) == (.24, .2, .5, 2., 1.)
    assert (c.eps_t1, c.eps_m1, c.eps_t2, c.eps_m2) == (.01, .02, .015, .025)
    np.testing.assert_allclose([c.E11, c.E22, c.G12, c.G23, c.G31, c.wp_ref],
                               np.array([1.3e11, 1e10, 5e9, 3e9, 4e9, 1e6])*p)
    np.testing.assert_allclose([c.sig_1yt, c.sig_2yt, c.sig_1yc, c.sig_2yc, c.sig_12yc, c.sig_12yt],
                               np.array([1e9, 5e7, 8e8, 1e8, 6e7, 7e7])*p)
    failure = c.failure
    assert failure is not None
    assert (failure.eps_f1, failure.eps_f2) == (.03, .04)
    assert failure.wp_max == pytest.approx(4e7*p)
    ortho, equal, stack = (model.properties[pid] for pid in (9, 10, 11))
    assert ortho.n_ipts == 3 and ortho.phi_ref == -30
    assert (ortho.dm, equal.dm, stack.dm) == (0., .05, .05)
    np.testing.assert_allclose(ortho.reference, [0, 1, 0])
    assert [ply.angle for ply in equal.plies] == [0, 45, -45, -45, 45, 0]
    np.testing.assert_allclose([ply.thickness for ply in equal.plies], .0005*length)
    assert [ply.angle for ply in stack.plies] == [15, 90]
    np.testing.assert_allclose([ply.z for ply in stack.plies], np.array([-.001, .0005])*length)
    np.testing.assert_allclose([ply.thickness for ply in stack.plies], np.array([.001, .002])*length)
    assert all(prop.thickness == pytest.approx(.003*length) for prop in (ortho, equal, stack))


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_law43_terminal_zero_deletes_shell(tmp_path: Path, device: str, precision: str) -> None:
    from miniexp import OutputRequest, Solver, SolverConfig
    from test_m65_advanced_shells import _evaluate

    deck = """/BEGIN
terminal zero
2026 0
kg m s
kg m s
/MAT/LAW43/43
sheet
2700
7e10 0.28
0 0 0
1 1 1 0 1
0 0 0 0 0
7 1 0
/FUNCT/7
softening
0 2e8
0.005 0
/PROP/TYPE9/9
sheet
1 2 2 0 0
0.01 0.01 0.01 0 0
3 0 0.003 0 0 2 1
1 0 0 0 0 0
/PART/1
coupon
9 43
/NODE
1 0 0 0
2 1 0 0
3 1 1 0
4 0 1 0
/SHELL/1
1 1 2 3 4
/END
"""
    model = _read(tmp_path, deck)
    model.output = OutputRequest(t_end=1e-5)
    sol = Solver(model, SolverConfig(device=device, precision=precision))
    _, block = sol.block_states[0]
    assert block.block.failures[43].eps_p_max == .005
    x = model.nodes
    f, m = _evaluate(sol, x, x[:, [1, 0, 2]]*1e3, 0*x, 1e-5)
    assert np.all(block.state.numpy()[:, 0] > .005)
    assert not block.active.numpy().any() and not block.stress.numpy().any()
    assert not f.any() and not m.any()
    assert not sol.mass.numpy().any()

    override = _read(tmp_path, deck.replace("0 0 0 0 0\n7 1", "0.012 0 0 0 0\n7 1"))
    assert override.build_element_blocks()[0].failures[43].eps_p_max == .012
    if precision == "float32":
        override.output = OutputRequest(t_end=1e-5)
        for limit in (1e-50, 1e50):
            override.materials[43].eps_max = limit
            with pytest.raises(ValueError, match="eps_p_max not representable"):
                Solver(override, SolverConfig(device=device, precision=precision))


@pytest.mark.host
def test_law43_python_failure_uses_only_first_terminal_zero() -> None:
    from miniexp import PlasticStrainFailure

    x = np.array([0., .001, .005])
    zero = np.array([2e8, 1e8, 0.])
    nonzero = np.array([2e8, 0., 1e8])
    model = Model()
    mat = HillTabMaterial(1, "sheet", 2700., 7e10, .28, [(0., x, zero), (1., x, nonzero)])
    assert model._resolve_material_failure(mat).eps_p_max == .005
    mat.curves = [(0., x, nonzero), (1., x, zero)]
    assert model._resolve_material_failure(mat) is None
    mat.curves = [(0., x, zero)]
    model.add_failure(PlasticStrainFailure(1, 1, .012))
    with pytest.raises(ValueError, match="terminal zero"):
        model._resolve_material_failure(mat)


@pytest.mark.host
def test_failure_and_automatic_ply_positions(tmp_path: Path) -> None:
    deck = (_starter().replace("1 0 0 0 0 1 0", "1 0 0 0 0 0 0")
            .replace("15 0.001 -0.001 25", "15 0.001 0 25")
            .replace("90 0.002 0.0005 25", "90 0.002 0 25"))
    model = _read(tmp_path, deck)
    block, = [b for b in model.build_element_blocks() if 25 in b.materials]
    assert block.failure_type == "fail_composite"
    assert block.failures[25] == model.materials[25].failure
    points = model.properties[11].section_points()
    np.testing.assert_allclose(points[:, 0], [-.001, .0005])
    np.testing.assert_allclose(points[:, 1], [.001, .002])


@pytest.mark.host
def test_native_single_ply_is_membrane_only(tmp_path: Path) -> None:
    deck = _starter().replace("6 0 0.003 0 0 1", "1 0 0.003 0 0 1")
    deck = deck.replace("0 45 -45 -45 45\n0\n", "0\n")
    prop = _read(tmp_path, deck).properties[10]
    assert prop.integration_points() == 1
    np.testing.assert_allclose(prop.section_points(), [[0, .003, 1, 0]])


@pytest.mark.host
def test_type11_rejects_hill_even_with_matching_ply_and_part_ids(tmp_path: Path) -> None:
    # IGMAT in hm_read_prop11.F activates composite membrane viscosity.
    deck = (_starter().replace(" 25 1 1\n", " 43 1 1\n")
            .replace("/PART/4\ncoupon\n11 25", "/PART/4\ncoupon\n11 43"))
    assert deck.count(" 43 1 1\n") == 2 and "\n11 43\n" in deck
    with pytest.raises(ValueError, match="TYPE11.*LAW25"):
        _read(tmp_path, deck)


@pytest.mark.host
@pytest.mark.parametrize("valid,invalid", [
    ("600000000 0.02 0.25 0 400000000", "600000000 0.02 0.25 .1 400000000"),
    ("0 0\n1.6 1.2 1.8 1", "1 .1\n1.6 1.2 1.8 1"),  # LAW32 rate
    ("1.6 1.2 1.8 1", "1.6 1.2 1.8 2"),
    ("0.9 1.1 1.4 0 1", "0.9 1.1 1.4 0.5 1"),  # kinematic hardening
    ("0 0 0 0 0\n7 1 0", "0 0 0 0 1\n7 1 0"),  # smoothing
    ("7 1.5 100", "7 1.5 0"),  # duplicate rate
    ("7 1.5 100", "99 1.5 100"),  # missing /FUNCT
    ("130000000000 10000000000 0.24 0 0", "130000000000 10000000000 0.24 1 0"),
    ("40000000 1000000 6 0", "40000000 1000000 2 0"),
    ("0.01 0.02 0.015 0.025 0.999", "0 0 .015 .025 .999"),  # failure without crack onset
    ("60000000 70000000 0 0 0", "60000000 70000000 0.1 1 1"),
    ("0 0 0\n0 0\n/PROP/TYPE9/9", ".2 .4 .9\n0 0\n/PROP/TYPE9/9"),  # delamination
    ("1 2 2 0 0", "24 2 2 0 0"),
    ("3 0 0.003 0 0 2 1", "3 0 0.003 0 0 0 1"),  # LAW32 variable thickness
    ("3 0 0.003 0 0 2 1", "3 0 0.003 0 0 2 0"),  # native radial return
    ("0.01 0.01 0.01 0 0\n6 0 0.003 0 0 1", "0.01 0.01 0.01 .1 0\n6 0 0.003 0 0 1"),
    ("0 1 0 -30 0 0", "0 0 0 -30 0 0"),
    ("0 1 0 -30 0 0", "0 1e-12 0 -30 0 0"),
    ("0 1 0 -30 0 0", "0 0 1 -30 0 0"),  # parallel to surface normal
    ("0 1 0 -30 0 0", "0 1 0 -30 0 1"),
    ("0 45 -45 -45 45", "0 45 -45 -45"),
    ("15 0.001 -0.001 25 1 1", "15 0.001 -0.001 32 1 1"),
    ("15 0.001 -0.001 25 1 1", "15 0.001 -0.001 25 1 .5"),
    ("15 0.001 -0.001 25 1 1", "15 0.001 -0.001 25 2 1"),
    ("90 0.002 0.0005 25 1 1", "90 0.002 0.001 25 1 1"),
    ("/SHELL/1\n1 1 2 3 4", "/SHELL/1\n1 1 2 3 4 30"),
    ("/SHELL/1", "/SHELL/1/7"),
    ("/SH3N/2\n2 1 2 3", "/SH3N/2\n2 1 2 3 30"),
    ("/SH3N/2", "/SH3N/2/7"),
])
def test_reject_unsupported_or_inconsistent_cards(tmp_path: Path, valid: str, invalid: str) -> None:
    deck = _starter()
    assert f"\n{valid}\n" in deck
    with pytest.raises(ValueError):
        _read(tmp_path, deck.replace(f"\n{valid}\n", f"\n{invalid}\n", 1))


@pytest.mark.host
def test_fixed_reserved_column_cannot_be_consumed_as_data(tmp_path: Path) -> None:
    deck = _starter(fixed=True)
    reserved = f"{7:10}{'':10}{1:20}{0:20}"
    assert reserved in deck
    with pytest.raises(ValueError, match="blank"):
        _read(tmp_path, deck.replace(reserved, f"{7:10}{1:10}{1:20}{0:20}"))


@pytest.mark.host
@pytest.mark.parametrize("element,nodes", [("hex8", 8), ("tet4", 4)])
@pytest.mark.parametrize("mid", [32, 43, 25])
def test_shell_laws_reject_solids(tmp_path: Path, element: str, nodes: int, mid: int) -> None:
    material = _read(tmp_path, _starter()).materials[mid]
    model = Model()
    model.add_material(material)
    model.add_nodes([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    model.add_property(SolidProperty(1))
    model.add_part(Part(1, "solid", mid, 1))
    model.add_elements(element, 1, [list(range(8)) if nodes == 8 else [0, 1, 3, 4]])
    with pytest.raises(ValueError, match="(?i)shell|plane.stress"):
        model.validate()


@pytest.mark.host
def test_ir_rejects_nonphysical_inputs(tmp_path: Path) -> None:
    model = _read(tmp_path, _starter())
    for mid, changes in [
        (32, dict(r00=0)), (32, dict(r90=np.inf)), (43, dict(r45=-1)),
        (43, dict(curves=[(0, np.array([0., .1]), np.array([0., 3.]))])),
        (25, dict(nu12=4.)), (25, dict(G31=0.)), (25, dict(G23=np.nan)),
        (25, dict(sig_2yc=-1.)), (25, dict(wp_ref=0.)),
    ]:
        with pytest.raises(ValueError):
            replace(model.materials[mid], **changes)
    for angle, thickness in ((np.nan, 1.), (0., -1.), (0., 0.)):
        with pytest.raises(ValueError):
            ShellPly(angle, thickness)
    with pytest.raises(ValueError):
        ShellProperty(1, thickness=1., reference=(1., np.nan, 0.)).integration_points()
    with pytest.raises(ValueError):
        ShellProperty(1, thickness=1., n_ipts=3, plies=(ShellPly(0., 1.),)).integration_points()


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_m7_memory_estimates(tmp_path: Path, precision: str) -> None:
    import warp as wp

    from miniexp.elements import get_element_handler
    from miniexp.precision import get_precision
    from miniexp.resources import _default_block_bytes

    model = _read(tmp_path, _starter())
    prec = get_precision(precision)
    for block in model.build_element_blocks():
        handler = get_element_handler(block.elem_type)
        estimate = handler.estimate_block_bytes(block, prec)
        assert _default_block_bytes(block, precision) == estimate
        packed = handler.init_block(block, model.nodes, "cpu", prec)
        # The global reference coordinates are already charged to nodal storage.
        actual = sum(a.capacity for k, a in vars(packed).items()
                     if isinstance(a, wp.array) and k != "_x0_init")
        assert estimate >= actual, (block.law_type, precision, estimate, actual)
        if 43 in block.materials:
            tables = estimate_material_table_bytes(block.materials, np.dtype(prec.np_float).itemsize)
            assert tables == packed.aux_f.capacity + packed.aux_i.capacity


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_same_strain_path_across_working_units(tmp_path: Path, device: str, precision: str) -> None:
    """Check actual updates, including rate interpolation and work-dependent hardening."""
    from miniexp import OutputRequest, Solver, SolverConfig
    from test_m65_advanced_shells import _evaluate

    def response(source: str, work: str) -> list[np.ndarray]:
        _, pressure, length, rate = SCALES[work]
        model = _read(tmp_path, _starter(source, work))
        dt = 5.e-5 / rate
        model.output = OutputRequest(t_end=dt)
        solver = Solver(model, SolverConfig(device=device, precision=precision))
        x = model.nodes
        for magnitude in (20., 60., 40., 50.):
            v = x * [magnitude*rate, 0., 0.]
            _evaluate(solver, x, v, np.zeros_like(x), dt)
        out = [solver.energy_buf.numpy()[:1] / (pressure*length**3),
               solver.dt_min_buf.numpy() * rate]
        for _, block in solver.block_states:
            out.append(block.stress.numpy().astype(float) / pressure)
            state = block.state.numpy().astype(float)
            assert state[:, 0].max() > 0
            if block.block.law_type == "law25_composite":
                state[:, 0] /= pressure
            else:
                state[:, 1:] /= rate
            out.append(state)
        return out

    reference = response(SI, SI)
    for source, work in (("Mg mm s", "Mg mm s"), ("g mm ms", "g mm ms"), (SI, "g mm ms")):
        for actual, expected in zip(response(source, work), reference, strict=True):
            scale = np.max(np.abs(expected))
            tol = 1e-4 if precision == "float32" else 1e-10
            np.testing.assert_allclose(actual, expected, atol=tol * scale, rtol=tol)
