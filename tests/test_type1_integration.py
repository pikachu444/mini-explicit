# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/elements/shell/coqini.F and
# engine/source/elements/shell/coque/layini.F.

"""TYPE1 section integration and host-side block specialization."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from miniexp import ElasticMaterial, HillMaterial, HillTabMaterial, Model, Part, ShellProperty
from miniexp.io.rad import load_rad
from test_m6_shell4 import _write_shell_rad_deck

pytestmark = pytest.mark.host


@pytest.mark.parametrize("count", range(1, 10))
def test_type1_force_and_moment_weights(count: int) -> None:
    t = .0015
    prop = ShellProperty(1, thickness=t, n_ipts=count, type1_integration=True)
    z, force, cosine, sine = prop.section_points().T
    moment = prop.moment_weights()
    np.testing.assert_array_equal(cosine, 1.)
    np.testing.assert_array_equal(sine, 0.)
    if count == 1:
        np.testing.assert_array_equal([z, force, moment], [[0.], [t], [0.]])
        return
    np.testing.assert_allclose(z/t, np.linspace(-.5, .5, count), atol=1.e-15)
    # Independently integrate each linear basis function and its first
    # moment using two Gauss samples on each interval between fibers.
    local = .5 * (1. + np.array([-1., 1.])/np.sqrt(3.))
    expected = np.zeros((2, count))
    for j, length in enumerate(np.diff(z)):
        points = z[j] + local*length
        basis = np.column_stack((1. - local, local))
        expected[:, j:j+2] += length/2 * np.vstack((np.ones(2), points)) @ basis
    np.testing.assert_allclose(force/t, expected[0]/t, rtol=0., atol=1.e-15)
    np.testing.assert_allclose(moment/t**2, expected[1]/t**2, rtol=0., atol=1.e-15)
    assert moment @ z == pytest.approx(t**3/12., rel=2.e-15, abs=0.)


@pytest.mark.parametrize("element,ishell", [("shell4", 1), ("shell4", 24), ("tri3", 1)])
def test_type1_blocks_separate_rules_but_share_counts(element: str, ishell: int) -> None:
    model = Model()
    model.add_nodes([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    model.add_material(ElasticMaterial(1, "Al", 2700., E=70.e9, nu=.3))
    for pid, (native, count) in enumerate(((False, 4), (True, 4), (True, 9)), 1):
        model.add_property(ShellProperty(
            pid, thickness=.0015, n_ipts=count, ishell=ishell, type1_integration=native,
        ))
        model.add_part(Part(pid, "", 1, pid))
        model.add_elements(element, pid, [[0, 1, 2, 3]] if element == "shell4" else [[0, 1, 2]])
    gauss, native = model.build_element_blocks()
    assert not gauss.type1_integration and native.type1_integration
    assert set(gauss.properties) == {1} and set(native.properties) == {2, 3}
    assert gauss.properties[1].section_points()[0, 0] > native.properties[2].section_points()[0, 0]
    equivalent = replace(native, properties={
        pid: replace(p, type1_integration=False) for pid, p in native.properties.items()
    })
    for size in (4, 8):
        assert native.estimate_block_bytes(size) == equivalent.estimate_block_bytes(size)
    invalid = replace(native, properties=model.properties)
    with pytest.raises(ValueError, match="Mixed shell integration"):
        invalid.estimate_block_bytes(8)
    with pytest.raises(ValueError, match="Mixed shell integration"):
        _ = invalid.type1_integration


@pytest.mark.parametrize("keyword", ["PROP/TYPE1", "PROP/SHELL"])
@pytest.mark.parametrize("ishell,triangles", [(1, False), (24, False), (24, True)])
def test_type1_import(tmp_path: Path, keyword: str, ishell: int, triangles: bool) -> None:
    si = ("kg", "m", "s")
    starter, engine = _write_shell_rad_deck(
        tmp_path, "section", si, si, prop_kw=keyword, ishell=ishell, iplas=1, triangles=triangles,
    )
    model = load_rad(starter, engine)
    prop = model.properties[1]
    assert prop.type1_integration
    assert model.build_element_blocks()[0].type1_integration
    np.testing.assert_allclose(prop.section_points()[:, 0]/prop.thickness, [-.5, -.25, 0., .25, .5])


def test_type1_cannot_replace_oriented_quadrature() -> None:
    with pytest.raises(ValueError, match="oriented"):
        ShellProperty(1, thickness=.002, oriented=True, type1_integration=True)
    with pytest.raises(ValueError, match="type1_integration"):
        ShellProperty(1, thickness=.002, type1_integration=1).validate()


@pytest.mark.parametrize("material", [
    HillMaterial(1, "Hill", 2700., E=70.e9, nu=.3, A=200.e6, eps0=.01, n=.5),
    HillTabMaterial(1, "tabulated", 2700., E=70.e9, nu=.3,
                    curves=[(0., np.array([0., .1]), np.array([200.e6, 250.e6]))]),
])
def test_type1_rejects_implicit_ply_axis(material: HillMaterial | HillTabMaterial) -> None:
    model = Model()
    model.add_nodes([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    model.add_material(material)
    model.add_property(ShellProperty(1, thickness=.002, n_ipts=2, type1_integration=True))
    model.add_part(Part(1, "sheet", 1, 1))
    model.add_elements("tri3", 1, [[0, 1, 2]])
    with pytest.raises(ValueError, match="TYPE1 integration.*plane-stress"):
        model.build_element_blocks()
