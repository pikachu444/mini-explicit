# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Host contracts for M8 sections, grouping and persistent storage."""

from dataclasses import replace

import numpy as np
import pytest

from miniexp import (
    BeamProperty, CompositeShellMaterial, CowperSymondsMaterial, ElasticMaterial,
    HillMaterial, HillTabMaterial, HyperelasticMaterial, JohnsonCookMaterial, Model,
    Part, PlasticStrainFailure, ShellProperty, Solver, SolverConfig, SpringBeamProperty,
    SpringProperty, TabulatedFoamMaterial,
    TabulatedPlasticMaterial, TrussProperty, ViscoelasticMaterial, ZerilliArmstrongMaterial,
    estimate_model_memory,
)
from miniexp.elements import get_element_handler
from miniexp.precision import get_precision
from miniexp.resources import _default_block_bytes

pytestmark = pytest.mark.host


def _beam() -> BeamProperty:
    return BeamProperty(1, area=1, iyy=2, izz=3, ixx=4)


@pytest.mark.parametrize("bad", [1.1, 1.2, np.float32(1), np.float64(1), True, np.bool_(True), np.array(True)])
def test_non_integer_ids_rejected_before_insertion(bad) -> None:
    model = Model()
    for add in (
        lambda: model.add_material(ElasticMaterial(bad, "", 1, E=100)),
        lambda: model.add_property(SpringProperty(bad, mass=1)),
        lambda: model.add_part(Part(bad, "", None, 1)),
        lambda: model.add_part(Part(1, "", bad, 1)),
        lambda: model.add_part(Part(1, "", None, bad)),
        lambda: model.add_curve(bad, [0, 1], [0, 1]),
        lambda: model.add_failure(PlasticStrainFailure(bad, 1, .1)),
        lambda: model.add_failure(PlasticStrainFailure(1, bad, .1)),
        lambda: model.add_elements("spring", bad, [[0, 1]]),
        lambda: model.add_elements("spring", 1, [[0, bad]]),
        lambda: model.add_elements("spring", 1, [[0, 1], [2, 3]], elem_ids=[1, bad]),
        lambda: model.add_nodes(np.zeros((2, 3)), node_ids=[1, bad]),
        lambda: model.add_rwall((0, 0, 0), (0, 0, 1), wall_id=bad),
    ):
        with pytest.raises(ValueError, match="integer"):
            add()
    assert model.num_nodes == 0 and not model.element_meshes and not model.rigid_walls
    assert not any((model.materials, model.properties, model.parts, model.curves, model.failures))


@pytest.mark.parametrize("owner,field,bad", [
    ("part", "material_id", True), ("part", "material_id", np.float32(1)),
    ("part", "property_id", np.bool_(True)), ("part", "part_id", 2.0),
    ("mesh", "part_id", np.float64(2)), ("mesh", "part_id", 2**32),
    ("property", "prop_id", 3), ("material", "mat_id", 3), ("part", "part_id", 3),
])
def test_mutated_section_ids_rejected_before_lookup(owner, field, bad) -> None:
    m = Model()
    m.add_nodes([[0, 0, 0], [1, 0, 0]])
    m.add_material(ElasticMaterial(1, "", 1, E=100))
    m.add_property(TrussProperty(1, area=1))
    m.add_part(Part(2, "", 1, 1))
    m.add_elements("truss", 2, [[0, 1]])
    objects = {"part": m.parts[2], "mesh": m.element_meshes[0],
               "property": m.properties[1], "material": m.materials[1]}
    setattr(objects[owner], field, bad)
    for check in (m.validate, m.build_element_blocks, lambda: Solver(m, SolverConfig(device="cpu"))):
        with pytest.raises(ValueError, match="inconsistent|" + field + ".*(integer|int32)"):
            check()


def test_unsigned_ids_preserve_negative_implicit_failure() -> None:
    mid = np.uint32(1)
    m = Model()
    m.add_nodes([[0, 0, 0], [1, 0, 0]])
    mat = JohnsonCookMaterial(mid, "", 1, E=100, A=1, eps_max=.01)
    hill = HillTabMaterial(mid, "", 1, 100, .3, [(0, np.array([0, .01]), np.array([1, 0]))])
    with np.errstate(over="raise"):
        for law in (mat, hill):
            failure = law.resolve_failure(None)
            assert failure.fail_id == -1
            law.validate_block_failure(failure)
        assert type(m.add_material(mat)) is int
        assert type(m.add_property(TrussProperty(mid, area=1))) is int
        assert type(m.add_part(Part(mid, "", mid, mid))) is int
        m.add_elements("truss", mid, [[0, 1]])
        m.validate()
        block, = m.build_element_blocks()
        assert block.failures[1].fail_id == -1
        mat.validate_block_failure(block.failures[1])


@pytest.mark.parametrize("bad", [[[.9, 1.]], [[2**32, 1]], [[True, False]]])
def test_mutated_connectivity_checked_before_block_cast(bad) -> None:
    m = Model()
    m.add_nodes([[0, 0, 0], [1, 0, 0]])
    m.add_property(SpringProperty(1, mass=1))
    m.add_part(Part(1, "", None, 1))
    m.add_elements("spring", 1, [[0, 1]])
    m.element_meshes[0].conn = np.asarray(bad)
    for check in (m.validate, m.build_element_blocks):
        with pytest.raises(ValueError, match="integer|int32"):
            check()


def test_registered_zero_material_cannot_supply_required_section() -> None:
    m = Model()
    m.add_nodes([[0, 0, 0], [1, 0, 0]])
    m.add_material(ElasticMaterial(0, "", 1, E=100))
    m.add_property(TrussProperty(1, area=1))
    m.add_part(Part(1, "", 0, 1))
    m.add_elements("truss", 1, [[0, 1]])
    for check in (m.validate, m.build_element_blocks):
        with pytest.raises(ValueError, match="material_id=0"):
            check()


@pytest.mark.parametrize("bc", [True, False])
def test_mixed_springs_reject_rotation_on_axial_only_nodes(bc: bool) -> None:
    m = Model()
    m.add_nodes([[x, 0, 0] for x in range(4)])
    for prop, nodes in ((SpringProperty(1, mass=1), [0, 1]),
                        (SpringBeamProperty(2, mass=1, inertia=1), [2, 3])):
        m.add_property(prop)
        m.add_part(Part(prop.prop_id, "", None, prop.prop_id))
        m.add_elements("spring", prop.prop_id, [nodes])
    if bc:
        m.add_bc([0, 2], fix_rz=True)
    else:
        m.add_inivel([0, 2], wz=7)
    with pytest.raises(ValueError, match="rotational DOFs"):
        Solver(m, SolverConfig(device="cpu"))


@pytest.mark.parametrize("prop,invalid", [
    (TrussProperty(1, area=1), dict(area=0, gap_ini=-1, vol_min_ratio=1)),
    (_beam(), dict(area=np.inf, iyy=-1, izz=0, ixx=np.nan, dm=-1, df=np.inf, ishear=2,
                   ismstr=5, vol_min_ratio=-1, reference=(0, 0, 0))),
    (SpringProperty(1, mass=1), dict(mass=0, k=-1, c=np.nan, a_scale=0, ileng=2,
                                     delta_min=1e30, delta_max=np.inf)),
    (SpringBeamProperty(1, mass=1, inertia=1), dict(mass=np.inf, inertia=0, k=(1,) * 5,
                                                   c=(np.nan,) * 6, ileng=-1, reference=(0, np.inf, 1))),
])
def test_section_validation(prop, invalid) -> None:
    prop.validate()
    for field, value in invalid.items():
        with pytest.raises(ValueError, match=field):
            replace(prop, **{field: value}).validate()
    with pytest.raises(ValueError, match="hex8"):
        prop.formulation_for("hex8")


@pytest.mark.parametrize("curve", [
    ([1], [2]), ([0, 1], [0]), ([[0, 1]], [[0, 1]]), ([0, 0], [1, 2]),
    ([1, 0], [0, 1]), ([0, np.inf], [0, 1]), ([0, 1], [np.nan, 1]),
])
def test_invalid_spring_curve(curve) -> None:
    with pytest.raises(ValueError):
        SpringProperty(1, mass=1, force_curve=curve).validate()


def test_reference_scaling_and_coefficient_shape() -> None:
    spring = SpringBeamProperty(1, mass=1, inertia=1)
    for prop in (_beam(), spring):
        for scale in (1e-300, 1e300):
            ref = replace(prop, reference=(0, 3 * scale, 4 * scale))
            np.testing.assert_allclose(ref.unit_reference(), [0, .6, .8])
    with pytest.raises(ValueError, match="k"):
        replace(spring, k=np.ones((6, 1))).validate()
    with pytest.raises(ValueError, match="ileng"):
        replace(spring, ileng=True).validate()


def test_material_capabilities() -> None:
    both = {ElasticMaterial, JohnsonCookMaterial, CowperSymondsMaterial}
    truss = both | {TabulatedPlasticMaterial, ZerilliArmstrongMaterial, ViscoelasticMaterial}
    for cls in (HillMaterial, HillTabMaterial, CompositeShellMaterial):
        assert not cls.supports_truss and not cls.supports_beam
    for cls in truss | {HyperelasticMaterial, TabulatedFoamMaterial}:
        mat = cls(1, "test", 1)
        for kind, prop, allowed in (("beam", _beam(), both), ("truss", TrussProperty(1, area=1), truss)):
            if cls in allowed:
                mat.validate_section(kind, prop)
            else:
                with pytest.raises(ValueError, match=kind):
                    mat.validate_section(kind, prop)


@pytest.mark.parametrize("precision,size", [("float32", 4), ("float64", 8)])
def test_line_block_layouts_and_rotation(precision: str, size: int) -> None:
    m = Model()
    m.add_nodes([[0, 0, 0], [1, 0, 0]])
    m.add_material(ElasticMaterial(1, "test", 1, E=100))
    curve = (np.arange(3), np.array([2, 1, 5]))
    for pid, (kind, mid, prop) in enumerate([
        ("beam", 1, _beam()), ("truss", 1, TrussProperty(2, area=1)),
        ("spring", None, SpringProperty(3, mass=1)),
        ("spring", 0, SpringProperty(4, mass=2, force_curve=curve)),
        ("spring", None, SpringBeamProperty(5, mass=1, inertia=2)),
    ], 1):
        m.add_property(prop)
        m.add_part(Part(pid, kind, mid, pid))
        m.add_elements(kind, pid, [[0, 1]])
    m.add_elements("beam", 1, [[1, 0]], orientations=np.arange(6, dtype=np.float32)[None, ::2])
    m.validate()
    beam, truss, axial_lin, axial_tab, torsion = m.build_element_blocks()
    assert beam.orientations.dtype == np.float64 and beam.orientations.flags.c_contiguous
    np.testing.assert_array_equal(beam.orientations, [[0, 0, 0], [0, 2, 4]])
    assert truss.orientations is None
    assert (axial_lin.formulation, axial_tab.formulation, torsion.formulation) == (4, 4, 13)
    for block in (axial_lin, axial_tab, torsion):
        assert block.law_type is block.failure_type is None
        assert not block.materials and not block.failures and not block.mat_ids.any()
    fixed = 7 * size + 4 + 8 + size + 4  # elastic, no-failure, density and two dummy arrays
    for block, rotational, expected in [
        (beam, True, 2 * (32 + 11 * size) + fixed + 8 + 10 * size + 8),
        (truss, False, 32 + 4 * size + fixed + 3 * size),
        (axial_lin, False, (36 + 2 * size) + 7 * size),
        (axial_tab, False, (36 + 2 * size) + 7 * size + 6 * size + 2 * 4),
        (torsion, True, 36 + 15 * size + 18 * size),
    ]:
        est = estimate_model_memory(m, [block], precision)
        assert est.element_bytes == expected
        assert block.has_rotational_dofs is rotational
        drift = 12 if size == 4 else 0
        assert est.nodal_bytes == 2 * (9 * size + 2 * 24 + 24 + drift + (9 * size + 8 if rotational else 0))
    m.parts[3].material_id = 1
    with pytest.raises(ValueError, match="material_id"):
        m.validate()
    m.parts[3].material_id = None
    m.parts[1].material_id = None
    with pytest.raises(ValueError, match="material_id"):
        m.validate()
    beam.materials.clear()
    axial_lin.mat_ids[0] = 1
    for block in (beam, axial_lin):
        with pytest.raises(ValueError, match="materials"):
            _default_block_bytes(block, precision)
    # Manually mixing linear and tabulated TYPE4 properties in one block must fail fast.
    mixed = replace(axial_tab, properties={3: m.properties[3], 4: m.properties[4]})
    with pytest.raises(ValueError, match="Cannot mix linear and tabulated"):
        get_element_handler("spring").init_block(mixed, m.nodes, "cpu", get_precision(precision))


def test_orientation_validation() -> None:
    m = Model()
    m.add_nodes([[0, 0, 0], [1, 0, 0]])
    m.add_part(Part(1, "spring", None, 1))
    m.add_property(SpringBeamProperty(1, mass=1, inertia=1))
    for bad in ([[1, 2]], [[0, 0, np.nan]], [[1, 2, 3]] * 2):
        with pytest.raises(ValueError, match="orientations"):
            m.add_elements("spring", 1, [[0, 1]], orientations=bad)
    m.add_elements("spring", 1, [[0, 1]], orientations=[[0, 1, 0]])
    m.element_meshes[0].orientations[0, 0] = np.inf
    with pytest.raises(ValueError, match="orientations"):
        m.validate()


def test_multi_property_shell_estimates() -> None:
    m = Model()
    m.add_nodes(np.eye(3))
    m.add_material(ElasticMaterial(1, "", 1, E=100))
    for pid, points in enumerate((2, 7), 1):
        m.add_property(ShellProperty(pid, thickness=1, n_ipts=points))
        m.add_part(Part(pid, "", 1, pid))
        m.add_elements("tri3", pid, [[0, 1, 2]])
    block, = m.build_element_blocks()
    handler = get_element_handler("tri3")
    for estimate in (lambda: _default_block_bytes(block, "float64"),
                     lambda: handler.estimate_block_bytes(block, get_precision("float64"))):
        block.properties = dict(m.properties)
        # Seven float64 fields including Dm, plus one aligned int32 slot.
        property_bytes = 2 * (7 * 8 + 8)
        assert estimate() == 2 * (36 + 7 * 11 * 8) + (37 * 8 + 8 + 8 + 4) + property_bytes
        for invalid in (replace(m.properties[2], ish3n=1), replace(m.properties[2], n_ipts=0), _beam()):
            block.properties[2] = invalid
            with pytest.raises(ValueError):
                estimate()
        block.properties.clear()
        with pytest.raises(ValueError, match="no properties"):
            estimate()
