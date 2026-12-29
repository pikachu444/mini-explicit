# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Nodal contact producer from OpenCourant starter/source/interfaces/inter3d1/asstifi.F."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from miniexp import (
    BeamProperty, ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, PenaltyContact,
    ShellProperty, SolidProperty, Solver, SolverConfig, STATUS_OK, TrussProperty,
)
from miniexp.model.contact import secondary_stiffness


def _contact(formulation: str, **options) -> PenaltyContact:
    return PenaltyContact(symmetric=True, formulation=formulation, penalty_law="linear", vis_n=0., **options)


def _solid() -> Model:
    model = Model()
    model.add_material(ElasticMaterial(1, "solid", 8., E=96., nu=.25))
    model.add_property(SolidProperty(1))
    model.add_part(Part(1, "solid", 1, 1))
    return model


def _square(z: float) -> list[tuple[int, int, float]]:
    return [(0, 0, z), (1, 0, z), (1, 1, z), (0, 1, z)]


@pytest.mark.host
@pytest.mark.parametrize("mode", range(6))
def test_interior_node_uses_all_incident_volumes(mode: int) -> None:
    model = _solid()
    model.add_material(ElasticMaterial(2, "stiffer", 8., E=192., nu=.25))
    model.add_part(Part(2, "stiffer", 2, 1))
    model.add_nodes(list(product([0, 1, 3], range(3), range(3))))
    grid = np.arange(27).reshape(3, 3, 3)
    for x, y, z in product(range(2), repeat=3):
        row = [grid[x + i, y + j, z + k] for i, j, k in _square(0) + _square(1)]
        model.add_elements("hex8", x + 1, [row])
    spec = _contact("type24", surface=ContactSurfaceSpec(segments=[[0, 3, 12, 9]]),
                    slave_nodes=[13], stiffness_mode=mode, stiffness_scale=.25)
    spec.validate(model)
    # Four cells contribute 1/8 each and four contribute 2/8. No exterior
    # facet contains this node. Modes 0/1 use a dimensionless live factor.
    expected = .25 * (64. + 2 * 128.) / 3. * np.cbrt(3.) if mode >= 2 else 1.
    np.testing.assert_allclose(secondary_stiffness(model, spec, model.build_element_blocks()), [expected])


@pytest.mark.host
def test_tetrahedron_uses_true_nodal_volume() -> None:
    model = _solid()
    model.add_nodes([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)])
    model.add_elements("tet4", 1, [[0, 1, 2, 3]])
    spec = _contact("type25", surface=ContactSurfaceSpec(), self_contact=True, stiffness_mode=4)
    spec.validate(model)
    np.testing.assert_allclose(secondary_stiffness(model, spec, model.build_element_blocks()),
                               64. * np.cbrt(2. / 24.))


@pytest.mark.host
@pytest.mark.parametrize("kind", ["truss", "beam", "tri3"])
@pytest.mark.parametrize("secondary", [False, True])
def test_unsupported_incident_element_is_rejected(kind: str, secondary: bool) -> None:
    model = _solid()
    model.add_elements("hex8", 1, [model.add_nodes(_square(-1) + _square(0))])
    model.add_elements("hex8", 1, [model.add_nodes(_square(1) + _square(2))])
    node = 8 if secondary else 4
    extra = model.add_nodes([(0, -1, 0), (-1, 0, 0)])
    if kind == "tri3":
        prop = ShellProperty(2, thickness=.125)
        row = [node, *extra]
    else:
        prop = (TrussProperty(2, area=1.) if kind == "truss" else
                BeamProperty(2, area=1., ixx=1., iyy=1., izz=1., reference=(1., 0., 0.)))
        row = [node, extra[0]]
    model.add_property(prop)
    model.add_part(Part(2, "incident", 1, 2))
    model.add_elements(kind, 2, [row])
    spec = _contact("type25", surface=ContactSurfaceSpec(segments=[[4, 5, 6, 7]]),
                    secondary_surface=ContactSurfaceSpec(segments=[[8, 11, 10, 9]]))
    with pytest.raises(ValueError, match="unselected incident shell" if kind == "tri3" else f"incident {kind}"):
        spec.validate(model)
    if kind != "tri3" and secondary:
        # The free endpoint has no incident facet at all. Its section still
        # contributes a gap, so it cannot be treated as a point cloud.
        group = _contact("type24", surface=spec.surface, slave_nodes=[extra[0]])
        with pytest.raises(ValueError, match=f"incident {kind}"):
            group.validate(model)


@pytest.fixture(params=["float32", "float64"])
def config(request: pytest.FixtureRequest, device: str) -> SolverConfig:
    return SolverConfig(device=device, precision=request.param, allow_cpu_fallback=False)


@pytest.mark.parametrize("formulation", ["type24", "type25"])
@pytest.mark.parametrize("mode", [2, 3, 4, 5])
def test_cube_corner_pair_force(config: SolverConfig, formulation: str, mode: int) -> None:
    model = _solid()
    p = 1. / 128.
    for z in (-1., -p):
        model.add_elements("hex8", 1, [model.add_nodes(_square(z) + _square(z + 1.))])
    model.add_contact(_contact(formulation, surface=ContactSurfaceSpec(segments=[[4, 5, 6, 7]]),
                               secondary_surface=ContactSurfaceSpec(segments=[[8, 11, 10, 9]]),
                               stiffness_mode=mode))
    model.output = OutputRequest(t_end=1.)
    solver = Solver(model, config)
    solver._launch_contacts(0, 0., 0., 0.)
    assert solver.status_buf.numpy()[0] == STATUS_OK
    a, b = 64., 64. * np.cbrt(2. / 8.)
    k = {2: .5 * (a + b), 3: a, 4: b, 5: a * b / (a + b)}[mode]
    for direction in solver.contact_states[0].directions:
        np.testing.assert_allclose(direction.slave_stiffness.numpy(), b)
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[4:12, 2], np.repeat([-k * p, k * p], 4))


@pytest.mark.parametrize("formulation", ["type24", "type25"])
def test_shell_junction_refresh(config: SolverConfig, formulation: str) -> None:
    model = Model()
    model.add_nodes(_square(0.) + _square(.09375) + [(2, 0, .09375)])
    for pid, young, thickness in ((1, 128., .125), (2, 192., .25)):
        model.add_material(ElasticMaterial(pid, "sheet", 8., E=young, nu=.25))
        model.add_property(ShellProperty(pid, thickness=thickness))
        model.add_part(Part(pid, "sheet", pid, pid))
    model.add_elements("shell4", 1, [[0, 1, 2, 3], [7, 6, 5, 4]])
    model.add_elements("tri3", 2, [[5, 6, 8]])
    model.add_contact(_contact(formulation, surface=ContactSurfaceSpec(segments=[[0, 1, 2, 3]]),
                               slave_nodes=[4, 5, 6, 7], stiffness_mode=3, stiffness_scale=.5,
                               gap_max_secondary=.09375, gap_max_main=.0625, delete_segments_on_fail=True))
    model.output = OutputRequest(t_end=1.)
    solver = Solver(model, config)
    solver._launch_contacts(0, 0., 0., 0.)
    direction, = solver.contact_states[0].directions
    # Nodes 5 and 6 share a quad and a triangle. Average their scaled E*t
    # (8 and 24), but take the maximum half thickness before applying the cap.
    np.testing.assert_array_equal(direction.slave_stiffness.numpy(), [8., 16., 16., 8.])
    np.testing.assert_array_equal(direction.slave_gap.numpy(), [.0625, .09375, .09375, .0625])
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[4:8, 2], [.125, .5, .5, .125])
    for _, state in solver.block_states:
        if state.block.elem_type == "tri3":
            state.active.zero_()
    status = solver.status_buf.numpy().copy()
    status[2] = 1
    solver.status_buf.assign(status)
    solver.f.zero_()
    assert solver._check_status_or_raise(1, .001, .001, .001) == STATUS_OK
    np.testing.assert_array_equal(direction.slave_stiffness.numpy(), 8.)
    np.testing.assert_array_equal(direction.slave_gap.numpy(), .0625)
    np.testing.assert_allclose(solver.contact_normal_force.numpy()[4:8, 2], .125)
