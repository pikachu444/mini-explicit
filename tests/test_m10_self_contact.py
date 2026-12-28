# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direct incidence and folded-shell force probes.

OpenCourant engine/source/interfaces/intsort/inter7_candidate_pairs.F90,
engine/source/interfaces/int07/i7cor3.F, engine/source/interfaces/int07/i7dst3.F
and engine/source/interfaces/int07/i7for3.F.
"""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from miniexp import (
    ContactSurfaceSpec, ElasticMaterial, Model, OutputRequest, Part, PenaltyContact,
    ShellProperty, Solver, SolverConfig,
)
from miniexp.model import extract_surface


@pytest.fixture(params=["float32", "float64"])
def precision(request: pytest.FixtureRequest) -> str:
    return request.param


def _sheet(points, faces, secondary, **options) -> Model:
    model = Model()
    model.add_nodes(points)
    model.add_material(ElasticMaterial(1, "elastic", 8., E=64., nu=.25))
    model.add_property(ShellProperty(1, thickness=.125, n_ipts=2))
    model.add_part(Part(1, "fold", 1, 1))
    for size, family in [(3, "tri3"), (4, "shell4")]:
        selected = [row for row in faces if len(row) == size]
        if selected:
            model.add_elements(family, 1, selected)
    model.add_contact(PenaltyContact(
        ContactSurfaceSpec(part_ids=[1]), secondary, self_contact=True,
        gap_min=.125, stiffness=128., vis_n=0., **options,
    ))
    model.output = OutputRequest(t_end=.001)
    return model


def _fold(family: str, z: float, origin: float = 0., **options) -> Model:
    # A return flap shares the lower edge with its target. Its free corner
    # is a one-ring neighbour of that edge, but is eligible for contact.
    points = [(-1., -1., origin), (1., -1., origin), (1., 1., origin),
              (-1., 1., origin), (0., 0., origin + z)]
    if family == "tri3":
        faces = [(0, 1, 2), (0, 2, 3), (1, 0, 4)]
    else:
        points.append((.75, 0., origin + z))
        faces = [(0, 1, 2, 3), (1, 0, 4, 5)]
    return _sheet(points, faces, [0, 1, 4], **options)


@pytest.mark.host
def test_mixed_csr_direct_rows_only() -> None:
    model = _sheet([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (.5, .5, .1)],
                   [(0, 1, 2, 3), (1, 0, 4)], [0, 1, 4])
    surface = extract_surface(model, model.contacts[0].surface)
    offsets, ids = surface.node_to_segments(6)
    assert offsets.dtype == np.int64 and ids.dtype == np.int32
    np.testing.assert_array_equal(offsets, [0, 2, 4, 5, 6, 7, 7])
    np.testing.assert_array_equal(ids, [0, 1, 0, 1, 1, 1, 0])
    for bad in ([[0, 1, 1, -1]], [[0, 1, 2, -2]], [[0, -1, 2, 3]],
                [[0, 1, 6, -1]], [[0, 1, 2, -1], [2, 0, 1, -1]],
                [[0, 1, 2**32, -1]], [[0, 1, 2.5, -1]]):
        with pytest.raises(ValueError):
            replace(surface, conn=np.asarray(bad)).node_to_segments(6)


@pytest.mark.host
def test_duplicate_shell_owner_even_with_absolute_stiffness() -> None:
    model = _fold("shell4", .0625)
    model.add_elements("shell4", 1, [[3, 2, 1, 0]])
    with pytest.raises(ValueError, match="Duplicate contact segment"):
        model.validate()


@pytest.mark.host
def test_explicit_self_quad_must_follow_owner_perimeter() -> None:
    # Unlike a crossed square, the crossed trapezoid still has positive
    # diagonal-cross area. It must be rejected by connectivity alone.
    model = _sheet([(0, 0, 0), (2, 0, 0), (1, 1, 0), (0, 1, 0)],
                   [(0, 1, 2, 3)], [0], delete_segments_on_fail=True)
    contact, = model.contacts
    for shift in range(4):
        for step in (-1, 1):
            cycle = np.roll(np.arange(4)[::step], shift)
            contact.surface = ContactSurfaceSpec(segments=[cycle])
            model.validate()
            data = extract_surface(model, contact.surface, contact=contact)
            np.testing.assert_array_equal(data.conn[0], cycle)
            assert data.area[0] == 1.5
            contact.surface = ContactSurfaceSpec(segments=[cycle[[0, 1, 3, 2]]])
            with pytest.raises(ValueError, match="parent perimeter"):
                model.validate()


@pytest.mark.parametrize("family", ["tri3", "shell4"])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("form", ["viscous", "incremental"])
def test_folded_flap_force_and_slip(
    device: str, precision: str, family: str, side: int, form: str,
) -> None:
    model = _fold(family, side * .0625, friction_form=form, friction_coeff=.25)
    model.add_inivel([4], vx=16.)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    # Probe the force stage with a known preceding half-step. Tangential
    # trial forces exceed the Coulomb cap in both formulations.
    solver._launch_contacts(1, .01, .01, 0., dt12=.01)
    assert solver.status_buf.numpy()[0] == 0
    state, = solver.contact_states
    np.testing.assert_array_equal(state.deactivations.numpy()[0], 0)
    fn, ft = solver.contact_normal_force.numpy(), solver.contact_friction_force.numpy()
    # d=g/2, k_sec=256. The shared diagonal of the two triangles has
    # exactly one owner. Incident flap vertices cannot shadow this pair.
    expected = np.zeros(model.num_nodes)
    expected[4] = 1.
    if family == "tri3":
        expected[[0, 2]] = -.5
    else:
        expected[:4] = -.25
    np.testing.assert_allclose(fn, expected[:, None] * [0., 0., side * 16.], atol=1.e-12)
    np.testing.assert_allclose(ft, expected[:, None] * [-4., 0., 0.], atol=1.e-12)
    if form == "incremental":
        np.testing.assert_array_equal(state.slot_seg_id.numpy()[:, 0], [-1, -1, 0])
        np.testing.assert_array_equal(state.slot_side.numpy()[:, 0], [0, 0, side])


@pytest.mark.parametrize("family", ["tri3", "shell4"])
def test_incident_only_across_refit_and_rebuild(
    device: str, precision: str, family: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _fold(family, .5)
    model.output = OutputRequest(t_end=.013, dt_max=.0001)
    solver = Solver(model, SolverConfig(device=device, precision=precision))
    reads = []
    numpy = wp.array.numpy

    def tracked(array):
        reads.append(id(array))
        return numpy(array)

    monkeypatch.setattr(wp.array, "numpy", tracked)
    result = solver.run()
    assert result.cycles == 130 and not result.contact_deactivations
    first = reads.index(id(solver.ke_buf)) + 1
    final = reads.index(id(solver.ke_buf), first)
    status, dt = id(solver.status_buf), id(solver.dt_min_buf)
    assert reads[first:final] == [status, dt] * result.cycles + [status]
    np.testing.assert_array_equal(solver.contact_normal_force.numpy(), 0.)
    np.testing.assert_array_equal(solver.nodal_k_contact.numpy(), 0.)


def test_initial_packing_preserves_nonincident_checks(device: str) -> None:
    # Packing loses only the through-thickness separation at this origin.
    model = _fold("shell4", .0625, 2.**21)
    with pytest.raises(ValueError, match="separation.*float32"):
        Solver(model, SolverConfig(device=device, precision="float32"))
    solver = Solver(model, SolverConfig(device=device, precision="float64"))
    solver._launch_contacts(0, 0., 0., 0.)
    assert solver.contact_normal_force.numpy()[4, 2] == pytest.approx(16.)


def test_nonincident_singular_fold_is_reported(device: str, precision: str) -> None:
    model = _fold("tri3", 0.)
    with pytest.warns(RuntimeWarning, match="1 slave.*node 5"):
        solver = Solver(model, SolverConfig(device=device, precision=precision))
        result = solver.run()
    assert result.contact_deactivations[0].count == 1
    np.testing.assert_array_equal(solver.contact_states[0].slave_nodes.numpy(), [0, 1, -1])


def test_rigid_normal_drift_preserves_viscous_slip(device: str, precision: str) -> None:
    # These barycentric weights do not sum to one after float32 packing.
    # A rigid boost must leave the strictly tangential slip unchanged.
    tractions = []
    for boost in (0., 1.):
        m = _sheet([(0, 0, 0), (1, 0, 0), (0, 1, 0), (.2, .2, .0625)],
                   [(0, 1, 2), (1, 0, 3)], [3], friction_coeff=.5)
        m.add_inivel([0, 1, 2], vz=boost)
        m.add_inivel([3], vx=.01, vz=boost)
        solver = Solver(m, SolverConfig(device=device, precision=precision))
        solver._launch_contacts(0, 0., 0., 0.)
        ft = solver.contact_friction_force.numpy()[3, 0]
        assert ft == pytest.approx(-.01 * np.sqrt(2 * solver.mass.numpy()[3] * 256.),
                                   rel=1.e-5 if precision == "float32" else 1.e-10)
        tractions.append(ft)
    assert tractions[0] == tractions[1]


def test_sliding_with_interpolated_normal_velocity(device: str, precision: str) -> None:
    # The foot has u=1/6 and v=1/4. Rounding the three weights separately
    # produces a spurious closing speed, selecting tangent damping.
    m = _sheet([(0, 0, 0), (3, 0, 0), (0, 3, 0), (.5, .75, .109375)],
               [(0, 1, 2), (1, 0, 3)], [3], friction_coeff=.5)
    m.add_inivel([2], vz=1.)
    m.add_inivel([3], vx=1/64, vz=.25)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    secant = 128 * .125 / .109375
    expected = -np.sqrt(2 * solver.mass.numpy()[3] * secant) / 64
    np.testing.assert_allclose(solver.contact_friction_force.numpy()[3], [expected, 0., 0.], atol=1.e-14)


def test_resolved_slow_closure_on_inclined_plane(device: str, precision: str) -> None:
    # The normal velocity survives packing, but is less than 8 eps32
    # times the absolute dot-product sum. The tangent branch must apply.
    offset = np.array([-1., 0., 1.]) / 16
    velocity = np.array([1/64, 0., 1/64 - 2.**-29])
    m = _sheet([(0, 0, 0), (1, 0, 1), (0, 1, 0), np.full(3, .25) + offset],
               [(0, 1, 2), (1, 0, 3)], [3], friction_coeff=.5)
    m.add_inivel([3], vx=velocity[0], vz=velocity[2])
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    normal = offset / np.linalg.norm(offset)
    vn = normal @ velocity
    assert vn < 0.
    tangent = 128 * (.125 / np.linalg.norm(offset))**2
    expected = -np.sqrt(2 * solver.mass.numpy()[3] * tangent) * (velocity - vn * normal)
    np.testing.assert_allclose(solver.contact_friction_force.numpy()[3], expected, atol=1.e-14)


@pytest.mark.parametrize("quad", [False, True])
def test_strict_edge_ignores_inactive_vertex_velocity(device: str, precision: str, quad: bool) -> None:
    # The unconstrained foot lies strictly outside AB. The moving vertex
    # cannot enter this interpolation, even with a very small closing speed.
    points = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (.5, -3/64, 4/64)]
    face = (0, 1, 2)
    if quad:
        # The chord to 2 is orthogonal to the gap, but the inward patch
        # tangent at the foot has negative dot product with the gap.
        points[2] = (0, .25, 3/16)
        points.append((1, .25, 0))
        face = (0, 1, 4, 2)
    normal = np.array([0., -.6, .8])
    velocity = np.array([1/64, 0., -2.**-36])
    tangent = 128 * (.125 / (5/64))**2
    tractions = []
    for speed in (0., 2048.):
        m = _sheet(points, [face, (1, 0, 3)], [3], friction_coeff=.5)
        m.add_inivel([2], vz=speed)
        m.add_inivel([3], vx=velocity[0], vz=velocity[2])
        solver = Solver(m, SolverConfig(device=device, precision=precision))
        solver._launch_contacts(0, 0., 0., 0.)
        expected = -np.sqrt(2 * solver.mass.numpy()[3] * tangent) * (velocity - (velocity @ normal) * normal)
        traction = solver.contact_friction_force.numpy()[3]
        np.testing.assert_allclose(traction, expected, rtol=1.e-12, atol=1.e-14)
        tractions.append(traction)
    np.testing.assert_array_equal(*tractions)


@pytest.mark.parametrize("shift", range(3))
@pytest.mark.parametrize("b,c,tip,vz", [
    ((5, 0, 0), (2, 4, 0), (3.5, 2, 3/32), 1.),
    ((1, 0, 0), (0, 3, 0), (.125, 2.625, 3/32), 16.),
])
def test_zero_weight_velocity_uses_secant_damping(
    device: str, precision: str, shift: int, b, c, tip, vz: float,
) -> None:
    # The exact foot is on BC. In some cyclic orders the scaled plane
    # projection assigns A a tiny positive weight and hence spurious closure.
    facet = (0, 1, 2)
    m = _sheet([(0, 0, 0), b, c, tip], [facet[shift:] + facet[:shift], (1, 0, 3)],
               [3], friction_coeff=.5)
    m.add_inivel([0], vz=vz)
    m.add_inivel([3], vx=1/64)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    mass = solver.mass.numpy()[3]
    assert mass == pytest.approx(np.linalg.norm(np.cross(b, tip)) / 6)  # rho * thickness = 1
    secant = 128 * .125 / tip[2]
    expected = -np.sqrt(2 * mass * secant) / 64
    np.testing.assert_allclose(solver.contact_friction_force.numpy()[3], [expected, 0., 0.],
                               rtol=1.e-12, atol=1.e-14)


@pytest.mark.parametrize("shift", range(3))
@pytest.mark.parametrize("inclined", [False, True])
def test_zero_closure_uses_secant_damping(
    device: str, precision: str, shift: int, inclined: bool,
) -> None:
    facet = (0, 1, 2)
    faces = [facet[shift:] + facet[:shift], (1, 0, 3)]
    if inclined:
        # z = 3x. Rounding the scaled cross product can introduce a
        # nonzero y component even though the normal is (-3, 0, 1)/sqrt(10).
        points = [(0, 0, 0), (1, 0, 3), (.75, 5, 2.25), (.34375, 1.25, 1.34375)]
        m = _sheet(points, faces, [3], friction_coeff=.5)
        m.add_inivel([3], vy=1/64)
        slip = np.array([0., 1/64, 0.])
        distance = (1.34375 - 3*.34375) / np.sqrt(10.)
    else:
        # The exact barycentric weights are thirds. The secondary and
        # interpolated main velocity both have normal component -1.
        points = [(0, 0, 0), (3, 0, 0), (0, 3, 0), (1, 1, 3/32)]
        m = _sheet(points, faces, [3], friction_coeff=.5)
        m.add_inivel([1], vz=-1.)
        m.add_inivel([2], vz=-2.)
        m.add_inivel([3], vx=1/64, vz=-1.)
        slip = np.array([1/64, 0., 0.])
        distance = 3/32
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    secant = 128 * .125 / distance
    expected = -np.sqrt(2 * solver.mass.numpy()[3] * secant) * slip
    np.testing.assert_allclose(solver.contact_friction_force.numpy()[3], expected, atol=1.e-14)


@pytest.mark.parametrize("reversed_order", [False, True])
@pytest.mark.parametrize("left,right,tip", [
    ((-1, 0, 0), (25/16, 0, 0), (2.**-32, .5, 13/128)),
    ((-1.25, 0, 0), (1, 0, 0), (2.**-32, .5, 3/32)),
    # Both packed projections can be just inside the inclined triangles.
    ((-1.25, 0, -.375), (1, 0, .3), (-.024, .5, .08)),
])
def test_coplanar_edge_has_one_reaction(
    device: str, precision: str, reversed_order: bool, left, right, tip,
) -> None:
    faces = [(0, 1, 2), (1, 0, 3)]
    if reversed_order:
        faces.reverse()
    m = _sheet([(0, 0, 0), (0, 1, 0), left, right, tip], [*faces, (1, 3, 4)], [4])
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    normal = np.array([-right[2], 0., right[0]])
    normal /= np.linalg.norm(normal)
    distance = normal @ tip
    expected = 128 * .125 * (.125 / distance - 1) * normal
    force = solver.contact_normal_force.numpy()
    np.testing.assert_allclose(force[4], expected, rtol=1.e-6, atol=1.e-14)
    if not right[2]:
        # Even though the two distances tie to working precision, the
        # interior of the right face has a resolved positive weight.
        assert force[3, 2] < 0. and force[2, 2] == 0.


@pytest.mark.parametrize("reversed_order", [False, True])
@pytest.mark.parametrize("origin", [0., 1., 16., 48., 512.])
@pytest.mark.parametrize("left,slope", [(-.5, .13), (-.25, .3125 + 3*2.**-19)])
def test_translated_inclined_edge_has_one_reaction(
    device: str, precision: str, reversed_order: bool, origin: float, left: float, slope: float,
) -> None:
    points = [(0, 0, origin), (0, 1, origin), (left, 0, origin + left*slope),
              (.5, 0, origin + .5*slope), (-3*slope/32, .5, origin + 3/32)]
    faces = [(0, 1, 2), (1, 0, 3)]
    if reversed_order:
        faces.reverse()
    m = _sheet(points, [*faces, (1, 3, 4)], [4])
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    force = solver.contact_normal_force.numpy()
    # Packing tilts each face separately. The distance is stationary at
    # the exact foot, while the force direction changes to first order.
    distance = 3/32 * np.hypot(1., slope)
    expected = 16 * (.125 / distance - 1)
    np.testing.assert_allclose(np.linalg.norm(force[4]), expected, rtol=1.e-8)
    packed = np.asarray(points, dtype=precision).astype(float)
    slopes = (packed[2:4, 2] - origin) / packed[2:4, 0]
    tilt = max(abs(slopes - slope))
    np.testing.assert_allclose(force[4], expected * np.array([-slope, 0., 1.]) / np.hypot(1., slope),
                               rtol=1.e-7, atol=expected * tilt)
    if precision == "float32" and ((origin == 16. and left == -.5) or (origin == 48. and left == -.25)):
        # Both packed feet are interior. The left facet wins the distance
        # tie at 16 by connectivity, and is strictly closer at 48.
        assert force[2, 2] < 0. and force[3, 2] == 0.
        np.testing.assert_allclose(-force[4, 0] / force[4, 2], slopes[0], rtol=1.e-12)
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-14)


@pytest.mark.parametrize("reversed_order", [False, True])
@pytest.mark.parametrize("origin,slope,left_y,right_y", [
    (0., 2.**-24, 0, 0), (1., 2.**-22, 0, 0), (16., 2.**-18, 0, 0), (48., 3*2.**-18, 0, 0),
    # Here coplanarity requires zL + zR - zA - zB = 0. The four rounding
    # cells can absorb two ulps, even though separate face bounds allow four.
    (48., 3*2.**-18, -1, 2),
])
def test_resolved_crease_keeps_both_reactions(
    device: str, precision: str, reversed_order: bool, origin: float, slope: float,
    left_y: int, right_y: int,
) -> None:
    # Near zero a sub-eps32 slope is resolved. Away from zero use a
    # resolvable change in z, including two ulps at the binade boundary.
    points = [(0, 0, origin), (0, 1, origin), (-1, left_y, origin), (1, right_y, origin + slope),
              (0, .5, origin + 3/32)]
    faces = [(0, 1, 2), (1, 0, 3)]
    if reversed_order:
        faces.reverse()
    m = _sheet(points, [*faces, (1, 3, 4)], [4])
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    assert solver.contact_normal_force.numpy()[4, 2] == pytest.approx(2 * 16/3)


@pytest.mark.parametrize("reversed_order", [False, True])
def test_near_edge_keeps_closest_facet(device: str, precision: str, reversed_order: bool) -> None:
    eps = 2.**-20
    faces = [(0, 1, 2), (1, 0, 3)]
    if reversed_order:
        faces.reverse()
    m = _sheet([(0, 0, 0), (0, 1, 0), (-1, 0, 0), (1, 0, 0), (3*eps, .5, 4*eps)],
               [*faces, (1, 3, 4)], [4])
    m.contacts[0].gap_min = 5.5*eps
    m.contacts[0].stiffness = 1/eps
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    # The face at distance 4 eps wins over its neighbour at 5 eps.
    np.testing.assert_array_equal(solver.contact_normal_force.numpy()[4], [0., 0., 2.0625])


def test_tilted_edge_tangential_slip(device: str, precision: str) -> None:
    edge = np.array([1., 1., 3.])
    offset = np.array([-3., -3., 2.]) / 32
    assert edge @ offset == 0
    m = _sheet([(0, 0, 0), edge, (4, 0, 0), .25*edge + offset],
               [(0, 1, 2), (1, 0, 3)], [3], friction_coeff=.5)
    m.contacts[0].gap_min = .25
    m.add_inivel([3], vx=1/128, vy=1/128, vz=3/128)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    secant = 128 * .25 / np.linalg.norm(offset)
    expected = -np.sqrt(2 * solver.mass.numpy()[3] * secant) * edge / 128
    np.testing.assert_allclose(solver.contact_friction_force.numpy()[3], expected,
                               rtol=1.e-5 if precision == "float32" else 1.e-10)


def test_multiple_fold_reactions(device: str, precision: str) -> None:
    # Four independent sheets on alternating sides of a sliding return tip.
    # The tip is also a vertex of the fifth sheet. Its own facet cannot
    # consume a slot, even after rebuilding the tree in place.
    z = np.array([-.08, .07, -.06, .05])
    points = [(x, y, h) for h in z for x, y in [(-1, -1), (1, -1), (0, 1)]]
    points.extend([(0, 0, 0), (2, 0, 0), (0, 2, 0)])
    m = _sheet(points, np.arange(15).reshape(-1, 3), [12],
               friction_form="incremental", friction_coeff=.2)
    m.add_inivel([12], vx=1.)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    tol = 1.e-5 if precision == "float32" else 1.e-10
    forces = -np.sign(z) * 128 * .125 * (.125 / np.abs(z) - 1)
    for increment, step in enumerate((127, 128), 1):
        solver.f.zero_()
        solver._launch_contacts(step, step * .001, .001, 0., dt12=.001)
        state, = solver.contact_states
        np.testing.assert_array_equal(state.slot_seg_id.numpy(), [[0, 1, 2, 3]])
        normal = solver.contact_normal_force.numpy()
        np.testing.assert_allclose(normal[12, 2], forces.sum(), rtol=tol)
        np.testing.assert_allclose(normal[:12, 2].reshape(4, 3).sum(axis=1), -forces, rtol=tol)
        shear = solver.contact_friction_force.numpy()
        assert shear[12, 0] == pytest.approx(-4 * .128 * increment, rel=tol)
        np.testing.assert_allclose((normal + shear).sum(axis=0), 0., atol=tol)


def test_multiple_contacts_under_rigid_translation(device: str, precision: str) -> None:
    z = [-.120, .111, -.118, .124]
    points = [(x, y, h) for h in z for x, y in [(-1, -1), (1, -1), (0, 1)]]
    points.extend([(0, 0, 0), (2, 0, 0), (0, 2, 0)])
    m = _sheet(points, np.arange(15).reshape(-1, 3), [12])
    m.add_inivel(range(15), vz=100.)
    m.output = OutputRequest(t_end=1.e-5)
    solver = Solver(m, SolverConfig(device=device, precision=precision))
    solver._launch_contacts(0, 0., 0., 0.)
    force = solver.contact_normal_force.numpy().copy()
    assert force.dtype == np.float64 and solver.contact_friction_force.numpy().dtype == np.float64
    np.testing.assert_allclose(force.sum(axis=0), 0., atol=1.e-15)
    result = solver.run()
    assert result.reached_t_end and result.cycles == 1
    # Uniform translation does no work. Evaluate the signed impulse work
    # in its rest frame using the actual packed staggered velocities.
    relative_v = result.v[:, 2].astype(np.float64) - 100.
    expected = .25 * result.final_time * (force[:, 2] @ relative_v)
    assert expected > 0.
    work = result.energy_history.records[-1].contact_normal_work
    assert work == pytest.approx(expected, rel=1.e-6, abs=1.e-18)


@pytest.mark.parametrize("side", [-1, 1])
def test_swept_flap_cannot_tunnel(device: str, precision: str, side: int) -> None:
    model = _fold("shell4", side * .5)
    model.add_inivel([4, 5], vz=-side * 1000.)
    model.add_bc(range(4), True, True, True, True, True, True)
    model.output = OutputRequest(t_end=.001, cfl=1., max_cycles=1)
    result = Solver(model, SolverConfig(device=device, precision=precision)).run()
    assert result.final_time == pytest.approx(.00025)
    assert side * result.x[4, 2] == pytest.approx(.25)
    assert not result.contact_deactivations
