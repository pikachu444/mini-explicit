# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/elements/truss/tdefo3.F
# OpenCourant engine/source/materials/mat/mat001/m1lawt.F
# OpenCourant starter/source/elements/beam/pmass.F
# OpenCourant engine/source/elements/beam/pcurv3.F
# OpenCourant engine/source/elements/beam/pdamp3.F
# OpenCourant engine/source/elements/beam/pfint3.F
# OpenCourant engine/source/materials/mat/mat002/m2lawp.F
# OpenCourant engine/source/materials/mat/mat044/sigeps44p.F
# OpenCourant engine/source/elements/spring/r4def3.F
# OpenCourant engine/source/elements/spring/r4cum3.F
# OpenCourant engine/source/elements/spring/r2len3.F
# OpenCourant starter/source/elements/spring/r4buf3.F
# OpenCourant engine/source/elements/spring/redef3.F90

"""Prescribed single-increment checks for M8 section forces, work and stability."""

from __future__ import annotations

from dataclasses import replace
from math import cos, exp, log, sin, sqrt

import numpy as np
import pytest

from miniexp import (
    STATUS_OK, BeamProperty, CowperSymondsMaterial, ElasticMaterial, JohnsonCookMaterial,
    Material, Model, OutputRequest, Part, PlasticStrainFailure, Property, Solver, SolverConfig,
    SpringBeamProperty, SpringProperty, TrussProperty, ViscoelasticMaterial,
)

L, E, NU, RHO, A = 2., 1200., .25, 3., 2.5
G = E / (2 * (1 + NU))
DT, CFL = .01, .7
BEAM = BeamProperty(1, area=A, ixx=.5, iyy=.125, izz=.25, df=0.)
TRUSS = TrussProperty(1, area=A)
SPR13 = SpringBeamProperty(1, mass=5., inertia=.75, k=(12., 24., 36., 4., 5., 6.),
                           c=(.1, .2, .3, .04, .05, .06))
ZERO = (0., 0., 0.)


@pytest.fixture(params=["float32", "float64"])
def patch(device: str, request: pytest.FixtureRequest):
    def build(prop: Property, mat: Material | None = None, *, failure: float = 0.,
              orient=None, end=(L, 0., 0.)) -> Solver:
        kind, = prop.supported_elem_types
        model = Model(kind)
        model.add_nodes([ZERO, end])
        if prop.requires_material:
            model.add_material(mat or ElasticMaterial(1, "elastic", RHO, E=E, nu=NU))
        if failure:
            model.add_failure(PlasticStrainFailure(1, 1, failure))
        model.add_property(prop)
        model.add_part(Part(1, kind, 1 if prop.requires_material else None, 1))
        model.add_elements(kind, 1, [[0, 1]], elem_ids=[51],
                           orientations=None if orient is None else [orient])
        return Solver(model, SolverConfig(device=device, precision=request.param,
                                          allow_cpu_fallback=False))

    return build


def _step(s: Solver, *, end=(L, 0., 0.), dv=ZERO, w1=ZERO, w2=ZERO, dt=DT, deleting=False):
    """Prescribe end geometry and half-step velocities. No integrator or loads."""
    for buf, val in ((s.x, [ZERO, end]), (s.v, [ZERO, dv]), (s.omega, [w1, w2])):
        if buf is not None:
            buf.assign(np.asarray(val, dtype=s.prec.np_float))
    s.f.zero_()
    if s.moment is not None:
        s.moment.zero_()
    s.dt_min_buf.fill_(1.e20)
    s.status_buf.assign(np.array([0, 2147483647, 0, 2147483647], np.int32))
    s._launch_internal_forces(dt, CFL)
    assert s.status_buf.numpy()[2] == int(deleting)
    assert s._check_status_or_raise(1, dt) == STATUS_OK
    return {name: float(arr[0]) for name, arr in s._collect_cell_fields().items()}


def _equilibrium(s: Solver, force: np.ndarray, couple: np.ndarray) -> None:
    arm = .5 * np.cross(s.x.numpy()[1] - s.x.numpy()[0], force)
    np.testing.assert_allclose(s.f.numpy(), [force, -force], rtol=2.e-5, atol=1.e-6)
    np.testing.assert_allclose(s.moment.numpy(), [arm + couple, arm - couple],
                               rtol=2.e-5, atol=1.e-6)


def _deleted(s: Solver, fields: dict[str, float]) -> None:
    assert fields["active"] == fields["axial_force"] == 0
    assert s.status_buf.numpy()[2] == 0  # Mass reassembly consumed the deletion flag.
    assert not s.f.numpy().any() and not s.mass.numpy().any()
    assert not s.node_elem_count.numpy().any()
    if s.has_rotational_dofs:
        assert not s.rot_mass.numpy().any() and not s.moment.numpy().any()
    # The deleted element neither retakes load nor asks for another mass rebuild.
    _step(s, dv=(1., 0., 0.))
    assert not s.f.numpy().any() and not s.status_buf.numpy()[2]
    assert s.dt_min_buf.numpy()[0] > 1.e19


def test_truss_uniaxial_patch(patch) -> None:
    s = patch(TRUSS)
    np.testing.assert_allclose(s.mass.numpy(), .5 * RHO * A * L)
    vel = (2., 0., 0.)
    assert _step(s, dv=vel, dt=0.)["axial_force"] == 0
    length = L + DT * vel[0]
    strain = DT * vel[0] / length
    fields = _step(s, dv=vel, end=(length, 0., 0.))
    area = A * (1 - 2 * NU * strain)
    force = E * strain * area
    assert fields["area"] == pytest.approx(area, rel=2.e-6)
    for key in ("axial_stress", "von_mises"):
        assert fields[key] == pytest.approx(E * strain, rel=2.e-6)
    assert fields["axial_force"] == pytest.approx(force, rel=2.e-6)
    np.testing.assert_allclose(s.f.numpy()[:, 0], [force, -force], rtol=2.e-6)
    assert s.energy_buf.numpy()[0] == pytest.approx(.5 * force * length * strain, rel=2.e-6)
    assert s.dt_min_buf.numpy()[0] == pytest.approx(CFL * length / sqrt(E / RHO), rel=2.e-6)


@pytest.mark.parametrize("prop", [TRUSS, BEAM], ids=["truss", "beam"])
@pytest.mark.parametrize("law", [ElasticMaterial, JohnsonCookMaterial, CowperSymondsMaterial])
def test_auxetic_axial_response(patch, prop, law) -> None:
    nu = -.999999
    mat = law(1, "auxetic", RHO, E=E, nu=nu, **({} if law is ElasticMaterial else {"A": 100.}))
    s = patch(prop, mat)
    fields = _step(s, dv=(L, 0., 0.))
    stress = fields["axial_force"] / fields.get("area", A)
    assert stress == pytest.approx(12., rel=2.e-6)
    if prop is TRUSS:
        assert fields["area"] == pytest.approx(A * (1 - 2 * nu * DT), rel=2.e-6)
        assert s.dt_min_buf.numpy()[0] == pytest.approx(CFL * L / sqrt(E / RHO), rel=2.e-6)
    elif law is ElasticMaterial:
        _step(s, w2=(L, 0., 0.))
        torque = s.block_states[0][1].resultants.numpy()[0, 3]
        assert torque == pytest.approx(E / (2 * (1 + nu)) * BEAM.ixx * DT, rel=2.e-6)


@pytest.mark.parametrize("mode", ["total", "deviatoric"])
def test_truss_rate_includes_plastic_lateral_strain(patch, mode) -> None:
    mat = JohnsonCookMaterial(1, "rate", RHO, E=E, nu=NU, A=5., C=.1, eps0_dot=.1, rate_mode=mode)
    s = patch(TRUSS, mat)
    fields = _step(s, dv=(2*L, 0., 0.))
    ep, rate, material_rate = s.block_states[0][1].state.numpy()[0]
    lateral = -2*NU + (NU - .5)*rate
    expected = sqrt(4 + 2*lateral**2) if mode == "total" else 2*(2 - lateral)/3
    assert material_rate == pytest.approx(expected, rel=2.e-5)
    assert fields["area"] == pytest.approx(A * (1 + 2 * lateral * DT), rel=2.e-6)
    assert E*(2*DT - ep) == pytest.approx(5*(1 + .1*log(expected/.1)), rel=5.e-5)


def test_truss_brackets_strong_rate_feedback(patch) -> None:
    mat = CowperSymondsMaterial(1, "rate", RHO, E=1000., nu=-.9, A=4., C=.25, P=1.,
                               rate_mode="deviatoric")
    s = patch(TRUSS, mat)
    fields = _step(s, dv=(L, 0., 0.))
    # For plastic rate r, 10 - 10r = 4 + 16 (2/3) (.1 + 1.4r).
    assert fields["eff_plastic_strain"] == pytest.approx(DT * 37/187, rel=5.e-5)


def test_truss_small_yield_after_large_trial(patch) -> None:
    mat = JohnsonCookMaterial(1, "low yield", RHO, E=2.**20, nu=NU, A=1.e-4)
    s = patch(TRUSS, mat)
    fields = _step(s, dv=(L, 0., 0.), dt=1./64)
    assert fields["axial_stress"] == pytest.approx(mat.A, rel=1.e-6)


def test_truss_gap_closes_at_threshold_and_reopens(patch) -> None:
    s = patch(replace(TRUSS, gap_ini=.25))
    for length, vel in ((1.875, -12.5), (1.75, -12.5), (1.875, 12.5)):
        closing = length == 1.75
        fields = _step(s, end=(length, 0., 0.), dv=(vel, 0., 0.))
        expected = -E * .125 / length if closing else 0.
        assert fields["axial_stress"] == pytest.approx(expected, rel=2.e-6)
        assert fields["active"] == 1 and s.mass.numpy().all()


@pytest.mark.parametrize("nu, rate", [(NU, 1.), (-.999999, .001), (-.999999, 1.)])
def test_truss_viscoelastic_history_is_advanced_once(patch, nu, rate) -> None:
    # Proportional bulk and shear branches keep Poisson's ratio constant.
    bulk, shear = E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))
    mat = ViscoelasticMaterial(1, "Prony", RHO, K_inf=bulk, G_inf=shear,
                              prony_bulk=[(bulk, 100.)], prony_shear=[(shear, 100.)])
    s = patch(TRUSS, mat)
    for i in range(3):
        fields = _step(s, dv=(L * rate, 0., 0.) if i == 0 else ZERO)
        branch = E * rate * DT * (1 - exp(-1.)) * exp(-i)
        assert fields["axial_stress"] == pytest.approx(E * rate * DT + branch, rel=2.e-6)
        assert fields["area"] == pytest.approx(A * (1 - 2 * nu * rate * DT), rel=2.e-6)
        state = s.block_states[0][1].state.numpy()[0, :7]
        np.testing.assert_allclose(state, branch * np.array([2., -1., -1., 0., 0., 0., 1.]) / 3,
                                   rtol=2.e-6)


def test_truss_viscoelastic_lateral_relaxation(patch) -> None:
    # Compare to the original isotropic 3D stress increments at zero transverse traction.
    mat = ViscoelasticMaterial(1, "Prony", RHO, K_inf=800., G_inf=G,
                              prony_bulk=[(300., 20.)], prony_shear=[(G, 100.)])
    s = patch(TRUSS, mat)
    k = 300. * (1 - exp(-.2)) / .2
    g = G * (1 - exp(-1.))
    stiffness = 2 * (G + g) * np.eye(3) + (800. + k - 2 * (G + g) / 3)
    stress, h, q, area = np.zeros(3), np.zeros(3), 0., A
    for rate in (1., 0., 0., -.5):
        fields = _step(s, dv=(L * rate, 0., 0.))
        decay = (exp(-1.) - 1) * h + (exp(-.2) - 1) * q
        dx = rate * DT
        lateral = np.linalg.solve(stiffness[1:, 1:], -decay[1:] - stiffness[1:, 0] * dx)
        strain = np.r_[dx, lateral]
        stress += stiffness @ strain + decay
        h = exp(-1.) * h + 2 * g * (strain - strain.mean())
        q = exp(-.2) * q + k * strain.sum()
        area *= 1 + lateral.sum()
        assert fields["axial_stress"] == pytest.approx(stress[0], rel=2.e-6)
        assert fields["area"] == pytest.approx(area, rel=2.e-6)
        state = s.block_states[0][1].state.numpy()[0]
        np.testing.assert_allclose(state[[0, 1, 2, 6]], np.r_[h, q], rtol=2.e-6)


@pytest.mark.parametrize("prop", [TRUSS, BEAM, SPR13], ids=["truss", "beam", "type13"])
def test_rigid_rotation(patch, prop) -> None:
    s = patch(prop)
    angle = .02
    end = np.array([L*cos(angle), L*sin(angle), 0.])
    spin = (0., 0., angle/DT)
    fields = _step(s, end=end, dv=(end - [L, 0., 0.])/DT, w1=spin, w2=spin)
    # tdefo3 and pcurv3 leave O(angle^4) axial and O(angle^3) shear
    # truncation errors. The midpoint atan in r4def3 is exact for this motion.
    assert abs(fields["axial_force"]) < E*A*angle**4
    if prop is BEAM:
        assert abs(fields["shear_y"]) < G*A*angle**3
        assert abs(fields["shear_z"]) < G*A*angle**3
    elif prop is SPR13:
        assert np.linalg.norm(s.f.numpy()) < 2.e-5
        assert np.linalg.norm(s.moment.numpy()) < 2.e-5


@pytest.mark.parametrize("ismstr", [1, 3])
def test_beam_explicit_rotation_with_reference_length(patch, ismstr) -> None:
    s = patch(replace(BEAM, ismstr=ismstr))
    angle = .1
    end = np.array([L*cos(angle), L*sin(angle), 0.])
    spin = (0., 0., angle/DT)
    fields = _step(s, end=end, dv=(end - [L, 0., 0.])/DT, w1=spin, w2=spin)
    # pcurv3.F subtracts sin²(angle)/2 from the apparent axial strain.
    expected = .5*E*A*(1 - cos(angle))**2
    assert fields["axial_force"] == pytest.approx(expected, rel=2.e-4)


@pytest.mark.parametrize("prop,law", [(TRUSS, 2), (BEAM, 2), (BEAM, 44)])
def test_rate_dependent_uniaxial_yield_and_deletion(patch, prop, law) -> None:
    kw = dict(mat_id=1, name="rate", rho=RHO, E=E, nu=NU, A=5., B=50., n=1.)
    if law == 2:
        mat = JohnsonCookMaterial(**kw, C=.1, eps0_dot=.1)
    else:
        mat = CowperSymondsMaterial(**kw, C=20., P=2.)
    s = patch(prop, mat, failure=.025)
    vel = (2*L, 0., 0.)
    fields = _step(s, dv=vel)
    ep = fields["eff_plastic_strain"]
    rate = ep / DT
    factor = 1 + (.1*log(rate/.1) if law == 2 else sqrt(rate/20.))
    assert 0. < ep < .025
    stress = fields["axial_force"] / fields.get("area", A)
    assert stress == pytest.approx((5. + 50.*ep)*factor, rel=1.e-4)
    # The beam midpoint uses half the returned axial force on first loading.
    # m2lawp.F also multiplies the plastic work by its rate factor EPSP.
    work_factor = factor if law == 2 else 1.
    plastic = ep if prop is TRUSS else 2*ep/work_factor
    assert stress == pytest.approx(E*(2*DT - plastic), rel=1.e-4)
    assert fields["damage"] == pytest.approx(ep/.025, rel=1.e-5)
    np.testing.assert_allclose(s.block_states[0][1].state.numpy()[0], [ep, rate, rate], rtol=2.e-5)
    if prop is BEAM and law == 44:
        # Midpoint work leaves this beam just below the limit on step two.
        fields = _step(s, dv=vel)
        new_stress = fields["axial_force"]/A
        plastic = 2*DT - (new_stress - stress)/E
        dep = .5*(stress + new_stress)*plastic/new_stress
        assert fields["eff_plastic_strain"] == pytest.approx(ep + dep, rel=2.e-5)
        assert fields["damage"] == pytest.approx((ep + dep)/.025, rel=2.e-5)
    fields = _step(s, dv=vel, deleting=True)
    _deleted(s, fields)
    block = s.block_states[0][1]
    assert not block.state.numpy().any()
    assert block.fail_state.numpy()[0, 0] == fields["damage"] == 1.
    if prop is TRUSS:
        assert fields["area"] == fields["axial_stress"] == 0.
    else:
        assert not block.resultants.numpy().any()


@pytest.mark.parametrize("law", [JohnsonCookMaterial, CowperSymondsMaterial])
def test_beam_midpoint_work_crossing_yield_from_rest(patch, law) -> None:
    mat = law(1, "perfect", RHO, E=1000., nu=NU, A=10., eps_max=.0025)
    prop = replace(BEAM, area=3., iyy=1., dm=0., df=0.)
    s = patch(prop, mat)
    fields = _step(s, w1=(0., -2., 0.), w2=(0., 2., 0.))
    assert fields["active"] == 1
    assert fields["moment_y"] == pytest.approx(10., rel=2.e-6)
    work = s.energy_buf.numpy()[0]
    assert work == pytest.approx(.2, rel=2.e-6)
    elastic = L*fields["moment_y"]**2/(2*mat.E*prop.iyy)
    assert elastic == pytest.approx(.1, rel=2.e-6)
    dep = (work - elastic)/(L*prop.area*mat.A)
    assert fields["eff_plastic_strain"] == pytest.approx(dep, rel=2.e-5)
    assert fields["damage"] == pytest.approx(dep/mat.eps_max, rel=2.e-5)
    # Reversal to the opposite yield point has zero midpoint plastic work.
    fields = _step(s, w1=(0., 4., 0.), w2=(0., -4., 0.))
    assert fields["moment_y"] == pytest.approx(-10., rel=2.e-6)
    assert fields["eff_plastic_strain"] == pytest.approx(dep, rel=2.e-5)


def test_beam_bending_plastic_work_and_rupture(patch) -> None:
    mat = JohnsonCookMaterial(1, "perfect", RHO, E=1000., nu=NU, A=10.)
    s = patch(replace(BEAM, area=3., iyy=1.), mat, failure=.005)
    bending = dict(w1=(0., -1., 0.), w2=(0., 1., 0.))
    assert _step(s, **bending)["eff_plastic_strain"] == pytest.approx(0.)
    fields = _step(s, **bending)
    # The second .01 curvature increment is entirely plastic at constant My.
    dep = 10.*.01/(3.*10.)
    assert fields["moment_y"] == pytest.approx(10., rel=2.e-5)
    np.testing.assert_allclose(s.block_states[0][1].state.numpy()[0],
                               [dep, dep/DT, dep/DT], rtol=2.e-5)
    assert fields["damage"] == pytest.approx(dep/.005, rel=2.e-5)
    _deleted(s, _step(s, **bending, deleting=True))


@pytest.mark.parametrize("law", [JohnsonCookMaterial, CowperSymondsMaterial])
@pytest.mark.parametrize("hardening", [0., 1024.])
def test_beam_small_plastic_increment_at_yield(patch, law, hardening) -> None:
    mat = law(1, "small increment", RHO, E=1024., nu=NU, A=8., B=hardening, n=1.,
              eps_max=2.2e-8 if hardening else 0.)
    s = patch(replace(BEAM, area=1.), mat)
    assert _step(s, dv=(L, 0., 0.), dt=1/128)["axial_force"] == 8.
    # A representable overstep smaller than the float32 solver tolerance.
    fields = _step(s, dv=(L*2.**-18, 0., 0.), dt=1/128)
    # For equal elastic and hardening slopes the overstep splits in half
    # to first order. The midpoint correction is of order (overstep)^2.
    dep = 2.**-26 if hardening else 2.**-25
    assert fields["active"] == 1
    assert fields["axial_force"] == pytest.approx(8. + hardening*dep, abs=5.e-7)
    assert fields["eff_plastic_strain"] == pytest.approx(dep, rel=2.e-5, abs=0)
    if hardening:
        assert fields["damage"] == pytest.approx(dep/mat.eps_max, rel=2.e-5)


@pytest.mark.parametrize("law", [2, 44])
def test_beam_rate_dependent_bending_work(patch, law) -> None:
    kw = dict(mat_id=1, name="rate", rho=RHO, E=1000., nu=NU, A=5., B=50., n=1.)
    mat = (JohnsonCookMaterial(**kw, C=.1, eps0_dot=.05) if law == 2
           else CowperSymondsMaterial(**kw, C=20., P=2.))
    s = patch(replace(BEAM, area=3., iyy=1.), mat)
    fields = _step(s, w1=(0., -1., 0.), w2=(0., 1., 0.))
    dep = fields["eff_plastic_strain"]
    rate = dep/DT
    factor = 1 + (.1*log(rate/mat.eps0_dot) if law == 2 else sqrt(rate/20.))
    assert factor > 1.
    assert fields["moment_y"] == pytest.approx((5. + 50.*dep)*factor, rel=2.e-5)
    work_factor = factor if law == 2 else 1.
    assert fields["moment_y"] == pytest.approx(10. - 6000.*dep/work_factor, rel=2.e-5)


def test_beam_combined_resultant_yield_leaves_shear_elastic(patch) -> None:
    mat = JohnsonCookMaterial(1, "J2", RHO, E=E, nu=NU, A=5.)
    s = patch(replace(BEAM, ismstr=1, ishear=1), mat)
    fields = _step(s, dv=(L, L, 0.), w1=(-1., -1., -1.), w2=(1., 1., 1.))
    # The y translation corrects both the axial rate and the x spin.
    corrected = 1. - .5*DT
    trial = DT*np.array([E*A*corrected, G*BEAM.ixx*corrected, E*BEAM.iyy, E*BEAM.izz])
    ii = [BEAM.ixx, BEAM.iyy, BEAM.izz]
    equivalent = sqrt(trial[0]**2 + 3*A*sum(trial[1:]**2/ii))/A
    keys = ("axial_force", "torque", "moment_y", "moment_z")
    np.testing.assert_allclose([fields[k] for k in keys], trial * (5./equivalent), rtol=3.e-5)
    returned = np.array([fields[k] for k in keys])
    plastic = (trial - returned) / [E*A, G*BEAM.ixx, E*BEAM.iyy, E*BEAM.izz]
    assert fields["eff_plastic_strain"] == pytest.approx(.5*returned @ plastic / (5.*A), rel=3.e-5)
    assert fields["von_mises"] == pytest.approx(5., rel=3.e-5)
    assert fields["shear_y"] == pytest.approx(12*E*BEAM.izz/L**2*DT, rel=2.e-6)


def test_beam_fractional_hardening(patch) -> None:
    # A root very near zero still carries half the trial stress in hardening.
    mat = JohnsonCookMaterial(1, "fractional", 1., E=1000., nu=.25, A=10., B=1000., n=.1)
    single = patch(BEAM, mat)
    if single.prec.name == "float64":
        single = patch(BEAM, replace(mat, n=.02))
    fields = _step(single, dv=(2*L, 0., 0.))
    target = 1.e-100 if single.prec.name == "float64" else 1.e-20
    assert fields["eff_plastic_strain"] == pytest.approx(target, abs=0, rel=5.e-4)
    assert fields["axial_force"] == pytest.approx(20*A, rel=2.e-5)


@pytest.mark.parametrize("mode,rate", [("total", 2.), ("deviatoric", 4./3.)])
@pytest.mark.parametrize("law", [2, 44])
def test_beam_prescribed_material_rate_survives_return_mapping(patch, mode, rate, law) -> None:
    kw = dict(mat_id=1, name=mode, rho=RHO, E=E, nu=NU, A=5., B=50., n=1., rate_mode=mode)
    if law == 2:
        mat = JohnsonCookMaterial(**kw, C=.1, eps0_dot=.1)
        factor = 1 + .1*log(rate/.1)
    else:
        mat = CowperSymondsMaterial(**kw, C=20., P=2.)
        factor = 1 + sqrt(rate/20.)
    s = patch(BEAM, mat)
    fields = _step(s, dv=(2*L, 0., 0.))
    work_factor = factor if law == 2 else 1.
    dep = (E*2*DT - 5*factor)/(2*E/work_factor + 50*factor)
    assert fields["axial_force"] == pytest.approx(A*(5 + 50*dep)*factor, rel=2.e-5)
    np.testing.assert_allclose(s.block_states[0][1].state.numpy()[0], [dep, dep/DT, rate], rtol=2.e-5)


@pytest.mark.parametrize("ishear", [0, 1])
@pytest.mark.parametrize("override", [False, True])
def test_beam_director_and_shear_equilibrium(patch, ishear, override) -> None:
    prop = replace(BEAM, ishear=ishear, reference=(0., 0., 1.), ismstr=1)
    s = patch(prop, orient=(1., 3., 0.) if override else None)
    fields = _step(s, w2=(0., 0., 2.))
    inertia = prop.izz if override else prop.iyy
    bending = 12*E*inertia/L**2
    shear = 5./6.*G*A
    stiffness = bending if ishear else bending*shear/(bending + shear)
    v = -stiffness*DT
    m = 2*E*inertia*DT/L
    assert fields["shear_y" if override else "shear_z"] == pytest.approx(v if override else -v)
    _equilibrium(s, np.array([0., v, 0.]), np.array([0., 0., m]))
    assert s.energy_buf.numpy()[0] == pytest.approx(-s.moment.numpy()[1, 2]*DT, rel=2.e-6)


@pytest.mark.parametrize("damping", [0., .05])
def test_beam_large_finite_impedance(patch, damping) -> None:
    mat = ElasticMaterial(1, "large", rho=1.e22, E=1.e22, nu=NU)
    prop = replace(BEAM, dm=damping, df=damping)
    s = patch(prop, mat)
    _step(s, dt=0.)
    fields = _step(s, dv=(L, 0., 0.), w1=(-1., 0., 0.), w2=(1., 0., 0.))
    g = mat.E/(2*(1 + NU))
    force = A*(mat.E*DT + damping*L*sqrt(2*mat.rho*mat.E))
    torque = prop.ixx*(g*DT + damping*L*sqrt(2*mat.rho*g))
    assert fields["axial_force"] == pytest.approx(A*mat.E*DT, rel=2.e-6)
    assert fields["torque"] == pytest.approx(prop.ixx*g*DT, rel=2.e-6)
    _equilibrium(s, np.array([force, 0., 0.]), np.array([torque, 0., 0.]))
    assert 0 < s.dt_min_buf.numpy()[0] < 1.e20


def test_beam_damping_only_in_work_and_assembled_forces(patch) -> None:
    prop = replace(BEAM, dm=.05, df=.03)
    s = patch(prop)
    _step(s, dv=(L, 0., 0.), w1=(-1., 0., 0.), w2=(1., 0., 0.), dt=0.)
    assert not s.f.numpy().any() and not s.moment.numpy().any()
    fields = _step(s, dv=(L, 0., 0.), w1=(-1., 0., 0.), w2=(1., 0., 0.))
    n, t = E*A*DT, G*prop.ixx*DT
    nd, td = prop.dm*A*L*sqrt(2*RHO*E), prop.df*prop.ixx*L*sqrt(2*RHO*G)
    assert fields["axial_force"] == pytest.approx(n)
    assert fields["torque"] == pytest.approx(t)
    _equilibrium(s, np.array([n + nd, 0., 0.]), np.array([t + td, 0., 0.]))
    assert s.energy_buf.numpy()[0] == pytest.approx((.5*(n + t) + nd + td)*L*DT, rel=2.e-6)
    _step(s)
    _equilibrium(s, np.array([n, 0., 0.]), np.array([t, 0., 0.]))


@pytest.mark.parametrize("ismstr", [1, 3])
def test_small_strain_beam_midpoint_work_on_changed_chord(patch, ismstr) -> None:
    s = patch(replace(BEAM, ismstr=ismstr))
    vel = np.array([1., 0., 0.])
    spin = np.array([0., 0., 2.])
    _step(s, end=(L + DT, 0., 0.), dv=vel, w2=spin)
    # Initially unloaded, with zero damping. Midpoint force and moment
    # are exactly half their final values even when L differs from L0.
    power = s.f.numpy()[1] @ vel + s.moment.numpy()[1] @ spin
    assert s.energy_buf.numpy()[0] == pytest.approx(-.5 * DT * power, rel=2.e-6)


@pytest.mark.parametrize("length,ish", [(L, 1), (3., 0), (1., 0)])
def test_beam_lumped_mass_and_six_mode_spectrum(patch, length, ish) -> None:
    prop = replace(BEAM, ishear=ish, dm=.02, df=.01)
    s = patch(prop)
    _step(s, end=(length, 0., 0.), dt=0.)
    m = .5 * RHO*A*L
    j = 1.2*m*(1.2*L)**2/12 + .5*RHO*L*prop.izz
    np.testing.assert_allclose(s.mass.numpy(), m, rtol=2.e-6)
    np.testing.assert_allclose(s.rot_mass.numpy(), j, rtol=2.e-6)
    # Generalized strains in DOF order [u1, w1, u2, w2]. Form the
    # mass-normalized 12x12 tangent independently of the scalar mode bounds.
    b = np.hstack((-np.eye(6), np.eye(6))) / length
    b[1, [5, 11]] = -.5
    b[2, [4, 10]] = .5
    ky, kz = 12*E*np.array([prop.izz, prop.iyy])/length**2
    if not ish:
        ky, kz = 1./(1./np.array([ky, kz]) + 1./(5./6.*G*A))
    d = np.diag([E*A, ky, kz, G*prop.ixx, E*prop.iyy, E*prop.izz])
    b /= np.sqrt(([m]*3 + [j]*3)*2)
    spectrum = np.linalg.eigvalsh(length*b.T@d@b)
    damp = sqrt(2)*max(prop.dm, prop.df)
    expected = CFL*(sqrt(1 + damp*damp) - damp)*2/sqrt(spectrum[-1])
    # With equal endpoints each row of b is orthogonal to the others.
    # Check viscous stability independently on those same six modes.
    ze, zg = sqrt(2*E*RHO), sqrt(2*G*RHO)
    c = length*np.array([prop.dm*A*ze, prop.df*A*ze, prop.df*A*ze,
                         prop.df*prop.ixx*zg, prop.df*prop.iyy*ze, prop.df*prop.izz*ze])
    modal = length*np.sum(b*b, axis=1)
    visc, omega_sq = modal*c, modal*np.diag(d)
    expected = min(expected, CFL*np.min(4/(np.sqrt(visc**2 + 4*omega_sq) + visc)))
    assert s.dt_min_buf.numpy()[0] == pytest.approx(expected, rel=3.e-6)


def test_beam_slender_viscous_shear_stability(patch) -> None:
    # For a slender section the shear damping coefficient uses E*A, even
    # when the restoring shear force is limited by the much smaller 12*EI/L².
    h = .01
    area, inertia = h**2, h**4/12
    prop = replace(BEAM, area=area, iyy=inertia, izz=inertia, ixx=2*inertia, df=.5)
    end = (1., 0., 0.)
    s = patch(prop, ElasticMaterial(1, "unit", 1., E=1., nu=.25), end=end)
    _step(s, end=end, dt=0.)
    m, j = s.mass.numpy()[0], s.rot_mass.numpy()[0]
    b = 2/m + 1/(2*j)
    omega_sq = b/(1/(12*inertia) + 1/((5./6.)*.4*area))
    damping = prop.df*area*sqrt(2)*b
    bound = 4/(sqrt(damping**2 + 4*omega_sq) + damping)
    assert 0 < s.dt_min_buf.numpy()[0] <= CFL*bound*(1 + 2.e-6)


@pytest.mark.parametrize("prop", [BEAM, SPR13], ids=["beam", "type13"])
def test_fallback_director_follows_axial_spin(patch, prop) -> None:
    end = (0., L, 0.)
    s = patch(prop, end=end)
    director = s.block_states[0][1].e_y
    initial = [0., 0., 1.] if prop is BEAM else [1., 0., 0.]
    np.testing.assert_allclose(director.numpy()[0], initial)
    spin = (0., .5/DT, 0.)
    _step(s, end=end, w1=spin, w2=spin)
    rotated = [sin(.5), 0., cos(.5)] if prop is BEAM else [cos(.5), 0., -sin(.5)]
    np.testing.assert_allclose(director.numpy()[0], rotated, atol=2.e-6)
    assert not s.f.numpy().any() and not s.moment.numpy().any()


@pytest.mark.parametrize("prop", [TRUSS, BEAM, SpringProperty(1, mass=1., k=1.), SPR13],
                         ids=["truss", "beam", "type4", "type13"])
def test_collapsed_chord_diagnostic(patch, prop) -> None:
    s = patch(prop)
    with pytest.raises(RuntimeError, match="status=1, elem_id=51"):
        _step(s, end=ZERO)
    assert not s.f.numpy().any() and not s.energy_buf.numpy().any()


@pytest.mark.parametrize("ileng", [0, 1])
def test_type4_curve_scaled_slope_viscosity_and_rupture(patch, ileng) -> None:
    curve = (np.array([0., .125, .25]), np.array([0., 1., 5.]))
    prop = SpringProperty(1, mass=2., k=1., c=.25, ileng=ileng, force_curve=curve,
                          a_scale=2., delta_max=.875)
    s = patch(prop)
    lam = L if ileng else 1.
    np.testing.assert_allclose(s.mass.numpy(), prop.mass*lam/2)
    delta = .375*lam
    fields = _step(s, end=(L + delta, 0., 0.))
    force = 3. + prop.c*delta/(DT*lam)
    assert fields["elongation"] == pytest.approx(delta)
    assert fields["axial_force"] == pytest.approx(force)
    elastic = (.5*.25 + 2.*.125)*lam  # Two trapezoids meeting at q=.25.
    assert s.energy_buf.numpy()[0] == pytest.approx(elastic + prop.c*delta**2/(DT*lam))
    m, c, k = prop.mass*lam, prop.c/lam, 32./(prop.a_scale*lam)
    modal = CFL*m/(sqrt(c*c + m*k) + c)
    # Two free ends at rest, each with mass m/2. A displacement cap can
    # govern even when the tangent and dashpot are spectrally stable.
    accel = 4*force/m
    drift = .5*(sqrt(DT**2 + 4*CFL*(L + delta)/accel) - DT)
    assert s.dt_min_buf.numpy()[0] == pytest.approx(min(modal, drift), rel=2.e-6)
    assert _step(s, end=(L + delta, 0., 0.))["axial_force"] == pytest.approx(3.)
    # Linear extrapolation below the first knot. Holding removes the dashpot.
    _step(s, end=(L - .25*lam, 0., 0.))
    assert _step(s, end=(L - .25*lam, 0., 0.))["axial_force"] == pytest.approx(-1.)
    _deleted(s, _step(s, end=(L + 1., 0., 0.), deleting=True))
    assert not s.block_states[0][1].state.numpy().any()


def test_type4_compressive_rupture_precedes_chord_normalization(patch) -> None:
    s = patch(SpringProperty(1, mass=1., k=1., delta_min=-.5))
    _deleted(s, _step(s, end=ZERO, deleting=True))


def test_type4_curve_reversal_integrates_each_segment(patch) -> None:
    curve = (np.array([0., .1, .2]), np.array([0., 1., 101.]))
    s = patch(SpringProperty(1, mass=2., force_curve=curve, c=.01))
    # A single return increment traverses both slopes. The elastic loop
    # closes exactly and the three dashpot increments leave 0.06 J.
    for extension, expected in ((.1, .06), (.2, 5.17), (0., .06)):
        _step(s, end=(L + extension, 0., 0.))
        atol = 5.e-14 if extension else 2.e-15
        if s.prec.name == "float32":
            atol = 3.e-5 if extension else 2.e-7
        assert s.energy_buf.numpy()[0] == pytest.approx(expected, abs=atol)


@pytest.mark.parametrize("ileng", [0, 1])
def test_type4_curve_multiple_knots_and_extrapolation(patch, ileng) -> None:
    curve = (np.array([-.25, -.125, .125, .25]), np.array([-3., -1., 2., 1.]))
    s = patch(SpringProperty(1, mass=2., force_curve=curve, ileng=ileng, a_scale=2.))
    stride = 2.*(L if ileng else 1.)
    # From -.375 to .375 the extrapolated endpoint forces are -5 and 0.
    _step(s, end=(L - .375*stride, 0., 0.))
    initial = s.energy_buf.numpy()[0]
    _step(s, end=(L + .375*stride, 0., 0.))
    integral = .125*(-4. - 2. + 2.*.5 + 1.5 + .5)
    assert s.energy_buf.numpy()[0] - initial == pytest.approx(stride*integral)
    _step(s, end=(L - .375*stride, 0., 0.))
    assert s.energy_buf.numpy()[0] == pytest.approx(initial)


@pytest.mark.parametrize("mode", range(6), ids=["axial", "shear_y", "shear_z", "torsion", "ry", "rz"])
def test_type13_modes_and_shear_moment_arms(patch, mode) -> None:
    prop = replace(SPR13, ileng=1)
    s = patch(prop)
    np.testing.assert_allclose(s.mass.numpy(), prop.mass*L/2)
    np.testing.assert_allclose(s.rot_mass.numpy(), prop.inertia*L/2)
    q = .125*np.eye(6)[mode]
    # Mean rotation drives pure shear, opposite rotations isolate couples.
    mean = np.array([0., q[2], -q[1]])/(L*DT)
    spin = .5*q[3:]/DT
    fields = _step(s, end=(L+q[0], 0., 0.), dv=(q[0]/DT, 0., 0.),
                   w1=mean-spin, w2=mean+spin)
    resultants = (np.array(prop.k) + np.array(prop.c)/DT)*q/L
    _equilibrium(s, resultants[:3], resultants[3:])
    assert fields["moment_mag"] == pytest.approx(np.linalg.norm(resultants[3:]), abs=1.e-7)
    work = (.5*prop.k[mode] + prop.c[mode]/DT)*q[mode]**2/L
    assert s.energy_buf.numpy()[0] == pytest.approx(work, rel=2.e-6)
    length = L + q[0]
    k, c = [(max(values[3:]) + length**2*max(values[1:3]))/L for values in (prop.k, prop.c)]
    j = prop.inertia*L
    assert s.dt_min_buf.numpy()[0] == pytest.approx(CFL*j/(sqrt(c*c + j*k) + c), rel=2.e-6)


@pytest.mark.parametrize("k,c", [(1., 0.), (0., 1.), (1., .2)])
def test_type13_coupled_shear_stability(patch, k, c) -> None:
    """Near equal separate limits, transverse motion and mean spin add in one mode."""
    end = (1., 0., 0.)
    prop = SpringBeamProperty(1, mass=1., inertia=1., k=(0., k, 0., 0., 0., 0.),
                              c=(0., c, 0., 0., 0., 0.))
    s = patch(prop, end=end)
    _step(s, end=end, dt=0.)
    # Shear = y2 - y1 - L*(rz1 + rz2)/2. Each endpoint carries half the total.
    b = np.array([-1., -.5, 1., -.5])
    eigenvalue = np.linalg.eigvalsh(2 * np.outer(b, b))[-1]
    visc = eigenvalue * c
    critical = 4 / (sqrt(visc**2 + 4*eigenvalue*k) + visc)
    assert s.dt_min_buf.numpy()[0] == pytest.approx(CFL * critical, rel=2.e-6)


@pytest.mark.parametrize("prop", [
    SpringProperty(1, mass=2., k=1000., delta_max=.01, ileng=1),
    replace(SPR13, mass=2., ileng=1),
], ids=["type4", "type13"])
def test_offset_spring_has_no_preload(device, prop) -> None:
    # The two represented float32 endpoints are .125 apart. Reference mass
    # must use the input length, but an unmoved spring has zero extension.
    model = Model()
    model.add_nodes([[1.e6, 0., 0.], [1.e6 + .1, 0., 0.]])
    model.add_property(prop)
    model.add_part(Part(1, "offset", None, 1))
    model.add_elements("spring", 1, [[0, 1]])
    s = Solver(model, SolverConfig(device=device, precision="float32", allow_cpu_fallback=False))
    np.testing.assert_array_equal(s.mass.numpy(), model.nodes[1, 0] - model.nodes[0, 0])
    for dt in (0., DT):
        s.dt_min_buf.fill_(1.e20)
        s._launch_internal_forces(dt, CFL)
        assert s._check_status_or_raise(1, dt) == STATUS_OK
        fields = s._collect_cell_fields()
        assert fields["active"][0] == 1 and fields["elongation"][0] == 0.
        assert not s.f.numpy().any() and not s.energy_buf.numpy().any()


@pytest.mark.parametrize("ileng", [0, 1])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_type4_transverse_preload_stability(device, precision, ileng) -> None:
    curve = (np.array([0., 1.]), np.array([1.e6, 1.e6 + 1.]))
    model = Model()
    model.add_nodes([ZERO, (1., 0., 0.)])
    model.add_property(SpringProperty(1, mass=2., force_curve=curve, ileng=ileng))
    model.add_part(Part(1, "spring", None, 1))
    model.add_elements("spring", 1, [[0, 1]])
    model.add_bc([0], fix_x=True, fix_y=True, fix_z=True)
    model.add_bc([1], fix_x=True)
    model.add_inivel([1], vy=.1)
    model.output = OutputRequest(t_end=.05, dt_max=.01, dt_history=.001)
    result = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert result.cycles == 40  # No predictor penalty for the constrained axial motion.
    # A transverse mode of angular frequency 1000 has amplitude 1e-4.
    # KE is staggered and IE is evaluated at the full step, with O(dt) error.
    assert abs(result.x[1, 1]) < 2.e-4
    # For this staggered harmonic oscillator the bounds are 1/(1 ± omega*dt/2).
    assert all(.60 < r.energy_ratio < 2.76 for r in result.energy_history.records)


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("fixed,vy", [(True, .1), (True, 0.), (False, 0.)])
def test_type4_free_preload_resolves_near_pass_or_reports_collapse(device, precision, fixed, vy) -> None:
    curve = (np.array([0., 1.]), np.array([1.e6, 1.e6 + 1.]))
    model = Model()
    model.add_nodes([ZERO, (1., 0., 0.)])
    model.add_property(SpringProperty(1, mass=2., force_curve=curve))
    model.add_part(Part(1, "spring", None, 1))
    model.add_elements("spring", 1, [[0, 1]], elem_ids=[51])
    if fixed:
        model.add_bc([0], fix_x=True, fix_y=True, fix_z=True)
    model.add_inivel([1], vy=vy)
    model.output = OutputRequest(t_end=.003, dt_max=.01, max_cycles=150)
    solver = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False,
                                        energy_log_every=1))
    if vy == 0.:
        # Collinear motion reaches zero length. Two free endpoints approach
        # the common offset x=.5, where float32 can run out of resolution.
        with pytest.raises(RuntimeError, match="status=1, elem_id=51"):
            solver.run()
        return
    result = solver.run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    # Angular momentum per unit mass is 0.1. With speed ~sqrt(2e6) at
    # closest approach the radius is ~7.07e-5. IE = 1e6*dl + dl^2/2.
    records = result.energy_history.records
    minimum = min(r.internal_energy for r in records)
    assert 1. + (minimum - .5)/1.e6 == pytest.approx(.1/sqrt(2.e6), rel=.05)
    # Away from the brief turn the radial acceleration is nearly constant.
    # Reflect the collinear solution at t=sqrt(2/a) and allow for the turn.
    elapsed = .003 - sqrt(2./1.e6)
    expected = -sqrt(2.e6)*elapsed + .5*1.e6*elapsed**2
    assert result.x[1, 0] == pytest.approx(expected, abs=1.e-4)
    assert abs(result.x[1, 1]) < .001
    assert records[-1].internal_energy == pytest.approx(1.e6*(-expected - 1.), rel=.01)
    # Stored KE is staggered by dt/2, with O(dt) mismatch to full-step IE.
    # Center the unit tip mass velocity and normalize by released preload
    # energy because the initial transverse KE is only 0.005 J.
    v_end = result.v[1] + .5*records[-1].dt*solver.f.numpy()[1]
    balance = .5*(v_end @ v_end - vy**2) + records[-1].internal_energy
    assert abs(balance / minimum) < 1.e-5


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_type4_nearly_rigid_translation_is_not_collapse(device, precision) -> None:
    model = Model()
    model.add_nodes([ZERO, (1., 0., 0.)])
    model.add_property(SpringProperty(1, mass=2., k=1.))
    model.add_part(Part(1, "spring", None, 1))
    model.add_elements("spring", 1, [[0, 1]])
    dtype = np.dtype(precision).type
    model.add_inivel([0], vx=1.)
    model.add_inivel([1], vx=np.nextafter(dtype(1.), dtype(0.)))
    model.output = OutputRequest(t_end=.25, dt_max=.125, cfl=.5)
    result = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)).run()
    assert result.status_code == STATUS_OK and result.reached_t_end and result.cycles == 2
    np.testing.assert_array_equal(result.x[:, 0], [.25, 1.25])
    assert result.energy_history.records[-1].internal_energy == 0.


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_type4_unloaded_motion_keeps_requested_step(device, precision) -> None:
    model = Model()
    model.add_nodes([ZERO, (1., 0., 0.)])
    model.add_property(SpringProperty(1, mass=2., k=1.e4))
    model.add_part(Part(1, "spring", None, 1))
    model.add_elements("spring", 1, [[0, 1]])
    model.add_bc([0], fix_x=True, fix_y=True, fix_z=True)
    model.add_inivel([1], vy=.1)
    model.output = OutputRequest(t_end=.05, dt_max=.01)
    result = Solver(model, SolverConfig(device=device, precision=precision, allow_cpu_fallback=False)).run()
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert result.cycles == 5


@pytest.mark.parametrize("preload", [-1.e6, 1.e6])
def test_type4_acceleration_and_velocity_limit(patch, preload) -> None:
    curve = (np.array([0., 1.]), np.array([preload, preload]))
    s = patch(SpringProperty(1, mass=2., force_curve=curve))
    _step(s, dv=(-300., 400., 0.), dt=0.)
    h = float(s.dt_min_buf.numpy()[0])
    # Each endpoint has unit mass. The force has no axial tangent.
    assert 500.*h + abs(preload)*h**2 == pytest.approx(.5*CFL*L, rel=2.e-6)


def test_type4_unresolved_drift_fails_before_work(patch) -> None:
    s = patch(SpringProperty(1, mass=2., k=1.))
    with pytest.raises(RuntimeError, match="status=1, elem_id=51"):
        _step(s, end=(-1., .01, 0.), dv=(-3./DT, .01/DT, 0.))
    assert not s.f.numpy().any() and not s.energy_buf.numpy().any()


def test_type13_global_y_anisotropic_shear(patch) -> None:
    end = (0., L, 0.)
    s = patch(replace(SPR13, c=(0.,)*6), end=end)
    spin = (0., 0., 1.)
    _step(s, end=end, w1=spin, w2=spin)
    # r4buf3.F uses local y = global X, so this spin loads ky, not kz.
    _equilibrium(s, np.array([SPR13.k[1]*L*DT, 0., 0.]), np.zeros(3))


@pytest.mark.parametrize("prop", [
    SpringProperty(1, mass=20., c=10.),
    SpringBeamProperty(1, mass=20., inertia=1., c=(10., 0., 0., 0., 0., 0.)),
], ids=["type4", "type13"])
def test_dashpot_reversal_work(patch, prop) -> None:
    s = patch(prop)
    _step(s, end=(L + .01, 0., 0.), dv=(10., 0., 0.), dt=.001)
    assert s.energy_buf.numpy()[0] == pytest.approx(1., rel=3.e-6)
    _step(s, end=(L - .09, 0., 0.), dv=(-1., 0., 0.), dt=.1)
    assert s.energy_buf.numpy()[0] == pytest.approx(2., rel=3.e-6)


@pytest.mark.parametrize("tilt, axis", [(5.e-6, 0), (2.e-5, 2), (.0012, 2)])
def test_type13_nearly_parallel_fallback(patch, tilt, axis) -> None:
    s = patch(SPR13, end=(0., 1., tilt))
    director = s.block_states[0][1].e_y.numpy()[0]
    assert np.argmax(np.abs(director)) == axis


@pytest.mark.parametrize("prop", [TRUSS, BEAM, SpringProperty(1, mass=1., k=1.), SPR13],
                         ids=["truss", "beam", "type4", "type13"])
def test_short_member_initialization_in_mm_and_m(patch, prop) -> None:
    for length in (1.e-10, 1.e-13):
        s = patch(prop, end=(length, 0., 0.))
        assert s.block_states[0][1].len0.numpy()[0] == pytest.approx(length, abs=0.)


@pytest.mark.parametrize("stiffness", [0., 1.])
@pytest.mark.parametrize("ileng", [0, 1])
def test_spring_dt_mass_unit_invariance(patch, stiffness, ileng) -> None:
    lam = L if ileng else 1.
    for scale in (1.e-17, 1.e-14, 1., 1.e22):
        s = patch(SpringProperty(1, mass=scale, k=stiffness*scale, c=scale, ileng=ileng))
        _step(s, dt=0.)
        expected = CFL*lam/(sqrt(1/lam**2 + stiffness) + 1/lam)
        assert s.dt_min_buf.numpy()[0] == pytest.approx(expected, rel=2.e-6)
