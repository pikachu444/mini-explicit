# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant starter/source/materials/mat/mat025/read_mat25_tsaiwu.F90
# OpenCourant engine/source/materials/mat/mat025/mat25_tsaiwu_c.F90
# OpenCourant engine/source/materials/mat/mat025/sigeps25c.F and m25crak.F
# OpenCourant engine/source/materials/mat_share/mulawc.F90

"""LAW25 laminate stiffness, yield, progressive damage and element deletion."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from miniexp import (
    STATUS_MATERIAL_NONCONVERGENCE, Model, OutputRequest, Part, ShellProperty, Solver,
    SolverConfig,
)
from miniexp.model import CompositeFailure, CompositeShellMaterial, ShellPly
from test_m65_advanced_shells import _evaluate

PRECISIONS = pytest.mark.parametrize("prec", ["float32", "float64"])
SQUARE = np.array([[-.5, -.5, 0.], [.5, -.5, 0.], [.5, .5, 0.], [-.5, .5, 0.]])
DT = 1e-5
THICKNESS = .008


def _material(**changes) -> CompositeShellMaterial:
    base = CompositeShellMaterial(
        1, "lamina", 1600., E11=120e9, E22=10e9, nu12=.28,
        G12=5e9, G23=3.5e9, G31=6e9, sig_1yt=1200e6, sig_1yc=900e6,
        sig_2yt=200e6, sig_2yc=250e6, sig_12yt=100e6, sig_12yc=100e6,
        wp_ref=1e6,
    )
    return replace(base, **changes)


def _plate(device: str, prec: str, mat: CompositeShellMaterial, angles=(0.,),
           *, fractions=None, count=1, point_mass=0., tri=0,
           failure: CompositeFailure | None = None, **kwargs) -> Solver:
    # Separate coincident patches let one launch probe independent strain paths.
    model = Model("LAW25")
    npe = 3 if tri else 4
    model.add_nodes(np.tile(SQUARE[:npe], (count, 1)))
    model.add_material(mat)
    if failure is not None:
        model.add_failure(failure)
    if fractions is None:
        fractions = np.full(len(angles), 1 / len(angles))
    plies = tuple(ShellPly(angle, THICKNESS * frac)
                  for angle, frac in zip(angles, fractions, strict=True))
    model.add_property(ShellProperty(
        1, thickness=THICKNESS, oriented=True, plies=plies, n_ipts=2*len(plies),
        hm=0., hf=0., hr=0., ish3n=tri or 2, **kwargs,
    ))
    model.add_part(Part(1, "plate", 1, 1))
    conn = np.arange(npe * count, dtype=np.int32).reshape(-1, npe)
    model.add_elements("tri3" if tri else "shell4", 1, conn)
    if point_mass:
        model.add_point_mass([0], point_mass)
    model.output = OutputRequest(t_end=DT)
    return Solver(model, SolverConfig(device=device, precision=prec))


@pytest.mark.host
@pytest.mark.parametrize("family", ["shell4", "tri3"])
def test_direct_handler_requires_canonical_failure_and_section(family: str) -> None:
    from miniexp.elements import get_element_handler
    from miniexp.model import ElementBlock
    from miniexp.precision import get_precision

    failure = CompositeFailure(1, 1, wp_max=4.)
    mat = _material(failure=failure)
    prop = ShellProperty(1, thickness=THICKNESS, n_ipts=1, ish3n=1,
                         plies=(ShellPly(0., THICKNESS, material_id=1),))
    handler = get_element_handler(family)
    ids = np.ones(1, dtype=np.int32)
    block = ElementBlock(
        elem_type=family, formulation=1, law_type=mat.law_type, failure_type=failure.fail_type,
        conn=np.arange(handler.nodes_per_elem, dtype=np.int32)[None, :],
        mat_ids=ids, prop_ids=ids, part_ids=ids, elem_ids=ids.astype(np.int64),
        materials={1: mat}, properties={1: prop},
    )

    def pack(**changes):
        return handler.init_block(replace(block, **changes), SQUARE, "cpu", get_precision("float64"))

    with pytest.raises(ValueError, match="block.failures"):
        pack()
    with pytest.raises(ValueError, match="block.failures"):
        pack(failure_type=None)
    for other in (replace(failure), replace(failure, wp_max=8.)):
        with pytest.raises(ValueError, match="must match"):
            pack(failures={1: other})
    block.failures = {1: failure}
    with pytest.raises(ValueError, match="layered shell"):
        pack(properties={1: replace(prop, plies=())})
    other_prop = replace(prop, prop_id=2, plies=(ShellPly(0., THICKNESS, material_id=2),))
    with pytest.raises(ValueError, match="ply material_id"):
        pack(properties={2: other_prop}, prop_ids=ids * 2)
    # An unused section need not match this material.
    state = pack(properties={1: prop, 2: other_prop})
    values = np.zeros(state.state.shape)
    values[0, 0] = 1.
    state.state.assign(values)
    assert handler.extract_cell_fields(state)["damage"][0] == pytest.approx(.25)


def _qbar(mat: CompositeShellMaterial, angle: float) -> np.ndarray:
    """Reduced stiffness from the engineering compliance and work conjugacy."""
    s11, s22, s12 = 1 / mat.E11, 1 / mat.E22, -mat.nu12 / mat.E11
    q = np.linalg.inv([[s11, s12, 0], [s12, s22, 0], [0, 0, 1 / mat.G12]])
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    t = np.array([[c*c, s*s, c*s], [s*s, c*c, -c*s], [-2*s*c, 2*s*c, c*c-s*s]])
    return t.T @ q @ t


def _affine(strains: np.ndarray) -> np.ndarray:
    """Nodal increments for independent [exx, eyy, engineering gxy] patches."""
    inc = np.zeros((len(strains), 4, 3))
    x, y = SQUARE[:, 0], SQUARE[:, 1]
    ex, ey, g = strains.T[:, :, None]
    inc[:, :, 0] = ex*x + .5*g*y
    inc[:, :, 1] = ey*y + .5*g*x
    return inc.reshape(-1, 3)


@PRECISIONS
@pytest.mark.parametrize("angles, fractions", [
    ((0, 90, 90, 0), (.25,)*4),
    ((0, 45, -45, 90, 90, -45, 45, 0), (.125,)*8),
    ((0, 90), (.5, .5)),
    ((30, -20, 75), (.2, .35, .45)),
])
def test_clt_from_nodal_forces_and_moments(device, prec, angles, fractions):
    """Recover all 36 entries of [A B; B D] by independent virtual work."""
    mat = _material()
    sol = _plate(device, prec, mat, angles, fractions=fractions, count=6)
    z = THICKNESS * (np.r_[0., np.cumsum(fractions)] - .5)
    qbars = np.array([_qbar(mat, a) for a in angles])
    a, b, d = [np.einsum("i,ijk->jk", np.diff(z**k) / k, qbars) for k in (1, 2, 3)]
    if angles == (0, 90):
        assert b[0, 0] < 0 < b[1, 1]
    # All patches have unit area at the midpoint. Curvatures produce the
    # same maximum fiber strain as the three membrane extension probes.
    amplitudes = 1e-5 * np.r_[np.ones(3), np.full(3, 2 / THICKNESS)]
    trials = np.diag(amplitudes)
    x = np.tile(SQUARE, (6, 1))
    v = _affine(trials[:, :3]) / DT
    w = np.cross([0., 0., 1.], _affine(trials[:, 3:])) / DT
    f, m = _evaluate(sol, x, v, w, DT)
    # The force scatter uses the current (end-of-increment) configuration.
    xe = sol.x.numpy().astype(float).reshape(6, 4, 3)
    area = np.cross(xe[:, 1] - xe[:, 0], xe[:, 3] - xe[:, 0])[:, 2]
    work = np.concatenate([f[:, :2], m[:, 1:2], -m[:, :1]], axis=1).reshape(6, 4, 4)
    resultants = -np.einsum("eij,eik->ejk", work, xe) / area[:, None, None]
    measured = resultants[:, [0, 1, 0, 2, 3, 2], [0, 1, 1, 0, 1, 1]].T / amplitudes
    # Use a thickness-dependent scale for zero entries (especially symmetric B).
    tol = 5e-6 if prec == "float32" else 2e-12
    for name, block, exact, power in (
        ("A", measured[:3, :3], a, 1), ("D", measured[3:, 3:], d, 3),
        ("B", measured[:3, 3:], b, 2), ("B.T", measured[3:, :3], b.T, 2),
    ):
        np.testing.assert_allclose(block, exact, rtol=tol, err_msg=name,
                                   atol=tol * mat.E11 * THICKNESS**power / 2**power)
    assert np.isfinite(sol.dt_min_buf.numpy()[0]) and sol.dt_min_buf.numpy()[0] > 0.


@PRECISIONS
@pytest.mark.parametrize("tri", [0, 1, 2], ids=["BT", "Ish3n1", "Ish3n2"])
def test_rotated_transverse_shear(device, prec, tri):
    mat = _material()
    # Reference at 45 degrees (with an out-of-plane component), +15 and -30.
    sol = _plate(device, prec, mat, (-30.,), reference=(1., 1., 2.), phi_ref=15., tri=tri)
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    r = np.array([[c, -s], [s, c]])
    gamma = np.array([.002, -.003])
    q = (5 / 6) * THICKNESS * r @ np.diag([mat.G31, mat.G23]) @ r.T @ gamma
    x, area = (SQUARE[:3], .5) if tri else (SQUARE, 1.)
    w = np.tile([-gamma[1], gamma[0], 0.], (len(x), 1)) / DT
    f, _ = _evaluate(sol, x, 0*x, w, DT)
    np.testing.assert_allclose(-x[:, :2].T @ f[:, 2] / area, q, rtol=3e-6)
    assert sol.energy_buf.numpy()[0] == pytest.approx(.5 * area * q @ gamma, rel=3e-6)


def _increment(sol: Solver, strain: np.ndarray) -> None:
    v = _affine(np.atleast_2d(strain)) / DT
    _evaluate(sol, np.tile(SQUARE, (len(v) // 4, 1)), v, 0*v, DT)


@PRECISIONS
def test_membrane_viscosity_work_and_time_step(device, prec):
    """Dm contributes membrane forces and work independently of ply stress."""
    mat = _material()
    dm = .05
    dry = _plate(device, prec, mat)
    damped = _plate(device, prec, mat, dm=dm)
    # The common extension keeps the frame aligned even with shear.
    rate = np.array([10., 10., 6.])
    ssp = np.sqrt(_qbar(mat, 0.)[0, 0] / mat.rho)
    prev = np.zeros(3)
    work = 0.
    for factor in (1., .5):
        inc = factor * DT * rate
        for sol in (dry, damped):
            _increment(sol, inc)
        x = damped.x.numpy().astype(float)
        area = np.cross(x[1] - x[0], x[3] - x[0])[2]
        visc = 1.414 * dm * mat.rho * ssp * np.sqrt(area) * factor * np.array([15., 15., 2.])
        block = damped.block_states[0][1]
        np.testing.assert_allclose(block.viscous.numpy()[0], visc, rtol=3e-6)
        np.testing.assert_array_equal(block.stress.numpy(), dry.block_states[0][1].stress.numpy())
        delta_f = damped.f.numpy().astype(float) - dry.f.numpy()
        n = -delta_f.T @ x / (THICKNESS * area)
        np.testing.assert_allclose(n[[0, 1, 0], [0, 1, 1]], visc, rtol=1e-5)
        work += .5 * area * THICKNESS * (prev + visc) @ inc
        prev = visc
        extra = damped.energy_buf.numpy()[0] - dry.energy_buf.numpy()[0]
        assert extra == pytest.approx(work, rel=4e-6)
        ratio = damped.dt_min_buf.numpy()[0] / dry.dt_min_buf.numpy()[0]
        assert ratio == pytest.approx(np.sqrt(1 + dm*dm) - dm, rel=1e-6)


@PRECISIONS
def test_tsai_wu_yield_onset(device, prec):
    mat = _material(alpha=.7)
    # A mixed loading ray exercises the sign and magnitude of 2 F12.
    x, y, tau = .6 * mat.sig_1yt, -.4 * mat.sig_2yc, .5 * mat.sig_12yt
    u = x / np.sqrt(mat.sig_1yt * mat.sig_1yc)
    v = y / np.sqrt(mat.sig_2yt * mat.sig_2yc)
    quad = u*u + v*v - mat.alpha*u*v + tau*tau / (mat.sig_12yt * mat.sig_12yc)
    linear = x*(1/mat.sig_1yt - 1/mat.sig_1yc) + y*(1/mat.sig_2yt - 1/mat.sig_2yc)
    factor = 2 / (linear + np.sqrt(linear**2 + 4*quad))
    # Bracket the onset by 0.2% on each side. In uniaxial stress, the
    # two roots of the Tsai-Wu polynomial are +Xt and -Xc, or +Yt and -Yc.
    targets = np.array([
        [mat.sig_1yt, 0, 0], [-mat.sig_1yc, 0, 0],
        [0, mat.sig_2yt, 0], [0, -mat.sig_2yc, 0],
        [0, 0, np.sqrt(mat.sig_12yt * mat.sig_12yc)],
        [factor*x, factor*y, factor*tau],
    ])
    sol = _plate(device, prec, mat, count=len(targets))
    state = sol.block_states[0][1]
    strain = np.linalg.solve(_qbar(mat, 0.), targets.T).T
    _increment(sol, .998 * strain)
    sigma = state.stress.numpy()[::2, [0, 1, 0], [0, 1, 1]]
    np.testing.assert_allclose(sigma, .998 * targets, rtol=3e-6, atol=300.)
    assert not state.state.numpy()[:, 0].any()
    _increment(sol, .004 * strain)
    assert np.all(state.state.numpy()[:, 0] > 0)
    assert not state.stress.numpy()[:, 2, 2].any()


@PRECISIONS
def test_damage_uses_packed_work_limit(device: str, prec: str) -> None:
    failure = CompositeFailure(1, 1, wp_max=1e5)
    mat = _material(sig_1yc=1200e6, sig_2yc=200e6, failure=failure)
    sol = _plate(device, prec, mat)
    shear = np.array([0., 0., mat.sig_12yt / mat.G12])
    _increment(sol, .99 * shear)
    _increment(sol, .02 * shear)
    handler, state = sol.block_states[0]
    before = handler.extract_cell_fields(state)["damage"].copy()
    np.testing.assert_allclose(before, .396, rtol=1e-5)
    failure.wp_max *= 2
    np.testing.assert_array_equal(handler.extract_cell_fields(state)["damage"], before)


@PRECISIONS
def test_work_hardening_and_saturation(device, prec):
    # Under pure shear with symmetric normal strengths, the shell tangent
    # projection removes the first plastic shear increment exactly.
    for cap, hardens in ((1., False), (2., True)):
        mat = _material(sig_1yc=1200e6, sig_2yc=200e6, b=2., n=1., fmax=cap)
        sol = _plate(device, prec, mat)
        state = sol.block_states[0][1]
        shear = np.array([0., 0., mat.sig_12yt / mat.G12])
        _increment(sol, .99 * shear)
        _increment(sol, .02 * shear)
        wp0 = .99 * mat.sig_12yt * .02 * shear[2]
        np.testing.assert_allclose(state.state.numpy()[:, 0], wp0, rtol=1e-5)
        assert 1.01**2 < 1 + mat.b * wp0 / mat.wp_ref
        _increment(sol, .02 * shear)
        tau = (1.01 if hardens else .99) * mat.sig_12yt
        np.testing.assert_allclose(state.stress.numpy()[:, 0, 1], tau, rtol=3e-6)


@PRECISIONS
@pytest.mark.parametrize("mpa", [1e6, 1., .001], ids=["Pa", "MPa", "GPa"])
def test_active_hardening_is_unit_invariant(device, prec, mpa):
    """Change the mass unit while keeping length, time and strain fixed."""
    mat = _material(
        rho=1600. * mpa / 1e6, E11=120000*mpa, E22=10000*mpa,
        G12=5000*mpa, G23=3500*mpa, G31=6000*mpa,
        sig_1yt=1200*mpa, sig_1yc=1200*mpa, sig_2yt=200*mpa, sig_2yc=200*mpa,
        sig_12yt=100*mpa, sig_12yc=100*mpa, b=2., n=1., fmax=4., wp_ref=2*mpa,
    )
    sol = _plate(device, prec, mat)
    block = sol.block_states[0][1]
    for gamma in (.0198, .0004):
        _increment(sol, np.array([0., 0., gamma]))
    np.testing.assert_allclose(block.state.numpy()[:, 0] / mpa, .0396, rtol=1e-5)
    # At 99 MPa the hardening and elastic terms in the tangent are equal.
    # The 20 MPa trial increment splits equally, adding .002*104 MPa to Wp.
    _increment(sol, np.array([0., 0., .004]))
    np.testing.assert_allclose(block.stress.numpy()[:, 0, 1] / mpa, 109., rtol=3e-6)
    np.testing.assert_allclose(block.state.numpy()[:, 0] / mpa, .2476, rtol=1e-5)


@PRECISIONS
def test_tensile_softening_is_irreversible(device, prec):
    mat = _material(nu12=0., eps_t1=.001, eps_m1=.005)
    sol = _plate(device, prec, mat)
    block = sol.block_states[0][1]
    _increment(sol, np.array([.002, 0., 0.]))
    d = (.002 - mat.eps_t1) * mat.eps_m1 / (.002 * (mat.eps_m1 - mat.eps_t1))
    np.testing.assert_allclose(block.state.numpy()[:, 3], d, rtol=3e-6)
    fields = sol.block_states[0][0].extract_cell_fields(block)
    np.testing.assert_allclose(fields["damage"], d, rtol=3e-6)
    before = block.stress.numpy()[:, 0, 0].copy()
    # M25CRAK initiates damage after stress recovery. Only subsequent
    # increments advance the crack opening, hence eps_t1 + .003 here.
    _increment(sol, np.array([.003, 0., 0.]))
    damaged = block.state.numpy()[:, 3].copy()
    expected = .003 * mat.eps_m1 / (.004 * (mat.eps_m1 - mat.eps_t1))
    np.testing.assert_allclose(damaged, expected, rtol=3e-6)
    assert np.all(block.stress.numpy()[:, 0, 0] < before)
    _increment(sol, np.array([-.0005, 0., 0.]))
    np.testing.assert_array_equal(block.state.numpy()[:, 3], damaged)
    assert not block.state.numpy()[:, 4].any()


@pytest.mark.host
def test_ioff6_requires_a_reachable_failure_criterion():
    with pytest.raises(ValueError, match="Ioff=6"):
        _material(failure=CompositeFailure(1, 1))


@pytest.mark.parametrize("direction", [1, 2])
@pytest.mark.parametrize("embedded", [True, False], ids=["embedded", "registered"])
def test_rupture_must_remain_above_onset_at_device_precision(device, direction, embedded):
    onset, rupture = .0078125, .0078125001
    failure = CompositeFailure(1, 1, **{f"eps_f{direction}": rupture})
    mat = _material(nu12=0., failure=failure if embedded else None,
                    **{f"eps_t{direction}": onset, f"eps_m{direction}": .02})
    registered = None if embedded else failure
    sol = _plate(device, "float64", mat, failure=registered)
    # A unit rate and binary-exact dt put the stored strain exactly at onset.
    _evaluate(sol, SQUARE, SQUARE * np.eye(3)[direction-1], 0*SQUARE, onset)
    block = sol.block_states[0][1]
    np.testing.assert_array_equal(block.state.numpy()[:, direction], onset)
    assert block.active.numpy()[0] == 1 and not block.fail_state.numpy().any()
    assert not block.state.numpy()[:, 3:6].any()
    with pytest.raises(ValueError, match=rf"LAW25.*eps_f{direction}.*float32"):
        _plate(device, "float32", mat, failure=registered)


@pytest.mark.parametrize("direction", [1, 2])
def test_softening_end_must_remain_above_onset_at_device_precision(device, direction):
    mat = _material(**{f"eps_t{direction}": .0078125, f"eps_m{direction}": .0078125001})
    with pytest.raises(ValueError, match="LAW25.*softening.*float32"):
        _plate(device, "float32", mat)


@PRECISIONS
@pytest.mark.parametrize("dmax, rupture, latch", [(.999, .003, 1), (.7, .005, 0), (.7, 0., 0)])
def test_directional_damage_and_rupture(device, prec, dmax, rupture, latch):
    """Ioff=6 counts a capped direction but only full rupture latches decay."""
    mat = _material(nu12=0., eps_t1=.001, eps_m1=.006, dmax=dmax,
                    failure=CompositeFailure(1, 1, eps_f1=rupture))
    sol = _plate(device, prec, mat, (0., 90.))
    block = sol.block_states[0][1]
    for axis in np.eye(3)[:2]:
        _increment(sol, .0015 * axis)
        assert block.active.numpy()[0] == 1
        # eps_t + crack opening = .0035. This reaches either the total
        # strain threshold or the directional cap, depending on the card.
        _increment(sol, .0025 * axis)
        if axis[0]:
            assert block.active.numpy()[0] == 1
            np.testing.assert_array_equal(block.fail_state.numpy()[:, 0], [latch, latch, 0, 0])
            assert (block.state.numpy()[0, 5] >= 1) == (not latch)
    assert not block.active.numpy().any() and not block.stress.numpy().any()
    fields = sol.block_states[0][0].extract_cell_fields(block)
    np.testing.assert_allclose(fields["damage"], 1. if latch else dmax, rtol=3e-6)


@PRECISIONS
def test_ply_decay_and_all_ply_deletion(device, prec):
    # X yields at 1% strain, Y at 2%. Their first plastic increments
    # independently exceed the common work limit on different cycles.
    mat = _material(nu12=0., sig_1yc=1200e6, sig_2yc=200e6,
                    failure=CompositeFailure(1, 1, wp_max=1e3))
    sol = _plate(device, prec, mat, (0., 90.), point_mass=2.**-62, dm=.05)
    block = sol.block_states[0][1]
    ex = np.array([1., 0., 0.])
    _increment(sol, .0095 * ex)
    _increment(sol, .001 * ex)
    np.testing.assert_array_equal(block.fail_state.numpy()[:, 0], [1., 1., 0., 0.])
    old = block.stress.numpy().copy()
    frozen = block.state.numpy()[:2].copy()
    assert old[0, 0, 0] > 0. and block.active.numpy()[0] == 1
    _increment(sol, .001 * ex)
    np.testing.assert_allclose(block.stress.numpy()[:2], .8 * old[:2], rtol=2e-6)
    np.testing.assert_array_equal(block.state.numpy()[:2], frozen)
    assert block.stress.numpy()[-1, 0, 0] > old[-1, 0, 0]
    assert np.all(sol.node_elem_count.numpy() == 1) and block.viscous.numpy().any()
    block.hg_state.fill_(1.)
    v = _affine(np.array([.01 * ex])) / DT
    sol.v.assign(v.astype(sol.prec.np_float))
    sol.x.assign((SQUARE + .5 * DT * v).astype(sol.prec.np_float))
    sol.f.zero_()
    sol.moment.zero_()
    sol._launch_internal_forces(dt_old=DT, cfl=.6)
    assert sol.status_buf.numpy()[2] == 1 and not block.active.numpy().any()
    assert not block.stress.numpy().any() and not block.hg_state.numpy().any()
    assert not block.viscous.numpy().any()
    assert not sol.f.numpy().any() and not sol.moment.numpy().any()
    assert sol._check_status_or_raise(4, 4*DT) == 0
    assert sol.status_buf.numpy()[2] == 0
    assert not sol.rot_mass.numpy().any() and not sol.node_elem_count.numpy().any()
    np.testing.assert_array_equal(sol.mass.numpy(), [2.**-62, 0., 0., 0.])


@PRECISIONS
def test_late_ply_rejection_rolls_back_decay_and_viscous_work(device, prec):
    mat = _material(nu12=0., sig_1yc=1200e6, sig_2yc=200e6,
                    failure=CompositeFailure(1, 1, wp_max=1e3))
    sol = _plate(device, prec, mat, (0.,) + (90.,)*8, dm=.05)
    block = sol.block_states[0][1]
    ex = np.array([1., 0., 0.])
    _increment(sol, .0095 * ex)
    _increment(sol, .001 * ex)
    assert np.sum(block.fail_state.numpy()) == 2
    # The last of 18 IPs fails after the first ply has provisionally decayed.
    stress = block.stress.numpy().copy()
    stress[-1, 0, 0] = np.nan
    block.stress.assign(stress)
    fields = (block.stress, block.state, block.fail_state, block.viscous, block.active,
              block.hg_state, sol.energy_buf, sol.mass)
    original = [field.numpy().tobytes() for field in fields]
    sol.f.zero_()
    sol.moment.zero_()
    sol._launch_internal_forces(dt_old=DT, cfl=.6)
    status = sol.status_buf.numpy()
    assert status[0] == STATUS_MATERIAL_NONCONVERGENCE
    assert status[2] == 0 and status[3] == block.elem_ids.numpy()[0]
    assert not sol.f.numpy().any() and not sol.moment.numpy().any()
    for field, saved in zip(fields, original, strict=True):
        assert field.numpy().tobytes() == saved
