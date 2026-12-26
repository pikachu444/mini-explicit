# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant starter/source/materials/mat/mat032/hm_read_mat32.F
# OpenCourant starter/source/materials/mat/mat043/hm_read_mat43.F
# OpenCourant engine/source/materials/mat/mat043/sigeps43c.F

"""Single-element Hill coupons with independent stress and plastic-flow checks."""

import functools

import numpy as np
import pytest
import warp as wp

from miniexp import STATUS_MATERIAL_NONCONVERGENCE, Solver, SolverConfig
from miniexp.materials import get_material_spec
from miniexp.model import (
    HillMaterial, HillTabMaterial, Model, OutputRequest, Part, ShellProperty,
    estimate_material_table_bytes,
)
from miniexp.precision import get_precision
from miniexp.resources import estimate_model_memory
from test_m65_advanced_shells import _evaluate

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

PRECISIONS = pytest.mark.parametrize("prec", ["float64", "float32"])
LAWS = pytest.mark.parametrize("law", [32, 43])
E, NU, Y = 70e9, 0.28, 180e6
R = (0.65, 1.38, 2.1)


def _coupon(law: int, *, iyield: int = 1, r=R, curves=None, capped=True):
    params = dict(mat_id=1, name="sheet", rho=2700., E=E, nu=NU, iyield=iyield,
                  r00=r[0], r45=r[1], r90=r[2])
    if law == 32:
        return HillMaterial(**params, A=Y / 0.01**0.25, eps0=0.01, n=0.25,
                            sigma_max=Y if capped else 0.)
    if curves is None:
        curves = [(0., np.array([0., 1.]), np.array([Y, Y]))]
    return HillTabMaterial(**params, curves=curves)


def _rotation(degrees: float) -> np.ndarray:
    c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def _plate(mat, device: str, prec: str, *, tri=0, spin=0., angle=0., vector=0.):
    x = np.array([[0., 0., 0.], [0.1, 0., 0.], [0.1, 0.08, 0.], [0., 0.08, 0.]])
    x = x[:3 if tri else 4] @ _rotation(spin).T
    m = Model("coupon")
    m.add_nodes(x)
    m.add_material(mat)
    # Inclination exercises projection onto the initial midsurface.
    ref = _rotation(vector) @ [2., 0., 1.]
    m.add_property(ShellProperty(1, thickness=0.001, n_ipts=3, ish3n=tri or 2,
                                 reference=tuple(ref), phi_ref=angle, oriented=True))
    m.add_part(Part(1, "coupon", 1, 1))
    m.add_elements("tri3" if tri else "shell4", 1, [list(range(len(x)))])
    m.output = OutputRequest(t_end=2e-5)
    sol = Solver(m, SolverConfig(device=device, precision=prec))
    return sol, x, sol.block_states[0][1]


def _free_lateral_edges(sol, x, b, axial: float) -> tuple[np.ndarray, np.ndarray]:
    """Solve for width and shear strains at zero transverse and shear traction.

    Plastic incompressibility recovers the thickness strain independently of
    the implementation's equivalent strain and yield-surface derivatives.
    """
    def trial(lateral):
        b.state.zero_()
        b.stress.zero_()
        b.hg_state.zero_()
        yy, xy = lateral
        strain = np.array([[axial, xy, 0.], [xy, yy, 0.], [0., 0., 0.]])
        _evaluate(sol, x, x @ strain / 1e-5, 0*x, 1e-5)
        return b.stress.numpy()[0].astype(float)

    lateral = np.array([-NU * axial, 0.])
    for _ in range(8):
        stress = trial(lateral)
        residual = stress[1, [1, 0]]
        if np.linalg.norm(residual) < 1e-5 * Y:
            break
        h = 1e-6
        tangent = np.column_stack([(trial(lateral+d)[1, [1, 0]] - residual) / h
                                   for d in h * np.eye(2)])
        lateral -= np.linalg.solve(tangent, residual)
    else:
        pytest.fail("transverse tractions did not relax in the coupon test")
    sx, sy = stress[0, 0], stress[1, 1]
    plastic = [axial, lateral[0]] - np.array([sx-NU*sy, sy-NU*sx])/E
    return stress, plastic


@pytest.mark.slow
@PRECISIONS
@LAWS
@pytest.mark.parametrize("iyield", [0, 1])
@pytest.mark.parametrize("angle", [0, 45, 90])
def test_uniaxial_yield_and_lankford(device, prec, law, iyield, angle):
    r0, r45, r90 = R
    rmean = (r0 + 2*r45 + r90)/4
    h = r0/(1+r0) if iyield else rmean/(1+rmean)
    # Closed-form directional strengths from the Hill ellipse.
    factors = (1+1/r0, (1+r45)*(1/r0+1/r90)/2, 1+1/r90)
    expected = Y / np.sqrt(h * factors[angle//45])
    sol, x, b = _plate(_coupon(law, iyield=iyield), device, prec, angle=angle)
    stress, plastic = _free_lateral_edges(sol, x, b, expected/E + 0.002)
    ratio = plastic[1] / -plastic.sum()
    assert np.all(b.state.numpy()[:, 0] > 0)
    assert stress[2, 2] == 0.
    assert stress[0, 0] == pytest.approx(expected, rel=5e-4)
    assert ratio == pytest.approx(R[angle//45], rel=2e-3)


@PRECISIONS
@LAWS
def test_mises_limit_mixed_loading(device, prec, law):
    mat = _coupon(law, r=(1., 1., 1.), capped=False)
    sol, x, b = _plate(mat, device, prec, angle=24.)
    for shear in (130., -600.):
        v = x @ np.array([[400., shear, 0.], [shear, -150., 0.], [0., 0., 0.]])
        _evaluate(sol, x, v, 0*x, 1e-5)
        sig = b.stress.numpy()[0].astype(float)
        ep = b.state.numpy()[0, 0]
        assert ep > 0
        dev = sig - np.eye(3)*np.trace(sig)/3
        mises = np.sqrt(1.5*np.sum(dev*dev))
        flow = Y*(1+ep/0.01)**0.25 if law == 32 else Y
        assert mises == pytest.approx(flow, rel=1e-4)


@PRECISIONS
@LAWS
@pytest.mark.parametrize("tri", [0, 1, 2], ids=["BT", "Ish3n1", "Ish3n2"])
def test_rotate_element_or_material(device, prec, law, tri):
    def run(spin, vector, angle):
        sol, x, b = _plate(_coupon(law), device, prec, tri=tri, spin=spin,
                           vector=vector, angle=angle)
        rot = _rotation(spin)
        grad = np.array([[500., 80., 0.], [80., -75., 0.], [0., 0., 0.]])
        v = x @ rot @ grad @ rot.T
        w = np.tile([14., 23., 0.], (len(x), 1)) @ rot.T
        f, m = _evaluate(sol, x, v, w, 1e-5)
        assert 0 < sol.dt_min_buf.numpy()[0] < 1.
        assert np.all(b.state.numpy()[:, 0] > 0.)
        assert np.linalg.norm(b.stress.numpy()[0, :2, 2]) > 0.
        if not tri:
            # Even on the Hill surface the transverse pair remains elastic.
            shear = np.array([23., -14.])*np.sqrt(5/6) * 1e-5 * E/(2*(1+NU))
            np.testing.assert_allclose(b.stress.numpy()[0, :2, 2], shear, rtol=1e-5)
        return f @ rot, m @ rot, b.stress.numpy(), b.state.numpy()[:, 0]

    base = run(0., 29., 0.)
    for other in (run(-29., 0., 0.), run(0., 12., 17.)):
        for actual, expected in zip(other, base):
            tol = 1e-9 if prec == "float64" else 1e-4
            assert np.linalg.norm(actual - expected) < tol * np.linalg.norm(expected)


@PRECISIONS
def test_table_rate_interpolation_softening_and_rollback(device, prec):
    # The linear rate blend at 100/s is 1/4 of the interval from 50 to 250/s.
    knots = np.array([0., 0.002, 0.006, 0.01])
    values = 1e6*np.array([175., 210., 185., 200.])
    curves = [(50., knots, values), (250., knots, values + 60e6)]
    sol, x, b = _plate(_coupon(43, curves=curves), device, prec)
    previous_ep = previous_flow = 0.
    for ep in (0.001, 0.002, 0.004, 0.006, 0.009):
        flow = np.interp(ep, knots, values) + 15e6
        elastic = (flow - previous_flow)/E
        dep = ep - previous_ep
        axial = dep + elastic
        transverse = -NU*elastic - R[0]/(1+R[0])*dep
        dt = axial/100.
        _evaluate(sol, x, x*[axial/dt, transverse/dt, 0.], 0*x, dt)
        sig = b.stress.numpy()
        np.testing.assert_allclose(sig[:, 0, 0], flow, rtol=2e-4)
        np.testing.assert_allclose(sig[:, 1, 1], 0., atol=flow*2e-4)
        np.testing.assert_allclose(b.state.numpy()[:, 0], ep, rtol=2e-4)
        previous_ep, previous_flow = ep, flow

    # Reject only the last fiber after both earlier fibers have plastified.
    state = b.state.numpy().copy()
    state[-1, 0] = np.nan
    b.state.assign(state)
    history = (b.stress, b.state, b.active, b.hg_state, sol.energy_buf, b.orientation)
    old = [a.numpy().tobytes() for a in history]
    sol.f.zero_()
    sol.moment.zero_()
    sol._launch_internal_forces(dt_old=dt, cfl=0.6)
    status = sol.status_buf.numpy()
    assert status[0] == STATUS_MATERIAL_NONCONVERGENCE
    assert status[2] == 0 and status[3] == b.elem_ids.numpy()[0]
    assert not sol.f.numpy().any() and not sol.moment.numpy().any()
    assert [a.numpy().tobytes() for a in history] == old


@PRECISIONS
def test_principal_rate_in_rotated_shear(device, prec):
    # Starter duplicates the first curve down to zero. Engine extrapolates
    # above the final rate, using the maximum absolute principal rate.
    knots = np.array([0., 0.1])
    curves = [(50., knots, np.full(2, Y)), (250., knots, np.full(2, Y+60e6))]
    mat = _coupon(43, r=(1., 1., 1.), curves=curves)
    for rate, expected in ((25., Y), (100., Y+15e6), (300., Y+75e6)):
        sol, x, b = _plate(mat, device, prec, angle=22.)
        _evaluate(sol, x, x[:, [1, 0, 2]]*rate, 0*x, 0.005/rate)
        np.testing.assert_allclose(b.state.numpy()[:, 2], rate, rtol=1e-5)
        np.testing.assert_allclose(b.stress.numpy()[:, 0, 1], expected/np.sqrt(3.), rtol=1e-5)


@PRECISIONS
def test_first_admissible_root_across_steep_softening(device, prec):
    # Pure shear in the Mises limit has q = q_trial - 3 G dp. The graph
    # crosses the strength curve three times. The first intersection lies
    # on the initial hardening branch, well before the softening segment.
    knots = np.array([0., 0.002, 0.003, 0.006])
    values = 1e6*np.array([180., 200., 20., 170.])
    mat = _coupon(43, r=(1., 1., 1.), curves=[(0., knots, values)])
    sol, x, b = _plate(mat, device, prec)
    g = E/(2*(1+NU))
    trial = 330e6
    dp = (trial-values[0])/(3*g + (values[1]-values[0])/knots[1])
    shear = trial / (2*g*np.sqrt(3.))
    v = x[:, [1, 0, 2]]*shear/1e-5
    _evaluate(sol, x, v, 0*x, 1e-5)
    np.testing.assert_allclose(b.state.numpy()[:, 0], dp, rtol=1e-5)
    np.testing.assert_allclose(b.stress.numpy()[:, 0, 1], (trial-3*g*dp)/np.sqrt(3.), rtol=1e-5)


@PRECISIONS
def test_first_root_before_nearly_vertical_drop(device, prec):
    k = 0.003
    knots = np.array([0., k, k + 1e-16, 0.02])
    values = 1e6*np.array([100., 200., 100., 100.])
    mat = _coupon(43, r=(1., 1., 1.), curves=[(0., knots, values)])
    if prec == "float32":
        with pytest.raises(ValueError, match="collapse"):
            _plate(mat, device, prec)
        return
    sol, x, b = _plate(mat, device, prec)
    g = E/(2*(1+NU))
    trial = 3*g*k + 200e6 - 1e5
    shear = trial / (2*g*np.sqrt(3.))
    _evaluate(sol, x, x[:, [1, 0, 2]]*shear/1e-5, 0*x, 1e-5)
    # q_trial - 3G dp = 100 MPa (1 + dp/k) on the first branch.
    np.testing.assert_allclose(b.state.numpy()[:, 0], 0.002999133183, rtol=1e-9)
    np.testing.assert_allclose(b.stress.numpy()[:, 0, 1]*np.sqrt(3.), 199.971106095e6, rtol=1e-9)


@PRECISIONS
def test_first_root_after_multiple_knots(device, prec):
    # An increment spanning two full segments must keep the original p=0
    # as its origin. The first crossing lies on the final plateau.
    knots = np.array([0., .001, .002, .01])
    values = 1e6*np.array([100., 120., 150., 150.])
    mat = _coupon(43, r=(1., 1., 1.), curves=[(0., knots, values)])
    sol, x, b = _plate(mat, device, prec)
    g = E/(2*(1+NU))
    trial = 3*g*.004 + values[-1]
    shear = trial / (2*g*np.sqrt(3.))
    _evaluate(sol, x, x[:, [1, 0, 2]]*shear/1e-5, 0*x, 1e-5)
    np.testing.assert_allclose(b.state.numpy()[:, 0], .004, rtol=1e-5)
    np.testing.assert_allclose(b.stress.numpy()[:, 0, 1]*np.sqrt(3.), values[-1], rtol=1e-5)


@pytest.mark.parametrize("width", [1e-17, 1e-16, 1e-4])
def test_positive_peak_residual_reaches_plateau_and_deletes(device, width):
    k = .003
    knots = np.array([0., k, k + width, .02])
    values = 1e6*np.array([100., 200., 100., 100.])
    mat = _coupon(43, r=(1., 1., 1.), curves=[(0., knots, values)])
    mat.eps_max = .0035
    sol, x, b = _plate(mat, device, "float64")
    g = E/(2*(1+NU))
    trial = 446093750.0002
    # Pure shear gives q = q_trial - 3G dp. The residual at the peak
    # falls inside the Newton tolerance but stays strictly positive.
    assert 0 < trial - 3*g*k - values[1] < 1e-12*trial
    dt = 1e-5
    v = x[:, [1, 0, 2]] * (trial/(2*g*np.sqrt(3.)*dt))
    sol.x.assign(x + .5*dt*v)
    sol.v.assign(v)
    sol._launch_internal_forces(dt_old=dt, cfl=.6)
    status = sol.status_buf.numpy()
    assert status[0] == 0 and status[2] == 1
    np.testing.assert_allclose(b.state.numpy()[:, 0], (trial-values[-1])/(3*g), rtol=1e-10)
    assert not b.active.numpy().any() and not b.stress.numpy().any()
    assert not sol.f.numpy().any() and not sol.moment.numpy().any()


def test_positive_softening_minimum_cannot_trigger_early_return(device):
    # Mises in equibiaxial tension plus shear has two independent modes.
    # At lambda = dp/q, their returned amplitudes are z_i/(1+K_i*lambda).
    s = 250e6
    stiffness = np.array([E/(2*(1-NU)), 3*E/(2*(1+NU))])
    z = s*np.array([1., np.sqrt(3.)])
    lam = 1e-11
    modes = z/(1 + stiffness*lam)
    q = np.linalg.norm(modes)
    dq = -np.sum(modes**2 * stiffness/(1 + stiffness*lam))/q
    slope = dq/(q + lam*dq)
    # Shift the tangent down by 0.0002 Pa so only the plateau intersects.
    knots = np.array([0., .004661617601757257, .02])
    values = q - .0002 + slope*(np.minimum(knots, knots[1]) - lam*q)
    assert 0 < q - np.interp(lam*q, knots, values) < 1e-12*np.linalg.norm(z)
    mat = _coupon(43, r=(1., 1., 1.), curves=[(0., knots, values)])
    sol, x, b = _plate(mat, device, "float64")
    normal, shear = s*(1-NU)/E, s*(1+NU)/E
    strain = np.array([[normal, shear, 0.], [shear, normal, 0.], [0., 0., 0.]])
    _evaluate(sol, x, x @ strain / 1e-5, 0*x, 1e-5)
    dp = b.state.numpy()[:, 0]
    assert np.all(dp > knots[1])
    # At the plateau root q=Y, so ||z_i/(Y+K_i*dp)|| = 1.
    np.testing.assert_allclose(np.linalg.norm(z/(values[-1]+dp[:, None]*stiffness), axis=1),
                               1., rtol=1e-10)


@functools.lru_cache(maxsize=1)
def _float32_shear_probe():
    spec = get_material_spec("law43_hill_tab", get_precision("float32"))
    Params, update = spec.param_struct, spec.update_stress

    @wp.kernel(
        module="unique",
        enable_backward=False,
        module_options={"fuse_fp": False, "enable_backward": False},
    )
    def probe(params: wp.array(dtype=Params), state: wp.array2d(dtype=wp.float32),
              data: wp.array(dtype=wp.float32), meta: wp.array(dtype=wp.int32),
              axial: wp.float32, result: wp.array(dtype=wp.float32)):
        d = wp.mat33()
        d[0, 0] = axial
        d[0, 1] = 1.0
        d[1, 0] = 1.0
        stress, work, ok = update(wp.mat33(), d, 0.5, params[0], state, 0, data, meta)
        result[0] = wp.float32(ok)
        result[1] = stress[0, 1]
        result[2] = work

    return probe


@pytest.mark.parametrize("case", ["adjacent", "steep", "rate"])
def test_float32_unrepresentable_first_root(device, case):
    k = np.float32(.25)
    peak = np.nextafter(k, np.float32(1.))
    axial = 0.
    if case == "rate":
        # Dxx = Dxy = 1 gives principal rate (1 + sqrt(5))/2, between
        # adjacent rates. The converged flow differs from the stored one.
        axial = 1.
        hi = np.float32((1 + np.sqrt(5.))/2)
        lo = np.nextafter(hi, np.float32(0.))
        curves = [(lo, [0., 2.], [.2, .2]), (hi, [0., 2.], [.3, .3])]
    else:
        # All knots survive packing. For adjacent knots the float64 root
        # lies halfway between k and peak, changing Y by ~0.643 on rounding.
        # A wider segment still amplifies the storage error above roundoff.
        if case == "steep":
            peak = np.float32(k + 2.**-12)
        knots = np.array([0., k, peak, np.nextafter(peak, np.float32(1.)), 2.])
        values = np.array([.2, .3391014635562897, 1.625, .2, .2])
        curves = [(0., knots, values)]
    mat = HillTabMaterial(1, "sheet", 1., 2., 0., curves)
    prec = get_precision("float32")
    spec = get_material_spec(mat.law_type, prec)
    params, data, meta = spec.pack_block_params([mat], device, prec)
    state = wp.zeros((1, spec.n_state), dtype=wp.float32, device=device)
    result = wp.zeros(3, dtype=wp.float32, device=device)
    wp.launch(_float32_shear_probe(), 1, inputs=[params, state, data, meta, axial],
              outputs=[result], device=device)
    np.testing.assert_array_equal(result.numpy(), [0., 0., 0.])
    assert not state.numpy().any()


def test_unresolvable_first_root_rolls_back_instead_of_advancing(device):
    # No representable strain lies between the two knots bracketing the
    # first root. A later solution on the final plateau is inadmissible.
    k = 0.003
    peak = np.nextafter(k, 1.)
    knots = np.array([0., k, peak, np.nextafter(peak, 1.), .02])
    values = 1e6*np.array([100., 180., 240., 100., 100.])
    mat = _coupon(43, r=(1., 1., 1.), curves=[(0., knots, values)])
    sol, x, b = _plate(mat, device, "float64")
    dt = 1e-5
    shear = 460e6 / (E/(1+NU)*np.sqrt(3.))
    v = x[:, [1, 0, 2]]*shear/dt
    sol.x.assign(x + .5*dt*v)
    sol.v.assign(v)
    history = (b.stress, b.state, b.active, b.hg_state, sol.energy_buf, b.orientation)
    old = [a.numpy().tobytes() for a in history]
    sol._launch_internal_forces(dt_old=dt, cfl=.6)
    status = sol.status_buf.numpy()
    assert status[0] == STATUS_MATERIAL_NONCONVERGENCE
    assert status[2] == 0 and status[3] == b.elem_ids.numpy()[0]
    assert not sol.f.numpy().any() and not sol.moment.numpy().any()
    assert [a.numpy().tobytes() for a in history] == old


@PRECISIONS
@LAWS
def test_block_memory_includes_reference_and_curve_storage(device, prec, law):
    sol, _, b = _plate(_coupon(law), device, prec)
    handler, _ = sol.block_states[0]
    predicted = estimate_model_memory(sol.model, sol.element_blocks, prec).element_bytes
    assert predicted == handler.estimate_block_bytes(b.block, sol.prec)
    allocated = sum(a.capacity for a in vars(b).values() if isinstance(a, wp.array))
    assert predicted >= allocated
    if law == 43:
        tables = estimate_material_table_bytes(b.block.materials, np.dtype(prec).itemsize)
        assert tables == b.aux_f.capacity + b.aux_i.capacity


def test_rotated_prestress_does_not_drift_on_hold(device):
    sol, _, block = _plate(_coupon(32), device, "float32", angle=43., vector=45.)
    initial = block.stress.numpy().copy()
    initial[:, 0, 0], initial[:, 1, 1] = 24.32e6, -3.13e6
    initial[:, 0, 1] = initial[:, 1, 0] = 5.71e6
    initial[:, 0, 2] = initial[:, 2, 0] = 45e6
    initial[:, 1, 2] = initial[:, 2, 1] = 38e6
    block.stress.assign(initial)
    for _ in range(64):
        sol._launch_internal_forces(dt_old=1e-6, cfl=.6)
    assert sol.status_buf.numpy()[0] == 0
    np.testing.assert_array_equal(block.stress.numpy(), initial)
    assert not sol.energy_buf.numpy()[0]


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
@PRECISIONS
@LAWS
def test_cpu_cuda_mixed_loading(prec, law):
    def response(device):
        sol, x, b = _plate(_coupon(law), device, prec, angle=35.)
        for shear in (200., -560., 310.):
            v = x @ np.array([[350., shear, 0.], [shear, -150., 0.], [0., 0., 0.]])
            _evaluate(sol, x, v, 0*x, 1e-5)
        return tuple(a.numpy().copy() for a in (b.stress, b.state, sol.f, sol.energy_buf))

    for cpu, cuda in zip(response("cpu"), response("cuda:0")):
        np.testing.assert_allclose(cpu, cuda, rtol=1e-9 if prec == "float64" else 1e-4)
