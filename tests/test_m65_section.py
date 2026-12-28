# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Section-level plane stress and transactional shell history checks."""

import numpy as np
import pytest
import warp as wp

from miniexp import (
    STATUS_MATERIAL_NONCONVERGENCE, JohnsonCookFailure, JohnsonCookMaterial, Model,
    OutputRequest, Part, ShellProperty, Solver, SolverConfig,
)
from miniexp.elements._kernel_common import make_material_dispatch
from miniexp.elements._shell_section import make_section
from miniexp.io.units import resolve_unit_scale
from test_m6_shell4 import _build_plate_mesh
from test_m65_advanced_shells import _evaluate

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

SI = ("kg", "m", "s")
UNITS = [SI, ("Mg", "mm", "s"), ("g", "mm", "ms"), ("kg", "mm", "ms")]
PRECISIONS = pytest.mark.parametrize("prec", ["float64", "float32"])


def _plate(device, prec, units=SI, *, n_ipts=5, damage=False, hardening=100e6):
    s = resolve_unit_scale(SI, units)
    x, q, _, _ = _build_plate_mesh(0.12, 0.10, 1, 1)
    model = Model("section")
    model.add_nodes(x * s.length)
    model.add_material(JohnsonCookMaterial(
        1, "Al", 2700.0 * s.density, E=70e9 * s.stress, nu=0.3,
        A=150e6 * s.stress, B=hardening * s.stress, n=0.3,
    ))
    if damage:
        model.add_failure(JohnsonCookFailure(fail_id=1, mat_id=1, D1=0.1))
    model.add_property(ShellProperty(1, thickness=0.01 * s.length, ishell=24, n_ipts=n_ipts))
    model.add_part(Part(1, "plate", 1, 1))
    model.add_elements("shell4", 1, q)
    model.output = OutputRequest(t_end=2e-5 * s.time)
    return Solver(model, SolverConfig(device=device, precision=prec)), x, s


@PRECISIONS
@pytest.mark.parametrize("units", UNITS, ids=["SI", "Mg-mm-s", "g-mm-ms", "kg-mm-ms"])
def test_plane_stress_after_plastic_prestretch(device, prec, units):
    sol, x, s = _plate(device, prec, units)
    b = sol.block_states[0][1]
    dt = 1e-5 * s.time
    v = x*[500*s.velocity, 0, 0]
    # End the prestretch at the prescribed rectangle used by the hold.
    _evaluate(sol, x*s.length - 0.5*dt*v, v, 0*x, dt)
    ep = b.state.numpy()[:, 0].copy()
    assert np.all(ep > 0)
    # Opposite principal curvatures give a near-zero in-plane trace.
    w = np.zeros_like(x)
    w[:, 1] = 1e4 * (x[:, 0] - 0.06) / s.time
    w[:, 0] = 1e4 * (x[:, 1] - 0.05) / s.time
    _evaluate(sol, x*s.length, 0*x, w, dt)
    sigma = b.stress.numpy().astype(float) / s.stress
    ratio = np.max(abs(sigma[:, 2, 2]) / np.linalg.norm(sigma, axis=(1, 2)))
    print(f"[plane stress {device}/{prec}/{units}] max |zz|/norm={ratio:.9g}")
    assert np.isfinite(sigma).all() and np.all(b.state.numpy()[:, 0] >= ep)
    assert b.state.numpy()[-1, 0] > ep[-1]
    assert ratio <= (1e-11 if prec == "float64" else 1e-5)


@PRECISIONS
def test_late_failure_rolls_back_whole_section(device, prec):
    sol, x, _ = _plate(device, prec, n_ipts=9, damage=True)
    b = sol.block_states[0][1]
    dt = 1e-5
    _evaluate(sol, x, x*[500, 0, 0], 0*x, dt)
    assert np.all((b.fail_state.numpy() > 0) & (b.fail_state.numpy() < 1))
    # The next increment plastifies the earlier fibers and advances damage.
    # Poison only the final trial to force STATUS_MATERIAL_NONCONVERGENCE.
    sigma = b.stress.numpy().copy()
    sigma[-1, 0, 0] = np.nan
    b.stress.assign(sigma)
    history = (b.stress, b.state, b.fail_state, b.active, b.hg_state, sol.energy_buf)
    before = [arr.numpy().copy() for arr in history]
    sol.f.zero_()
    sol.moment.zero_()
    sol._launch_internal_forces(dt_old=dt, cfl=0.6)
    status = sol.status_buf.numpy()
    assert status[0] == STATUS_MATERIAL_NONCONVERGENCE
    assert status[2] == 0 and status[3] == b.elem_ids.numpy()[0]
    assert not sol.f.numpy().any() and not sol.moment.numpy().any()
    changed = [
        sum(new.tobytes() != old.tobytes() for new, old in zip(arr.numpy(), saved))
        for arr, saved in zip(history[:3], before[:3])
    ]
    print(f"[rollback {device}/{prec}] changed rows in stress/state/damage={changed}")
    assert changed == [0, 0, 0]
    for arr, saved in zip(history[3:], before[3:]):
        assert arr.numpy().tobytes() == saved.tobytes()


@PRECISIONS
@pytest.mark.parametrize("hardening", [0.0, 100e6])
def test_live_fiber_factors(device, prec, hardening):
    """One failed outer fiber, elastic core, and plastifying opposite face."""
    sol, _, _ = _plate(device, prec, damage=True, hardening=hardening)
    b = sol.block_states[0][1]
    damage = b.fail_state.numpy().copy()
    damage[0, 0] = 1.0
    b.fail_state.assign(damage)
    p = sol.prec
    mat, update, _ = make_material_dispatch(b.block.law_type, p)
    fail = b.kernels["fail_spec"]
    integrate = make_section(mat, update, fail, p, 12)
    f_t, vec3_t, mat33_t = p.wp_float, p.wp_vec3, p.wp_mat33
    Rates = wp.types.vector(length=8, dtype=f_t)

    @wp.kernel(
        module="unique",
        enable_backward=False,
        module_options={"fuse_fp": False, "enable_backward": False},
    )
    def probe(
        ids: wp.array(dtype=wp.int32), prop: wp.array(dtype=b.kernels["prop_struct"]),
        mp: wp.array(dtype=mat.param_struct), fp: wp.array(dtype=fail.param_struct),
        af: wp.array(dtype=f_t), ai: wp.array(dtype=wp.int32), active: wp.array(dtype=wp.int32),
        stress: wp.array(dtype=mat33_t), state: wp.array2d(dtype=f_t),
        damage_state: wp.array2d(dtype=f_t), hg: wp.array2d(dtype=f_t),
        status: wp.array(dtype=wp.int32), out: wp.array(dtype=vec3_t),
    ):
        rates = Rates()
        rates[3] = f_t(1.0e5)
        eye = wp.identity(n=3, dtype=f_t)
        _res, _work, factors, _ok = integrate(
            0, ids, rates, f_t(0.012), f_t(1.0e-5), 5, prop[0], mp[0], fp[0],
            af, ai, active, stress, state, damage_state, hg, status, eye, eye,
        )
        out[0] = factors

    out = wp.zeros(1, dtype=vec3_t, device=device)
    wp.launch(probe, dim=1, device=device, inputs=[
        b.elem_ids, b.prop_params_arr, b.mat_params_arr, b.fail_params_arr, b.aux_f, b.aux_i,
        b.active, b.stress, b.state, b.fail_state, b.hg_state, sol.status_buf, out,
    ])
    assert sol.status_buf.numpy()[0] == 0
    live = b.fail_state.numpy()[:, 0] < 1
    np.testing.assert_array_equal(live, [False, True, True, True, True])
    ep = b.state.numpy()[live, 0].astype(float)
    assert ep[1] == 0.0 and ep[-1] > 0.0
    delta = hardening * ep**0.3
    # OpenCourant m2cplr.F:274-280 uses the tangent modulus H = d(sigy)/d(ep).
    h_tan = np.zeros_like(ep)
    np.multiply(0.3 * hardening, np.power(ep, -0.7, where=ep > 0, out=np.zeros_like(ep)), out=h_tan)
    fac = np.ones_like(ep)
    np.divide(h_tan, h_tan + 70e9, where=ep > 0, out=fac)
    weights = np.polynomial.legendre.leggauss(5)[1][live]
    expected = [np.average(fac, weights=weights), fac.min(),
                np.average(150e6 + delta, weights=weights)]
    actual = out.numpy()[0]
    print(f"[live fibers {device}/{prec} B={hardening}] measured={actual} expected={expected}")
    np.testing.assert_allclose(actual, expected, rtol=1e-9 if prec == "float64" else 2e-4)

def test_plane_stress_iterates_past_return_map_switch(device):
    """Replay one fiber at 857.84 us in the matched closed-tube impact.

    On opposite sides of the root, the inner J2 solve takes two or three
    Newton steps. Eight outer secants left |sigma_zz| above its limit.
    """
    from miniexp.elements._shell_common import make_plane_stress_evaluator
    from miniexp.precision import get_precision

    material = JohnsonCookMaterial(1, "steel", 7800., E=210e9, nu=.3, A=250e6, B=450e6, n=.5)
    prec = get_precision("float64")
    spec, update, _ = make_material_dispatch(material.law_type, prec)
    evaluate = make_plane_stress_evaluator(spec, update, prec)
    Params = spec.param_struct
    ep = .003433658949489229
    old = np.array([[-37769878.373259708, -141618549.51580626, 3707760.3740999498],
                    [-141618549.51580626, -139868463.60955465, 12438097.943852974],
                    [3707760.3740999498, 12438097.943852974, -5.1967799663543701e-5]])
    rates = [12.321429435663763, -20.148435828783157, -24.733892753488671,
             -1.4762945199568926, 1.6569529980762323]

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def probe(
        mp: Params, stress: wp.array(dtype=wp.mat33d), state: wp.array2d(dtype=wp.float64),
        rate: wp.array(dtype=wp.float64), af: wp.array(dtype=wp.float64), ok: wp.array(dtype=wp.int32),
    ):
        saved = wp.vec3d(state[0, 0], state[0, 1], state[0, 2])
        result, work, status = evaluate(
            stress[0], rate[0], rate[1], rate[2], rate[3], rate[4], wp.float64(8.e-8),
            mp.G, mp, state, 0, af, ok, saved,
        )
        stress[0] = result
        ok[0] = status

    stress = wp.array(old[None], dtype=wp.mat33d, device=device)
    state = wp.array([[ep, 0., 0.]], dtype=wp.float64, device=device)
    ok = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(probe, dim=1, device=device, inputs=[
        spec.pack_params(material), stress, state, wp.array(rates, dtype=wp.float64, device=device),
        wp.zeros(1, dtype=wp.float64, device=device), ok,
    ])
    assert ok.numpy()[0] == 1
    sig = stress.numpy()[0]
    assert abs(sig[2, 2]) <= 1e-11 * np.linalg.norm(sig)
    plastic = state.numpy()[0, 0]
    assert plastic > ep
    dev = sig - np.trace(sig) / 3 * np.eye(3)
    assert np.sqrt(1.5 * np.sum(dev**2)) == pytest.approx(250e6 + 450e6*np.sqrt(plastic), rel=2e-10)
