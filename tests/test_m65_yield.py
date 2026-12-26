# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check shell flow-stress queries against rate-dependent J2 material updates."""

import functools
import math

import numpy as np
import pytest
import warp as wp

from miniexp.materials import get_material_spec
from miniexp.model import (
    CowperSymondsMaterial, JohnsonCookMaterial, Material, TabulatedPlasticMaterial,
    ZerilliArmstrongMaterial,
)
from miniexp.precision import Precision, get_precision
from test_m65_advanced_shells import _evaluate
from test_m65_section import SI, _plate

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=None)
def _make_probe(law_type: str, prec: Precision):
    spec = get_material_spec(law_type, prec)
    f_t, m_t, Params = prec.wp_float, prec.wp_mat33, spec.param_struct
    flow, update = spec.yield_stress, spec.update_stress

    @wp.kernel(
        module="unique",
        enable_backward=False,
        module_options={"fuse_fp": False, "enable_backward": False},
    )
    def probe(
        params: wp.array(dtype=Params), state: wp.array2d(dtype=f_t),
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
        result: wp.array(dtype=f_t),
    ):
        p = params[0]
        result[0] = flow(p, state, 0, aux_f, aux_i)
        result[1] = flow(p, state, 1, aux_f, aux_i)
        # Uniaxial strain yields two equal lateral stresses, so seq = sxx - syy.
        D = m_t()
        D[0, 0] = f_t(4.0)
        stress, _work, ok = update(m_t(), D, f_t(0.025), p, state, 2, aux_f, aux_i)
        result[2] = flow(p, state, 2, aux_f, aux_i)
        result[3] = stress[0, 0] - stress[1, 1]
        result[4] = f_t(ok)

    return probe


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("mat, virgin, hardened", [
    pytest.param(
        JohnsonCookMaterial(1, "JC", 1, E=1e4, A=100, B=80, n=0.5, C=0.1,
                            sigma_max=120, icc=1, rate_mode="total"),
        100, 120 * (1 + 0.1 * math.log(4)), id="johnson-cook-scaled-cap"),
    pytest.param(
        ZerilliArmstrongMaterial(1, "ZA", 1, E=1e4, C0=100, C1=10, C4=1 / 600,
                                 C5=80, temp_ref=300, rate_mode="total"),
        100 + 10 * math.sqrt(1e-15), 140, id="zerilli-armstrong"),
    pytest.param(
        CowperSymondsMaterial(1, "CS", 1, E=1e4, A=100, B=80, C=4, P=2,
                              sigma_max=220, icc=2, rate_mode="total"),
        100, 220, id="cowper-symonds-fixed-cap"),
    pytest.param(
        TabulatedPlasticMaterial(1, "tab", 1, E=1e4, rate_mode="total", log_rate_interp=True,
                                  curves=[(1, [0, 0.5], [100, 140]), (16, [0, 0.5], [200, 280])]),
        100, 180, id="tabulated-log-rate"),
])
def test_flow_stress(device: str, precision: str, mat: Material, virgin: float, hardened: float):
    prec = get_precision(precision)
    spec = get_material_spec(mat.law_type, prec)
    if spec.pack_block_params is not None:
        params, aux_f, aux_i = spec.pack_block_params([mat], device, prec)
    else:
        params = wp.array([spec.pack_params(mat)], dtype=spec.param_struct, device=device)
        aux_f = wp.zeros(1, dtype=prec.wp_float, device=device)
        aux_i = wp.zeros(1, dtype=wp.int32, device=device)

    initial = np.zeros((3, spec.n_state), dtype=prec.np_float)
    initial[1] = (0.25, 0.0, 4.0)  # Elastic reloading after plastic deformation.
    state = wp.array(initial, dtype=prec.wp_float, device=device, copy=True)
    result = wp.zeros(5, dtype=prec.wp_float, device=device)
    wp.launch(_make_probe(mat.law_type, prec), dim=1, device=device,
              inputs=[params, state, aux_f, aux_i], outputs=[result])
    y0, y1, flow, seq, ok = result.numpy()
    np.testing.assert_array_equal(state.numpy()[:2], initial[:2])
    np.testing.assert_allclose([y0, y1], [virgin, hardened], rtol=8 * np.finfo(prec.np_float).eps)
    assert ok == 1 and state.numpy()[2, 0] > 0
    # Match the return mapping's residual scale and allow for stress reconstruction.
    trial = mat.E * 0.1 / (1 + mat.nu)
    tol = 1e-5 if precision == "float32" else 1e-10
    assert flow == pytest.approx(seq, abs=2 * tol * trial)


@pytest.mark.host
def test_elastic_has_no_flow_stress():
    assert get_material_spec("law01_elastic", get_precision()).yield_stress is None


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_plastic_prestretch_is_unit_invariant(device: str, precision: str):
    def prestretch(units: tuple[str, str, str]) -> np.ndarray:
        sol, x, scale = _plate(device, precision, units)
        _evaluate(sol, x * scale.length, x * [500 * scale.velocity, 0, 0], 0 * x, 1e-5 * scale.time)
        block = sol.block_states[0][1]
        sxx = block.stress.numpy()[:, 0, 0].astype(float) / scale.stress
        ep = block.state.numpy()[:, 0]
        assert np.all(ep > 0)
        print(f"[prestretch {device}/{precision}/{units}] sxx={sxx[0]:.9g} Pa, ep={ep[0]:.9g}")
        return np.column_stack((sxx, ep))

    reference = prestretch(SI)
    # In both systems the trial stress is below one work-unit of stress.
    rtol = 2e-5 if precision == "float32" else 2e-10
    for units in (("Mg", "mm", "ms"), ("kg", "mm", "us")):
        np.testing.assert_allclose(prestretch(units), reference, rtol=rtol)
