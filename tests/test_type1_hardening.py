# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/materials/mat/mat002/m2cplr.F:186-192,274-280.

"""TYPE1 uses incoming strain for saturation and regularizes only the tangent."""

import numpy as np
import pytest
import warp as wp

from miniexp import JohnsonCookMaterial, ZerilliArmstrongMaterial
from miniexp.materials import get_material_spec
from miniexp.precision import get_precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@pytest.mark.parametrize("precision", ["float32", "float64"])
@pytest.mark.parametrize("law", ["JC", "ZA"])
def test_type1_trial_hardening_cap(device: str, precision: str, law: str) -> None:
    params = dict(mat_id=1, name=law, rho=7800., E=210.e9, n=.5, sigma_max=150.1e6)
    if law == "JC":
        material = JohnsonCookMaterial(**params, A=150.e6, B=400.e6)
    else:
        material = ZerilliArmstrongMaterial(**params, C0=150.e6, C5=400.e6)
    prec = get_precision(precision)
    spec = get_material_spec(material.law_type, prec)
    f_t, Params = prec.wp_float, spec.param_struct
    factors, unshifted = spec.shell_trial_factors, spec.hardening_modulus

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def probe(
        mat: Params, state: wp.array2d(dtype=f_t), aux_f: wp.array(dtype=f_t),
        aux_i: wp.array(dtype=wp.int32), out: wp.array2d(dtype=f_t),
    ):
        i = wp.tid()
        sy, hard = factors(mat, state[i, 0], state, i, aux_f, aux_i)
        out[i, 0] = sy
        out[i, 1] = hard
        out[i, 2] = unshifted(mat, state, i, aux_f, aux_i)

    # All three shifted strains exceed the cap. Only the last incoming
    # strain reaches it, so the first two tangents must remain positive.
    state = np.zeros((3, 3))
    state[:, 0] = [0., 4.e-8, (1.e5 / 4.e8)**2]
    out = wp.empty((3, 3), dtype=f_t, device=device)
    wp.launch(probe, dim=3, device=device, inputs=[
        spec.pack_params(material), wp.array(state, dtype=f_t, device=device),
        wp.zeros(1, dtype=f_t, device=device), wp.zeros(1, dtype=wp.int32, device=device), out,
    ])
    expected = [
        [150.e6, 2.e8 / np.sqrt(1.e-7), 0.],
        [150.08e6, 2.e8 / np.sqrt(1.4e-7), 2.e8 / np.sqrt(4.e-8)],
        [150.1e6, 0., 0.],
    ]
    np.testing.assert_allclose(out.numpy(), expected, rtol=3.e-7 if precision == "float32" else 1.e-13, atol=0.)
