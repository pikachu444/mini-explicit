# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant, original work copyright Altair Engineering Inc., Siemens
# (2026) and OpenCourant contributors, GNU AGPL v3.
#   hm_cfg_files/config/CFG/radioss140/MAT/matl32_hill.cfg
#   starter/source/materials/mat/mat032/hm_read_mat32.F
#   engine/source/materials/mat/mat032/sigeps32c.F
#   engine/source/materials/mat/mat032/m32plas.F

"""LAW32 / HILL, rate-independent plane-stress Hill plasticity.

q² = a11 s11² + a22 s22² - 2h s11 s22 + a12 t12².
Associated flow dεp = dp ∂q/∂s with Y = min(A (eps0 + p)^n, sigma_max).
State (n_state=3): 0 equivalent plastic strain, 1 plastic rate [1/s],
2 maximum absolute in-plane principal rate [1/s] (diagnostic only).

| Name          | Meaning                                      | SI     |
|---------------|----------------------------------------------|--------|
| rho           | mass density                                 | kg/m³  |
| E, nu         | Young modulus and Poisson ratio              | Pa, -  |
| r00,r45,r90   | Lankford coefficients at 0,45,90 degrees    | -      |
| iyield        | 0 mean normalization, 1 rolling direction    | -      |
| A, eps0, n    | power-law scale, strain offset and exponent | Pa,-,- |
| sigma_max     | optional flow-stress cap (0 disables)        | Pa     |
"""

import functools

import numpy as np
import warp as wp

from miniexp.materials._hill import make_hill_spec, pack_elastic
from miniexp.materials.base import MaterialLawSpec, uniaxial_membrane_speed
from miniexp.model import HillMaterial
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=4)
def make_law32_spec(prec: Precision) -> MaterialLawSpec:
    f_t, v_t, m_t = prec.wp_float, prec.wp_vec3, prec.wp_mat33

    @wp.struct
    class Law32Params:
        rho: f_t
        E: f_t
        nu: f_t
        G: f_t
        c_dil: f_t
        basis: m_t
        inverse: m_t
        modes: v_t
        A: f_t
        eps0: f_t
        n: f_t
        sigma_max: f_t

    def pack(mat: HillMaterial) -> Law32Params:
        p = Law32Params()
        pack_elastic(mat, p, prec)
        with np.errstate(over="ignore"):
            values = np.asarray([mat.A, mat.eps0, mat.n, mat.sigma_max], dtype=prec.np_float)
        if (not np.isfinite(values).all() or np.any(values[:3] <= 0)
                or (mat.sigma_max > 0 and values[3] == 0)):
            raise ValueError(f"LAW32 parameters not representable in {prec.name}")
        p.A, p.eps0, p.n, p.sigma_max = mat.A, mat.eps0, mat.n, mat.sigma_max
        return p

    @wp.func
    def flow(ep: wp.float64, rate: wp.float64, p: Law32Params,
             data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32)):
        eps = ep + wp.float64(p.eps0)
        y = wp.float64(p.A) * wp.pow(eps, wp.float64(p.n))
        h = wp.float64(p.n) * y / eps
        if p.sigma_max > f_t(0.0) and y >= wp.float64(p.sigma_max):
            y = wp.float64(p.sigma_max)
            h = wp.float64(0.0)
        return y, h, wp.float64(-1.0)

    # engine/source/elements/shell/coquez/czforc3.F:383 initializes SIGY to EP30.
    # engine/source/materials/mat_share/mulawc.F90:1189-1197 leaves it unchanged,
    # bypassing the limiter in engine/source/elements/shell/coquez/czfintn.F:300.
    return make_hill_spec(prec, "law32_hill", Law32Params, pack, flow,
                          membrane_speed=uniaxial_membrane_speed, elastic_stabilization=True)
