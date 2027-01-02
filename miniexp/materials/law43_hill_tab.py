# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant, original work copyright Altair Engineering Inc., Siemens
# (2026) and OpenCourant contributors, GNU AGPL v3.
#   hm_cfg_files/config/CFG/radioss2021/MAT/matl43_HILL_TAB.cfg
#   starter/source/materials/mat/mat043/hm_read_mat43.F
#   engine/source/materials/mat/mat043/sigeps43c.F
#   engine/source/tools/curve/vinter.F

"""LAW43 / HILL_TAB, associated plane-stress plasticity.

q² = a11 s11² + a22 s22² - 2h s11 s22 + a12 t12².
Y(p,r) is piecewise linear in accumulated equivalent plastic strain p,
then linear in the maximum absolute in-plane principal rate r. Constant
below the first rate, extrapolate on the last segment above the last rate.
State (n_state=3): 0 p [-], 1 dp/dt [1/s], 2 r [1/s].

| Name         | Meaning                                  | SI         |
|--------------|------------------------------------------|------------|
| rho          | mass density                             | kg/m³      |
| E, nu        | Young modulus and Poisson ratio          | Pa, -      |
| r00,r45,r90  | Lankford coefficients at 0,45,90 degrees | -         |
| iyield       | 0 mean normalization, 1 rolling direction | -         |
| curves       | rate, plastic strain, yield stress        | 1/s,-,Pa  |
| eps_max      | failure strain (0 uses first curve's terminal zero, if any) | - |
"""

import functools
from typing import Any

import numpy as np
import warp as wp

from miniexp.materials._hill import make_hill_spec, pack_elastic
from miniexp.materials.base import MaterialLawSpec, plane_stress_membrane_speed
from miniexp.model import HillTabMaterial
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=4)
def make_law43_spec(prec: Precision) -> MaterialLawSpec:
    f_t, v_t, m_t = prec.wp_float, prec.wp_vec3, prec.wp_mat33

    @wp.struct
    class Law43Params:
        rho: f_t
        E: f_t
        nu: f_t
        G: f_t
        c_dil: f_t
        basis: m_t
        inverse: m_t
        modes: v_t
        n_curves: wp.int32
        rates: wp.int32
        meta: wp.int32

    def pack(mat: HillTabMaterial) -> Law43Params:
        p = Law43Params()
        pack_elastic(mat, p, prec)
        p.n_curves = len(mat.curves)
        return p

    def pack_block(materials: list[HillTabMaterial], device: str,
                   precision: Precision) -> tuple[Any, Any, Any]:
        packed, data, meta = [], [], []
        for mat in materials:
            p = pack(mat)
            p.rates, p.meta = len(data), len(meta)
            with np.errstate(over="ignore"):
                rates = np.asarray([c[0] for c in mat.curves], dtype=precision.np_float)
            if not np.isfinite(rates).all() or np.any(np.diff(rates) <= 0):
                raise ValueError("LAW43 rates must remain finite and increasing at device precision")
            data.extend(rates)
            for rate, strain, strength in mat.curves:
                with np.errstate(over="ignore"):
                    xy = np.asarray([strain, strength], dtype=precision.np_float)
                if (not np.isfinite(xy).all() or np.any(np.diff(xy[0]) <= 0)
                        or np.any((np.asarray(strength) > 0) & (xy[1] == 0))):
                    raise ValueError("LAW43 curve points collapse or overflow at device precision")
                meta.extend([len(data), xy.shape[1]])
                data.extend(xy.T.ravel())
            packed.append(p)
        return (wp.array(packed, dtype=Law43Params, device=device),
                wp.array(data, dtype=f_t, device=device),
                wp.array(meta, dtype=wp.int32, device=device))

    @wp.func
    def curve(ep: wp.float64, offset: wp.int32,
              data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32)):
        base = meta[offset]
        lo = wp.int32(0)
        hi = meta[offset + 1] - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if wp.float64(data[base + 2 * mid]) <= ep:
                lo = mid
            else:
                hi = mid
        i = base + 2 * lo
        x0, y0 = wp.float64(data[i]), wp.float64(data[i + 1])
        x1, y1 = wp.float64(data[i + 2]), wp.float64(data[i + 3])
        h = (y1 - y0) / (x1 - x0)
        # The first-root scan requests exact values at the union of knots
        # of the two rate curves. Only interpolate between distinct knots.
        if ep == x0:
            return y0, h, x1
        if ep == x1:
            return y1, h, wp.float64(-1.0)
        if ep > x1:
            return y1 + h * (ep - x1), h, wp.float64(-1.0)
        return y0 + h * (ep - x0), h, x1

    @wp.func
    def flow(ep: wp.float64, rate: wp.float64, p: Law43Params,
             data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32)):
        if p.n_curves == 1 or rate <= wp.float64(data[p.rates]):
            ya, ha, ka = curve(ep, p.meta, data, meta)
            return ya, ha, ka
        j = wp.int32(0)
        for idx in range(1, p.n_curves - 1):
            if rate >= wp.float64(data[p.rates + idx]):
                j = idx
        i = p.meta + 2 * j
        y0, h0, k0 = curve(ep, i, data, meta)
        y1, h1, k1 = curve(ep, i + 2, data, meta)
        r0 = wp.float64(data[p.rates + j])
        r1 = wp.float64(data[p.rates + j + 1])
        if rate == r0:
            return y0, h0, k0
        if rate == r1:
            return y1, h1, k1
        frac = (rate - r0) / (r1 - r0)
        knot = k0
        if k0 < wp.float64(0.0) or (k1 > ep and k1 < k0):
            knot = k1
        return y0 + frac * (y1 - y0), h0 + frac * (h1 - h0), knot

    # engine/source/materials/mat/mat043/sigeps43c.F:176 sets SSP before Dm.
    return make_hill_spec(prec, "law43_hill_tab", Law43Params, pack, flow, pack_block,
                          membrane_speed=plane_stress_membrane_speed)
