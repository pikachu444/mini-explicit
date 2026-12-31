# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/interfaces/interf/i2for3.F (I2FOR3N)
# and engine/source/interfaces/interf/i2vit3.F (I2VIT3N).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.
"""Device-resident translational ties with a fixed interpolation matrix H."""

import functools

import warp as wp

from miniexp.contact._status import report_contact_error
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

STATUS_TIED_NUMERICS = 12


@functools.lru_cache(maxsize=2)
def tied_kernels(prec: Precision) -> tuple:
    vec = prec.wp_vec3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def collect(
        secondary: wp.array(dtype=wp.int32), force: wp.array(dtype=vec),
        saved: wp.array(dtype=wp.vec3d),
    ):
        row = wp.tid()
        node = secondary[row]
        saved[row] = wp.vec3d(force[node])
        force[node] = vec()

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def distribute(
        offsets: wp.array(dtype=wp.int32), slots: wp.array(dtype=wp.int32),
        weights: wp.array2d(dtype=wp.float64), saved: wp.array(dtype=wp.vec3d),
        force: wp.array(dtype=vec), status: wp.array(dtype=wp.int32),
    ):
        # Gather H^T F in a stable order so shared main nodes round just once.
        node = wp.tid()
        total = wp.vec3d(force[node])
        for k in range(offsets[node], offsets[node + 1]):
            slot = slots[k]
            row = slot // 4
            total += weights[row, slot % 4] * saved[row]
        result = vec(total)
        if not wp.isfinite(result):
            report_contact_error(status, STATUS_TIED_NUMERICS)
        force[node] = result

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def restore(
        secondary: wp.array(dtype=wp.int32), main: wp.array2d(dtype=wp.int32),
        weights: wp.array2d(dtype=wp.float64), saved: wp.array(dtype=wp.vec3d),
        x: wp.array(dtype=vec), v: wp.array(dtype=vec), a: wp.array(dtype=vec),
        dt: wp.float64, work: wp.array(dtype=wp.float64),
        residual: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32),
    ):
        row = wp.tid()
        node = secondary[row]
        xp = wp.vec3d()
        vp = wp.vec3d()
        ap = wp.vec3d()
        for k in range(4):
            j = main[row, k]
            h = weights[row, k]
            xp += h * wp.vec3d(x[j])
            vp += h * wp.vec3d(v[j])
            ap += h * wp.vec3d(a[j])
        x[node] = vec(xp)
        v[node] = vec(vp)
        a[node] = vec(ap)
        # Adjoint force transfer does zero net work in exact arithmetic.
        # Use the same dt * v_new as the independent external work kernel.
        dx = xp - wp.vec3d(x[node])
        dv = vp - wp.vec3d(v[node])
        dw = dt * wp.dot(saved[row], dv)
        prev = wp.atomic_add(work, 0, dw)
        rx = wp.length(dx)
        rv = wp.length(dv)
        if not wp.isfinite(rx) or not wp.isfinite(rv) or not wp.isfinite(a[node]) or not wp.isfinite(prev + dw):
            report_contact_error(status, STATUS_TIED_NUMERICS)
            return
        wp.atomic_max(residual, 0, rx)
        wp.atomic_max(residual, 1, rv)

    return collect, distribute, restore
