# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Used for the principal stretches of OpenCourant
# engine/source/materials/mat/mat042/sigeps42.F.
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Symmetric 3-by-3 Jacobi eigendecomposition for Warp material kernels."""

import functools
from typing import Any

import warp as wp

from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@functools.lru_cache(maxsize=4)
def make_jacobi_eig3(prec: Precision) -> Any:
    f_t, v_t, m_t = prec.wp_float, prec.wp_vec3, prec.wp_mat33
    jac_tol_val = 1.0e-14 if prec.name == "float64" else 1.0e-6

    @wp.func
    def jacobi_params(app: f_t, aqq: f_t, apq: f_t) -> tuple[f_t, f_t, f_t]:
        """Compute (c, s, t) for a 2x2 symmetric Jacobi rotation zeroing apq."""
        tau = (aqq - app) / (f_t(2.0) * apq)
        abs_tau = wp.abs(tau)
        # Avoid tau*tau overflow at extreme stretch ratios or tiny off-diagonals
        if abs_tau > f_t(1.0e7):
            t = f_t(0.5) / tau
        else:
            root = wp.sqrt(f_t(1.0) + tau * tau)
            if tau >= f_t(0.0):
                t = f_t(1.0) / (abs_tau + root)
            else:
                t = f_t(-1.0) / (abs_tau + root)
        c = f_t(1.0) / wp.sqrt(f_t(1.0) + t * t)
        s = t * c
        return c, s, t

    @wp.func
    def jacobi_eig3(B: m_t) -> tuple[v_t, m_t]:
        """Symmetric 3x3 Jacobi eigensolver returning (eigenvalues, eigenvector columns)."""
        a00 = B[0, 0]
        a11 = B[1, 1]
        a22 = B[2, 2]
        a01 = f_t(0.5) * (B[0, 1] + B[1, 0])
        a02 = f_t(0.5) * (B[0, 2] + B[2, 0])
        a12 = f_t(0.5) * (B[1, 2] + B[2, 1])

        v0 = v_t(f_t(1.0), f_t(0.0), f_t(0.0))
        v1 = v_t(f_t(0.0), f_t(1.0), f_t(0.0))
        v2 = v_t(f_t(0.0), f_t(0.0), f_t(1.0))

        for _sweep in range(10):
            scale = wp.abs(a00) + wp.abs(a11) + wp.abs(a22)
            tol = f_t(jac_tol_val) * scale
            if wp.abs(a01) + wp.abs(a02) + wp.abs(a12) <= tol:
                break

            # Rotate (0, 1)
            if wp.abs(a01) > f_t(jac_tol_val) * (wp.abs(a00) + wp.abs(a11)):
                c, s, t = jacobi_params(a00, a11, a01)
                a00_n = a00 - t * a01
                a11_n = a11 + t * a01
                a02_n = c * a02 - s * a12
                a12_n = s * a02 + c * a12
                a00 = a00_n
                a11 = a11_n
                a01 = f_t(0.0)
                a02 = a02_n
                a12 = a12_n
                v0_n = c * v0 - s * v1
                v1_n = s * v0 + c * v1
                v0 = v0_n
                v1 = v1_n

            # Rotate (0, 2)
            if wp.abs(a02) > f_t(jac_tol_val) * (wp.abs(a00) + wp.abs(a22)):
                c, s, t = jacobi_params(a00, a22, a02)
                a00_n = a00 - t * a02
                a22_n = a22 + t * a02
                a01_n = c * a01 - s * a12
                a12_n = s * a01 + c * a12
                a00 = a00_n
                a22 = a22_n
                a02 = f_t(0.0)
                a01 = a01_n
                a12 = a12_n
                v0_n = c * v0 - s * v2
                v2_n = s * v0 + c * v2
                v0 = v0_n
                v2 = v2_n

            # Rotate (1, 2)
            if wp.abs(a12) > f_t(jac_tol_val) * (wp.abs(a11) + wp.abs(a22)):
                c, s, t = jacobi_params(a11, a22, a12)
                a11_n = a11 - t * a12
                a22_n = a22 + t * a12
                a01_n = c * a01 - s * a02
                a02_n = s * a01 + c * a02
                a11 = a11_n
                a22 = a22_n
                a12 = f_t(0.0)
                a01 = a01_n
                a02 = a02_n
                v1_n = c * v1 - s * v2
                v2_n = s * v1 + c * v2
                v1 = v1_n
                v2 = v2_n

        V = m_t(
            v0[0], v1[0], v2[0],
            v0[1], v1[1], v2[1],
            v0[2], v1[2], v2[2],
        )
        return v_t(a00, a11, a22), V

    return jacobi_eig3
