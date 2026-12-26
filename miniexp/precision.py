# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens, and OpenCourant contributors under GNU AGPL v3.

"""Precision switching (float64/float32) and Warp device utilities."""

from dataclasses import dataclass
import functools
import os
from typing import Any

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@dataclass(frozen=True)
class Precision:
    """Floating-point type bundle shared across kernels and host arrays."""

    name: str
    wp_float: Any
    wp_vec3: Any
    wp_mat33: Any
    np_float: Any
    eps: float


def _build_precision(name: str) -> Precision:
    norm = name.strip().lower()
    if norm in ("float64", "f64", "double", "fp64"):
        return Precision(
            name="float64",
            wp_float=wp.float64,
            wp_vec3=wp.vec3d,
            wp_mat33=wp.mat33d,
            np_float=np.float64,
            eps=1e-12,
        )
    if norm in ("float32", "f32", "single", "fp32"):
        return Precision(
            name="float32",
            wp_float=wp.float32,
            wp_vec3=wp.vec3f,
            wp_mat33=wp.mat33f,
            np_float=np.float32,
            eps=1e-6,
        )
    raise ValueError(
        f"Unsupported precision {name!r}. Expected 'float64' or 'float32'."
    )


def get_precision(name: str | None = None) -> Precision:
    """Return active Precision from argument or MINIEXP_PRECISION env var (default float64)."""
    if name is None:
        name = os.environ.get("MINIEXP_PRECISION", "float64")
    return _build_precision(name)


# Module-level aliases reflecting MINIEXP_PRECISION at import time
_DEFAULT_PREC = get_precision()
PRECISION_NAME: str = _DEFAULT_PREC.name
WP_FLOAT = _DEFAULT_PREC.wp_float
WP_VEC3 = _DEFAULT_PREC.wp_vec3
WP_MAT33 = _DEFAULT_PREC.wp_mat33
NP_FLOAT = _DEFAULT_PREC.np_float


_WARP_INITIALIZED = False


def ensure_warp_init() -> None:
    """Initialize Warp runtime once per process."""
    global _WARP_INITIALIZED
    if not _WARP_INITIALIZED:
        wp.init()
        _WARP_INITIALIZED = True


def select_device(device: str = "auto") -> str:
    """Select execution device ('auto' -> 'cuda:0' if available else 'cpu')."""
    ensure_warp_init()
    req = device.strip().lower()
    if req == "auto":
        return "cuda:0" if wp.is_cuda_available() else "cpu"
    if req == "cuda":
        if not wp.is_cuda_available():
            raise RuntimeError("CUDA device requested but not available.")
        return "cuda:0"
    available = {str(d) for d in wp.get_devices()}
    if req not in available:
        raise ValueError(
            f"Requested device {device!r} not in available devices: {sorted(available)}"
        )
    return req


@functools.lru_cache(maxsize=4)
def get_tensor_helpers(prec: Precision) -> dict[str, Any]:
    """Return precision-specialized Warp @wp.func 3x3 tensor helpers."""
    f_t = prec.wp_float
    m_t = prec.wp_mat33

    @wp.func
    def identity3() -> m_t:
        return wp.identity(n=3, dtype=f_t)

    @wp.func
    def sym3(a: m_t) -> m_t:
        return f_t(0.5) * (a + wp.transpose(a))

    @wp.func
    def skew3(a: m_t) -> m_t:
        return f_t(0.5) * (a - wp.transpose(a))

    @wp.func
    def dev3(a: m_t) -> m_t:
        third = f_t(1.0) / f_t(3.0)
        return a - (wp.trace(a) * third) * wp.identity(n=3, dtype=f_t)

    return {
        "identity3": identity3,
        "sym3": sym3,
        "skew3": skew3,
        "dev3": dev3,
    }
