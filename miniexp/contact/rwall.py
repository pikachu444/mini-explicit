# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/constraints/general/rwall/rgwall.F
#   - engine/source/constraints/general/rwall/rgwalc.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Planar rigid wall kinematic constraint (OpenCourant /RWALL/PLANE).

Enforces `(x_new - origin) . normal >= 0` on slave nodes during Step 6 of the
explicit cycle (before leapfrog update), projecting onto the admissible free-DOF
subspace defined by `bc_mask`, with optional Coulomb friction.
"""

import functools
from typing import Any

import numpy as np
import warp as wp

from miniexp.model import RigidWall
from miniexp.precision import Precision


@functools.lru_cache(maxsize=4)
def _get_rwall_kernel(prec: Precision) -> Any:
    f_t = prec.wp_float
    vec3_t = prec.wp_vec3

    @wp.kernel
    def apply_rwall_plane(
        slave_nodes: wp.array(dtype=wp.int32),
        x: wp.array(dtype=vec3_t),
        v: wp.array(dtype=vec3_t),
        a: wp.array(dtype=vec3_t),
        mass: wp.array(dtype=f_t),
        bc_mask: wp.array(dtype=wp.int32),
        p0: vec3_t,
        normal: vec3_t,
        mu: f_t,
        radius_sq: f_t,
        use_radius: wp.int32,
        dt_half: f_t,
        dt: f_t,
    ):
        tid = wp.tid()
        nid = slave_nodes[tid]
        m = mass[nid]
        if m <= f_t(0.0) or dt <= f_t(0.0) or dt_half <= f_t(0.0):
            return

        mask = bc_mask[nid]
        xi = x[nid]
        vi = v[nid]
        ai = a[nid]

        # Predict admissible trial velocity respecting fixed-DOF BCs
        vx_tr = f_t(0.0) if (mask & 1) != 0 else vi[0] + dt_half * ai[0]
        vy_tr = f_t(0.0) if (mask & 2) != 0 else vi[1] + dt_half * ai[1]
        vz_tr = f_t(0.0) if (mask & 4) != 0 else vi[2] + dt_half * ai[2]
        v_tr = vec3_t(vx_tr, vy_tr, vz_tr)
        x_tr = xi + dt * v_tr

        rel = x_tr - p0
        d = wp.dot(rel, normal)
        if d >= f_t(0.0):
            return

        if use_radius != 0:
            rel_t = rel - d * normal
            if wp.dot(rel_t, rel_t) > radius_sq:
                return

        # Project normal onto free-DOF subspace so fixed BCs cannot undo correction
        nx_f = f_t(0.0) if (mask & 1) != 0 else normal[0]
        ny_f = f_t(0.0) if (mask & 2) != 0 else normal[1]
        nz_f = f_t(0.0) if (mask & 4) != 0 else normal[2]
        n_free = vec3_t(nx_f, ny_f, nz_f)
        nf_sq = wp.dot(n_free, n_free)
        if nf_sq <= f_t(1e-24):
            return

        # Choose free-DOF normal impulse alpha * n_free so:
        #   dot(xi + dt * (v_tr + alpha * n_free) - p0, normal) == 0
        # => alpha = -d / (dt * nf_sq)
        alpha = -d / (dt * nf_sq)
        if alpha <= f_t(0.0):
            return

        dv = alpha * n_free
        # Physical normal reaction impulse multiplier is alpha (NOT alpha * |n_free|),
        # because R_wall = m * alpha * n projects onto free DOFs as m * alpha * n_free.
        dv_n_mag = alpha

        # Optional Coulomb friction (stick-slip) restricted to free DOFs
        if mu > f_t(0.0):
            vn_tr = wp.dot(v_tr, normal)
            vt_raw = v_tr - vn_tr * normal
            vtx = f_t(0.0) if (mask & 1) != 0 else vt_raw[0]
            vty = f_t(0.0) if (mask & 2) != 0 else vt_raw[1]
            vtz = f_t(0.0) if (mask & 4) != 0 else vt_raw[2]
            v_t = vec3_t(vtx, vty, vtz)
            # Remove component along n_free to keep normal gap exact
            v_t = v_t - (wp.dot(v_t, n_free) / nf_sq) * n_free
            v_t_mag = wp.length(v_t)
            if v_t_mag > f_t(0.0):
                dv_t_max = mu * dv_n_mag
                scale = wp.min(f_t(1.0), dv_t_max / v_t_mag)
                dv = dv - scale * v_t

        a[nid] = ai + dv / dt_half

    return apply_rwall_plane


class RigidWallHandler:
    """Device-resident planar rigid wall constraint handler."""

    def __init__(
        self, rw: RigidWall, num_nodes: int, device: str, prec: Precision
    ) -> None:
        self.rw = rw
        self.device = device
        self.prec = prec
        self._kernel = _get_rwall_kernel(prec)

        if rw.node_indices is None:
            sidx = np.arange(num_nodes, dtype=np.int32)
        else:
            # Deduplicate slave node indices to prevent concurrent RMW races
            sidx = np.ascontiguousarray(np.unique(rw.node_indices), dtype=np.int32)
        self.slave_nodes = wp.array(sidx, dtype=wp.int32, device=device)
        self.n_slaves = int(sidx.shape[0])

        n_vec = np.asarray(rw.normal, dtype=np.float64)
        n_vec = n_vec / np.linalg.norm(n_vec)
        vec3_t = prec.wp_vec3
        self.p0 = vec3_t(float(rw.origin[0]), float(rw.origin[1]), float(rw.origin[2]))
        self.normal = vec3_t(float(n_vec[0]), float(n_vec[1]), float(n_vec[2]))
        self.mu = prec.wp_float(float(rw.friction))
        if rw.radius is not None and rw.radius > 0.0:
            self.use_radius = 1
            self.radius_sq = prec.wp_float(float(rw.radius) ** 2)
        else:
            self.use_radius = 0
            self.radius_sq = prec.wp_float(0.0)

    def apply(
        self,
        x: Any,
        v: Any,
        a: Any,
        mass: Any,
        bc_mask: Any,
        dt_half: float,
        dt: float,
        energy_buf: Any,
    ) -> None:
        if self.n_slaves == 0:
            return
        f_t = self.prec.wp_float
        wp.launch(
            self._kernel,
            dim=self.n_slaves,
            inputs=[
                self.slave_nodes,
                x,
                v,
                a,
                mass,
                bc_mask,
                self.p0,
                self.normal,
                self.mu,
                self.radius_sq,
                self.use_radius,
                f_t(dt_half),
                f_t(dt),
            ],
            device=self.device,
        )
