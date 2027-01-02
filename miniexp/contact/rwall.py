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

Energy & reaction impulse accounting (float64):
  - Work per wall uses `v_mid = 0.5 * (v_start + v_new)` where `v_start` is the
    pre-wall BC-projected velocity (tracked sequentially across multiple walls via
    an optional `v_wall_ref` buffer) and `v_new = v_tr + dv`.
    - Normal impact work `dW_n = m * dot(dv_n, v_mid)` -> `energy_buf[3]`
    - Frictional dissipation `dW_t = m * dot(dv_t, v_mid)` -> `energy_buf[4]`
    Note: OpenCourant's unfiltered sliding branch (`rgwall.F:475-513`) computes
    tangential work using pre-friction projected velocity rather than midpoint
    velocity; this module uses `v_mid` (exact for single walls, unloaded
    sequential multi-walls, and loaded orthogonal multi-walls; general loaded
    non-orthogonal sequential projections remain Gauss-Seidel order-dependent).
  - Cumulative physical wall reaction impulses:
    - `J_n = sum(m * alpha * normal)` (true wall normal reaction, NOT conflated
      with fixed-DOF support reactions)
    - `J_t = sum(m * dv_t)` (recorded for both stick and slip, even when `dW_t = 0`)

Known limitation: when multiple non-orthogonal rigid walls share slave nodes,
applying them sequentially is a Gauss-Seidel projection whose final position
and impulse depend on wall ordering. Simultaneous multi-wall LCP projection is
outside the current M1 scope.
"""

import functools
from typing import Any, Optional

import numpy as np
import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.model import RigidWall
from miniexp.precision import Precision
from miniexp.contact._status import report_contact_error


def _walls_coupled(a: RigidWall, b: RigidWall, bc_mask: np.ndarray) -> bool:
    """Check global and free-DOF normals only on shared slave nodes."""
    i, j = a.node_indices, b.node_indices
    shared = j if i is None else i if j is None else np.intersect1d(i, j)
    masks = bc_mask if shared is None else bc_mask[shared]
    if not masks.size:
        return False
    normals = np.array([a.normal, b.normal], dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    if abs(np.dot(*normals)) > 1e-6:
        return True
    # Removing a constrained component can destroy global orthogonality.
    for mask in np.unique(masks):
        if mask:
            u, v = normals[:, (mask & np.array([1, 2, 4])) == 0]
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu > 1e-12 and nv > 1e-12 and abs(u @ v) / (nu * nv) > 1e-6:
                return True
    return False


@functools.lru_cache(maxsize=2)
def _get_wall_sweep_kernel(prec: Precision) -> Any:
    V = prec.wp_vec3
    F = prec.wp_float
    D = wp.float64

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def bound_wall_projection(
        nodes: wp.array(dtype=wp.int32), x: wp.array(dtype=V), mass: wp.array(dtype=D),
        bc: wp.array(dtype=wp.int32), start: wp.array(dtype=wp.vec3d), predicted: wp.array(dtype=wp.vec3d),
        horizon: wp.array(dtype=F), p0_hi: V, p0_lo: V, normal: wp.vec3d, mu: D, use_radius: int, radius_sq: D,
        bounds: wp.array(dtype=wp.vec2d), status: wp.array(dtype=wp.int32), drift_error: wp.array(dtype=V),
    ):
        # Enclose the correction from apply_rwall_plane for *every* h <= H.
        # Testing the projection at H alone misses earlier wall impacts.
        i = nodes[wp.tid()]
        if mass[i] <= D(0.0):
            return
        free = wp.vec3d(normal)
        for j in range(3):
            if (bc[i] & (1 << j)) != 0:
                free[j] = D(0.0)
        q = wp.dot(free, free)
        if q <= D(1.e-24):
            return
        rel = wp.vec3d(x[i]) - wp.vec3d(p0_hi)
        if drift_error:
            rel -= wp.vec3d(drift_error[i]) - wp.vec3d(p0_lo)
        gap = wp.dot(rel, normal)
        closing = -wp.min(wp.dot(free, start[i]), wp.dot(free, predicted[i]))
        # Previous walls can already have changed displacement by P + h V.
        # Penetration / q multiplies the free normal. Orthogonal Coulomb
        # slip is bounded by mu times that multiplier. A radius cutoff can
        # only remove a correction, so the same envelope covers that branch.
        prior = bounds[i]
        nf = wp.sqrt(q)
        speed = wp.max(D(0.0), closing + nf * prior[1])
        remaining = gap - nf * prior[0]
        if remaining >= speed * D(horizon[0]):
            return
        if use_radius != 0:
            # Exclude the disk only if no candidate drift (including prior
            # wall corrections) can reach it. Being behind the infinite
            # plane outside that disk does not impose an initial correction.
            radial = wp.length(rel - gap * normal)
            vmax = wp.max(wp.length(start[i]), wp.length(predicted[i]))
            reach = prior[0] + D(horizon[0]) * (prior[1] + vmax)
            if radial > wp.sqrt(radius_sq) + reach:
                return
        factor = wp.sqrt(q + mu * mu) / q
        extra = wp.vec2d(wp.max(D(0.0), -remaining), speed)
        bounds[i] = prior + factor * extra
        if not wp.isfinite(bounds[i]):
            report_contact_error(status, 7)

    return bound_wall_projection


@functools.lru_cache(maxsize=4)
def _get_rwall_kernel(prec: Precision) -> Any:
    vec3_t = prec.wp_vec3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def apply_rwall_plane(
        slave_nodes: wp.array(dtype=wp.int32),
        x: wp.array(dtype=vec3_t),
        v: wp.array(dtype=wp.vec3d),
        v_ref: wp.array(dtype=wp.vec3d),
        use_v_ref: wp.int32,
        a: wp.array(dtype=wp.vec3d),
        mass: wp.array(dtype=wp.float64),
        bc_mask: wp.array(dtype=wp.int32),
        p0_hi: vec3_t,
        p0_lo: vec3_t,
        normal: wp.vec3d,
        mu: wp.float64,
        radius_sq: wp.float64,
        use_radius: wp.int32,
        dt_half: wp.float64,
        dt: wp.float64,
        energy_buf: wp.array(dtype=wp.float64),
        normal_impulse: wp.array(dtype=wp.vec3d),
        friction_impulse: wp.array(dtype=wp.vec3d),
        drift_error: wp.array(dtype=vec3_t),
    ):
        tid = wp.tid()
        nid = slave_nodes[tid]
        m = mass[nid]
        if not (m > wp.float64(0.0)) or dt <= wp.float64(0.0) or dt_half <= wp.float64(0.0):
            return

        mask = bc_mask[nid]
        vi = v[nid]
        ai = a[nid]

        # Predict admissible trial velocity respecting fixed-DOF BCs
        v_src = v_ref[nid] if use_v_ref != 0 else vi
        v_start = wp.vec3d(
            wp.float64(0.0) if (mask & 1) != 0 else v_src[0],
            wp.float64(0.0) if (mask & 2) != 0 else v_src[1],
            wp.float64(0.0) if (mask & 4) != 0 else v_src[2],
        )
        vx_tr = wp.float64(0.0) if (mask & 1) != 0 else vi[0] + dt_half * ai[0]
        vy_tr = wp.float64(0.0) if (mask & 2) != 0 else vi[1] + dt_half * ai[1]
        vz_tr = wp.float64(0.0) if (mask & 4) != 0 else vi[2] + dt_half * ai[2]
        v_tr = wp.vec3d(vx_tr, vy_tr, vz_tr)
        # Cancel the common origin before adding a potentially sub-ulp drift.
        rel0 = wp.vec3d(x[nid]) - wp.vec3d(p0_hi)
        if drift_error:
            rel0 -= wp.vec3d(drift_error[nid]) - wp.vec3d(p0_lo)
        rel = rel0 + dt * v_tr
        d = wp.dot(rel, normal)
        if d >= wp.float64(0.0):
            return

        if use_radius != 0:
            rel_t = rel - d * normal
            if wp.dot(rel_t, rel_t) > radius_sq:
                return

        # Project normal onto free-DOF subspace so fixed BCs cannot undo correction
        nx_f = wp.float64(0.0) if (mask & 1) != 0 else normal[0]
        ny_f = wp.float64(0.0) if (mask & 2) != 0 else normal[1]
        nz_f = wp.float64(0.0) if (mask & 4) != 0 else normal[2]
        n_free = wp.vec3d(nx_f, ny_f, nz_f)
        nf_sq = wp.dot(n_free, n_free)
        if nf_sq <= wp.float64(1e-24):
            return

        # Choose free-DOF normal impulse alpha * n_free so:
        #   dot(rel0 + dt * (v_tr + alpha * n_free), normal) == 0
        # => alpha = -d / (dt * nf_sq)
        alpha = -d / (dt * nf_sq)
        if alpha <= wp.float64(0.0):
            return

        dv_n = alpha * n_free
        # Physical normal reaction impulse multiplier is alpha (NOT alpha * |n_free|),
        # because R_wall = m * alpha * n projects onto free DOFs as m * alpha * n_free.
        dv_n_mag = alpha

        # Optional Coulomb friction (stick-slip) restricted to free DOFs
        dv_t = wp.vec3d()
        has_fric_imp = wp.int32(0)
        if mu > wp.float64(0.0):
            vn_tr = wp.dot(v_tr, normal)
            vt_raw = v_tr - vn_tr * normal
            vtx = wp.float64(0.0) if (mask & 1) != 0 else vt_raw[0]
            vty = wp.float64(0.0) if (mask & 2) != 0 else vt_raw[1]
            vtz = wp.float64(0.0) if (mask & 4) != 0 else vt_raw[2]
            v_t = wp.vec3d(vtx, vty, vtz)
            # Remove component along n_free to keep normal gap exact
            v_t = v_t - (wp.dot(v_t, n_free) / nf_sq) * n_free
            v_t_mag = wp.length(v_t)
            if v_t_mag > wp.float64(0.0):
                dv_t_max = mu * dv_n_mag
                scale = wp.min(wp.float64(1.0), dv_t_max / v_t_mag)
                dv_t = -scale * v_t
                has_fric_imp = wp.int32(1)

        dv = dv_n + dv_t
        a[nid] = ai + dv / dt_half
        v_new = v_tr + dv
        if use_v_ref != 0:
            # Track ONLY wall impulse velocity increments (never bake dt_half*a_i into v_ref)
            v_ref[nid] = v_start + dv

        v_mid = wp.float64(0.5) * v_start + wp.float64(0.5) * v_new
        root_m = wp.sqrt(m)
        wp.atomic_add(energy_buf, 3, wp.dot(root_m * dv_n, root_m * v_mid))

        # Physical wall normal reaction impulse is m * alpha * normal (not conflated with BC support)
        wp.atomic_add(normal_impulse, 0, m * alpha * normal)
        if has_fric_imp != 0:
            wp.atomic_add(energy_buf, 4, wp.dot(root_m * dv_t, root_m * v_mid))
            wp.atomic_add(friction_impulse, 0, m * dv_t)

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
        # Mirror Solver's coordinate packing so coincident nodes have zero gap.
        p0_f64 = np.asarray(rw.origin, dtype=np.float64)
        p0_hi = p0_f64.astype(prec.np_float)
        p0_lo = np.zeros_like(p0_hi)
        if prec.name == "float32":
            np.subtract(p0_hi, p0_f64, out=p0_lo, dtype=np.float64)
            np.nextafter(p0_lo, np.float32(0.), out=p0_lo, where=p0_hi - p0_lo != p0_hi)
        self.p0_hi = prec.wp_vec3(*p0_hi)
        self.p0_lo = prec.wp_vec3(*p0_lo)
        self.normal = wp.vec3d(float(n_vec[0]), float(n_vec[1]), float(n_vec[2]))
        self.mu = wp.float64(float(rw.friction))
        if rw.radius is not None and rw.radius > 0.0:
            self.use_radius = 1
            self.radius_sq = wp.float64(float(rw.radius) ** 2)
        else:
            self.use_radius = 0
            self.radius_sq = wp.float64(0.0)

        self.normal_impulse = wp.zeros(1, dtype=wp.vec3d, device=device)
        self.friction_impulse = wp.zeros(1, dtype=wp.vec3d, device=device)

    def get_reaction_impulses(self) -> tuple[np.ndarray, np.ndarray]:
        """Return independent float64 copies of (normal_impulse, friction_impulse)."""
        jn = np.array(self.normal_impulse.numpy()[0], dtype=np.float64, copy=True)
        jt = np.array(self.friction_impulse.numpy()[0], dtype=np.float64, copy=True)
        return jn, jt

    def bound_projection(
        self, x: wp.array, mass: wp.array, bc: wp.array, start: wp.array, predicted: wp.array,
        horizon: wp.array, bounds: wp.array, status: wp.array, drift_error: Optional[wp.array] = None,
    ) -> None:
        """Predict the wall's contribution without applying or recording an impulse."""
        if self.n_slaves:
            wp.launch(
                _get_wall_sweep_kernel(self.prec), dim=self.n_slaves, device=self.device,
                inputs=[self.slave_nodes, x, mass, bc, start, predicted, horizon,
                        self.p0_hi, self.p0_lo, self.normal, self.mu, self.use_radius, self.radius_sq,
                        bounds, status, drift_error],
            )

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
        v_ref: Optional[Any] = None,
        drift_error: Optional[wp.array] = None,
    ) -> None:
        if self.n_slaves == 0:
            return
        use_ref = 1 if v_ref is not None else 0
        v_ref_arr = v_ref if v_ref is not None else v
        wp.launch(
            self._kernel,
            dim=self.n_slaves,
            inputs=[
                self.slave_nodes,
                x,
                v,
                v_ref_arr,
                use_ref,
                a,
                mass,
                bc_mask,
                self.p0_hi,
                self.p0_lo,
                self.normal,
                self.mu,
                self.radius_sq,
                self.use_radius,
                wp.float64(dt_half),
                wp.float64(dt),
                energy_buf,
                self.normal_impulse,
                self.friction_impulse,
                drift_error,
            ],
            device=self.device,
        )
