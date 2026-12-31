# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant engine/source/interfaces/interf/i2for3.F (I2MOM3N)
# and engine/source/interfaces/interf/i2vit3.F (I2ROT3).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.
"""Spatial angular increments for shell ties with a fixed local lever arm."""

import functools

import warp as wp

from miniexp.contact._status import report_contact_error
from miniexp.contact._tied_kernels import STATUS_TIED_NUMERICS
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


@wp.func
def _spatial_increment(w: wp.vec3d, dt: wp.float64):
    """Exponential of a spatial spin and its half-angle chord factors."""
    half_dt = wp.float64(0.5) * dt
    angle = half_dt * wp.length(w)
    sinc = wp.float64(1.0)
    if angle != wp.float64(0.0):
        sinc = wp.sin(angle) / angle
    cosine = wp.cos(angle)
    return wp.quatd((half_dt * sinc) * w, cosine), sinc, cosine


@functools.lru_cache(maxsize=2)
def rotational_tied_kernels(prec: Precision) -> tuple:
    vec = prec.wp_vec3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def collect_moment(
        secondary: wp.array(dtype=wp.int32), arm: wp.array(dtype=wp.vec3d),
        saved_force: wp.array(dtype=wp.vec3d), moment: wp.array(dtype=vec),
        saved_moment: wp.array(dtype=wp.vec3d),
    ):
        row = wp.tid()
        node = secondary[row]
        saved_moment[row] = wp.vec3d(moment[node]) + wp.cross(arm[row], saved_force[row])
        moment[node] = vec()

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def rotate(
        secondary: wp.array(dtype=wp.int32), main: wp.array2d(dtype=wp.int32),
        weights: wp.array2d(dtype=wp.float64), saved: wp.array(dtype=wp.vec3d),
        x: wp.array(dtype=vec), v: wp.array(dtype=vec), a: wp.array(dtype=vec),
        dt: wp.float64, work: wp.array(dtype=wp.float64),
        residual: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32),
        omega: wp.array(dtype=vec), alpha: wp.array(dtype=vec),
        initial_arm: wp.array(dtype=wp.vec3d), arm: wp.array(dtype=wp.vec3d),
        rotation: wp.array(dtype=wp.quatd), normal: wp.array(dtype=wp.vec3d),
        saved_moment: wp.array(dtype=wp.vec3d), arm_tolerance: wp.float64,
    ):
        row = wp.tid()
        node = secondary[row]
        xp = wp.vec3d()
        vp = wp.vec3d()
        ap = wp.vec3d()
        w = wp.vec3d()
        al = wp.vec3d()
        for k in range(4):
            j = main[row, k]
            h = weights[row, k]
            xp += h * wp.vec3d(x[j])
            vp += h * wp.vec3d(v[j])
            ap += h * wp.vec3d(a[j])
            w += h * wp.vec3d(omega[j])
            al += h * wp.vec3d(alpha[j])

        # Spatial rates multiply on the left. Evaluate the exponential in
        # double precision and always rotate the original arm to bound drift.
        half = wp.float64(0.5)
        dq, sinc, cosine = _spatial_increment(w, dt)
        q = wp.normalize(dq * rotation[row])
        old = arm[row]
        current = wp.quat_rotate(q, initial_arm[row])
        director = wp.quat_rotate(q, normal[row])
        # A reversal relative to the material director or a collapsed corner
        # invalidates the four-node interpolation even at a nonzero total area.
        for k in range(4):
            xk = wp.vec3d(x[main[row, k]])
            next_edge = wp.vec3d(x[main[row, (k + 1) % 4]]) - xk
            prev_edge = wp.vec3d(x[main[row, (k + 3) % 4]]) - xk
            jac = wp.dot(wp.cross(next_edge, prev_edge), director)
            if not wp.isfinite(jac) or jac <= wp.float64(0.0):
                report_contact_error(status, STATUS_TIED_NUMERICS)
                return

        # The staggered velocity is the chord divided by dt. Rodrigues in
        # half-angle form avoids subtracting nearly equal arms as dt -> 0.
        # HALF belongs to the chord's second term in its time expansion.
        # The instantaneous acceleration has the full centripetal term.
        tangent = wp.cross(w, old)
        radial = wp.cross(w, tangent)
        chord = (sinc * cosine) * tangent + (half * dt * sinc * sinc) * radial
        x_new = xp + current
        v_new = vp + chord
        a_new = ap + wp.cross(al, old) + radial
        # Reconstruct the stored arm after the addition and precision cast.
        # Comparing x_new to its cast alone misses loss in double addition.
        packed = vec(x_new)
        arm_error = (wp.vec3d(packed) - xp) - current
        radius = wp.length(initial_arm[row])
        if radius > wp.float64(0.0) and wp.length(arm_error) > arm_tolerance * radius:
            report_contact_error(status, STATUS_TIED_NUMERICS)
            return
        x[node] = packed
        v[node] = vec(v_new)
        a[node] = vec(a_new)
        omega[node] = vec(w)
        alpha[node] = vec(al)
        rotation[row] = q
        arm[row] = current

        # Power of H^T(F,M+r x F) less secondary power using actual drift.
        # The lever-arm moment uses r at the force evaluation, while the
        # secondary displacement follows a finite chord over the whole step.
        ms = saved_moment[row] - wp.cross(old, saved[row])
        dw = dt * (wp.dot(saved[row], vp + tangent - wp.vec3d(v[node]))
                   + wp.dot(ms, w - wp.vec3d(omega[node])))
        prior = wp.atomic_add(work, 0, dw)
        rx = wp.length(x_new - wp.vec3d(x[node]))
        rv = wp.length(v_new - wp.vec3d(v[node]))
        if (not wp.isfinite(rx) or not wp.isfinite(rv) or not wp.isfinite(prior + dw)
                or not wp.isfinite(a[node]) or not wp.isfinite(omega[node]) or not wp.isfinite(alpha[node])):
            report_contact_error(status, STATUS_TIED_NUMERICS)
            return
        wp.atomic_max(residual, 0, rx)
        wp.atomic_max(residual, 1, rv)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def check_corners(
        cells: wp.array2d(dtype=wp.int32), x: wp.array(dtype=vec),
        omega: wp.array(dtype=vec), dt: wp.float64, directors: wp.array(dtype=wp.vec3d),
        status: wp.array(dtype=wp.int32),
    ):
        # This pass follows restoration of all dependent spins. The spatial
        # spin at the shell center has four equal interpolation weights.
        i = wp.tid()
        w = wp.vec3d()
        for k in range(4):
            w += wp.float64(0.25) * wp.vec3d(omega[cells[i, k]])
        dq, sinc, cosine = _spatial_increment(w, dt)
        director = wp.normalize(wp.quat_rotate(dq, directors[i]))
        # A whole reversal flips every corner together with the diagonals.
        # Only the independently transported material normal detects it.
        d02 = wp.vec3d(x[cells[i, 2]]) - wp.vec3d(x[cells[i, 0]])
        d13 = wp.vec3d(x[cells[i, 3]]) - wp.vec3d(x[cells[i, 1]])
        normal = wp.cross(d02, d13)
        orientation = wp.dot(normal, director)
        if not wp.isfinite(orientation) or orientation <= wp.float64(0.0):
            report_contact_error(status, STATUS_TIED_NUMERICS)
            return
        for k in range(4):
            corner = wp.vec3d(x[cells[i, k]])
            edge1 = wp.vec3d(x[cells[i, (k + 1) % 4]]) - corner
            edge2 = wp.vec3d(x[cells[i, (k + 3) % 4]]) - corner
            signed = wp.dot(wp.cross(edge1, edge2), normal)
            if not wp.isfinite(signed) or signed <= wp.float64(0.0):
                report_contact_error(status, STATUS_TIED_NUMERICS)
                return
        directors[i] = director

    return collect_moment, rotate, check_corners
