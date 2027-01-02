# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant engine/source/constraints/general/rbody/rgbodfp.F,
# rgbodv.F, rbycor.F. Original OpenRadioss / OpenCourant work copyright
# Altair Engineering Inc., Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Global angular impulse followed by energy-preserving free rotation."""

import functools

import warp as wp

from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

STATUS_RIGID_NUMERICS = 13


@wp.kernel(enable_backward=False)
def rotate(
    reference: wp.array(dtype=wp.int32), mask: wp.array(dtype=wp.int32),
    inverse: wp.array(dtype=wp.mat33d), orientation: wp.array(dtype=wp.mat33d),
    previous: wp.array(dtype=wp.mat33d), torque: wp.array(dtype=wp.vec3d), momentum: wp.array(dtype=wp.vec3d),
    omega: wp.array(dtype=wp.vec3d), kick: wp.float64, dt: wp.float64,
    status: wp.array(dtype=wp.int32),
):
    b = wp.tid()
    if previous:
        previous[b] = orientation[b]
    if mask[reference[b]] & 56:
        return
    # Kick at the old configuration. Spatial L remains constant through
    # the drift. Midpoint Euler equations in body axes conserve both |L|
    # and rotational energy, including non-principal torque-free spin.
    angular = momentum[b] + kick * torque[b]
    basis = orientation[b]
    initial = wp.transpose(basis) * angular
    mid = initial
    half = wp.float64(0.5) * dt
    inv = inverse[b]
    scale = wp.length(initial)
    converged = bool(False)
    for iteration in range(32):
        trial = initial + half * wp.cross(mid, inv * mid)
        if wp.length(trial - mid) <= wp.float64(2.e-15) * scale:
            converged = True
            break
        mid = trial
    if not converged or wp.length(inv * mid) * dt > wp.float64(1.):
        wp.atomic_cas(status, 0, 0, STATUS_RIGID_NUMERICS)
        return
    # Cayley rotation transports the same midpoint angular momentum
    # and the entire material frame, including off-diagonal inertia.
    p = half * (inv * mid)
    z = wp.float64(0.)
    skew = wp.mat33d(z, -p[2], p[1], p[2], z, -p[0], -p[1], p[0], z)
    basis = basis + basis * ((wp.float64(2.) / (wp.float64(1.) + wp.dot(p, p))) * (skew + skew * skew))
    spin = basis * (inv * (wp.transpose(basis) * angular))
    if not wp.isfinite(spin) or not wp.isfinite(angular):
        wp.atomic_cas(status, 0, 0, STATUS_RIGID_NUMERICS)
        return
    orientation[b] = basis
    momentum[b] = angular
    omega[b] = spin


@functools.lru_cache(maxsize=2)
def contact_precision_kernel(prec: Precision):
    vec = prec.wp_vec3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def check_gap(
        packed: wp.array(dtype=wp.vec2i), limit: wp.array(dtype=wp.float64),
        x: wp.array(dtype=vec), status: wp.array(dtype=wp.int32),
    ):
        k = wp.tid()
        row = packed[k]
        point = wp.vec3d(x[row[0]])
        for j in range(3):
            if (row[1] & (1 << j)) != 0 and wp.abs(point[j]) > limit[k]:
                wp.atomic_cas(status, 0, 0, STATUS_RIGID_NUMERICS)

    return check_gap


@functools.lru_cache(maxsize=2)
def rigid_kernels(prec: Precision) -> tuple:
    vec = prec.wp_vec3

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def gather(
        refs: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int32),
        nodes: wp.array(dtype=wp.int32), arms: wp.array(dtype=wp.vec3d),
        orientation: wp.array(dtype=wp.mat33d), center: wp.array(dtype=wp.vec3d),
        kick_center: wp.array(dtype=wp.vec3d), nodal: wp.array(dtype=vec),
        force: wp.array(dtype=wp.vec3d), torque: wp.array(dtype=wp.vec3d),
        normal: wp.array(dtype=wp.vec3d),
        contact_force: wp.array(dtype=wp.vec3d), contact_torque: wp.array(dtype=wp.vec3d),
        status: wp.array(dtype=wp.int32), event_force: wp.array(dtype=wp.vec3d),
    ):
        b = wp.tid()
        ref = refs[b]
        resultant = wp.vec3d(nodal[ref])
        if event_force:
            resultant = event_force[ref]
        moment = wp.vec3d()
        cf = wp.vec3d()
        ct = wp.vec3d()
        # Fixed order gives one final conversion to nodal precision.
        for k in range(offsets[b], offsets[b + 1]):
            i = nodes[k]
            r = orientation[b] * arms[k]
            f = wp.vec3d(nodal[i])
            if event_force:
                f = event_force[i]
            resultant += f
            moment += wp.cross(r, f)
            if normal:
                cf += normal[i]
                ct += wp.cross(r, normal[i])
        force[b] = resultant
        torque[b] = moment
        contact_force[b] = cf
        contact_torque[b] = ct
        kick_center[b] = center[b]
        if event_force:
            # References are disjoint from all member lists, so the kick and
            # reaction consumers can share this unrounded resultant in place.
            event_force[ref] = resultant
        nodal[ref] = vec(resultant)
        if not wp.isfinite(nodal[ref]) or not wp.isfinite(moment) or not wp.isfinite(cf) or not wp.isfinite(ct):
            wp.atomic_cas(status, 0, 0, STATUS_RIGID_NUMERICS)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def specimen(
        dependent: wp.array(dtype=wp.int32), x: wp.array(dtype=vec),
        normal: wp.array(dtype=wp.vec3d), center: wp.array(dtype=wp.vec3d),
        resultant: wp.array(dtype=wp.vec3d), moment: wp.array(dtype=wp.vec3d),
    ):
        i = wp.tid()
        if dependent[i] == 0:
            wp.atomic_add(resultant, 0, normal[i])
            wp.atomic_add(moment, 0, wp.cross(wp.vec3d(x[i]) - center[0], normal[i]))

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def restore(
        refs: wp.array(dtype=wp.int32), owners: wp.array(dtype=wp.int32),
        nodes: wp.array(dtype=wp.int32), arms: wp.array(dtype=wp.vec3d),
        orientation: wp.array(dtype=wp.mat33d), omega: wp.array(dtype=wp.vec3d),
        x: wp.array(dtype=vec), v: wp.array(dtype=wp.vec3d), a: wp.array(dtype=wp.vec3d),
        residual: wp.array(dtype=vec), center: wp.array(dtype=wp.vec3d),
        kick: wp.float64, dt: wp.float64, tolerance: wp.array(dtype=wp.float64), previous: wp.array(dtype=wp.mat33d),
        external: wp.array(dtype=wp.vec3d), energy: wp.array(dtype=wp.float64), status: wp.array(dtype=wp.int32),
    ):
        k = wp.tid()
        b = owners[k]
        i = nodes[k]
        ref = refs[b]
        origin = wp.vec3d(x[ref])
        if residual:
            origin -= wp.vec3d(residual[ref])
        if k == 0 or owners[k - 1] != b:
            center[b] = origin
        r = orientation[b] * arms[k]
        point = origin + r
        v_exact = v[ref] + wp.cross(omega[b], r)
        if kick > wp.float64(0.):
            a[i] = (v_exact - v[i]) / kick
        if external:
            # Finite rotation moves a loaded material point along the chord.
            # Its end tangent dt*(omega x r) differs even for steady spin.
            dx = dt * v[ref] + (orientation[b] - previous[b]) * arms[k]
            work = wp.dot(external[i], dx)
            if work != wp.float64(0.):
                before = wp.atomic_add(energy, 2, work)
                if not wp.isfinite(before + work):
                    wp.atomic_cas(status, 0, 0, STATUS_RIGID_NUMERICS)
        x[i] = vec(point)
        if residual:
            residual[i] = vec(wp.vec3d(x[i]) - point)
        v[i] = v_exact
        # Contact and output consume packed coordinates. Reject a drift
        # that loses a lever arm even when all unpacked values are finite.
        error = (wp.vec3d(x[i]) - wp.vec3d(x[ref])) - r
        if (not wp.isfinite(x[i]) or not wp.isfinite(v[i]) or not wp.isfinite(a[i])
                or wp.length(error) > tolerance[b]):
            wp.atomic_cas(status, 0, 0, STATUS_RIGID_NUMERICS)

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def bound(
        nodes: wp.array(dtype=wp.int32), speed: wp.float64,
        start: wp.array(dtype=wp.vec3d), predicted: wp.array(dtype=wp.vec3d), bounds: wp.array(dtype=wp.vec2d),
    ):
        i = nodes[wp.tid()]
        # A sweep interpolates its endpoints with h/H. Two signed extrema
        # there would miss a constant approach at one end of that interval.
        start[i] = wp.vec3d()
        predicted[i] = wp.vec3d()
        bounds[i] = wp.vec2d(wp.float64(0.), speed)

    return gather, specimen, restore, bound
