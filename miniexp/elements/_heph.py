# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Elastic HEPH for one-point bricks and triangular prisms, following OpenCourant
engine/source/elements/solid/solide/{srepiso3,sortho3,srcoor3}.F and
engine/source/elements/solid/solidez/{szderi3,szhour3,szforc3}.F and
engine/source/elements/solid/solide6z/{s6zrcoor3,s6zhourg3}.F90.
Original work copyright Altair Engineering Inc., Siemens (2026) and
OpenCourant contributors, AGPL v3.
"""

import functools
from typing import Any, Dict

import warp as wp

from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


def _make_prop_struct(prec: Precision) -> Any:
    f_t = prec.wp_float

    @wp.struct
    class StabilizedSolidParams:
        hg_visc: f_t
        hg_stiff: f_t
        q1_quad: f_t
        q2_lin: f_t
        vol_min_ratio: f_t

    return StabilizedSolidParams


_PROP_STRUCT_CACHE: Dict[str, Any] = {}


def _get_prop_struct(prec: Precision) -> Any:
    if prec.name not in _PROP_STRUCT_CACHE:
        _PROP_STRUCT_CACHE[prec.name] = _make_prop_struct(prec)
    return _PROP_STRUCT_CACHE[prec.name]


@functools.lru_cache(maxsize=2)
def make_modal_signs(prec: Precision):
    f_t = prec.wp_float

    @wp.func
    def gamma_base(alpha: wp.int32, a: wp.int32) -> f_t:
        if alpha == 0:
            if a == 0 or a == 1 or a == 6 or a == 7:
                return f_t(1.0)
            return f_t(-1.0)
        elif alpha == 1:
            if a == 0 or a == 3 or a == 5 or a == 6:
                return f_t(1.0)
            return f_t(-1.0)
        elif alpha == 2:
            if (a % 2) == 0:
                return f_t(1.0)
            return f_t(-1.0)
        else:
            if a == 1 or a == 3 or a == 4 or a == 6:
                return f_t(1.0)
            return f_t(-1.0)

    return gamma_base


@functools.lru_cache(maxsize=4)
def make_heph(prec: Precision, gamma_base, wedge: bool = False):
    scalar, vec = prec.wp_float, prec.wp_vec3
    # Construct the native decimal in the selected precision before Warp
    # can round a Python float expression to float32.
    viscosity = wp.constant(scalar(0.00666666667 * 0.25 * 0.1))
    Modes = wp.types.matrix(shape=(4, 3), dtype=scalar)
    History = wp.types.vector(length=12, dtype=scalar)
    Projection = wp.types.matrix(shape=(4, 8), dtype=scalar)
    Nodes = wp.types.matrix(shape=(8, 3), dtype=scalar)

    @wp.func
    def basis(a: vec, b: vec, c: vec, d: vec):
        # The scaled Jacobian columns are four times the edge vectors.
        r = (a + d) - (b + c)
        s = (a + b) - (c + d)
        t = (a + d) + (b + c)
        return r, s, t

    @wp.func
    def center(x0: vec, x1: vec, x2: vec, x3: vec, x4: vec, x5: vec, x6: vec, x7: vec):
        r, s, t = basis(x6 - x0, x7 - x1, x4 - x2, x5 - x3)
        det = wp.dot(r, wp.cross(s, t))
        inv = scalar(0.0)
        if det > scalar(0.0):
            inv = scalar(1.0) / det
        u = inv * wp.cross(s, t)
        v = inv * wp.cross(t, r)
        w = inv * wp.cross(r, s)
        return det / scalar(64.0), -u-v-w, u-v-w, u+v-w, -u+v-w, -u-v+w, u-v+w, u+v+w, -u+v+w

    @wp.func
    def axes(r: vec, s: vec, t: vec):
        # SREPISO3 orders columns y,z,x before SORTHO3's three iterations.
        y, z, x = wp.normalize(s), wp.normalize(t), wp.normalize(r)
        for k in range(3):
            yn = wp.normalize(y + wp.cross(z, x))
            zn = wp.normalize(z + wp.cross(x, y))
            x = wp.normalize(x + wp.cross(y, z))
            y, z = yn, zn
        x = wp.normalize(wp.cross(y, z))
        z = wp.cross(x, y)
        return wp.matrix_from_rows(x, y, z), vec(wp.dot(x, r), wp.dot(y, s), wp.dot(z, t))

    @wp.func
    def couple(q: Modes, j: vec, nu: scalar):
        # q[mode, component] is FHOURT. The symmetric operator also supplies
        # a row-sum upper bound on its spectral radius for the Courant test.
        n1 = scalar(2.0) / (scalar(1.0) - nu)
        n2 = nu * n1
        n3 = scalar(2.0) * (scalar(1.0) + nu) / scalar(3.0)
        h = vec(j[1]*j[2]/j[0], j[0]*j[2]/j[1], j[0]*j[1]/j[2])
        out = Modes()
        bound = scalar(0.0)
        for a in range(3):
            b, c = (a+1)%3, (a+2)%3
            out[a, a] = (h[b]+h[c])*q[a, a] + j[c]*q[b, b] + j[b]*q[c, c]
            out[b, a] = n1*h[a]*q[b, a] + n2*j[c]*q[a, b]
            out[c, a] = n1*h[a]*q[c, a] + n2*j[b]*q[a, c]
            out[3, a] = n3*h[a]*q[3, a]
            bound = wp.max(bound, h[b]+h[c]+j[b]+j[c])
            bound = wp.max(bound, n1*h[a] + wp.abs(n2)*wp.max(j[b], j[c]))
        return out, bound

    @wp.func
    def local_node(i: wp.int32):
        # S6ZHOUR3 uses the virtual brick 1,2,3,3,4,5,6,6 only for modes.
        if wp.static(wedge):
            return 3 * (i // 4) + wp.min(i % 4, 2)
        return i

    @wp.func
    def stabilize(
        e: wp.int32, conn: wp.array2d(dtype=wp.int32),
        x: wp.array(dtype=vec), v: wp.array(dtype=wp.vec3d),
        history: wp.array2d(dtype=scalar), dt: scalar, shear: scalar,
        nu: scalar, rho: scalar, speed: scalar, length: scalar,
        b0: vec, b1: vec, b2: vec, b3: vec,
    ):
        r, s, t = basis(x[conn[e, local_node(6)]] - x[conn[e, local_node(0)]], x[conn[e, local_node(7)]] - x[conn[e, local_node(1)]],
                        x[conn[e, local_node(4)]] - x[conn[e, local_node(2)]], x[conn[e, local_node(5)]] - x[conn[e, local_node(3)]])
        frame, j = axes(r, s, t)
        if not (j[0] > scalar(0.0) and j[1] > scalar(0.0) and j[2] > scalar(0.0)):
            return Nodes(), wp.float64(0.0), scalar(-1.0), scalar(0.0), scalar(0.0), History()
        # hm_read_prop14.F:357 Dn=0.1, IHKT=1. FCL has units of mass/(length*time).
        damping = viscosity * rho * length * speed
        eighth = scalar(0.125)
        gradients = wp.matrix_from_rows(b0, b1, b2, b3, -b2, -b3, -b0, -b1)
        projection = Projection()
        rate = Modes()
        previous = Modes()
        updated = Modes()
        # Only the caller can validate the combined forces and stable step.
        # Keep all trial history local until those final checks succeed.
        candidate = History()
        distortion2 = scalar(0.0)
        v0 = v[conn[e, 0]]
        for m in range(4):
            moment = vec(scalar(0.0))
            for a in range(8):
                moment = moment + (eighth * gamma_base(m, a)) * (x[conn[e, local_node(a)]] - x[conn[e, local_node(0)]])
            velocity = vec(scalar(0.0))
            for a in range(8):
                correction = wp.dot(gradients[a], moment)
                distortion2 += correction * correction
                projection[m, a] = eighth * gamma_base(m, a) - correction
                velocity = velocity + projection[m, a] * vec(v[conn[e, local_node(a)]] - v0)
            local = frame * velocity
            rate[m] = local
            for i in range(3):
                # FHOUR is stored in the convected frame, in pressure units.
                old = history[e, 3*m+i]
                new = old + shear * dt * local[i] / (scalar(3.0)*j[i])
                candidate[3*m+i] = new
                previous[m, i] = j[i]*old + damping*local[i]
                updated[m, i] = j[i]*new + damping*local[i]
        before, _unused = couple(previous, j, nu)
        after, bound = couple(updated, j, nu)
        work = wp.float64(0.0)
        forces = Nodes()
        for m in range(4):
            avg = wp.float64(0.5) * (wp.vec3d(before[m]) + wp.vec3d(after[m]))
            work += wp.dot(avg, wp.vec3d(rate[m])) * wp.float64(dt)
            force = wp.transpose(frame) * after[m]
            for a in range(8):
                forces[a] = forces[a] - projection[m, a] * force
        return forces, work, bound, damping, distortion2, candidate

    @wp.func
    def stable_dt(b0: vec, b1: vec, b3: vec, speed: scalar, shear: scalar,
                  rho0: scalar, mass: scalar, volume: scalar, delta2: scalar,
                  qx: scalar, tangent: scalar, bound: scalar, damping: scalar,
                  distortion2: scalar, cfl: scalar):
        # Principal inverse edge lengths d_i diagonalize the affine elastic
        # problem. Normal stiffness is 2G diag(d_i^2)+lambda d d^T, and shear
        # eigenvalues are G(d_i^2+d_j^2). Bound max d_i^2 by a Gram row sum.
        dual = wp.matrix_from_rows(scalar(2.0)*(b1-b0), scalar(2.0)*(b3-b0),
                                   scalar(-2.0)*(b1+b3))
        gram = dual * wp.transpose(dual)
        inv_l = wp.sqrt(wp.trace(gram))
        largest = scalar(0.0)
        for i in range(3):
            largest = wp.max(largest, gram[i, i]+wp.abs(gram[i, (i+1)%3])+wp.abs(gram[i, (i+2)%3]))
        lam = wp.max(scalar(0.0), rho0*speed*speed - scalar(2.0)*shear)
        affine = scalar(4.0)*volume*(scalar(2.0)*shear*largest + lam*inv_l*inv_l)/mass
        # The orthogonal Walsh basis separates constant gradients from HG.
        # On warped bricks the projection adds a shear transform [I,0;P,I].
        # Its norm is bounded by 1 + ||P||_F (eight nodes per mode).
        gain = scalar(1.0) + wp.sqrt(scalar(8.0)*distortion2)
        # For the integrated stress gradient add ||Bmean-Bcenter||_F to
        # the center operator norm before squaring. The largest isotropic
        # elasticity eigenvalue is max(2G, 2G+3 lambda), m_node=mass/8.
        correction = scalar(8.0)*volume*(scalar(2.0)*shear + scalar(3.0)*lam)*delta2/mass
        omega = gain*wp.sqrt(wp.max(affine, bound*shear/(scalar(3.0)*mass))) + wp.sqrt(correction)
        omega2 = omega*omega
        # mqviscb.F:257-258 uses secant QX for the user-scaled step.
        # Independently enforce the damped leapfrog limit using dq/dAD.
        # The divergence operator contributes 4 sum(d_i^2) to C/M. The
        # current density cancels against lumped inertia since rho V = mass.
        modal = bound*damping/(scalar(2.0)*mass)
        half = gain*gain*wp.max(scalar(2.0)*qx*inv_l, modal)
        target = scalar(2.0)*cfl / (wp.sqrt(omega2 + half*half) + half)
        # The corresponding divergence correction has squared norm delta2.
        root = gain*wp.sqrt(wp.max(scalar(2.0)*tangent*inv_l*inv_l, modal))
        root = root + wp.sqrt(scalar(4.0)*tangent*delta2)
        limit = root*root
        critical = scalar(2.0) / (wp.sqrt(omega2 + limit*limit) + limit)
        return wp.min(target, critical)

    return center, stabilize, stable_dt
