# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant (Altair Engineering Inc., Siemens and OpenCourant contributors):
#   starter/source/materials/mat/mat025/read_mat25_tsaiwu.F90
#   starter/source/materials/globmat.F
#   engine/source/materials/mat/mat025/sigeps25c.F
#   engine/source/materials/mat/mat025/mat25_tsaiwu_c.F90
#   engine/source/materials/mat/mat025/m25crak.F

"""LAW25 COMPSH, rate-independent Tsai-Wu shell (Iform=0).

In undamaged ply axes nu21=nu12 E22/E11, Qii=Eii/(1-nu12 nu21),
Q12=nu12 Q22, tau_ij=Gij gamma_ij. The section applies the transverse
shear factor symmetrically to the input rate and output resultant.
With x_i=sigma_i/sqrt(T_i C_i), z=tau12/sqrt(T_12 C_12),
F=sum((1/T_i-1/C_i) sigma_i + x_i^2) - alpha x_1 x_2 + z^2.
F > min(fmax, 1+b (Wp/wp_ref)^n) activates the explicit tangent correction
of mat25_tsaiwu_c.F90, using the previous stress for the flow direction.
This is a single explicit step, so coarse steps can overshoot the surface.

State (n_state=6) per IP:
  0 plastic work density Wp [Pa], 1,2 accumulated axial strains until damage,
  then eps_t + nonnegative crack opening strain, 3,4 irreversible directional
  damage, 5 max(d1,d2)/dmax. Wp is dimensional and unsigned. The independent
  failure criterion owns the latch that OpenCourant encodes in the sign of Wp.

SI parameters:
  | Name                         | Description                      | Unit   |
  | rho                          | mass density                     | kg/m^3 |
  | E11,E22,G12,G23,G31          | Young's and shear moduli         | Pa     |
  | nu12,alpha                   | major Poisson ratio, interaction | 1      |
  | sig_1yt, sig_2yt, sig_12yt   | positive tensile strengths T     | Pa     |
  | sig_1yc, sig_2yc, sig_12yc   | positive compressive strengths C | Pa     |
  | b,n,fmax                     | hardening factor, exponent, cap  | 1      |
  | wp_ref,wp_max                | reference and failure work       | Pa     |
  | eps_t1,eps_t2,eps_m1,eps_m2  | softening onset and end strains  | 1      |
  | eps_f1,eps_f2,dmax           | rupture strains and damage cap   | 1      |
"""

import functools
import math

import numpy as np
import warp as wp

from miniexp.materials.base import MaterialLawSpec, midpoint_work
from miniexp.model import CompositeFailure, CompositeShellMaterial
from miniexp.precision import Precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})


def _check_precision(prec: Precision, *values: float) -> None:
    """A positive cutoff rounding to zero would silently disable a criterion."""
    with np.errstate(over="ignore", under="ignore"):
        packed = np.asarray(values, dtype=prec.np_float)
    if not np.isfinite(packed).all() or np.any((packed == 0) & (np.asarray(values) != 0)):
        raise ValueError(f"LAW25 parameters not representable in {prec.name}")


def check_rupture_precision(mat: CompositeShellMaterial, failure: CompositeFailure,
                            prec: Precision) -> None:
    """A rounded rupture threshold must not latch at zero damage onset."""
    f = prec.np_float
    for axis, onset, limit in ((1, mat.eps_t1, failure.eps_f1),
                               (2, mat.eps_t2, failure.eps_f2)):
        if limit and f(limit) <= f(onset):
            raise ValueError(f"LAW25 requires eps_f{axis} > eps_t{axis} at {prec.name} precision")


@functools.lru_cache(maxsize=4)
def make_law25_spec(prec: Precision) -> MaterialLawSpec:
    f_t, m_t = prec.wp_float, prec.wp_mat33

    @wp.struct
    class Law25Params:
        rho: f_t
        E11: f_t
        E22: f_t
        nu12: f_t
        nu21: f_t
        G12: f_t
        G23: f_t
        G31: f_t
        speed: f_t
        ssp: f_t
        ssp_layered: f_t
        eps_t1: f_t
        eps_m1: f_t
        eps_t2: f_t
        eps_m2: f_t
        dmax: f_t
        b: f_t
        n: f_t
        fmax: f_t
        wp_ref: f_t
        F1: f_t
        F2: f_t
        r1: f_t
        r2: f_t
        rs: f_t
        alpha: f_t

    @wp.func
    def damage_update(
        eps: f_t, inc: f_t, old_d: f_t, onset: f_t, end: f_t, cap: f_t,
    ) -> tuple[f_t, f_t, f_t]:
        # m25crak.F initializes damage *after* the first stress update.
        # Subsequently mat25_tsaiwu_c.F90 accumulates only the positive
        # opening, including closure on reversal, before updating stress.
        strain = eps + inc
        damage = old_d
        if old_d > f_t(0.0):
            strain = wp.max(onset, strain)
        if onset > f_t(0.0) and strain > onset:
            dd = ((strain - onset) / (end - onset)) * (end / strain)
            damage = wp.max(old_d, wp.min(cap, dd))
        current = damage
        if old_d == f_t(0.0) and damage > f_t(0.0):
            strain = onset
            current = old_d
        return strain, damage, current

    @wp.func
    def update_stress(
        sigma: m_t, D: m_t, dt: f_t, p: Law25Params,
        state: wp.array2d(dtype=f_t), ip: wp.int32,
        aux_f: wp.array(dtype=f_t), aux_i: wp.array(dtype=wp.int32),
    ) -> tuple[m_t, f_t, wp.int32]:
        if dt <= f_t(0.0):
            return sigma, f_t(0.0), wp.int32(1)
        zero, one, two = f_t(0.0), f_t(1.0), f_t(2.0)
        work = state[ip, 0]
        de1, de2 = dt * D[0, 0], dt * D[1, 1]
        s1, s2, s3 = sigma[0, 0], sigma[1, 1], sigma[0, 1]
        d1, d2 = state[ip, 3], state[ip, 4]
        eps1, damage1, eff1 = damage_update(
            state[ip, 1], de1, d1, p.eps_t1, p.eps_m1, p.dmax,
        )
        eps2, damage2, eff2 = damage_update(
            state[ip, 2], de2, d2, p.eps_t2, p.eps_m2, p.dmax,
        )
        # Crack closure restores compressive stiffness. Poisson coupling
        # vanishes when either tensile direction is damaged.
        h1 = one - d1 if s1 >= zero else one
        h2 = one - d2 if s2 >= zero else one
        coupled = one if h1 == one and h2 == one else zero
        e1 = (s1 / h1 - coupled * p.nu12 * s2) / p.E11 + de1
        e2 = (s2 / h2 - coupled * p.nu21 * s1) / p.E22 + de2
        g12 = s3 / (h1 * h2 * p.G12) + two * dt * D[0, 1]
        g23 = sigma[1, 2] / (h2 * p.G23) + two * dt * D[1, 2]
        g31 = sigma[0, 2] / (h1 * p.G31) + two * dt * D[0, 2]
        h1 = one - eff1 if s1 >= zero else one
        h2 = one - eff2 if s2 >= zero else one
        coupled = one if h1 == one and h2 == one else zero
        det = one - coupled * p.nu12 * p.nu21
        q11, q22 = p.E11 * h1 / det, p.E22 * h2 / det
        q12, q66 = coupled * p.nu21 * q11, h1 * h2 * p.G12
        t1, t2 = q11 * e1 + q12 * e2, q12 * e1 + q22 * e2
        t3, t4, t5 = q66 * g12, h2 * p.G23 * g23, h1 * p.G31 * g31

        # Use reciprocal strength roots. Squaring dimensional strengths
        # first would overflow fp32 for a high elastic cutoff in SI units.
        x, y, z = t1 * p.r1, t2 * p.r2, t3 * p.rs
        trial = p.F1 * t1 + p.F2 * t2 + x*x + y*y + z*z - p.alpha*x*y
        limit = one
        hard = zero
        if work > zero and p.b > zero:
            limit = wp.min(p.fmax, one + p.b * wp.pow(work / p.wp_ref, p.n))
            if limit < p.fmax:
                # mat25_tsaiwu_c.F90:539-543 stores WPLA = Wp/Wref and
                # :493-494,522-523 uses n*b*WPLA^(n-1) in the tangent.
                # Differentiate with respect to dimensional Wp here. The
                # extra 1/Wref keeps the correction invariant to stress units.
                hard = p.n * p.b * wp.pow(work / p.wp_ref, p.n - one) / p.wp_ref
        if not wp.isfinite(trial) or not wp.isfinite(limit):
            return sigma, zero, wp.int32(0)
        if trial > limit:
            ox, oy, oz = s1 * p.r1, s2 * p.r2, s3 * p.rs
            a = p.F1 + (two * ox - p.alpha * oy) * p.r1
            b = p.F2 + (two * oy - p.alpha * ox) * p.r2
            c = two * oz * p.rs
            drive = a * (t1 - s1) + b * (t2 - s2) + c * (t3 - s3)
            if drive != zero:
                denom = (a * (q11*a + q12*b) + b * (q12*a + q22*b)
                         + two * c * q66 * c + hard * (s1*a + s2*b + two*s3*c))
                if denom <= zero or not wp.isfinite(denom):
                    return sigma, zero, wp.int32(0)
                scale = drive / denom
                dp1, dp2, dp3 = scale*a, scale*b, scale*c
                t1 = t1 - q11*dp1 - q12*dp2
                t2 = t2 - q12*dp1 - q22*dp2
                t3 = t3 - two*q66*dp3
                dw = f_t(0.5) * (dp1*(t1+s1) + dp2*(t2+s2) + two*dp3*(t3+s3))
                work = work + wp.max(zero, dw)
        new_stress = m_t(t1, t3, t5, t3, t2, t4, t5, t4, zero)
        d_ie = f_t(midpoint_work(sigma, new_stress, D, dt))
        if (not wp.isfinite(d_ie) or not wp.isfinite(work)
                or not wp.isfinite(eps1) or not wp.isfinite(eps2)):
            return sigma, zero, wp.int32(0)
        state[ip, 0] = work
        state[ip, 1] = eps1
        state[ip, 2] = eps2
        state[ip, 3] = damage1
        state[ip, 4] = damage2
        # NFIS3 is evaluated before m25crak.F initializes new damage.
        state[ip, 5] = wp.max(eff1, eff2) / p.dmax
        return new_stress, d_ie, wp.int32(1)

    @wp.func
    def sound_speed(p: Law25Params) -> f_t:
        return p.speed

    @wp.func
    def tangent_shear(p: Law25Params, state: wp.array2d(dtype=f_t), ip: wp.int32) -> f_t:
        return wp.max(p.G12, wp.max(p.G23, p.G31))  # Starter PM(22), for BT stabilization

    def pack_params(mat: CompositeShellMaterial) -> Law25Params:
        mat.validate()
        p = Law25Params()
        names = ("rho", "E11", "E22", "nu12", "G12", "G23", "G31", "eps_t1",
                 "eps_m1", "eps_t2", "eps_m2", "dmax", "b", "n", "fmax", "wp_ref", "alpha")
        _check_precision(prec, *(getattr(mat, name) for name in names))
        for name in names:
            setattr(p, name, float(getattr(mat, name)))
        nu21 = mat.nu12 * mat.E22 / mat.E11
        det = 1.0 - mat.nu12 * nu21
        p.nu21 = nu21
        # Bound the full symmetric-tensor stiffness for any ply angle.
        # Starter uses max(Q11,Q22,Gij), which omits off-diagonal coupling.
        largest = (mat.E11 + mat.E22 + math.hypot(mat.E11 - mat.E22,
                                                   2.0 * mat.nu12 * mat.E22)) / (2.0 * det)
        p.speed = math.sqrt(max(largest, 2*mat.G12, 2*mat.G23, 2*mat.G31) / mat.rho)
        # Native SSP also enters membrane damping, independently of the
        # conservative CFL bound used for the explicit time increment.
        p.ssp = math.sqrt(max(max(mat.E11, mat.E22) / det, mat.G12, mat.G23, mat.G31) / mat.rho)
        # For a single material on every TYPE11 ply, GLOBMAT's thickness
        # average of A11/rho reduces to this expression.
        p.ssp_layered = math.sqrt(max(mat.E11, mat.E22) / det / mat.rho)
        p.F1 = 1.0 / mat.sig_1yt - 1.0 / mat.sig_1yc
        p.F2 = 1.0 / mat.sig_2yt - 1.0 / mat.sig_2yc
        p.r1 = 1.0 / math.sqrt(mat.sig_1yt) / math.sqrt(mat.sig_1yc)
        p.r2 = 1.0 / math.sqrt(mat.sig_2yt) / math.sqrt(mat.sig_2yc)
        p.rs = 1.0 / math.sqrt(mat.sig_12yt) / math.sqrt(mat.sig_12yc)
        f = prec.np_float
        _check_precision(prec, p.speed, p.ssp, p.ssp_layered, p.nu21,
                         p.F1, p.F2, p.r1, p.r2, p.rs, largest)
        if (f(mat.dmax) >= 1 or f(mat.nu12) * f(nu21) >= 1
                or f(mat.alpha) >= 2):
            raise ValueError(f"LAW25 stiffness or damage bounds invalid at {prec.name} precision")
        for t, m in ((mat.eps_t1, mat.eps_m1), (mat.eps_t2, mat.eps_m2)):
            if t and f(t) >= f(m):
                raise ValueError(f"LAW25 softening interval collapses at {prec.name} precision")
        if mat.failure is not None:
            check_rupture_precision(mat, mat.failure, prec)
        return p

    return MaterialLawSpec(
        law_type="law25_composite", n_state=6, param_struct=Law25Params,
        pack_params=pack_params, update_stress=update_stress, sound_speed=sound_speed,
        tangent_shear=tangent_shear, is_plane_stress=True,
    )


@functools.lru_cache(maxsize=4)
def make_composite_failure_spec(prec: Precision):
    """Ioff=6, NFIS3 in mat25_tsaiwu_c.F90 and sigeps25c.F.

    Column 0 (n_fail_state=1) latches total ply rupture. The section keeps
    the triggering stress, then reduces every component by 20% per cycle.
    Reaching dmax alone counts toward deletion but retains directional
    stiffness and does not start the 0.8 decay. Full deletion follows the
    solver's immediate mass rebuild instead of the native OFF ramp.
    """
    from miniexp.materials.failure import FailureLawSpec

    f_t, m_t = prec.wp_float, prec.wp_mat33

    @wp.struct
    class CompositeFailParams:
        eps_f1: f_t
        eps_f2: f_t
        wp_max: f_t

    @wp.func
    def check_failure(
        sigma: m_t, state: wp.array2d(dtype=f_t), fail_state: wp.array2d(dtype=f_t),
        ip: wp.int32, dt: f_t, fp: CompositeFailParams,
    ) -> wp.int32:
        if fail_state[ip, 0] >= f_t(1.0):
            return wp.int32(1)
        if dt > f_t(0.0):
            if ((fp.wp_max > f_t(0.0) and state[ip, 0] >= fp.wp_max)
                    or (fp.eps_f1 > f_t(0.0) and state[ip, 1] >= fp.eps_f1)
                    or (fp.eps_f2 > f_t(0.0) and state[ip, 2] >= fp.eps_f2)):
                fail_state[ip, 0] = f_t(1.0)
                return wp.int32(1)
            if state[ip, 5] >= f_t(1.0):
                return wp.int32(2)
        return wp.int32(0)

    def pack_params(failure: CompositeFailure) -> CompositeFailParams:
        if not isinstance(failure, CompositeFailure):
            raise ValueError("LAW25 Ioff=6 requires CompositeFailure")
        failure.validate()
        _check_precision(prec, failure.eps_f1, failure.eps_f2, failure.wp_max)
        p = CompositeFailParams()
        p.eps_f1 = failure.eps_f1
        p.eps_f2 = failure.eps_f2
        p.wp_max = failure.wp_max
        return p

    return FailureLawSpec(
        fail_type="fail_composite", n_fail_state=1, param_struct=CompositeFailParams,
        pack_params=pack_params, check_failure=check_failure,
    )
