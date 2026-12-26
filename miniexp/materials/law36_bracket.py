# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""First-root isolation for the LAW36 tabulated J2 update.

Rate interpolation follows OpenCourant engine/source/materials/mat/mat036/sigeps36.F.
Scan in float64 so a narrow strain-rate peak cannot disappear when converted
to the increment space of the solver. Stress residuals are in Pa.
"""

from typing import Any

import warp as wp

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

from miniexp.precision import Precision


# Dekker splitting needs a separately rounded product, even when CUDA
# contracts ordinary multiply/subtract expressions into a single instruction.
@wp.func_native("""
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    volatile double product = a * b;
    return product;
#endif
""")
def _rounded_mul(a: wp.float64, b: wp.float64) -> wp.float64: ...


@wp.func
def two_sum_64(a: wp.float64, b: wp.float64) -> tuple[wp.float64, wp.float64]:
    """Knuth's sum and its exact rounding error."""
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


_SPLITTER = wp.constant(wp.float64(134217729.0))
_SPLIT_LIMIT = wp.constant(wp.float64(1e140))
_SCALE_DOWN = wp.constant(wp.float64(2.0**-512))
_SCALE_UP = wp.constant(wp.float64(2.0**512))


@wp.func
def two_prod_64(a: wp.float64, b: wp.float64) -> tuple[wp.float64, wp.float64]:
    """Dekker–Veltkamp product with exact power-of-two scaling for huge operands."""
    p = _rounded_mul(a, b)
    if not wp.isfinite(p):
        return p, wp.float64(0.0)
    a_s = a
    b_s = b
    sa = wp.float64(1.0)
    sb = wp.float64(1.0)
    scaled = wp.int32(0)
    if wp.abs(a) > _SPLIT_LIMIT:
        a_s = a * _SCALE_DOWN
        sa = _SCALE_UP
        scaled = wp.int32(1)
    if wp.abs(b) > _SPLIT_LIMIT:
        b_s = b * _SCALE_DOWN
        sb = _SCALE_UP
        scaled = wp.int32(1)
    p_s = _rounded_mul(a_s, b_s) if scaled != 0 else p
    ca = _rounded_mul(_SPLITTER, a_s)
    cb = _rounded_mul(_SPLITTER, b_s)
    ah = ca - (ca - a_s)
    bh = cb - (cb - b_s)
    al = a_s - ah
    bl = b_s - bh
    error = p_s - _rounded_mul(ah, bh)
    error = error - _rounded_mul(al, bh)
    error = error - _rounded_mul(ah, bl)
    p_lo = _rounded_mul(al, bl) - error
    if scaled != 0:
        return p, (p_lo * sa) * sb
    return p, p_lo


@wp.func
def residual_64(
    stress: wp.float64, y: wp.float64, y_err: wp.float64,
    modulus: wp.float64, x: wp.float64, x_err: wp.float64,
) -> wp.float64:
    """Preserve the sign of stress - (y + y_err) - modulus*(x + x_err)."""
    p_hi, p_lo = two_prod_64(modulus, x)
    s1, e1 = two_sum_64(stress, -y)
    s2, e2 = two_sum_64(s1, -p_hi)
    corr = ((e1 + e2) - p_lo) - y_err - modulus * x_err
    result, _ = two_sum_64(s2, corr)
    return result


@wp.func
def _log1p_small(u: wp.float64) -> wp.float64:
    tail = wp.float64(0.25) - u * wp.float64(0.2)
    third = wp.float64(1.0) / wp.float64(3.0)
    return u * (wp.float64(1.0) - u * (wp.float64(0.5) - u * (third - u * tail)))


@wp.func
def log_ratio_64(num: wp.float64, den: wp.float64) -> wp.float64:
    """Compute log(num / den) without losing small relative differences."""
    u = (num - den) / den
    if wp.abs(u) < wp.float64(1e-4):
        return _log1p_small(u)
    return wp.log(num / den)


@wp.func
def _log_weight(
    u: wp.float64, offset_a: wp.float64, dr: wp.float64, r0: wp.float64, denom: wp.float64,
) -> wp.float64:
    # Adding u*dr to the absolute rate first can erase an entire sub-ULP
    # variation. Form the offset from r0 before the logarithm instead.
    offset = (offset_a + u * dr) / r0
    if wp.abs(offset) < wp.float64(1e-4):
        return _log1p_small(offset) / denom
    return log_ratio_64(r0 + (offset_a + u * dr), r0) / denom


@wp.func
def log_slope_64(
    u: wp.float64, offset_a: wp.float64, dr: wp.float64, r0: wp.float64, denom: wp.float64,
    base: wp.float64, delta: wp.float64, d_diff: wp.float64,
) -> wp.float64:
    weight = _log_weight(u, offset_a, dr, r0, denom)
    dw = (dr / (r0 + (offset_a + u * dr))) / denom
    return base - weight * d_diff - dw * (delta + u * d_diff)


def make_first_interval(
    prec: Precision, Law36Params: Any, eval_curve_64: Any, raw_yield_64: Any, eval_yield: Any,
) -> Any:
    f_t = prec.wp_float
    prec_eps = 2.220446049250313e-16 if prec.name == "float64" else 1.1920928955078125e-7

    @wp.func
    def interior_minimum_64(
        a: wp.float64, b: wp.float64, rate_a: wp.float64, rate_b: wp.float64,
        from_rate: wp.int32, hit_rate: wp.int32,
        ep: wp.float64, step: wp.float64, three_G: wp.float64, stress: wp.float64, round_tol: wp.float64,
        j: wp.int32, p: Law36Params, data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32),
    ) -> tuple[wp.float64, wp.float64, wp.float64, wp.int32]:
        # Work on the unit interval. Even adjacent floats a,b can enclose
        # two mathematical roots with positive residuals at both endpoints.
        off = p.meta_offset + 1 + 2 * j
        y0, _s0, _i0 = eval_curve_64(ep + a, meta[off], meta[off+1], data)
        z0, _sz0, _iz0 = eval_curve_64(ep + b, meta[off], meta[off+1], data)
        y1, _s1, _i1 = eval_curve_64(ep + a, meta[off+2], meta[off+3], data)
        z1, _sz1, _iz1 = eval_curve_64(ep + b, meta[off+2], meta[off+3], data)
        r = meta[p.meta_offset] + j
        r0 = wp.float64(data[r])
        r1 = wp.float64(data[r + 1])
        dx = b - a
        dr = rate_b - rate_a
        dy0 = z0 - y0
        dy1 = z1 - y1
        delta = y1 - y0
        d_diff = dy1 - dy0
        base = -three_G * dx - dy0
        zero = wp.float64(0.0)
        one = wp.float64(1.0)
        two = wp.float64(2.0)
        u = wp.float64(0.0)
        weight = wp.float64(0.0)

        offset_a = zero
        lo = zero
        hi = one
        # Always recover exact rate-knot positions inside (a, b), even when
        # b - a spans multiple ULPs and midpoints are representable.
        x0, tail0 = two_prod_64(r0, step)
        x1, tail1 = two_prod_64(r1, step)
        d0, d0e = two_sum_64(x0, -a)
        d1, d1e = two_sum_64(x1, -a)
        u0 = (d0 + (d0e + tail0)) / dx
        u1 = (d1 + (d1e + tail1)) / dx
        near_knots = (dx <= wp.float64(16.0) * (wp.abs(tail0) + wp.abs(tail1)))
        if from_rate == 0 or near_knots:
            offset_a = -(d0 + (d0e + tail0)) / step
            if hit_rate == 0 or near_knots:
                dr = dx / step
        if zero < u0 and u0 < one and (x0 != a or near_knots):
            lo = u0
            fl = residual_64(stress, y0 + lo * dy0, zero, three_G, x0, tail0)
            if not wp.isfinite(fl) or fl <= round_tol:
                return lo, fl, base, wp.int32(1)
        if lo < u1 and u1 < one and (x1 != b or near_knots):
            hi = u1
            fh = residual_64(stress, y1 + hi * dy1, zero, three_G, x1, tail1)
            if not wp.isfinite(fh) or fh <= round_tol:
                return hi, fh, base, wp.int32(1)

        if p.log_rate_interp == 0:
            # f(u) = A0 + outgoing*u + A2*u^2.
            w0 = offset_a / (r1 - r0)
            dw = dr / (r1 - r0)
            outgoing = base - w0 * d_diff - dw * delta
            a2 = -d_diff * dw
            if a2 > zero:
                u = -outgoing / (two * a2)
                weight = w0 + u * dw
        else:
            denom = log_ratio_64(r1, r0)
            outgoing = log_slope_64(zero, offset_a, dr, r0, denom, base, delta, d_diff)
            # f'' has the sign of dr*(delta - u*d_diff) - 2*rate_a*d_diff.
            # Search only the convex part, where the derivative increases.
            left = lo
            right = hi
            if dr > zero and d_diff != zero:
                turn = delta / d_diff - two * (rate_a / dr)
                if d_diff > zero:
                    right = wp.min(right, turn)
                else:
                    left = wp.max(left, turn)
            if dr > zero and left < right:
                dl = log_slope_64(left, offset_a, dr, r0, denom, base, delta, d_diff)
                dh = log_slope_64(right, offset_a, dr, r0, denom, base, delta, d_diff)
                if dl < zero and dh > zero:
                    for _i in range(64):
                        mid = (left + right) * wp.float64(0.5)
                        if mid <= left or mid >= right:
                            break
                        if log_slope_64(mid, offset_a, dr, r0, denom, base, delta, d_diff) < zero:
                            left = mid
                        else:
                            right = mid
                    u = right
                    weight = _log_weight(u, offset_a, dr, r0, denom)

        if lo > zero:
            outgoing = base
        if lo < u and u < hi:
            c0 = y0 + u * dy0
            c1 = y1 + u * dy1
            fm = residual_64(stress, c0 + weight * (c1 - c0), zero, three_G, a + u * dx, zero)
            # A minimum safely above the rounding band needs no new bracket.
            if not wp.isfinite(fm) or fm <= round_tol:
                return u, fm, outgoing, wp.int32(1)
            return u, fm, outgoing, wp.int32(0)
        return zero, zero, outgoing, wp.int32(0)

    @wp.func
    def first_interval(
        ep: f_t, fixed: f_t, dt: f_t, trial: f_t, three_G: f_t, limit: f_t, tol: f_t,
        p: Law36Params, data: wp.array(dtype=f_t), meta: wp.array(dtype=wp.int32),
    ) -> tuple[f_t, f_t, f_t]:
        # Newton's tolerance governs convergence only after a crossing is known.
        zero = wp.float64(0.0)
        old = wp.float64(ep)
        step = wp.float64(dt)
        stress = wp.float64(trial)
        modulus = wp.float64(three_G)
        upper = wp.float64(limit)
        round_tol = wp.float64(8.0 * prec_eps) * wp.max(stress, wp.float64(1.0))
        implicit = p.rate_mode == 1 and p.n_curves > 1
        rates = meta[p.meta_offset]
        i = wp.int32(0)
        j = wp.int32(0)
        a = wp.float64(0.0)
        dx_err_a = zero
        rate_a = wp.float64(fixed)
        ya, ya_err, _ha, _dra, _inxa = raw_yield_64(old, rate_a, p, data, meta)
        pending_near_zero = wp.int32(0)
        from_rate = wp.int32(0)
        while a < upper:
            # Merge strain and rate knots. At a rate knot compare in rate
            # space, since distinct rates can have identical rounded r * dt.
            strain_b = upper
            dx_err_b = zero
            if i < p.n_knots:
                knot = wp.float64(data[p.knots_offset + i])
                strain_b, dx_err_b = two_sum_64(knot, -old)
                if knot <= old + a or strain_b <= a:
                    i = i + 1
                    continue
            b = strain_b
            if strain_b >= upper:
                b = upper
                dx_err_b = zero
            rate_b = wp.float64(fixed)
            hit_rate = wp.int32(0)
            if implicit:
                rate_b = b / step
                if j < p.n_curves:
                    r = wp.float64(data[rates + j])
                    x, x_tail = two_prod_64(r, step)
                    if (from_rate != 0 and r <= rate_a) or (from_rate == 0 and x <= a):
                        j = j + 1
                        continue
                    if x <= strain_b and x < upper:
                        hit_rate = wp.int32(1)
                        b = x
                        dx_err_b = x_tail
                        rate_b = r

            variable = implicit and j > 0
            if variable and b > a:
                segment = wp.min(j, p.n_curves - 1) - 1
                u, fm, outgoing, has_min = interior_minimum_64(
                    a, b, rate_a, rate_b, from_rate, hit_rate,
                    old, step, modulus, stress, round_tol, segment, p, data, meta)
                # An initially rising residual may turn down before the next knot.
                if pending_near_zero != 0 and outgoing > zero:
                    return f_t(a), f_t(b), f_t(-1.0)
                if has_min != 0:
                    if not wp.isfinite(fm) or fm > zero:
                        return f_t(a), f_t(b), f_t(-1.0)
                    minimum = a + u * (b - a)
                    if minimum <= a or minimum >= b:
                        return f_t(a), f_t(b), f_t(-1.0)
                    # The minimum is already a verified upper bound. Do not
                    # re-evaluate at a rounded rate and lose that crossing.
                    mid = minimum if fm == zero else a + (minimum - a) * wp.float64(0.5)
                    return f_t(a), f_t(minimum), f_t(mid)

            yb, yb_err, _hb, _drb, inx_b = raw_yield_64(old + b, rate_b, p, data, meta)
            fa = residual_64(stress, ya, ya_err, modulus, a, dx_err_a)
            # The analytical limit exhausts the trial deviator exactly.
            fb = -(yb + yb_err) if b == upper else residual_64(stress, yb, yb_err, modulus, b, dx_err_b)
            if not wp.isfinite(fb) or (pending_near_zero != 0 and fb > fa):
                # A positive local minimum inside the rounding band cannot
                # distinguish a tangency from two roots or no root.
                return f_t(a), f_t(b), f_t(-1.0)
            if fb <= zero and not (inx_b != 0 and fb == zero and b < upper):
                hi = f_t(b)
                if hit_rate != 0 and wp.float64(hi) / step < rate_b:
                    # Only extend to a representable endpoint if it still
                    # brackets the leading edge, never across the peak.
                    # For a normal positive hi the offset rounds to one
                    # spacing across the binade (0.75 to <1.5 spacings).
                    up = hi + hi * f_t(0.75 * prec_eps)
                    if up <= limit:
                        sy, _h, _dr = eval_yield(ep + up, up / dt, p, data, meta)
                        if trial - three_G * up - sy <= f_t(0.0):
                            hi = up
                guess = b
                if fb < zero:
                    if variable:
                        guess = (a + b) * wp.float64(0.5)
                    else:
                        # Solve the affine piece after any clamped prefix.
                        if ya < zero and yb > zero:
                            a = a - ya * (b - a) / (yb - ya)
                            fa = residual_64(stress, zero, zero, modulus, a, zero)
                        guess = a + fa * (b - a) / (fa - fb)
                # A midpoint between adjacent floats can round down to
                # the wrong endpoint and strand the safeguarded iteration.
                candidate = wp.clamp(f_t(guess), f_t(a), hi)
                if hit_rate != 0 and candidate == f_t(a):
                    candidate = hi
                return f_t(a), hi, candidate

            if fb > round_tol:
                pending_near_zero = wp.int32(0)
            elif fb < fa or (inx_b != 0 and fb == zero):
                pending_near_zero = wp.int32(1)
            if b >= upper:
                if pending_near_zero != 0:
                    return f_t(a), limit, f_t(-1.0)
                # Negative extrapolated yield clamps to zero at the bound.
                return f_t(a), limit, limit
            if hit_rate != 0:
                j = j + 1
            if strain_b <= b:
                i = i + 1
            a = b
            dx_err_a = dx_err_b
            ya = yb
            ya_err = yb_err
            rate_a = rate_b
            from_rate = hit_rate
        return f_t(a), limit, f_t(-1.0)

    return first_interval
