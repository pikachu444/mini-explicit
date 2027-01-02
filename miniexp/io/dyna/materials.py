# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Isotropic elasticity, perfect plasticity and single-curve MAT_024.

OpenCourant hm_cfg_files/config/CFG/Keyword971/MAT/mat_003.cfg,
hm_cfg_files/config/CFG/Keyword971_R10.1/MAT/mat_024.cfg
and reader/source/dyna2rad/dyna2rad/_private/convertmats.cxx,
ConvertMat::p_ConvertMatL24 (single LCSS function, FAIL > 0).
"""

from __future__ import annotations

import math

import numpy as np

from miniexp.model import ElasticMaterial, JohnsonCookFailure, JohnsonCookMaterial, TabulatedPlasticMaterial
from .cards import Card, Row
from .fields import count, number, positive_id, width, zeros
from .state import State


def _isotropic(row: Row) -> tuple[float, float, float]:
    """Check the common LAW1, LAW2 and LAW36 elastic packing at its source."""
    rho, young, nu = (number(row, i) for i in range(1, 4))
    if rho <= 0 or young <= 0 or not -1. < nu < .5:
        raise row.error("expected RO > 0, E > 0 and -1 < PR < 0.5")
    if not -1. < np.float32(nu) < .5:
        raise row.error("PR outside (-1, 0.5) after float32 conversion")
    # Mirror the double-precision derivation before conversion to the device type.
    bulk = young / (3. * (1. - 2. * nu))
    shear = young / (2. * (1. + nu))
    lam = bulk - (2. / 3.) * shear
    wave_speed = math.sqrt((bulk + (4. / 3.) * shear) / rho)
    with np.errstate(over="ignore", under="ignore"):
        packed = np.asarray((bulk, shear, lam, wave_speed), dtype=np.float32)
    if (not np.isfinite(packed).all() or min(packed[0], packed[1], packed[3]) <= 0.
            or (nu != 0. and packed[2] == 0.)):
        raise row.error("derived K, G, lambda or dilatational speed outside float32 range")
    return rho, young, nu


def material(card: Card, state: State) -> None:
    elastic = card.keyword in ("*MAT_ELASTIC", "*MAT_001")
    count(card, 1 if elastic else 2)
    row = card.rows[0]
    mid = positive_id(row, 0)
    if mid in state.model.materials:
        raise row.error(f"duplicate material ID {mid}")
    rho, e, nu = _isotropic(row)
    if elastic:
        width(row, 4)
        mat = ElasticMaterial(mid, card.keyword, rho, E=e, nu=nu)
        state.elastic_ids.add(mid)
    else:
        # Zero tangent and no rate effects reduce MAT_003 to perfect J2 plasticity.
        zeros(row, 5, 7)
        zeros(card.rows[1], 0, 4)
        yield_stress = number(row, 4)
        if yield_stress <= 0:
            raise row.error("MAT_003 requires positive SIGY")
        # C=0 makes the rate measure inactive. Keep the LAW2 reader default.
        mat = JohnsonCookMaterial(mid, card.keyword, rho, E=e, nu=nu, A=yield_stress, rate_mode="total")
    mat.validate()
    state.model.add_material(mat)


def tabulated(card: Card, state: State) -> None:
    """Resolve LCSS as yield stress versus equivalent plastic strain."""
    # Rows 3 and 4 are the alternative inline table. Never mix representations.
    if len(card.rows) != 2:
        count(card, 4)
        for row in card.rows[2:]:
            zeros(row, 0, 8)
    data, rate = card.rows[:2]
    width(data, 8)
    mid = positive_id(data, 0)
    rho, young, nu = _isotropic(data)
    if number(data, 4, 0.) or number(data, 5, 0.):
        raise data.error("MAT_024 with LCSS requires zero SIGY and ETAN")
    failure = number(data, 6, 0.)
    if failure < 0 or number(data, 7, 0.):
        raise data.error("MAT_024 requires FAIL >= 0 and TDEL = 0")
    zeros(rate, 3, 5)
    if number(rate, 0, 0.) or number(rate, 1, 0.):
        raise rate.error("MAT_024 rate dependence C, P is unsupported")
    cid = positive_id(rate, 2)
    curve = state.model.curves.get(cid)
    if curve is None:
        raise rate.error(f"MAT_024 unknown LCSS curve {cid}")
    points = state.curve_rows[cid]
    if curve.x[0] != 0:
        raise points[0].error(f"LCSS {cid} must start at zero plastic strain")
    # A zero crossing would activate a separate implicit deletion criterion.
    for i, stress in enumerate(curve.y):
        if stress <= 0 or (i and stress < curve.y[i - 1]):
            raise points[i].error(f"LCSS {cid} requires positive, nondecreasing yield stress")
    with np.errstate(over="ignore", under="ignore"):
        x, y = curve.x.astype(np.float32), curve.y.astype(np.float32)
    invalid = ~np.isfinite(x) | ~np.isfinite(y) | (y == 0)
    invalid[1:] |= x[1:] <= x[:-1]
    if invalid.any():
        raise points[np.flatnonzero(invalid)[0]].error(
            f"LCSS {cid} exceeds float32 range or loses distinct strain knots")
    material = TabulatedPlasticMaterial(
        mid, f"MAT_024_{mid}", rho, E=young, nu=nu,
        curves=[(0., curve.x.copy(), curve.y.copy())], rate_mode="deviatoric",
    )
    try:
        state.model.add_material(material)
        if failure:
            # Constant fracture strain gives damage sum(delta_eps_p / FAIL).
            state.model.add_failure(JohnsonCookFailure(mid, mid, D1=failure))
    except ValueError as exc:
        raise data.error(str(exc)) from exc
