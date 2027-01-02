# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - starter/source/materials/mat/mat002/hm_read_mat02_jc.F90
#   - starter/source/materials/mat/mat002/hm_read_mat02_zerilli.F90
#   - starter/source/materials/mat/mat028/hm_read_mat28.F
#   - starter/source/materials/mat/mat036/hm_read_mat36.F
#   - hm_cfg_files/config/CFG/radioss2017/MAT/matl36_plas_tab.cfg
#   - hm_cfg_files/config/CFG/radioss2025/MAT/matl2_plas_johns.cfg
#   - hm_cfg_files/config/CFG/radioss2023/MAT/matl2_plas_zeril.cfg
#   - hm_cfg_files/config/CFG/radioss2026/MAT/matl44_cowper.cfg
#   - starter/source/materials/mat/mat044/hm_read_mat44.F
#   - starter/source/materials/fail/johnson_cook/hm_read_fail_johnson.F
#   - starter/source/tools/curve/hm_read_funct.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Starter material, tabulated function and solid failure cards.

OpenCourant resolves the supported LAW2, PLAS_ZERIL and LAW44 VP flags
to total strain rate. Single-curve LAW36 supplies deviatoric rate to
failure models. Multi-rate solid LAW36 filters this rate before yield and failure.

For PLAS_ZERIL with C1 != 0 we reject rate-sensitive strength or failure.
Native ISRATE=1 freezes EPSD at zero cutoff despite VP=2. See
starter/source/materials/mat/mat002/hm_read_mat02_zerilli.F90:153,282
and engine/source/materials/mat_share/mstrain_rate.F:87.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

from miniexp.io.units import parse_unit_factor
from miniexp.model import (
    CowperSymondsMaterial, ElasticMaterial, HoneycombFailure, HoneycombMaterial, JohnsonCookMaterial, Model,
    TabulatedPlasticMaterial, ZerilliArmstrongMaterial, _check_int32_id,
)
from ._material_helpers import _BLANK, _F, _I, _check_cards, _material_header
from .cards import _parse_id, _parse_mixed_row, _parse_row_floats, _parse_row_ints, _row_ctx
from .materials_nonlinear import (
    _PendingLaw70,
    _PendingViscProny,
    _parse_fail_johnson,
    _parse_mat_law34,
    _parse_mat_law42,
    _parse_mat_law70,
    _parse_visc_prony,
)

if TYPE_CHECKING:
    from .starter import _RadState


def _parse_funct(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2:
        raise ValueError(f"Expected /FUNCT/<curve_id> in {ctx}")
    cid = _parse_id(hdr[1], "curve_id", ctx)
    points = []
    for line in lines[1:]:
        if line.strip():
            points.append(_parse_mixed_row(line, [_F, _F], ctx=ctx, required=2))
    if len(points) < 2:
        raise ValueError(f"Expected positive curve ID and at least two points in {ctx}")
    xs, ys = zip(*points)
    st.model.add_curve(cid, xs, ys, name=lines[0].strip())


def _parse_mat_law1(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    _check_cards(lines, 3, 3, ctx)
    mid, name, rho = _material_header(hdr, lines, ctx)
    E, nu = _parse_row_floats(lines[2], 2, ctx=ctx)
    st.model.add_material(ElasticMaterial(mat_id=mid, name=name, rho=rho, E=E, nu=nu))


def _parse_mat_law2(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    _check_cards(lines, 4, 5, ctx)
    mid, name, rho = _material_header(hdr, lines, ctx)
    E, nu, flag, vp, pmin = _parse_mixed_row(lines[2], [_F, _F, _I, _I, _F], ctx=ctx, required=2)
    if flag or vp not in (0, 2) or pmin:
        raise ValueError(f"Unsupported Iflag/flagVP/Pmin in {ctx}")
    A, B, n, eps_max, sig_max = _parse_row_floats(lines[3], 5, ctx=ctx)
    if A <= 0 or not 0 <= n <= 1:
        raise ValueError(f"Expected A > 0 and 0 <= n <= 1 in {ctx}")
    if eps_max < 0:
        raise ValueError(f"Negative EPS_p_max in {ctx}")
    C, eps0, icc, smooth, cut, hard = _parse_mixed_row(
        lines[4] if len(lines) > 4 else "", [_F, _F, _I, _I, _F, _F], ctx=ctx,
    )
    if icc not in (0, 1, 2) or smooth or cut or hard:
        raise ValueError(f"Unsupported ICC/Fsmooth/F_cut/C_hard in {ctx}")
    if eps0 < 0 or (C and eps0 == 0):
        raise ValueError(f"Invalid EPS_DOT_0 in {ctx}")
    st.model.add_material(JohnsonCookMaterial(
        mat_id=mid, name=name, rho=rho, E=E, nu=nu, A=A, B=B, n=n or 1.0,
        eps_max=eps_max, sigma_max=sig_max, C=C, eps0_dot=eps0 or 1.0, rate_mode="total", icc=int(icc or 1),
    ))


@dataclass
class _PendingLaw28:
    material: HoneycombMaterial
    curve_id: int
    scale: float
    ctx: str

    def resolve(self, model: Model) -> None:
        if self.curve_id not in model.curves:
            raise KeyError(f"{self.ctx}: Undefined curve ID={self.curve_id}")
        y = model.curves[self.curve_id].y
        if y[0] <= 0 or not (y == y[0]).all():
            raise ValueError(f"{self.ctx}: LAW28 requires a positive constant /FUNCT/{self.curve_id}")
        self.material.cap = self.scale * float(y[0])


def _parse_mat_law28(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    """hm_read_mat28.F:110-180. FScale has pressure units and strain limits are dimensionless."""
    ctx = st._ctx(hdr, lineno)
    _check_cards(lines, 8, 8, ctx)
    if len(hdr) != 3:
        raise ValueError(f"Expected /MAT/LAW28/<mat_id> in {ctx}")
    mid = _parse_id(hdr[2], "mat_id", ctx)
    rho, ref = _parse_row_floats(lines[1], 2, ctx=_row_ctx(lines, 1, ctx))
    normal = _parse_row_floats(lines[2], 3, ctx=_row_ctx(lines, 2, ctx))
    shear = _parse_row_floats(lines[3], 3, ctx=_row_ctx(lines, 3, ctx))
    E = normal[0]
    if ref or E <= 0 or normal != [E] * 3 or shear != [E / 2] * 3:
        raise ValueError(f"LAW28 requires default reference density, equal E>0 and G=E/2 in {ctx}")
    ids, scales, limits = [], [], []
    for row in (4, 6):
        a, b, c, flag, *factors = _parse_mixed_row(
            lines[row], [_I] * 4 + [_F] * 3, required=4, ctx=_row_ctx(lines, row, ctx),
        )
        if flag != 1:
            raise ValueError(f"LAW28 requires Iflag=1 in {_row_ctx(lines, row, ctx)}")
        ids.extend((a, b, c))
        scales.extend(factor or 1.0 for factor in factors)
        limits.extend(_parse_row_floats(lines[row+1], 3, ctx=_row_ctx(lines, row+1, ctx)))
    if len(set(ids)) != 1 or ids[0] <= 0 or len(set(scales)) != 1 or scales[0] <= 0:
        raise ValueError(f"LAW28 requires one common positive curve ID and pressure scale in {ctx}")
    cid = _check_int32_id(ids[0], "curve_id", ctx)
    material = HoneycombMaterial(mid, lines[0].strip() or f"mat_{mid}", rho, E=E)
    st.model.add_material(material)
    st.law28_raw.append(_PendingLaw28(material, cid, scales[0], ctx))
    if any(limits):
        failure = HoneycombFailure(mid, mid, limits=tuple(limits))
        failure.validate()
        st.model.add_failure(failure)


@dataclass
class _PendingLaw36:
    """Curve definitions can occur after the material that references them."""

    material: TabulatedPlasticMaterial
    entries: list[tuple[int, float, float]]
    ctx: str

    def resolve(self, model: Model) -> None:
        if len(self.entries) > 1 and not self.material.rate_cutoff:
            # Resolve after /BEGIN, in input units before Starter conversion.
            self.material.rate_cutoff = 10000.0 * parse_unit_factor(model.source_units[2], "time", ctx=self.ctx)
        for curve_id, scale, rate in self.entries:
            if curve_id not in model.curves:
                raise KeyError(f"{self.ctx}: Undefined curve ID={curve_id}")
            curve = model.curves[curve_id]
            stress = curve.y * (scale or 1.0)
            self.material.curves.append((rate, curve.x.copy(), stress))
        # hm_read_mat36.F:199-209 repeats the first curve below its rate.
        if len(self.entries) > 1 and self.entries[0][2] > 0:
            _, strain, stress = self.material.curves[0]
            self.material.curves.insert(0, (0.0, strain.copy(), stress.copy()))
        model.add_material(self.material)


def _parse_mat_law36(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(lines) < 5:
        raise ValueError(f"Incomplete material in {ctx}")
    mid, name, rho = _material_header(hdr, lines, ctx)
    E, nu, eps_max, eps_t, eps_m = _parse_row_floats(lines[2], 5, ctx=ctx)
    if not 0 <= nu < 0.5:
        raise ValueError(f"Expected 0 <= nu < 0.5 in {ctx}")
    if eps_max < 0 or eps_t or eps_m:
        raise ValueError(f"Unsupported Eps_p_max/Eps_t/Eps_m in {ctx}")
    count, smooth, hard, cut, eps_f, vp = _parse_mixed_row(
        lines[3], [_I, _I, _F, _F, _F, _BLANK, _I], ctx=ctx,
    )
    if not 1 <= count <= 100:
        raise ValueError(f"N_funct must be in [1, 100] in {ctx}")
    if hard or eps_f or vp or cut < 0 or smooth not in (0, 1) or (count == 1 and (smooth or cut)):
        raise ValueError(f"Unsupported F_smooth/C_hard/F_cut/Eps_f/VP in {ctx}")
    # Fscale applies to the optional pressure function only.
    idp, _, ide, einf, ce = _parse_mixed_row(lines[4], [_I, _F, _I, _F, _F], ctx=ctx)
    if idp or ide or einf or ce:
        raise ValueError(f"Unsupported fct_IDp/Fct_IDE/EInf/CE in {ctx}")

    rows = (count + 4) // 5
    _check_cards(lines, 5 + 3 * rows, 5 + 3 * rows, ctx)
    entries = []
    for j in range(rows):
        size = min(5, count - 5 * j)
        ids = _parse_row_ints(lines[5 + j], size, ctx=ctx)
        scales = _parse_row_floats(lines[5 + rows + j], size, ctx=ctx)
        rates = _parse_row_floats(lines[5 + 2 * rows + j], size, ctx=ctx)
        for curve_id, scale, rate in zip(ids, scales, rates):
            _check_int32_id(curve_id, "curve_id", ctx)
            if curve_id <= 0:
                raise ValueError(f"Expected positive curve IDs in {ctx}")
            if count > 1 and scale < 0:
                raise ValueError(f"{ctx}: Expected nonnegative LAW36 scales")
            if rate < 0 or (entries and rate <= entries[-1][2]):
                raise ValueError(f"{ctx}: Expected nonnegative strictly increasing LAW36 rates")
            entries.append((curve_id, scale, rate))
    material = TabulatedPlasticMaterial(
        mat_id=mid, name=name, rho=rho, E=E, nu=nu, eps_max=eps_max,
        # engine/source/materials/mat_share/mulaw.F90:1143-1147 sets IDEV=1
        # for LAW36, including static curves with rate-sensitive failure.
        rate_mode="deviatoric", rate_cutoff=cut,
    )
    st.law36_raw.append(_PendingLaw36(material, entries, ctx))


def _parse_mat_law44(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    _check_cards(lines, 5, 6, ctx)
    mid, name, rho = _material_header(hdr, lines, ctx)
    E, nu, flag = _parse_mixed_row(lines[2], [_F, _F, _I], ctx=ctx, required=2)
    if not 0 <= nu < 0.5:
        raise ValueError(f"Expected 0 <= nu < 0.5 in {ctx}")
    A, B, n, hard, sig_max = _parse_row_floats(lines[3], 5, ctx=ctx, defaults={2: 1.0})
    C, P, icc, smooth, cut, vp = _parse_mixed_row(
        lines[4], [_F, _F, _I, _I, _F, _BLANK, _I], ctx=ctx,
    )
    if flag or hard or icc not in (0, 1, 2) or smooth or cut or vp not in (0, 2):
        raise ValueError(f"Unsupported Iflag/C_hard/ICC/Ismooth/F_cut/VP in {ctx}")
    eps_max, epst1, epst2 = _parse_row_floats(lines[5] if len(lines) > 5 else "", 3, ctx=ctx)
    if eps_max < 0 or epst1 or epst2:
        raise ValueError(f"Unsupported EPS_MAX/EPST1/EPST2 in {ctx}")
    mat = CowperSymondsMaterial(
        mat_id=mid, name=name, rho=rho, E=E, nu=nu, A=A, B=B, n=n, rate_mode="total",
        C=C, P=P or 1.0, sigma_max=sig_max, icc=int(icc or 1), eps_max=eps_max,
    )
    mat.check_virgin_yield(ctx)
    st.model.add_material(mat)


def _reject_zeril_filter(ctx: str, coefficient: str) -> None:
    raise ValueError(
        f"{ctx}: OpenCourant PLAS_ZERIL forces strain-rate filtering for C1 != 0 even at Fcut=0. "
        f"With {coefficient} != 0 the result differs from unfiltered total rate. "
        "Use Python ZerilliArmstrongMaterial directly for unfiltered rate studies."
    )


def _parse_mat_plas_zeril(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    _check_cards(lines, 6, 6, ctx)
    mid, name, rho = _material_header(hdr, lines, ctx)
    E, nu, vp = _parse_mixed_row(lines[2], [_F, _F, _BLANK, _I], ctx=ctx, required=2)
    C0, C5, n, eps_max, sig_max = _parse_row_floats(lines[3], 5, ctx=ctx)
    C1, eps0, icc, smooth, cut = _parse_mixed_row(lines[4], [_F, _F, _I, _I, _F], ctx=ctx)
    C3, C4, rho_cp, temp = _parse_row_floats(lines[5], 4, ctx=ctx)
    if vp not in (0, 2) or eps_max < 0 or icc not in (0, 1, 2) or smooth or cut or rho_cp:
        raise ValueError(f"Unsupported flagVP/EPS_max/ICC/Fsmooth/Fcut/rhoC_p in {ctx}")
    if eps0 < 0 or (C1 and eps0 == 0):
        raise ValueError(f"Invalid EPS_0 in {ctx}")
    if C0 <= 0 or not 0 <= n <= 1:
        raise ValueError(f"Expected C0 > 0 and 0 <= n <= 1 in {ctx}")
    if C1 and C4:
        _reject_zeril_filter(ctx, "C4")
    if C3 < 0 or C4 < 0:
        raise ValueError(f"Negative C3/C4 in {ctx}")
    # hm_read_mat02_zerilli.F90:162 sets T_r to THREE100 for nonpositive input.
    st.model.add_material(ZerilliArmstrongMaterial(
        mat_id=mid, name=name, rho=rho, E=E, nu=nu, C0=C0, C1=C1, C3=C3, C4=C4,
        C5=C5, n=n or 1.0, eps0_dot=eps0 or 1.0, rate_mode="total",
        temp_ref=temp if temp > 0 else 300.0, sigma_max=sig_max,
        icc=int(icc or 1), eps_max=eps_max,
    ))
