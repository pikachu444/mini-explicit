# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - starter/source/materials/mat/mat034/hm_read_mat34.F
#   - starter/source/materials/mat/mat042/hm_read_mat42.F
#   - starter/source/materials/mat/mat070/hm_read_mat70.F
#   - starter/source/materials/fail/johnson_cook/hm_read_fail_johnson.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Radioss nonlinear, viscoelastic, foam, hyperelastic, and failure card parsers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

from miniexp.model import (
    ElasticMaterial, HyperelasticMaterial, JohnsonCookFailure, MAX_OGDEN_TERMS,
    MAX_PRONY_TERMS, Model, TabulatedFoamMaterial, ViscoelasticMaterial, _check_int32_id,
)
from ._material_helpers import _BLANK, _F, _I, _check_cards, _material_header
from .cards import _parse_id, _parse_mixed_row, _parse_row_floats, _parse_row_ints, _row_ctx

if TYPE_CHECKING:
    from .starter import _RadState


def _parse_mat_law34(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    _check_cards(lines, 4, 5, ctx)
    mid, name, rho = _material_header(hdr, lines, ctx)
    K, = _parse_row_floats(lines[2], 1, ctx=ctx)
    G0, Gl, beta = _parse_row_floats(lines[3], 3, ctx=ctx)
    if len(lines) > 4 and lines[4].strip():
        p0, phi, gamma0 = _parse_row_floats(lines[4], 3, ctx=ctx)
        if p0 != 0.0 or phi != 0.0 or gamma0 != 0.0:
            raise ValueError(f"Unsupported foam air pressure P0/Phi/Gamma0 in {ctx}")
    if rho <= 0.0 or K <= 0.0 or G0 <= 0.0 or Gl < 0.0 or G0 < Gl or beta <= 0.0:
        raise ValueError(
            f"Invalid LAW34 parameters (rho={rho}, K={K}, G0={G0}, Gl={Gl}, beta={beta}) in {ctx}"
        )
    st.model.add_material(
        ViscoelasticMaterial.from_boltzmann(
            mat_id=mid, name=name, rho=rho, K=K, G0=G0, G_inf=Gl, beta=beta
        )
    )


@dataclass
class _PendingViscProny:
    """/VISC/PRONY cards may appear before or after the referenced /MAT/LAW1 card."""

    mat_id: int
    prony_shear: List[tuple[float, float]]
    prony_bulk: List[tuple[float, float]]
    ctx: str

    def resolve(self, model: Model) -> None:
        if self.mat_id not in model.materials:
            raise KeyError(f"{self.ctx}: Undefined material ID={self.mat_id}")
        base = model.materials[self.mat_id]
        if not isinstance(base, ElasticMaterial):
            raise ValueError(
                f"{self.ctx}: /VISC/PRONY only supports /MAT/LAW1 base material, "
                f"got {base.law_type!r} (mat_id={self.mat_id})"
            )
        if not (-1.0 < base.nu < 0.5) or base.E <= 0.0 or base.rho <= 0.0:
            raise ValueError(f"{self.ctx}: Invalid base elastic properties on mat_id={self.mat_id}")
        K_inf = base.E / (3.0 * (1.0 - 2.0 * base.nu))
        G_inf = base.E / (2.0 * (1.0 + base.nu))
        model.materials[self.mat_id] = ViscoelasticMaterial(
            mat_id=base.mat_id,
            name=base.name,
            rho=base.rho,
            K_inf=K_inf,
            G_inf=G_inf,
            prony_shear=list(self.prony_shear),
            prony_bulk=list(self.prony_bulk),
        )


def _parse_visc_prony(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /VISC/PRONY/<mat_id> in {ctx}")
    mid = _parse_id(hdr[2], "mat_id", ctx)
    if not lines:
        raise ValueError(f"Incomplete block in {ctx}")
    m_order, kv, itab, ishape = _parse_mixed_row(
        lines[0], [_I, _BLANK, _F, _I, _I], ctx=ctx, required=1
    )
    if not (1 <= m_order <= MAX_PRONY_TERMS):
        raise ValueError(
            f"Unsupported Prony order M={m_order} (supported: 1..{MAX_PRONY_TERMS}) in {ctx}"
        )
    if kv != 0.0 or itab != 0 or ishape != 0:
        raise ValueError(f"Unsupported K_v/Itab/Ishape ({kv}, {itab}, {ishape}) in {ctx}")
    _check_cards(lines, 1 + m_order, 1 + m_order, ctx)
    prony_shear: List[tuple[float, float]] = []
    prony_bulk: List[tuple[float, float]] = []
    for i in range(m_order):
        gi, bi, ki, bki = _parse_row_floats(lines[1 + i], 4, ctx=ctx)
        if gi < 0.0 or ki < 0.0 or bi < 0.0 or bki < 0.0:
            raise ValueError(f"Negative Prony parameter in {ctx} row {i + 1}")
        if gi > 0.0 and bi <= 0.0:
            raise ValueError(f"Expected Beta_i > 0 when G_i > 0 in {ctx} row {i + 1}")
        if ki > 0.0 and bki <= 0.0:
            raise ValueError(f"Expected Beta_ki > 0 when K_i > 0 in {ctx} row {i + 1}")
        if gi == 0.0 and ki == 0.0:
            raise ValueError(f"Expected at least one of G_i or K_i > 0 in {ctx} row {i + 1}")
        if gi > 0.0:
            prony_shear.append((gi, bi))
        if ki > 0.0:
            prony_bulk.append((ki, bki))
    st.visc_prony_raw.append(_PendingViscProny(mid, prony_shear, prony_bulk, ctx))


@dataclass
class _PendingLaw70:
    """Deferred /MAT/LAW70 curve resolution (curves may appear after the material card)."""

    material: TabulatedFoamMaterial
    load_fid: int
    load_scale: float
    unload_fid: int
    unload_scale: float
    ctx: str

    def resolve(self, model: Model) -> None:
        if self.load_fid not in model.curves:
            raise KeyError(f"{self.ctx}: Undefined load curve ID={self.load_fid}")
        lc = model.curves[self.load_fid]
        self.material.load_curve = (lc.x.copy(), lc.y * self.load_scale)
        if self.unload_fid > 0:
            if self.unload_fid not in model.curves:
                raise KeyError(f"{self.ctx}: Undefined unload curve ID={self.unload_fid}")
            uc = model.curves[self.unload_fid]
            self.material.unload_curve = (uc.x.copy(), uc.y * self.unload_scale)
        model.add_material(self.material)


def _parse_mat_law70(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(lines) < 5:
        raise ValueError(f"Incomplete material in {ctx}")
    mid, name, rho = _material_header(hdr, lines, ctx)
    E0, nu, E_max, eps_max, itens = _parse_mixed_row(
        lines[2], [_F, _F, _F, _F, _I], ctx=ctx, required=2
    )
    # Card 3 column 2 is Israte in OpenCourant (hm_read_mat70.F); any nonzero value is rejected.
    fcut, israte, nload, nunload, iflag, shape, hys = _parse_mixed_row(
        lines[3], [_F, _I, _I, _I, _I, _F, _F], ctx=ctx, required=3
    )
    if rho <= 0.0 or E0 <= 0.0 or not (0.0 <= nu < 0.5):
        raise ValueError(f"Invalid rho/E0/nu ({rho}, {E0}, {nu}) in {ctx}")
    if E_max < 0.0 or eps_max < 0.0:
        raise ValueError(f"Negative E_max/EPS_max in {ctx}")
    if shape < 0.0:
        raise ValueError(f"Negative Shape={shape} in {ctx}")
    if hys < 0.0 or hys > 1.0:
        raise ValueError(f"Invalid Hys={hys} (expected 0 or in (0, 1]) in {ctx}")
    if itens != 0 or fcut != 0.0 or israte != 0:
        raise ValueError(f"Unsupported Itens/F_cut/Israte ({itens}, {fcut}, {israte}) in {ctx}")
    if nload != 1 or nunload not in (0, 1):
        raise ValueError(
            f"Unsupported Nload={nload}/Nunload={nunload} (supported: Nload=1, Nunload in 0/1) in {ctx}"
        )
    if iflag not in (0, 1, 2, 3, 4):
        raise ValueError(f"Unsupported Iflag={iflag} in {ctx}")
    if iflag in (1, 2) and nunload == 0:
        raise ValueError(f"Iflag={iflag} requires Nunload=1 in {ctx}")
    expected_cards = 5 + nunload
    _check_cards(lines, expected_cards, expected_cards, ctx)

    load_fid, _rate_l, load_scale = _parse_mixed_row(
        lines[4], [_I, _F, _F], ctx=ctx, required=1
    )
    _check_int32_id(load_fid, "funcID_load", ctx)
    if load_fid <= 0:
        raise ValueError(f"Expected positive loading curve ID in {ctx}")
    if load_scale < 0.0:
        raise ValueError(f"Negative load curve scale={load_scale} in {ctx}")
    unload_fid = 0
    unload_scale = 1.0
    if nunload == 1:
        unload_fid, _rate_u, unload_scale = _parse_mixed_row(
            lines[5], [_I, _F, _F], ctx=ctx, required=1
        )
        _check_int32_id(unload_fid, "funcID_unload", ctx)
        if unload_fid <= 0:
            raise ValueError(f"Expected positive unloading curve ID in {ctx}")
        if unload_scale < 0.0:
            raise ValueError(f"Negative unload curve scale={unload_scale} in {ctx}")
    mat = TabulatedFoamMaterial(
        mat_id=mid,
        name=name,
        rho=rho,
        E0=E0,
        nu=nu,
        E_max=E_max,
        eps_max=1.0 if eps_max == 0.0 else eps_max,
        iflag=int(iflag),
        shape=1.0 if shape == 0.0 else shape,
        hys=1.0 if hys == 0.0 else hys,
    )
    st.law70_raw.append(
        _PendingLaw70(
            mat,
            int(load_fid),
            1.0 if load_scale == 0.0 else load_scale,
            int(unload_fid),
            1.0 if unload_scale == 0.0 else unload_scale,
            ctx,
        )
    )


def _parse_mat_law42(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    """Parse /MAT/LAW42 or /MAT/OGDEN hyperelastic rubber (hm_read_mat42.F, matl42_Ogden.cfg)."""
    ctx = st._ctx(hdr, lineno)
    # Cards: title, rho, card2, mu1..5, mu6..10, alpha1..5, [alpha6..10 (may be trimmed if blank)]
    _check_cards(lines, 6, 7, ctx)
    mid, name, rho = _material_header(hdr, lines, ctx)
    nu, sigma_cut, jstrain, fun_bulk, _fscale_bulk, m_prony, iform = _parse_mixed_row(
        lines[2], [_F, _F, _I, _I, _F, _I, _I], ctx=ctx, required=0
    )
    if rho <= 0.0:
        raise ValueError(f"Invalid rho={rho} in {ctx}")
    if not (0.0 <= nu < 0.5):
        raise ValueError(f"Invalid nu={nu} (expected in [0, 0.5)) in {ctx}")
    if sigma_cut < 0.0:
        raise ValueError(f"Negative sigma_cut={sigma_cut} in {ctx}")
    if jstrain != 0:
        raise ValueError(f"Unsupported Jstrain={jstrain} in {ctx}")
    if fun_bulk != 0:
        raise ValueError(f"Unsupported funIDbulk={fun_bulk} (tabulated bulk not supported) in {ctx}")
    if m_prony != 0:
        raise ValueError(f"Unsupported Prony order M={m_prony} in /MAT/LAW42 in {ctx}")
    if iform not in (0, 1, 2):
        raise ValueError(f"Unsupported I_form={iform} (expected 0, 1, or 2) in {ctx}")

    mu_1_5 = _parse_row_floats(lines[3], 5, ctx=ctx) if lines[3].strip() else [0.0] * 5
    mu_6_10 = _parse_row_floats(lines[4], 5, ctx=ctx) if lines[4].strip() else [0.0] * 5
    al_1_5 = _parse_row_floats(lines[5], 5, ctx=ctx) if lines[5].strip() else [0.0] * 5
    al_6_10 = (
        _parse_row_floats(lines[6], 5, ctx=ctx)
        if len(lines) >= 7 and lines[6].strip()
        else [0.0] * 5
    )

    terms = [
        (mu, al)
        for mu, al in zip(mu_1_5 + mu_6_10, al_1_5 + al_6_10)
        if mu != 0.0
    ]
    if not (1 <= len(terms) <= MAX_OGDEN_TERMS):
        raise ValueError(f"Expected 1..{MAX_OGDEN_TERMS} non-zero Ogden terms in {ctx}, got {len(terms)}")
    if any(al == 0.0 for _mu, al in terms):
        raise ValueError(f"Ogden exponent alpha cannot be 0 when mu != 0 in {ctx}")
    gmax = sum(mu * al for mu, al in terms)
    if gmax <= 0.0:
        raise ValueError(f"Ogden initial stiffness sum(mu_i*alpha_i) must be > 0, got {gmax} in {ctx}")

    st.model.add_material(HyperelasticMaterial(
        mat_id=mid,
        name=name,
        rho=rho,
        nu=0.495 if nu == 0.0 else nu,
        ogden_terms=terms,
        iform=1 if iform == 0 else int(iform),
        sigma_cut=sigma_cut,
    ))


def _parse_fail_johnson(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /FAIL/JOHNSON/<mat_id> in {ctx}")
    mid = _parse_id(hdr[2], "mat_id", ctx)
    _check_cards(lines, 2, 3, ctx)
    d1, d2, d3, d4, d5 = _parse_row_floats(lines[0], 5, ctx=_row_ctx(lines, 0, ctx))
    # IFAIL_SH affects shells and DADV applies to XFEM. Neither is used
    # for the one-point solids accepted here (IXFEM must be zero).
    eps0, shell, solid, eps_min, dadv, xfem = _parse_mixed_row(
        lines[1], [_F, _I, _I, _F, _F, _BLANK, _I], ctx=_row_ctx(lines, 1, ctx),
    )
    failip, = _parse_row_ints(lines[2] if len(lines) > 2 else "", 1, ctx=_row_ctx(lines, 2, ctx))
    if d5:
        raise ValueError(f"Unsupported D5={d5} in {_row_ctx(lines, 0, ctx)}")
    flags_ctx = _row_ctx(lines, 1, ctx)
    for name, flag in (("IFAIL_SH", shell), ("IFAIL_SO", solid)):
        if flag not in (0, 1):
            raise ValueError(f"Unsupported {name}={flag} in {flags_ctx}")
    for name, flag in (("DADV", dadv), ("IXFEM", xfem)):
        if flag:
            raise ValueError(f"Unsupported {name}={flag} in {flags_ctx}")
    if eps_min < 0:
        raise ValueError(f"Invalid EPSF_MIN={eps_min} in {flags_ctx}")
    if eps0 < 0 or (d4 and not eps0):
        raise ValueError(f"Invalid EPSILON_DOT_0={eps0} for D4={d4} in {flags_ctx}")
    if failip not in (0, 1):
        raise ValueError(f"Unsupported FAILIP={failip} in {_row_ctx(lines, 2, ctx)}")
    st.failure_ctx[mid] = ctx
    st.fail_johnson_failip[mid] = int(failip)
    st.model.add_failure(JohnsonCookFailure(
        fail_id=mid, mat_id=mid, D1=d1, D2=d2, D3=d3, D4=d4,
        eps0_dot=eps0 or 1.0, eps_f_min=eps_min,
    ))
