# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant source correspondence:
#   starter/source/materials/mat/mat032/hm_read_mat32.F
#   starter/source/materials/mat/mat043/hm_read_mat43.F
#   starter/source/materials/mat/mat025/read_mat25_tsaiwu.F90
#   hm_cfg_files/config/CFG/radioss140/MAT/matl32_hill.cfg
#   hm_cfg_files/config/CFG/radioss2021/MAT/matl43_HILL_TAB.cfg
#   hm_cfg_files/config/CFG/radioss2019/MAT/matl25_compsh.cfg

"""Native plane-stress materials. Curve coordinates stay in input units
until the common Starter conversion pass, including pressure-valued Fscale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from miniexp.model import (
    CompositeFailure, CompositeShellMaterial, HillMaterial, HillTabMaterial,
    Model, _check_int32_id,
)
from .cards import _parse_mixed_row, _parse_row_floats
from ._material_helpers import _BLANK, _F, _I, _check_cards, _material_header

if TYPE_CHECKING:
    from .starter import _RadState


def _parse_mat_law32(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    _check_cards(lines, 6, 6, ctx)
    mid, name, rho = _material_header(hdr, lines, ctx)
    E, nu = _parse_row_floats(lines[2], 2, ctx=ctx)
    A, eps0, n, eps_max, sigma_max = _parse_row_floats(lines[3], 5, ctx=ctx)
    rate, m = _parse_row_floats(lines[4], 2, ctx=ctx)
    if eps_max or rate or m:
        raise ValueError(f"Unsupported EPS_max/EPS_DOT_0/m in {ctx}")
    r00, r45, r90, iyield = _parse_mixed_row(
        lines[5], [_F, _F, _F, ("blank", 20), _I], required=3, ctx=ctx,
    )
    st.model.add_material(HillMaterial(
        mat_id=mid, name=name, rho=rho, E=E, nu=nu, A=A, eps0=eps0, n=n or 1.0,
        sigma_max=sigma_max, r00=r00, r45=r45, r90=r90, iyield=int(iyield),
    ))


@dataclass
class _PendingLaw43:
    """Resolve /FUNCT after reading all cards, before validating the material."""

    mid: int
    name: str
    rho: float
    E: float
    nu: float
    r00: float
    r45: float
    r90: float
    iyield: int
    eps_max: float
    references: list[tuple[int, float, float]]
    ctx: str

    def resolve(self, model: Model) -> None:
        curves = []
        for cid, scale, rate in self.references:
            if cid not in model.curves:
                raise ValueError(f"Undefined curve ID={cid} in {self.ctx}")
            curve = model.curves[cid]
            curves.append((rate, curve.x.copy(), curve.y * scale))
        model.add_material(HillTabMaterial(
            mat_id=self.mid, name=self.name, rho=self.rho, E=self.E, nu=self.nu,
            r00=self.r00, r45=self.r45, r90=self.r90, iyield=self.iyield, curves=curves,
            eps_max=self.eps_max,
        ))


def _parse_mat_law43(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    _check_cards(lines, 7, 16, ctx)
    mid, name, rho = _material_header(hdr, lines, ctx)
    E, nu = _parse_row_floats(lines[2], 2, ctx=ctx)
    if any(_parse_mixed_row(lines[3], [_I, _BLANK, _F, _F], ctx=ctx)):
        raise ValueError(f"Unsupported funct_IDE/Einf/CE in {ctx}")
    r00, r45, r90, hard, iyield = _parse_mixed_row(
        lines[4], [_F] * 4 + [_I], required=3, ctx=ctx,
    )
    if hard:
        raise ValueError(f"Unsupported C_hard in {ctx}")
    eps_max, *options = _parse_mixed_row(lines[5], [_F] * 4 + [_I], ctx=ctx)
    if eps_max < 0 or any(options):
        raise ValueError(f"Unsupported EPSP_max/EPS_t/EPS_m/Fcut/Fsmooth in {ctx}")
    references = []
    for row in lines[6:]:
        cid, scale, rate = _parse_mixed_row(row, [_I, _BLANK, _F, _F], required=1, ctx=ctx)
        if cid <= 0 or scale < 0:
            raise ValueError(f"Invalid func_ID/Fscale in {ctx}")
        references.append((_check_int32_id(int(cid), "curve_id", ctx), scale or 1.0, rate))
    st.law43_raw.append(_PendingLaw43(
        mid, name, rho, E, nu, r00, r45, r90, int(iyield), eps_max, references, ctx,
    ))


def _parse_mat_law25(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    _check_cards(lines, 9, 11, ctx)
    mid, name, rho = _material_header(hdr, lines, ctx)
    e11, e22, nu12, iflag, e33 = _parse_mixed_row(
        lines[2], [_F] * 3 + [_I, _BLANK, _F], ctx=ctx,
    )
    if iflag or e33:
        raise ValueError(f"Unsupported LAW25 Iflag/E33 in {ctx}")
    g12, g23, g31, f1, f2 = _parse_row_floats(lines[3], 5, ctx=ctx)
    t1, m1, t2, m2, dmax = _parse_row_floats(lines[4], 5, ctx=ctx)
    wp_max, wp_ref, ioff, ratio = _parse_mixed_row(
        lines[5], [_F, _F, _I, _BLANK, _F], ctx=ctx,
    )
    if ratio not in (0, 1) or ioff not in (0, 6) or (ioff == 0 and (wp_max or f1 or f2)):
        raise ValueError(f"Unsupported LAW25 Ioff/ratio, failure requires Ioff=6 in {ctx}")
    failure = None
    if ioff == 6:
        failure = CompositeFailure(fail_id=-mid, mat_id=mid, eps_f1=f1, eps_f2=f2, wp_max=wp_max)
    b, n, fmax = _parse_row_floats(lines[6], 3, ctx=ctx)
    xt, yt, xc, yc, alpha = _parse_row_floats(lines[7], 5, ctx=ctx)
    sc, stens, c, rate, icc = _parse_mixed_row(lines[8], [_F] * 4 + [_I], ctx=ctx)
    if c or rate or icc:
        raise ValueError(f"Unsupported LAW25 strain-rate C/EPS_DOT_0/ICC in {ctx}")
    if len(lines) >= 10 and any(_parse_row_floats(lines[9], 3, ctx=ctx)):
        raise ValueError(f"Unsupported LAW25 delamination GAMMA_ini/GAMMA_max/Dmax in {ctx}")
    if len(lines) == 11 and any(_parse_mixed_row(lines[10], [_I, _F], ctx=ctx)):
        raise ValueError(f"Unsupported LAW25 Fsmooth/Fcut in {ctx}")
    st.model.add_material(CompositeShellMaterial(
        mat_id=mid, name=name, rho=rho, E11=e11, E22=e22, nu12=nu12,
        G12=g12, G23=g23, G31=g31, sig_1yt=xt, sig_2yt=yt, sig_1yc=xc, sig_2yc=yc,
        sig_12yc=sc, sig_12yt=stens, alpha=alpha or 1.0, b=b, n=n or 1.0,
        fmax=fmax or 1e20, wp_ref=wp_ref or 1.0, eps_t1=t1, eps_m1=m1,
        eps_t2=t2, eps_m2=m2, dmax=dmax or 0.999, failure=failure,
    ))
