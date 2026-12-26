# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p14_solid.cfg
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p1_shell.cfg
#   - starter/source/properties/shell/hm_read_prop01.F
#   - engine/source/elements/sh3n/coquedk/cncoef3.F
#   - starter/source/properties/solid/hm_read_prop14.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Solid and shell property cards."""

from __future__ import annotations

from typing import TYPE_CHECKING, List
import warnings

from miniexp.model import ShellProperty, SolidProperty
from .cards import _parse_id, _parse_mixed_row, _parse_row_floats

if TYPE_CHECKING:
    from .starter import _RadState


def _parse_prop_solid(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /PROP/SOLID/<prop_id> (unit IDs not yet supported) in {ctx}")
    prop_id = _parse_id(hdr[2], "prop_id", ctx)
    if len(lines) < 2:
        raise ValueError(f"Incomplete /PROP/SOLID card in {ctx}")
    name = lines[0].strip() or f"prop_{prop_id}"
    isolid, ismstr, *flags, dn = _parse_mixed_row(
        lines[1], [("i", 10)] * 8 + [("f", 20)], ctx=ctx,
    )
    if isolid not in (0, 1, 24):
        raise ValueError(f"Unsupported Isolid={isolid} in {ctx}")
    if ismstr not in (0, 2):
        raise ValueError(f"Unsupported Ismstr={ismstr} in {ctx}")
    iale, icpre, itetra10, inpts, itetra4, iframe = flags
    if itetra4 not in (0, 1000):
        raise ValueError(f"Unsupported Itetra4={itetra4} in {ctx}")
    for key, value in (("Iale", iale), ("Icpre", icpre), ("Itetra10", itetra10),
                       ("Inpts", inpts), ("Iframe", iframe)):
        if value:
            raise ValueError(f"Unsupported {key}={value} in {ctx}")
    if dn:
        raise ValueError(f"Unsupported Dn={dn} in {ctx}")
    qa, qb, h, lam, mu = _parse_row_floats(lines[2] if len(lines) > 2 else "", 5, ctx=ctx)
    if min(qa, qb, h) < 0 or lam or mu or any(line.strip() for line in lines[3:]):
        raise ValueError(f"Unsupported viscosity or extra card in {ctx}")
    st.model.add_property(SolidProperty(
        prop_id=prop_id, name=name, hg_visc=h or 0.05, hg_stiff=0.0 if isolid == 1 else 0.15,
        q1_quad=qa or 1.5, q2_lin=qb or 0.06, isolid=int(isolid), itetra4=int(itetra4),
    ))


def _parse_prop_shell(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /PROP/SHELL/<prop_id> (unit IDs not yet supported) in {ctx}")
    prop_id = _parse_id(hdr[2], "prop_id", ctx)
    if len(lines) < 4:
        raise ValueError(f"Incomplete /PROP/SHELL card in {ctx} (expected 4 cards)")
    if any(line.strip() for line in lines[4:]):
        raise ValueError(f"Unexpected extra card in {ctx}")
    name = lines[0].strip() or f"prop_{prop_id}"
    ishell, ismstr, ish3, idrill, ipinch, p_thick_fail = _parse_mixed_row(
        lines[1], [("i", 10)] * 5 + [("blank", 10), ("f", 20)], ctx=ctx,
    )
    if ishell not in (0, 1, 24):
        raise ValueError(f"Unsupported Ishell={ishell} in {ctx}")
    if ismstr not in (0, 2):
        raise ValueError(f"Unsupported Ismstr={ismstr} in {ctx} (supported: 0/2)")
    if ish3 not in (0, 1, 2):
        raise ValueError(f"Unsupported Ish3n={ish3} in {ctx}")
    for key, value in (("Idrill", idrill), ("Ipinch", ipinch)):
        if value:
            raise ValueError(f"Unsupported {key}={value} in {ctx}")
    if p_thick_fail:
        raise ValueError(f"Unsupported P_Thick_Fail={p_thick_fail} in {ctx}")
    hm, hf, hr, dm, dn = _parse_row_floats(lines[2], count=5, width=20, ctx=ctx)
    if min(hm, hf, hr) < 0.0:
        raise ValueError(f"Shell hourglass coefficients must be >= 0 in {ctx}")
    eff_ishell = int(ishell or 1)
    if dm or dn < 0.0 or (dn and eff_ishell != 24):
        raise ValueError(f"Unsupported shell damping Dm={dm}, Dn={dn} in {ctx}")
    if eff_ishell == 24:
        # HM_READ_PROP01 moves Dn into GEO(13), read as AMU by CNCOEF3.
        if any(h not in (0.0, 0.01) for h in (hm, hf, hr)):
            warnings.warn(
                f"{ctx}: QEPH ignores Hm/Hf/Hr and uses Dn (default 0.015).",
                UserWarning, stacklevel=2,
            )
        hm = hf = hr = float(dn or 0.015)
    n_ipts, istrain, thick, ashear, ithick, iplas, ipos = _parse_mixed_row(
        lines[3],
        [("i", 10), ("i", 10), ("f", 20), ("f", 20), ("blank", 10), ("i", 10), ("i", 10), ("i", 10)],
        ctx=ctx,
    )
    if n_ipts == 0:
        n_ipts = 5
    if not (1 <= int(n_ipts) <= 9):
        raise ValueError(f"Unsupported shell N={n_ipts} in {ctx} (supported: 1..9 or 0->5)")
    if istrain:
        raise ValueError(f"Unsupported Istrain={istrain} in {ctx}")
    if thick <= 0.0:
        raise ValueError(f"Shell Thick must be > 0 in {ctx}, got {thick}")
    if ashear < 0.0:
        raise ValueError(f"Shell Ashear must be >= 0 in {ctx}, got {ashear}")
    if iplas == 2:
        raise ValueError("Unsupported Iplas=2 (non-iterative radial return not implemented; "
                         f"use Iplas=1 or 0->1 iterative plane stress) in {ctx}")
    if iplas not in (0, 1):
        raise ValueError(f"Unsupported Iplas={iplas} in {ctx}")
    if iplas == 0:
        warnings.warn(
            f"{ctx}: Iplas=0 defaults to Radial Return (2) in OpenCourant, "
            "but miniexp uses iterative plane stress (Iplas=1).",
            UserWarning,
            stacklevel=2,
        )
    for key, value in (("Ithick", ithick), ("Ipos", ipos)):
        if value:
            raise ValueError(f"Unsupported {key}={value} in {ctx}")
    eff_ashear = (5.0 / 6.0) if ashear == 0.0 else float(ashear)
    st.model.add_property(ShellProperty(
        prop_id=prop_id, name=name, thickness=float(thick), n_ipts=int(n_ipts),
        ishell=eff_ishell, ismstr=2 if int(ismstr) == 0 else int(ismstr),
        ish3n=int(ish3 or 2), iplas=int(iplas or 1), ashear=eff_ashear,
        hm=float(hm or 0.01), hf=float(hf or 0.01), hr=float(hr or 0.01),
    ))
