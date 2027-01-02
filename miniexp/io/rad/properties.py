# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p14_solid.cfg
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p1_shell.cfg
#   - starter/source/properties/shell/hm_read_prop01.F
#   - starter/source/properties/shell/hm_read_prop09.F
#   - starter/source/properties/shell/hm_read_prop10.F
#   - starter/source/properties/shell/hm_read_prop11.F
#   - hm_cfg_files/config/CFG/radioss2024/PROP/prop_p9_sh_orth.cfg
#   - hm_cfg_files/config/CFG/radioss2024/PROP/prop_p10_sh_comp.cfg
#   - hm_cfg_files/config/CFG/radioss2026/PROP/prop_p11_sh_sandw.cfg
#   - engine/source/elements/sh3n/coquedk/cncoef3.F
#   - starter/source/properties/solid/hm_read_prop14.F
#   - starter/source/properties/solid/hm_read_prop06.F
#   - hm_cfg_files/config/CFG/radioss2023/PROP/prop_p6_sol_orth.cfg
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Solid and shell property cards."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, List
import warnings

from miniexp.model import ShellPly, ShellProperty, SolidProperty, _check_int32_id
from .cards import _parse_id, _parse_mixed_row, _parse_row_floats, _reject_extra_rows, _row_ctx

if TYPE_CHECKING:
    from .starter import _RadState

_F = ("f", 20)
_I = ("i", 10)
_BLANK = ("blank", 10)


def _read_layup(
    kind: str, lines: List[str], count: int, thickness: float, ctx: str,
) -> tuple[tuple[float, float, float], float, tuple[ShellPly, ...]]:
    """Read constant co-rotating axes and centered plies, bottom to top."""
    if kind in ("TYPE9", "SH_ORTH"):
        if not lines:
            # Trailing blank cards are stripped. A missing direction uses global X.
            return (1.0, 0.0, 0.0), 0.0, ()
        vx, vy, vz, phi, ipos, ip = _parse_mixed_row(
            lines[0], [_F] * 4 + [_I, _I], ctx=ctx,
        )
        if ipos or ip or len(lines) != 1:
            raise ValueError(f"Unsupported Ipos/Ip or extra card in {ctx}")
        return (vx, vy, vz), phi, ()

    if not lines:
        raise ValueError(f"Missing laminate orientation and plies in {ctx}")
    plies = []
    if kind in ("TYPE10", "SH_COMP"):
        vx, vy, vz, skew, ipos, ip = _parse_mixed_row(
            lines[0], [_F] * 3 + [_I, _BLANK, _I, _I], ctx=ctx,
        )
        if skew or ipos or ip:
            raise ValueError(f"Unsupported Iskew/Ipos/Ip in {ctx}")
        if len(lines) != 1 + (count + 4) // 5:
            raise ValueError(f"Expected {count} ply angles, five per row in {ctx}")
        for row in lines[1:]:
            n = min(5, count - len(plies))
            angles = _parse_mixed_row(row, [_F] * n, required=n, ctx=ctx)
            plies.extend(ShellPly(angle=phi, thickness=thickness / count) for phi in angles)
    else:
        vx, vy, vz, skew, iorth, ipos, ip = _parse_mixed_row(
            lines[0], [_F] * 3 + [_I] * 4, ctx=ctx,
        )
        if skew or iorth or ipos not in (0, 1) or ip:
            raise ValueError(f"Unsupported Iskew/Iorth/Ipos/Ip in {ctx}")
        if len(lines) != 1 + count:
            raise ValueError(f"Expected {count} ply rows in {ctx}")
        for row in lines[1:]:
            phi, t, z, mid, ipply, weight = _parse_mixed_row(
                row, [_F] * 3 + [_I, _I, _F], ctx=ctx, required=3 if ipos else 0,
            )
            if mid <= 0:
                raise ValueError(f"Expected positive ply material ID in {ctx}")
            if ipply not in (0, 1) or weight not in (0.0, 1.0):
                raise ValueError(f"Unsupported Ipply/F_weight in {ctx}")
            if not ipos and z:
                raise ValueError(f"Explicit ply Z requires Ipos=1 in {ctx}")
            # hm_read_prop11.F:453-489 normalizes input lengths by total
            # thickness. The IR retains physical centroids for unit scaling.
            plies.append(ShellPly(
                angle=phi, thickness=t, z=z if ipos else None,
                material_id=_check_int32_id(int(mid), "ply material ID", ctx),
            ))
    return (vx, vy, vz), 0.0, tuple(plies)


def _parse_prop_type6(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    """One-point orthotropic bricks, with material axes along the brick edges."""
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or len(lines) < 4:
        raise ValueError(f"Expected /PROP/TYPE6/<prop_id> with orientation in {ctx}")
    prop_id = _parse_id(hdr[2], "prop_id", ctx)
    _reject_extra_rows(lines, 6, ctx)
    isolid, ismstr, *options = _parse_mixed_row(
        lines[1], [_I, _I, _BLANK] + [_I] * 5 + [_F], ctx=_row_ctx(lines, 1, ctx),
    )
    if isolid != 1 or ismstr != 2 or any(options):
        raise ValueError(f"TYPE6 requires Isolid=1, Ismstr=2 and default options in {_row_ctx(lines, 1, ctx)}")
    qa, qb, h = _parse_row_floats(lines[2], 3, ctx=_row_ctx(lines, 2, ctx))
    if min(qa, qb, h) < 0:
        raise ValueError(f"Negative TYPE6 viscosity in {_row_ctx(lines, 2, ctx)}")
    axes = _parse_mixed_row(lines[3], [_F] * 3 + [_I] * 3, ctx=_row_ctx(lines, 3, ctx))
    if axes != [0, 0, 0, 0, 1, 0]:
        raise ValueError(f"TYPE6 requires Ip=1 and no other orientation options in {_row_ctx(lines, 3, ctx)}")
    for row, count in ((4, 4), (5, 5)):
        if row < len(lines) and any(_parse_row_floats(lines[row], count, ctx=_row_ctx(lines, row, ctx))):
            raise ValueError(f"Unsupported TYPE6 angle, projection or deletion options in {_row_ctx(lines, row, ctx)}")
    st.property_ctx[prop_id] = ctx
    st.solid_ismstr[prop_id] = int(ismstr)
    st.solid_viscosity[prop_id] = qa, qb, h
    # hm_read_prop06.F:390-403 uses viscous hourglass control for Isolid=1.
    st.model.add_property(SolidProperty(
        prop_id, lines[0].strip() or f"prop_{prop_id}", isolid=1, aligned_orthotropic=True,
        q1_quad=qa or 1.1, q2_lin=qb or .05, hg_visc=h or .1, hg_stiff=0.,
    ))


def _parse_prop_solid(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /PROP/SOLID/<prop_id> (unit IDs not yet supported) in {ctx}")
    prop_id = _parse_id(hdr[2], "prop_id", ctx)
    if len(lines) < 2:
        raise ValueError(f"Incomplete /PROP/SOLID card in {ctx}")
    ctx = _row_ctx(lines, 1, ctx)
    st.property_ctx[prop_id] = ctx
    name = lines[0].strip() or f"prop_{prop_id}"
    isolid, ismstr, *flags, dn = _parse_mixed_row(
        lines[1], [("i", 10)] * 8 + [("f", 20)], ctx=ctx,
    )
    if isolid not in (0, 1, 24):
        raise ValueError(f"Unsupported Isolid={isolid} in {ctx}")
    # For Lagrangian elastic HEPH, 0 defaults to 4 (hm_read_prop14.F:282).
    # Both 4 and 2 follow srcoor3.F:329 with live geometry. The transition
    # in smallgeo3.F:71-75 is disabled without unsupported /DT/BRICK/CST.
    if ismstr not in (0, 2):
        raise ValueError(f"Unsupported Ismstr={ismstr} in {ctx}")
    iale, icpre, itetra10, inpts, itetra4, iframe = flags
    if itetra4 not in (0, 1000):
        raise ValueError(f"Unsupported Itetra4={itetra4} in {ctx}")
    if itetra10 and (itetra10 != 1000 or isolid != 1 or ismstr != 2):
        raise ValueError(f"Unsupported Itetra10={itetra10}, requires 1000, Isolid=1, Ismstr=2 in {ctx}")
    for key, value in (("Iale", iale), ("Icpre", icpre),
                       ("Inpts", inpts), ("Iframe", iframe)):
        if value:
            raise ValueError(f"Unsupported {key}={value} in {ctx}")
    if dn:
        raise ValueError(f"Unsupported Dn={dn} in {ctx}")
    ctx = _row_ctx(lines, 2, st._ctx(hdr, lineno))
    qa, qb, h, lam, mu = _parse_row_floats(lines[2] if len(lines) > 2 else "", 5, ctx=ctx)
    st.solid_ismstr[prop_id] = ismstr
    st.solid_viscosity[prop_id] = qa, qb, h
    if min(qa, qb, h) < 0 or lam or mu:
        raise ValueError(f"Unsupported viscosity Qa={qa}, Qb={qb}, h={h}, lambda={lam}, mu={mu} in {ctx}")
    _reject_extra_rows(lines, 3, st._ctx(hdr, lineno))
    st.model.add_property(SolidProperty(
        itetra10=int(itetra10), prop_id=prop_id, name=name, hg_visc=h or 0.05, hg_stiff=0.0 if isolid == 1 else 0.15,
        q1_quad=qa or 1.5, q2_lin=qb or 0.06, isolid=int(isolid), itetra4=int(itetra4),
    ))


def _parse_prop_shell(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /PROP/SHELL/<prop_id> (unit IDs not yet supported) in {ctx}")
    prop_id = _parse_id(hdr[2], "prop_id", ctx)
    if len(lines) < 4:
        raise ValueError(f"Incomplete /PROP/SHELL card in {ctx} (expected 4 cards)")
    kind = hdr[1].upper()
    oriented = kind not in ("TYPE1", "SHELL")
    if not oriented:
        _reject_extra_rows(lines, 4, ctx)
    ctx = _row_ctx(lines, 1, ctx)
    st.property_ctx[prop_id] = ctx
    name = lines[0].strip() or f"prop_{prop_id}"
    if oriented:
        ishell, ismstr, ish3, idrill, p_thick_fail = _parse_mixed_row(
            lines[1], [_I] * 4 + [("blank", 20), _F], ctx=ctx,
        )
        ipinch = 0
        if ishell == 24 and kind not in ("TYPE9", "SH_ORTH"):
            raise ValueError(f"Unsupported QEPH Ishell=24 for layered shells in {ctx}")
    else:
        ishell, ismstr, ish3, idrill, ipinch, p_thick_fail = _parse_mixed_row(
            lines[1], [_I] * 5 + [_BLANK, _F], ctx=ctx,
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
    ctx = _row_ctx(lines, 2, st._ctx(hdr, lineno))
    hm, hf, hr, dm, dn = _parse_row_floats(lines[2], count=5, width=20, ctx=ctx)
    if min(hm, hf, hr) < 0.0:
        raise ValueError(f"Shell hourglass coefficients must be >= 0 in {ctx}")
    eff_ishell = int(ishell or 1)
    if (dm and not (oriented and dm == 0.05)) or dn < 0.0 or (dn and eff_ishell != 24):
        raise ValueError(f"Unsupported shell damping Dm={dm}, Dn={dn} in {ctx}")
    if eff_ishell == 24:
        # starter/source/properties/shell/hm_read_prop01.F:303-312 and
        # starter/source/properties/shell/hm_read_prop09.F:381-389 store
        # GEO(171)=23. After printing the input Dm, the group initializer
        # (starter/source/elements/shell/coque/set_elgroup_param.F:73-116)
        # sets independent membrane viscosity for TYPE1 and TYPE9.
        if dm:
            raise ValueError(f"Unsupported explicit QEPH Dm={dm} in {ctx}")
        dm = 0.015
        # HM_READ_PROP01 moves Dn into GEO(13), read as AMU by CNCOEF3.
        if any(h not in (0.0, 0.01) for h in (hm, hf, hr)):
            warnings.warn(
                f"{ctx}: QEPH ignores Hm/Hf/Hr and uses Dn (default 0.015).",
                UserWarning, stacklevel=2,
            )
        hm = hf = hr = float(dn or 0.015)
    ctx = _row_ctx(lines, 3, st._ctx(hdr, lineno))
    if oriented:
        has_skew = kind in ("TYPE9", "SH_ORTH")
        n_ipts, istrain, thick, ashear, *skew, ithick, iplas = _parse_mixed_row(
            lines[3], [_I, _I, _F, _F, _I if has_skew else _BLANK, _I, _I], ctx=ctx,
        )
        if any(skew):
            raise ValueError(f"Unsupported Iskew in {ctx}")
        ipos = 0
        if has_skew and n_ipts == 0:
            n_ipts = 1
    else:
        n_ipts, istrain, thick, ashear, ithick, iplas, ipos = _parse_mixed_row(
            lines[3], [_I, _I, _F, _F, _BLANK, _I, _I, _I], ctx=ctx,
        )
        if n_ipts == 0:
            n_ipts = 5
    if not (1 <= int(n_ipts) <= 9):
        raise ValueError(f"Unsupported shell N={n_ipts} in {ctx} (supported: 1..9)")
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
    if iplas == 0 and not oriented:
        warnings.warn(
            f"{ctx}: Iplas=0 defaults to Radial Return (2) in OpenCourant, "
            "but miniexp uses iterative plane stress (Iplas=1).",
            UserWarning,
            stacklevel=2,
        )
    # Keep raw options until the material on the part has been resolved.
    st.shell_flags[prop_id] = (int(ithick), int(iplas))
    if oriented:
        if ithick == 2:  # Explicitly constant thickness.
            ithick = 0
    variable_thickness = not oriented and ithick == 1
    for key, value in (("Ithick", 0 if variable_thickness else ithick), ("Ipos", ipos)):
        if value:
            raise ValueError(f"Unsupported {key}={value} in {ctx}")
    eff_ashear = (5.0 / 6.0) if ashear == 0.0 else float(ashear)
    ctx = st._ctx(hdr, lineno)
    reference, phi_ref, plies = None, 0.0, ()
    if oriented:
        # HM_READ_PROP10/11 use one midpoint per layer for Ipply=0/1.
        # N=1 is membrane-only, including when an explicit Ashear was given.
        reference, phi_ref, plies = _read_layup(kind, lines[4:], int(n_ipts), thick, ctx)
        # HM_READ_PROP09/10/11 replace vectors shorter than EM10 by global
        # X. Fail explicitly instead of silently changing the supplied axis.
        if math.hypot(*reference) < 1e-10:
            raise ValueError(f"Reference vector norm below 1e-10 in {ctx}")
    st.model.add_property(ShellProperty(
        prop_id=prop_id, name=name, thickness=float(thick), n_ipts=int(n_ipts),
        ishell=eff_ishell, ismstr=2 if int(ismstr) == 0 else int(ismstr),
        ish3n=int(ish3 or 2), iplas=int(iplas or 1), ashear=eff_ashear,
        hm=float(hm or 0.01), hf=float(hf or 0.01), hr=float(hr or 0.01),
        oriented=oriented, reference=reference, phi_ref=phi_ref, plies=plies, dm=dm,
        type1_integration=not oriented, variable_thickness=variable_thickness,
    ))
