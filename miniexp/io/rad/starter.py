# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p14_solid.cfg
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p1_shell.cfg
#   - hm_cfg_files/config/CFG/radioss2026/RWALL/plane.cfg
#   - starter/source/properties/solid/hm_read_prop14.F
#   - starter/source/elements/reader/hm_read_solid.F
#   - starter/source/elements/solid/solide/checksvolume.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Starter keywords and deferred mesh, curve and node-group resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from miniexp.io.units import UnitScale, resolve_unit_scale
from miniexp.model import (
    CowperSymondsMaterial, ElasticMaterial, HyperelasticMaterial, JohnsonCookFailure,
    JohnsonCookMaterial, Model, Part, ShellProperty, SolidProperty, TabulatedFoamMaterial,
    TabulatedPlasticMaterial, ViscoelasticMaterial, ZerilliArmstrongMaterial, _check_int32_id,
)
from .cards import (
    _parse_id, _parse_id_list_lines, _parse_int, _parse_mixed_row, _parse_node_line,
    _parse_row_floats, _parse_row_ints, _parse_unit_triple,
)
from .materials import (
    _PendingLaw36, _PendingLaw70, _PendingViscProny, _parse_fail_johnson, _parse_funct,
    _parse_mat_law1, _parse_mat_law2, _parse_mat_law34, _parse_mat_law36, _parse_mat_law42,
    _parse_mat_law44, _parse_mat_law70, _parse_mat_plas_zeril, _parse_visc_prony,
    _reject_zeril_filter,
)


@dataclass
class _RadState:
    source_name: str = ""
    has_begin: bool = False
    has_title: bool = False
    begin_runname: str = ""
    unit_scale: UnitScale = field(default_factory=lambda: UnitScale(("kg", "m", "s"), ("kg", "m", "s")))
    model: Model = field(default_factory=Model)
    nodes: List[Tuple[int, float, float, float]] = field(default_factory=list)
    bricks: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    tetras: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    shells: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    groups: Dict[int, Tuple[str, List[str], str]] = field(default_factory=dict)
    bcs_raw: List[Tuple[str, str, int, int]] = field(default_factory=list)  # (tr, rot, skew_id, gid)
    inivel_raw: List[Tuple[str, float, float, float, int]] = field(default_factory=list)  # (TRA|ROT, v1, v2, v3, gid)
    rwall_raw: List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float], float, int]] = field(
        default_factory=list
    )
    law36_raw: List[_PendingLaw36] = field(default_factory=list)
    law70_raw: List[_PendingLaw70] = field(default_factory=list)
    visc_prony_raw: List[_PendingViscProny] = field(default_factory=list)
    fail_johnson_failip: Dict[int, int] = field(default_factory=dict)

    def _ctx(self, hdr: List[str], lineno: int) -> str:
        return f"{self.source_name}:{lineno} /{'/'.join(hdr)}"


StarterParser = Callable[[_RadState, List[str], List[str], int], None]


def _parse_noop(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    if any(ln.strip() for ln in lines):
        raise ValueError(f"{st._ctx(hdr, lineno)}: Unexpected data lines under keyword")


def _parse_begin(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if st.has_begin:
        raise ValueError(f"Duplicate /BEGIN card in {ctx}")
    if len(lines) != 4:
        raise ValueError(f"Expected 4 /BEGIN lines in {ctx}")
    runname = lines[0].strip()
    _parse_row_ints(lines[1], count=2, width=10, ctx=ctx)
    in_units = _parse_unit_triple(lines[2], ctx=f"{ctx} (input units)")
    work_units = _parse_unit_triple(lines[3], ctx=f"{ctx} (work units)")
    st.unit_scale = resolve_unit_scale(in_units, work_units, ctx=ctx)
    st.has_begin = True
    st.begin_runname = runname
    st.model.source_units = in_units
    st.model.units = work_units


def _parse_title(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    titles = [line.strip() for line in lines if line.strip()]
    if len(titles) > 1:
        raise ValueError(f"Expected at most one title line in {st._ctx(hdr, lineno)}")
    if titles:
        st.has_title = True
        st.model.title = titles[0]


def _parse_node(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    for ln in lines:
        if ln.strip():
            st.nodes.append(_parse_node_line(ln, ctx=ctx))


def _parse_brick(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2:
        raise ValueError(f"Expected /BRICK/<part_id> in {ctx}")
    part_id = _parse_id(hdr[1], "part_id", ctx)
    for ln in lines:
        if not ln.strip():
            continue
        vals = _parse_row_ints(ln, count=9, width=10, ctx=ctx)
        if vals[0] <= 0 or any(nid <= 0 for nid in vals[1:9]):
            raise ValueError(f"Incomplete/non-positive /BRICK record in {ctx}: {ln!r}")
        _check_int32_id(vals[0], "elem_id", ctx)
        st.bricks.append((part_id, vals[0], vals[1:9]))


def _parse_tetra4(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2:
        raise ValueError(f"Expected /TETRA4/<part_id> in {ctx}")
    part_id = _parse_id(hdr[1], "part_id", ctx)
    for ln in lines:
        if not ln.strip():
            continue
        vals = _parse_row_ints(ln, count=5, width=10, ctx=ctx)
        if vals[0] <= 0 or any(nid <= 0 for nid in vals[1:]):
            raise ValueError(f"Incomplete/non-positive /TETRA4 record in {ctx}: {ln!r}")
        _check_int32_id(vals[0], "elem_id", ctx)
        st.tetras.append((part_id, vals[0], vals[1:]))


def _parse_shell(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2:
        raise ValueError(f"Expected /SHELL/<part_id> in {ctx}")
    part_id = _parse_id(hdr[1], "part_id", ctx)
    for ln in lines:
        if not ln.strip():
            continue
        vals = _parse_row_ints(ln, count=5, width=10, ctx=ctx)
        if vals[0] <= 0 or any(nid <= 0 for nid in vals[1:]):
            raise ValueError(f"Incomplete/non-positive /SHELL record in {ctx}: {ln!r}")
        if len(set(vals[1:])) < 4:
            raise ValueError(f"Degenerate 3-node /SHELL record not supported in {ctx}: {ln!r}")
        _check_int32_id(vals[0], "elem_id", ctx)
        st.shells.append((part_id, vals[0], vals[1:]))


def _parse_part(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2:
        raise ValueError(f"Expected /PART/<part_id> in {ctx}")
    part_id = _parse_id(hdr[1], "part_id", ctx)
    if len(lines) != 2:
        raise ValueError(f"Expected two cards for /PART card in {ctx}")
    name = lines[0].strip() or f"part_{part_id}"
    ids = _parse_row_ints(lines[1], count=2, width=10, ctx=ctx)
    if ids[0] <= 0 or ids[1] <= 0:
        raise ValueError(f"/PART/{part_id} requires positive prop_id and mat_id in {ctx}")
    _check_int32_id(ids[0], "prop_id", ctx)
    _check_int32_id(ids[1], "mat_id", ctx)
    st.model.add_part(Part(part_id=part_id, name=name, property_id=ids[0], material_id=ids[1]))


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
    if ishell not in (0, 1):
        raise ValueError(
            f"Unsupported Ishell={ishell} in {ctx} (QEPH/other not yet implemented; use Ishell=1 or 0->1)"
        )
    if ismstr not in (0, 2):
        raise ValueError(f"Unsupported Ismstr={ismstr} in {ctx} (supported: 0/2)")
    for key, value in (("Ish3", ish3), ("Idrill", idrill), ("Ipinch", ipinch)):
        if value:
            raise ValueError(f"Unsupported {key}={value} in {ctx}")
    if p_thick_fail:
        raise ValueError(f"Unsupported P_Thick_Fail={p_thick_fail} in {ctx}")
    hm, hf, hr, dm, dn = _parse_row_floats(lines[2], count=5, width=20, ctx=ctx)
    if min(hm, hf, hr) < 0.0:
        raise ValueError(f"Shell hourglass coefficients must be >= 0 in {ctx}")
    if dm or dn:
        raise ValueError(f"Unsupported shell damping Dm={dm}, Dn={dn} in {ctx}")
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
    for key, value in (("Ithick", ithick), ("Iplas", iplas), ("Ipos", ipos)):
        if value:
            raise ValueError(f"Unsupported {key}={value} in {ctx}")
    # OpenRadioss defaults (prop_p1_shell.cfg): Hm=Hf=Hr=0.01 when zero/blank, Ashear=5/6.
    eff_ishell = 1 if int(ishell) == 0 else int(ishell)
    eff_ashear = (5.0 / 6.0) if ashear == 0.0 else float(ashear)
    st.model.add_property(ShellProperty(
        prop_id=prop_id, name=name, thickness=float(thick), n_ipts=int(n_ipts),
        ishell=eff_ishell, ismstr=2 if int(ismstr) == 0 else int(ismstr),
        ashear=eff_ashear,
        hm=0.01 if hm == 0.0 else float(hm),
        hf=0.01 if hf == 0.0 else float(hf),
        hr=0.01 if hr == 0.0 else float(hr),
    ))


def _parse_grnod(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /GRNOD/<NODE|PART>/<id> in {ctx}")
    sub = hdr[1].upper()
    gid = _parse_int(hdr[2], ctx=ctx)
    if gid <= 0:
        raise ValueError(f"/GRNOD group ID must be positive in {ctx}")
    if gid in st.groups:
        raise ValueError(f"Duplicate /GRNOD ID={gid} in {ctx}")
    if sub not in ("NODE", "PART"):
        raise ValueError(f"Unsupported /GRNOD subtype {sub!r} in {ctx}")
    st.groups[gid] = (sub, lines[1:], ctx)


def _parse_bcs(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(lines) != 2:
        raise ValueError(f"Incomplete /BCS block in {ctx}")
    tr, rot, skew_id, gid = _parse_mixed_row(
        lines[1], [("i", 6), ("i", 4), ("i", 10), ("i", 10)], ctx=ctx,
    )
    tr_code, rot_code = str(tr).zfill(3), str(rot).zfill(3)
    if len(tr_code) != 3 or any(c not in "01" for c in tr_code):
        raise ValueError(f"Invalid /BCS translational DOF code {tr_code!r} in {ctx}")
    if len(rot_code) != 3 or any(c not in "01" for c in rot_code):
        raise ValueError(f"Invalid /BCS rotational DOF code {rot_code!r} in {ctx}")
    if skew_id != 0:
        raise ValueError(f"/BCS non-zero skew_id={skew_id} is not supported yet in {ctx}")
    if gid <= 0:
        raise ValueError(f"/BCS requires positive grnod_id in {ctx}")
    st.bcs_raw.append((tr_code, rot_code, skew_id, gid))


def _parse_inivel(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    sub = hdr[1].upper() if len(hdr) >= 2 else "TRA"
    if sub not in ("TRA", "ROT"):
        raise ValueError(f"Unsupported /INIVEL subtype {hdr[1]!r} in {ctx} (only TRA/ROT supported)")
    if len(lines) not in (2, 3):
        raise ValueError(f"Incomplete /INIVEL block in {ctx}")
    v1, v2, v3, gid, skew_id = _parse_mixed_row(
        lines[1], [("f", 20)] * 3 + [("i", 10)] * 2, ctx=ctx,
    )
    if len(lines) == 3:
        if gid:
            raise ValueError(f"Duplicate /INIVEL group ID in {ctx}")
        gid, = _parse_row_ints(lines[2], 1, ctx=ctx)
    if skew_id != 0:
        raise ValueError(f"/INIVEL non-zero skew_id={skew_id} is not supported yet in {ctx}")
    if gid <= 0:
        raise ValueError(f"/INIVEL requires positive grnod_id in {ctx}")
    st.inivel_raw.append((sub, v1, v2, v3, gid))


def _parse_rwall_plane(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(lines) != 5:
        raise ValueError(f"Incomplete /RWALL/PLANE block in {ctx}")
    wall_id = _parse_id(hdr[2], "wall_id", ctx) if len(hdr) == 3 else 1
    node_id, slide, gid, gid_excl = _parse_row_ints(lines[1], 4, ctx=ctx)
    if node_id != 0:
        raise ValueError(f"Moving /RWALL/PLANE (node_id={node_id}) is not supported in {ctx}")
    if slide not in (0, 2):
        raise ValueError(f"Unsupported /RWALL/PLANE Slide={slide} in {ctx} (only 0 or 2 supported)")
    if gid <= 0:
        raise ValueError(f"/RWALL/PLANE requires positive grnd_ID1 in {ctx}")
    if gid_excl != 0:
        raise ValueError(f"/RWALL/PLANE excluded group grnd_ID2={gid_excl} is not supported in {ctx}")
    c2 = _parse_row_floats(lines[2], count=3, width=20, ctx=ctx)
    if c2[2] != 0.0:
        raise ValueError(f"Unsupported /RWALL/PLANE diameter={c2[2]} in {ctx}")
    search_d, fric = c2[0], (c2[1] if slide == 2 else 0.0)
    if search_d != 0.0:
        raise ValueError(f"/RWALL/PLANE non-zero search distance d={search_d} is not supported in {ctx}")
    m0 = _parse_row_floats(lines[3], count=3, width=20, ctx=ctx)
    m1 = _parse_row_floats(lines[4], count=3, width=20, ctx=ctx)
    origin = (m0[0], m0[1], m0[2])
    normal = (m1[0] - m0[0], m1[1] - m0[1], m1[2] - m0[2])
    st.rwall_raw.append((wall_id, origin, normal, fric, gid))


STARTER_PARSERS: Dict[str, StarterParser] = {
    "BEGIN": _parse_begin,
    "END": _parse_noop,
    "TITLE": _parse_title,
    "NODE": _parse_node,
    "BRICK": _parse_brick,
    "TETRA4": _parse_tetra4,
    "SHELL": _parse_shell,
    "PART": _parse_part,
    "PROP/SOLID": _parse_prop_solid,
    "PROP/TYPE14": _parse_prop_solid,
    "PROP/SHELL": _parse_prop_shell,
    "PROP/TYPE1": _parse_prop_shell,
    "FUNCT": _parse_funct,
    "MAT/LAW1": _parse_mat_law1,
    "MAT/ELAST": _parse_mat_law1,
    "MAT/LAW2": _parse_mat_law2,
    "MAT/PLAS_JOHNS": _parse_mat_law2,
    "MAT/PLAS_ZERIL": _parse_mat_plas_zeril,
    "MAT/LAW34": _parse_mat_law34,
    "MAT/BOLTZMAN": _parse_mat_law34,
    "MAT/LAW36": _parse_mat_law36,
    "MAT/PLAS_TAB": _parse_mat_law36,
    "MAT/LAW42": _parse_mat_law42,
    "MAT/OGDEN": _parse_mat_law42,
    "MAT/LAW44": _parse_mat_law44,
    "MAT/COWPER": _parse_mat_law44,
    "MAT/LAW70": _parse_mat_law70,
    "MAT/FOAM_TAB": _parse_mat_law70,
    "VISC/PRONY": _parse_visc_prony,
    "FAIL/JOHNSON": _parse_fail_johnson,
    "GRNOD": _parse_grnod,
    "BCS": _parse_bcs,
    "INIVEL": _parse_inivel,
    "RWALL/PLANE": _parse_rwall_plane,
}


def _match_starter_parser(parts: List[str]) -> Optional[StarterParser]:
    if not parts:
        return None
    key = parts[0].upper()
    if key in ("BEGIN", "END", "TITLE", "NODE") and len(parts) != 1:
        return None
    if (key == "BCS" and len(parts) > 2) or (key == "RWALL" and len(parts) > 3):
        return None
    if key == "INIVEL" and len(parts) > 3:
        return None
    return STARTER_PARSERS.get(key) or STARTER_PARSERS.get("/".join(parts[:2]).upper())



from .resolve import _apply_unit_scale, _resolve_starter
