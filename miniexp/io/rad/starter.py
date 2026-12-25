# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p14_solid.cfg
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
    JohnsonCookMaterial, Model, Part, SolidProperty, TabulatedFoamMaterial,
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
    groups: Dict[int, Tuple[str, List[str], str]] = field(default_factory=dict)
    bcs_raw: List[Tuple[str, int, int]] = field(default_factory=list)  # (dof_code, skew_id, gid)
    inivel_raw: List[Tuple[float, float, float, int]] = field(default_factory=list)
    rwall_raw: List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float], float, int]] = field(
        default_factory=list
    )
    law36_raw: List[_PendingLaw36] = field(default_factory=list)
    law70_raw: List[_PendingLaw70] = field(default_factory=list)
    visc_prony_raw: List[_PendingViscProny] = field(default_factory=list)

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
    if rot_code != "000":
        raise ValueError(f"Unsupported /BCS rotational DOFs ({rot_code}) in {ctx}")
    if skew_id != 0:
        raise ValueError(f"/BCS non-zero skew_id={skew_id} is not supported yet in {ctx}")
    if gid <= 0:
        raise ValueError(f"/BCS requires positive grnod_id in {ctx}")
    st.bcs_raw.append((tr_code, skew_id, gid))


def _parse_inivel(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) >= 2 and hdr[1].upper() != "TRA":
        raise ValueError(f"Unsupported /INIVEL subtype {hdr[1]!r} in {ctx} (only TRA supported)")
    if len(lines) not in (2, 3):
        raise ValueError(f"Incomplete /INIVEL block in {ctx}")
    vx, vy, vz, gid, skew_id = _parse_mixed_row(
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
    st.inivel_raw.append((vx, vy, vz, gid))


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
    "PART": _parse_part,
    "PROP/SOLID": _parse_prop_solid,
    "PROP/TYPE14": _parse_prop_solid,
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


def _apply_unit_scale(st: _RadState) -> None:
    """Convert Starter quantities from `in_units` to `work_units` once `/BEGIN` is confirmed."""
    u = st.unit_scale
    if u.is_identity:
        return
    f_l, f_v, f_rho, f_sig, f_rate = u.length, u.velocity, u.density, u.stress, u.strain_rate
    st.nodes = [(nid, x * f_l, y * f_l, z * f_l) for nid, x, y, z in st.nodes]
    st.inivel_raw = [(vx * f_v, vy * f_v, vz * f_v, gid) for vx, vy, vz, gid in st.inivel_raw]
    st.rwall_raw = [
        (wid, (ox * f_l, oy * f_l, oz * f_l), normal, fric, gid)
        for wid, (ox, oy, oz), normal, fric, gid in st.rwall_raw
    ]
    for mat in st.model.materials.values():
        mat.rho *= f_rho
        if isinstance(mat, ElasticMaterial):
            mat.E *= f_sig
        elif isinstance(mat, JohnsonCookMaterial):
            mat.E *= f_sig
            mat.A *= f_sig
            mat.B *= f_sig
            mat.sigma_max *= f_sig
            mat.eps0_dot *= f_rate
        elif isinstance(mat, CowperSymondsMaterial):
            mat.E *= f_sig
            mat.A *= f_sig
            mat.B *= f_sig
            mat.sigma_max *= f_sig
            mat.C *= f_rate
        elif isinstance(mat, ZerilliArmstrongMaterial):
            mat.E *= f_sig
            mat.C0 *= f_sig
            mat.C1 *= f_sig
            mat.C5 *= f_sig
            mat.sigma_max *= f_sig
            mat.eps0_dot *= f_rate
        elif isinstance(mat, TabulatedPlasticMaterial):
            mat.E *= f_sig
            mat.curves = [(r * f_rate, x, y * f_sig) for r, x, y in mat.curves]
        elif isinstance(mat, TabulatedFoamMaterial):
            mat.E0 *= f_sig
            mat.E_max *= f_sig
            if mat.load_curve is not None:
                lx, ly = mat.load_curve
                mat.load_curve = (lx, ly * f_sig)
            if mat.unload_curve is not None:
                ux, uy = mat.unload_curve
                mat.unload_curve = (ux, uy * f_sig)
        elif isinstance(mat, HyperelasticMaterial):
            mat.ogden_terms = [(mu * f_sig, al) for mu, al in mat.ogden_terms]
            if mat.sigma_cut > 0.0:
                mat.sigma_cut *= f_sig
            if mat.bulk_modulus is not None:
                mat.bulk_modulus *= f_sig
        elif isinstance(mat, ViscoelasticMaterial):
            mat.K_inf *= f_sig
            mat.G_inf *= f_sig
            mat.prony_shear = [(g * f_sig, b * f_rate) for g, b in mat.prony_shear]
            mat.prony_bulk = [(k * f_sig, b * f_rate) for k, b in mat.prony_bulk]
    for fm in st.model.failures.values():
        if isinstance(fm, JohnsonCookFailure):
            fm.eps0_dot *= f_rate


def _resolve_starter(st: _RadState) -> Model:
    model = st.model
    if not st.has_begin:
        raise ValueError(f"{st.source_name}: Missing required /BEGIN card for unit definition")
    if not st.has_title and st.begin_runname:
        model.title = st.begin_runname
    if not st.nodes:
        raise ValueError(f"{st.source_name}: Radioss starter file contains no /NODE records")

    for pending in st.law36_raw:
        pending.resolve(model)
    for pending_f in st.law70_raw:
        pending_f.resolve(model)
    seen_visc: set[int] = set()
    for pending_v in st.visc_prony_raw:
        if pending_v.mat_id in seen_visc:
            raise ValueError(f"{pending_v.ctx}: Duplicate /VISC/PRONY for mat_id={pending_v.mat_id}")
        seen_visc.add(pending_v.mat_id)
        pending_v.resolve(model)
    _apply_unit_scale(st)

    # mmain.F90:2199-2203 supplies the filtered material rate to
    # fail_johnson.F:119. Failure and material cards may appear in either order.
    for mat in model.materials.values():
        if isinstance(mat, ZerilliArmstrongMaterial) and mat.C1:
            failure = model.failures.get(mat.mat_id)
            if isinstance(failure, JohnsonCookFailure) and failure.D4:
                _reject_zeril_filter(f"{st.source_name} /FAIL/JOHNSON/{mat.mat_id}", "D4")

    n_ids = np.array([row[0] for row in st.nodes], dtype=np.int64)
    coords = np.array([[row[1], row[2], row[3]] for row in st.nodes], dtype=np.float64)
    model.add_nodes(coords, node_ids=n_ids)
    nid_to_idx = {int(nid): i for i, nid in enumerate(n_ids)}

    brick_parts = {pid for pid, _, _ in st.bricks}
    tetra_parts = {pid for pid, _, _ in st.tetras}
    used_props = set()
    for pid in sorted(brick_parts | tetra_parts):
        keyword = "BRICK" if pid in brick_parts else "TETRA4"
        if pid not in model.parts:
            raise ValueError(f"{st.source_name}: /{keyword}/{pid} references undefined part_id={pid}")
        prop_id = model.parts[pid].property_id
        prop = model.properties.get(prop_id)
        if not isinstance(prop, SolidProperty):
            raise ValueError(f"/{keyword}/{pid} requires a solid property, got property_id={prop_id}")
        if pid in brick_parts and prop.isolid not in (1, 24):
            raise ValueError(f"Unsupported Isolid={prop.isolid} for /BRICK/{pid}")
        if pid in tetra_parts and prop.itetra4 not in (0, 1000):
            raise ValueError(f"Unsupported Itetra4={prop.itetra4} for /TETRA4/{pid}")
        used_props.add(prop_id)
    for prop_id, prop in model.properties.items():
        if prop_id not in used_props and isinstance(prop, SolidProperty):
            if prop.isolid == 0 and prop.itetra4 != 1000:
                raise ValueError(f"Unsupported Isolid=0 for unreferenced /PROP/SOLID/{prop_id}")

    part_to_nodes: Dict[int, np.ndarray] = {}
    for keyword, family, records in (("BRICK", "hex8", st.bricks), ("TETRA4", "tet4", st.tetras)):
        by_part: Dict[int, Tuple[List[int], List[List[int]]]] = {}
        for pid, eid, nlist in records:
            try:
                row = [nid_to_idx[n] for n in nlist]
            except KeyError as exc:
                raise ValueError(
                    f"{st.source_name}: /{keyword}/{pid} elem {eid} references undefined node {exc.args[0]}"
                ) from exc
            eids, rows = by_part.setdefault(pid, ([], []))
            eids.append(eid)
            rows.append(row)
        for pid, (eids, rows) in by_part.items():
            conn = np.asarray(rows, dtype=np.int32)
            if family == "tet4":
                # hm_read_solid.F:273-292 and checksvolume.F:241-270.
                # Normalize winding for VTK, leaving degeneracy to the volume check.
                a, b, c, d = (coords[col] for col in conn.T)
                left = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) < 0.0
                conn[left, 1:3] = conn[left, 2:0:-1]
            model.add_elements(family, part_id=pid, conn=conn, elem_ids=eids)
            nodes = np.unique(conn)
            part_to_nodes[pid] = np.union1d(part_to_nodes[pid], nodes) if pid in part_to_nodes else nodes

    grnod_nodes: Dict[int, List[int]] = {}
    grnod_parts: Dict[int, List[int]] = {}
    for gid, (sub, lines, ctx) in st.groups.items():
        known = nid_to_idx if sub == "NODE" else part_to_nodes
        ids = _parse_id_list_lines(lines, ctx=ctx, known=known)
        if not ids or min(ids) <= 0:
            raise ValueError(f"Expected positive group members in {ctx}")
        groups = grnod_nodes if sub == "NODE" else grnod_parts
        groups[gid] = ids

    def resolve_grnod(gid: int) -> np.ndarray:
        if gid in grnod_nodes:
            out: List[int] = []
            for n in grnod_nodes[gid]:
                if n not in nid_to_idx:
                    raise ValueError(f"{st.source_name}: /GRNOD/NODE/{gid} references undefined node {n}")
                out.append(nid_to_idx[n])
            return np.unique(np.asarray(out, dtype=np.int32))
        if gid in grnod_parts:
            chunks: List[np.ndarray] = []
            for p in grnod_parts[gid]:
                if p not in part_to_nodes:
                    raise ValueError(f"{st.source_name}: /GRNOD/PART/{gid} references empty/undefined part {p}")
                chunks.append(part_to_nodes[p])
            return np.unique(np.concatenate(chunks)).astype(np.int32)
        raise KeyError(f"{st.source_name}: Undefined node group ID={gid}")

    for tr_code, _skew_id, gid in st.bcs_raw:
        nidx = resolve_grnod(gid)
        model.add_bc(nidx, fix_x=tr_code[0] == "1", fix_y=tr_code[1] == "1", fix_z=tr_code[2] == "1")

    for vx, vy, vz, gid in st.inivel_raw:
        nidx = resolve_grnod(gid)
        model.add_inivel(nidx, vx=vx, vy=vy, vz=vz)

    for wall_id, origin, normal, fric, gid in st.rwall_raw:
        nidx = resolve_grnod(gid)
        model.add_rwall(origin=origin, normal=normal, friction=fric, node_indices=nidx, wall_id=wall_id)

    return model
