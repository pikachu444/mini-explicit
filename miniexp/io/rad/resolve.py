# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Derivative work referencing OpenCourant (https://github.com/OpenCourant/OpenCourant).
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Global Starter reference resolution and commercial unit conversion.

Invariant: ALL pending material/curve/viscoelastic resolutions MUST execute
inside `_resolve_starter` strictly BEFORE `_apply_unit_scale(st)` so that
resolved parameters and curves are scaled consistently from `in_units` to `work_units`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np

from miniexp.model import (
    CompositeShellMaterial, HillMaterial, HillTabMaterial,
    CowperSymondsMaterial, ElasticMaterial, HyperelasticMaterial, JohnsonCookFailure,
    JohnsonCookMaterial, Model, ShellProperty, SolidProperty, TabulatedFoamMaterial,
    TabulatedPlasticMaterial, ViscoelasticMaterial, ZerilliArmstrongMaterial,
)
from .cards import _parse_id_list_lines
from .materials import _reject_zeril_filter

if TYPE_CHECKING:
    from .starter import _RadState


def _apply_unit_scale(st: _RadState) -> None:
    """Convert Starter quantities from `in_units` to `work_units` once `/BEGIN` is confirmed."""
    u = st.unit_scale
    if u.is_identity:
        return
    f_l, f_v, f_rho, f_sig, f_rate = u.length, u.velocity, u.density, u.stress, u.strain_rate
    st.nodes = [(nid, x * f_l, y * f_l, z * f_l) for nid, x, y, z in st.nodes]
    # Rotational velocity (/INIVEL/ROT) has dimension 1/T (same as strain_rate), never L/T.
    st.inivel_raw = [
        (kind, v1 * (f_v if kind == "TRA" else f_rate),
         v2 * (f_v if kind == "TRA" else f_rate),
         v3 * (f_v if kind == "TRA" else f_rate), gid)
        for kind, v1, v2, v3, gid in st.inivel_raw
    ]
    for prop in st.model.properties.values():
        if isinstance(prop, ShellProperty):
            prop.thickness *= f_l
            prop.plies = tuple(
                replace(ply, thickness=ply.thickness * f_l, z=None if ply.z is None else ply.z * f_l)
                for ply in prop.plies
            )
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
        elif isinstance(mat, HillMaterial):
            mat.E *= f_sig
            mat.A *= f_sig
            mat.sigma_max *= f_sig
        elif isinstance(mat, CompositeShellMaterial):
            mat.E11 *= f_sig
            mat.E22 *= f_sig
            mat.G12 *= f_sig
            mat.G23 *= f_sig
            mat.G31 *= f_sig
            mat.sig_1yt *= f_sig
            mat.sig_2yt *= f_sig
            mat.sig_1yc *= f_sig
            mat.sig_2yc *= f_sig
            mat.sig_12yc *= f_sig
            mat.sig_12yt *= f_sig
            # Plastic work per volume has the same units as stress.
            mat.wp_ref *= f_sig
            if mat.failure is not None:
                mat.failure.wp_max *= f_sig
        elif isinstance(mat, (TabulatedPlasticMaterial, HillTabMaterial)):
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
    for pending_hill in st.law43_raw:
        pending_hill.resolve(model)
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

    families = (
        ("BRICK", "hex8", st.bricks),
        ("TETRA4", "tet4", st.tetras),
        ("SHELL", "shell4", st.shells),
        ("SH3N", "tri3", st.sh3ns),
    )
    used_props = set()
    for pid, keyword in sorted({(pid, kw) for kw, _, rows in families for pid, _, _ in rows}):
        if pid not in model.parts:
            raise ValueError(f"{st.source_name}: /{keyword}/{pid} references undefined part_id={pid}")
        prop_id = model.parts[pid].property_id
        prop = model.properties.get(prop_id)
        if keyword in ("SHELL", "SH3N"):
            if not isinstance(prop, ShellProperty):
                raise ValueError(f"/{keyword}/{pid} requires a shell property, got property_id={prop_id}")
            if keyword == "SHELL" and prop.ishell not in (1, 24):
                raise ValueError(f"Unsupported Ishell={prop.ishell} for /SHELL/{pid}")
            if keyword == "SH3N" and prop.ish3n not in (1, 2):
                raise ValueError(f"Unsupported Ish3n={prop.ish3n} for /SH3N/{pid}")
            mid = model.parts[pid].material_id
            mat = model.materials.get(mid)
            # starter/source/materials/mat/init_mat_keyword.F:239.
            if isinstance(mat, (HillMaterial, HillTabMaterial)) and not prop.oriented:
                raise ValueError(f"Hill material {mid} requires /PROP/TYPE9 or TYPE10")
            # starter/source/elements/shell/coque/cgrtails.F:826-840 and
            # starter/source/elements/sh3n/coque3n/c3grtails.F:783-795.
            # LAW32 defaults to evolving thickness and radial projection.
            if isinstance(mat, HillMaterial) and st.oriented_flags[prop_id] != (2, 1):
                raise ValueError(f"LAW32 requires constant Ithick=2 and iterative Iplas=1 on property {prop_id}")
            # engine/source/materials/mat_share/mulawc.F90:1198-1234
            # dispatches TYPE9 to a separate non-layered LAW25 formulation.
            if isinstance(mat, CompositeShellMaterial):
                if not prop.plies:
                    raise ValueError(f"LAW25 material {mid} requires /PROP/TYPE10 or TYPE11")
                # starter/source/elements/shell/coque/set_elgroup_param.F:108-116
                # sets composite membrane viscosity. Model.validate rejects
                # sharing this property with another law requiring zero Dm.
                prop.dm = 0.05
            if st.fail_johnson_failip.get(mid, 0) != 0:
                raise ValueError(
                    f"Unsupported /FAIL/JOHNSON FAILIP=1 on multi-IP /{keyword}/{pid} "
                    "(only FAILIP=0 all-IP deletion is supported)"
                )
        else:
            if not isinstance(prop, SolidProperty):
                raise ValueError(f"/{keyword}/{pid} requires a solid property, got property_id={prop_id}")
            if keyword == "BRICK" and prop.isolid not in (1, 24):
                raise ValueError(f"Unsupported Isolid={prop.isolid} for /BRICK/{pid}")
            if keyword == "TETRA4" and prop.itetra4 not in (0, 1000):
                raise ValueError(f"Unsupported Itetra4={prop.itetra4} for /TETRA4/{pid}")
        used_props.add(prop_id)
    for prop_id, prop in model.properties.items():
        if isinstance(prop, ShellProperty) and prop.plies and prop.plies[0].material_id is not None:
            # starter/source/properties/shell/hm_read_prop11.F:144-146 sets
            # IGMAT even for Hill. That activates composite Dm in
            # set_elgroup_param.F:109-110, which is supported only for LAW25.
            mid = prop.plies[0].material_id
            if (any(ply.material_id != mid for ply in prop.plies)
                    or not isinstance(model.materials.get(mid), CompositeShellMaterial)):
                raise ValueError(f"/PROP/TYPE11/{prop_id} requires one shared LAW25 material ID")
        if prop_id not in used_props and isinstance(prop, SolidProperty):
            if prop.isolid == 0 and prop.itetra4 != 1000:
                raise ValueError(f"Unsupported Isolid=0 for unreferenced /PROP/SOLID/{prop_id}")

    part_to_nodes: Dict[int, np.ndarray] = {}
    for keyword, family, records in families:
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

    for tr_code, rot_code, _skew_id, gid in st.bcs_raw:
        nidx = resolve_grnod(gid)
        model.add_bc(
            nidx,
            fix_x=tr_code[0] == "1", fix_y=tr_code[1] == "1", fix_z=tr_code[2] == "1",
            fix_rx=rot_code[0] == "1", fix_ry=rot_code[1] == "1", fix_rz=rot_code[2] == "1",
        )

    for kind, v1, v2, v3, gid in st.inivel_raw:
        nidx = resolve_grnod(gid)
        if kind == "TRA":
            model.add_inivel(nidx, vx=v1, vy=v2, vz=v3)
        else:
            model.add_inivel(nidx, wx=v1, wy=v2, wz=v3)

    for wall_id, origin, normal, fric, gid in st.rwall_raw:
        nidx = resolve_grnod(gid)
        model.add_rwall(origin=origin, normal=normal, friction=fric, node_indices=nidx, wall_id=wall_id)

    return model
