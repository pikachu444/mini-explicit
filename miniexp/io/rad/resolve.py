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

from typing import TYPE_CHECKING, Dict, List, Tuple

import numpy as np

from miniexp.model import (
    CompositeShellMaterial, HillMaterial, HillTabMaterial, JohnsonCookFailure,
    HyperelasticMaterial, Model, ShellProperty, SolidProperty, ViscoelasticMaterial,
    ZerilliArmstrongMaterial, extract_surface,
)
from .cards import _parse_id_list_lines
from .cload import _prepare_cloads
from .distributed_loads import _resolve_distributed_loads
from .contact import _resolve_surfaces
from .edge_contact import _PendingType11, _resolve_edge_lines
from .materials import _reject_zeril_filter
from .unit_scale import _apply_unit_scale
from .tied import _PendingType2

if TYPE_CHECKING:
    from .starter import _RadState


def _set_solid_viscosity(prop: SolidProperty, qa: float, qb: float) -> None:
    # OpenCourant starter/source/properties/solid/hm_read_prop14.F:349-353.
    # TETRA4 also inherits these values when it shares the property.
    prop.q1_quad, prop.q2_lin = qa or 1.1, qb or 0.05


class _SolidProperties:
    """Validate each part, then select shared defaults independently of part order."""

    def __init__(self, st: _RadState) -> None:
        self.st = st
        self.heph: set[int] = set()
        self.fb: set[int] = set()

    def register(self, pid: int, keyword: str) -> None:
        st = self.st
        part = st.model.parts[pid]
        prop_id = part.property_id
        prop = st.model.properties[prop_id]
        if not isinstance(prop, SolidProperty):
            raise ValueError(f"/{keyword}/{pid} requires a solid property, got property_id={prop_id}")
        if keyword == "PENTA6":
            # OpenCourant starter/source/elements/initia/initia.F:1084-1098.
            if st.solid_ismstr[prop_id] != 2:
                raise ValueError(f"/PENTA6/{pid} requires explicit Ismstr=2")
            prop.validate_for_element("penta6")
            self.heph.add(prop_id)
        elif keyword == "TETRA10":
            prop.validate_for_element("tet10")
            qa, qb, h = st.solid_viscosity[prop_id]
            if h:
                raise ValueError(f"Unsupported hourglass viscosity for /TETRA10/{pid}")
            _set_solid_viscosity(prop, qa, qb)
        elif keyword == "BRICK":
            if prop.isolid not in (1, 24):
                raise ValueError(f"{st.property_ctx[prop_id]}: Unsupported Isolid={prop.isolid} for /BRICK/{pid}")
            if prop.isolid == 24:
                mat = st.model.materials[part.material_id]
                (self.heph if mat.supports_heph else self.fb).add(prop_id)
        elif keyword == "TETRA4" and prop.itetra4 not in (0, 1000):
            raise ValueError(f"{st.property_ctx[prop_id]}: Unsupported Itetra4={prop.itetra4} for /TETRA4/{pid}")

    def resolve_defaults(self) -> None:
        st = self.st
        for prop_id in sorted(self.heph):
            prop = st.model.properties[prop_id]
            qa, qb, h = st.solid_viscosity[prop_id]
            if prop_id in self.fb:
                raise ValueError(f"{st.property_ctx[prop_id]}: HEPH requires separate properties for incompatible defaults")
            if h:
                raise ValueError(f"{st.property_ctx[prop_id]}: HEPH does not accept h={h}")
            prop.heph = True
            _set_solid_viscosity(prop, qa, qb)


def _resolve_starter(st: _RadState) -> Model:
    model = st.model
    if not st.has_begin:
        raise ValueError(f"{st.source_name}: Missing required /BEGIN card for unit definition")
    if not st.has_title and st.begin_runname:
        model.title = st.begin_runname
    if not st.nodes:
        raise ValueError(f"{st.source_name}: Radioss starter file contains no /NODE records")

    for pending_core in st.law28_raw:
        pending_core.resolve(model)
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
    for pending_spring in st.spring_curves:
        pending_spring.resolve(model)
    # Reject missing source functions before CLOAD creates converted curves.
    for requests in (st.motions, st.gravities, st.pressures):
        for request in requests.values():
            if request.curve_id not in model.curves:
                raise ValueError(f"{request.ctx}: undefined /FUNCT/{request.curve_id}")
    _prepare_cloads(st)
    _apply_unit_scale(st)

    # mmain.F90:2199-2203 supplies the filtered material rate to
    # fail_johnson.F:119. Failure and material cards may appear in either order.
    for mat in model.materials.values():
        if isinstance(mat, ZerilliArmstrongMaterial) and mat.C1:
            failure = model.failures.get(mat.mat_id)
            if isinstance(failure, JohnsonCookFailure) and failure.D4:
                _reject_zeril_filter(st.failure_ctx[mat.mat_id], "D4")

    n_ids = np.array([row[0] for row in st.nodes], dtype=np.int64)
    coords = np.array([[row[1], row[2], row[3]] for row in st.nodes], dtype=np.float64)
    model.add_nodes(coords, node_ids=n_ids)
    nid_to_idx = {int(nid): i for i, nid in enumerate(n_ids)}

    families = (
        ("BRICK", "hex8", st.bricks),
        ("PENTA6", "penta6", st.pentas),
        ("TETRA4", "tet4", st.tetras),
        ("TETRA10", "tet10", st.tetras10),
        ("SHELL", "shell4", st.shells),
        ("SH3N", "tri3", st.sh3ns),
        ("TRUSS", "truss", st.trusses),
        ("BEAM", "beam", st.beams),
        ("SPRING", "spring", st.springs),
    )
    # Even an unmeshed /PART must not silently discard a material assignment.
    for part in model.parts.values():
        prop = model.properties.get(part.property_id)
        if prop is None:
            raise ValueError(f"{st.part_ctx[part.part_id]} references unknown property_id={part.property_id}")
        if prop.requires_material and part.material_id not in model.materials:
            raise ValueError(f"{st.part_ctx[part.part_id]} references unknown material_id={part.material_id}")
        if not prop.requires_material and part.material_id is not None:
            raise ValueError(f"{st.part_ctx[part.part_id]} with {prop.prop_type} cannot use material_id={part.material_id}")
        if prop.requires_material:
            material = model.materials[part.material_id]
            if material.requires_aligned_orthotropic or getattr(prop, "aligned_orthotropic", False):
                material.validate_section("hex8", prop)
    used_props = set()
    solids = _SolidProperties(st)
    for pid, keyword in sorted({(pid, kw) for kw, _, rows in families for pid, _, _ in rows}):
        if pid not in model.parts:
            raise ValueError(f"{st.source_name}: /{keyword}/{pid} references undefined part_id={pid}")
        prop_id = model.parts[pid].property_id
        prop = model.properties[prop_id]
        if keyword in ("SHELL", "SH3N"):
            if not isinstance(prop, ShellProperty):
                raise ValueError(f"/{keyword}/{pid} requires a shell property, got property_id={prop_id}")
            if keyword == "SHELL" and prop.ishell not in (1, 24):
                raise ValueError(f"{st.property_ctx[prop_id]}: Unsupported Ishell={prop.ishell} for /SHELL/{pid}")
            if keyword == "SH3N" and prop.ish3n not in (1, 2):
                raise ValueError(f"{st.property_ctx[prop_id]}: Unsupported Ish3n={prop.ish3n} for /SH3N/{pid}")
            mid = model.parts[pid].material_id
            mat = model.materials.get(mid)
            if mid in seen_visc:
                raise ValueError(f"/VISC/PRONY is unsupported on /{keyword}/{pid}")
            if isinstance(mat, (ViscoelasticMaterial, HyperelasticMaterial)) and st.shell_flags[prop_id][1] != 1:
                raise ValueError(f"{mat.law_type} requires explicit Iplas=1 on property {prop_id}")
            # starter/source/materials/mat/init_mat_keyword.F:239.
            if isinstance(mat, (HillMaterial, HillTabMaterial)) and not prop.oriented:
                raise ValueError(f"Hill material {mid} requires /PROP/TYPE9 or TYPE10")
            # starter/source/elements/shell/coque/cgrtails.F:826-840 and
            # starter/source/elements/sh3n/coque3n/c3grtails.F:783-795.
            # LAW32 defaults to evolving thickness and radial projection.
            if isinstance(mat, HillMaterial) and st.shell_flags[prop_id] != (2, 1):
                raise ValueError(f"LAW32 requires constant Ithick=2 and iterative Iplas=1 on property {prop_id}")
            if isinstance(mat, HillTabMaterial) and prop.ishell == 24 and st.shell_flags[prop_id] != (0, 1):
                raise ValueError(f"LAW43 QEPH requires Ithick=0 and Iplas=1 on property {prop_id}")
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
                    f"{st.failure_ctx[mid]}: Unsupported /FAIL/JOHNSON FAILIP=1 on multi-IP /{keyword}/{pid} "
                    "(only FAILIP=0 all-IP deletion is supported)"
                )
        elif keyword in ("BRICK", "TETRA4", "TETRA10", "PENTA6"):
            solids.register(pid, keyword)
        else:
            prop.validate_for_element(keyword.lower())
        used_props.add(prop_id)
    solids.resolve_defaults()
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
                raise ValueError(f"{st.property_ctx[prop_id]}: Unsupported Isolid=0 for unreferenced /PROP/SOLID/{prop_id}")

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
            orientations = None
            if family in ("beam", "spring"):
                prop = model.properties[model.parts[pid].property_id]
                if prop.has_rotational_dofs:
                    orientations = np.zeros((len(eids), 3))
                for i, eid in enumerate(eids):
                    if eid not in st.directors:
                        continue
                    n3, vector = st.directors[eid]
                    ctx = f"/{keyword}/{pid} element {eid}"
                    if orientations is None:
                        raise ValueError(f"{ctx}: TYPE4 does not support N3")
                    if n3:
                        if n3 not in nid_to_idx:
                            raise ValueError(f"{ctx}: undefined orientation node N3={n3}")
                        if nid_to_idx[n3] in conn[i]:
                            raise ValueError(f"{ctx}: N3 must differ from N1 and N2")
                    if any(vector):
                        orientations[i] = np.asarray(vector) * st.unit_scale.length
                    else:
                        orientations[i] = coords[nid_to_idx[n3]] - coords[conn[i, 0]]
                        if not np.any(orientations[i]):
                            raise ValueError(f"{ctx}: N3 coincides with N1")
            model.add_elements(family, part_id=pid, conn=conn, elem_ids=eids, orientations=orientations)
            nodes = np.unique(conn)
            part_to_nodes[pid] = np.union1d(part_to_nodes[pid], nodes) if pid in part_to_nodes else nodes

    surfaces = _resolve_surfaces(st, nid_to_idx)
    surface_nodes: dict[int, np.ndarray] = {}

    def resolve_surface_nodes(sid: int) -> np.ndarray:
        if sid not in surface_nodes:
            surface_nodes[sid] = extract_surface(model, surfaces[sid]).node_indices
        return surface_nodes[sid]

    grnod_surfaces: dict[int, np.ndarray] = {}
    grnod_nodes: Dict[int, List[int]] = {}
    grnod_parts: Dict[int, List[int]] = {}
    for gid, (sub, lines, ctx) in st.groups.items():
        known = {"NODE": nid_to_idx, "PART": part_to_nodes, "SURF": surfaces}[sub]
        ids = _parse_id_list_lines(lines, ctx=ctx, known=known)
        if not ids or min(ids) <= 0:
            raise ValueError(f"Expected positive group members in {ctx}")
        if sub == "SURF":
            for sid in ids:
                if sid not in surfaces:
                    raise ValueError(f"{ctx}: undefined surface ID={sid}")
            grnod_surfaces[gid] = np.unique(np.concatenate([resolve_surface_nodes(sid) for sid in ids]))
        else:
            groups = grnod_nodes if sub == "NODE" else grnod_parts
            groups[gid] = ids

    def resolve_grnod(gid: int) -> np.ndarray:
        if gid in grnod_surfaces:
            return grnod_surfaces[gid]
        if gid in grnod_nodes:
            out: List[int] = []
            for n in grnod_nodes[gid]:
                if n not in nid_to_idx:
                    raise ValueError(f"{st.groups[gid][2]} references undefined node {n}")
                out.append(nid_to_idx[n])
            return np.unique(np.asarray(out, dtype=np.int32))
        if gid in grnod_parts:
            chunks: List[np.ndarray] = []
            for p in grnod_parts[gid]:
                if p not in part_to_nodes:
                    raise ValueError(f"{st.groups[gid][2]} references empty/undefined part {p}")
                chunks.append(part_to_nodes[p])
            return np.unique(np.concatenate(chunks)).astype(np.int32)
        raise KeyError(f"{st.source_name}: Undefined node group ID={gid}")

    edge_lines = _resolve_edge_lines(st, surfaces)
    for iid, interface in st.interfaces.items():
        if isinstance(interface, _PendingType2):
            model.add_tie(interface.resolve(iid, surfaces, resolve_grnod))
        elif isinstance(interface, _PendingType11):
            model.add_contact(interface.resolve(iid, edge_lines))
        else:
            model.add_contact(interface.resolve(iid, surfaces, resolve_grnod, resolve_surface_nodes))

    def required_nodes(gid: int, ctx: str) -> np.ndarray:
        try:
            return resolve_grnod(gid)
        except KeyError as exc:
            raise ValueError(f"{ctx}: undefined node group ID={gid}") from exc

    for mass, gid, ctx in st.added_masses.values():
        model.add_point_mass(required_nodes(gid, ctx), mass)

    for body_id, body in st.rigid_bodies.items():
        if body.reference_id not in nid_to_idx:
            raise ValueError(f"{body.ctx}: undefined reference node {body.reference_id}")
        gid = body.group_id
        nodes = required_nodes(gid, body.ctx)
        members = grnod_nodes.get(gid, grnod_parts.get(gid))
        if members is None:
            raise ValueError(f"{body.ctx}: expected /GRNOD/NODE or /GRNOD/PART for group ID={gid}")
        if len(set(members)) != len(members):
            raise ValueError(f"{body.ctx}: duplicate member of node group ID={gid}")
        try:
            model.add_rigid_body(body_id, nid_to_idx[body.reference_id], nodes)
        except ValueError as exc:
            raise ValueError(f"{body.ctx}: {exc}") from exc

    rigid_refs = {body.reference_id for body in st.rigid_bodies.values()}
    for tr_code, rot_code, gid, ctx in st.bcs_raw:
        # Normal group expansion removes repeated IDs before the model sees
        # them. Preserve the same duplicate constraint check as the model API.
        if rigid_refs and gid in grnod_nodes:
            seen_refs: set[int] = set()
            for nid in grnod_nodes[gid]:
                if nid in seen_refs:
                    raise ValueError(f"{ctx}: duplicate constraint on rigid reference {nid} in group ID={gid}")
                if nid in rigid_refs:
                    seen_refs.add(nid)
        nidx = required_nodes(gid, ctx)
        model.add_bc(
            nidx,
            fix_x=tr_code[0] == "1", fix_y=tr_code[1] == "1", fix_z=tr_code[2] == "1",
            fix_rx=rot_code[0] == "1", fix_ry=rot_code[1] == "1", fix_rz=rot_code[2] == "1",
        )

    for motion in st.motions.values():
        nodes = required_nodes(motion.group_id, motion.ctx)
        units = st.unit_scale
        factor = units.velocity if motion.kind == "velocity" else units.length
        try:
            model.add_motion(
                nodes, motion.axis, motion.curve_id, kind=motion.kind,
                time_scale=motion.time_scale * units.time, scale=motion.scale * factor,
            )
        except ValueError as exc:
            raise ValueError(f"{motion.ctx}: {exc}") from exc

    for history in st.histories.values():
        indices = []
        for nid, ctx in history.nodes:
            if nid not in nid_to_idx:
                raise ValueError(f"{ctx}: undefined node {nid}")
            indices.append(nid_to_idx[nid])
        try:
            model.add_node_history(indices, history.fields)
        except ValueError as exc:
            raise ValueError(f"{history.ctx}: {exc}") from exc

    _resolve_distributed_loads(st, surfaces, required_nodes)
    for load in st.cloads.values():
        nodes = required_nodes(load.group_id, load.ctx)
        force = [0.0, 0.0, 0.0]
        force[load.axis] = load.magnitude
        model.add_load(nodes, *force, curve_id=load.curve_id)

    for kind, v1, v2, v3, gid, ctx in st.inivel_raw:
        nidx = required_nodes(gid, ctx)
        if kind == "TRA":
            model.add_inivel(nidx, vx=v1, vy=v2, vz=v3)
        else:
            model.add_inivel(nidx, wx=v1, wy=v2, wz=v3)

    for wall_id, origin, normal, fric, gid, ctx in st.rwall_raw:
        nidx = required_nodes(gid, ctx)
        model.add_rwall(origin=origin, normal=normal, friction=fric, node_indices=nidx, wall_id=wall_id)

    return model
