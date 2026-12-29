# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# OpenCourant references (Altair Engineering Inc., Siemens and contributors):
#   hm_cfg_files/config/CFG/radioss2026/INTER/inter_type7.cfg
#   hm_cfg_files/config/CFG/radioss110/SETS/surf.cfg
#   starter/source/interfaces/int07/hm_read_inter_type07.F
#   starter/source/interfaces/interf1/definter.F
#   starter/source/groups/hm_read_surf.F
#   starter/source/groups/ssurftag.F

"""Radioss surfaces and single-pass TYPE7 contact.

For solids, use /SURF/PART/EXT for native compatibility. The reader also
accepts plain /SURF/PART for exterior faces. /ALL includes internal faces
of the listed parts. In all cases the list of part IDs is required.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Callable

import numpy as np

from miniexp.model.contact import ContactSurfaceSpec, PenaltyContact
from .cards import _parse_id, _parse_id_list_lines, _parse_mixed_row, _parse_row_floats, _parse_row_ints

if TYPE_CHECKING:
    from .starter import _RadState

_I = ("i", 10)
_F = ("f", 20)


@dataclass
class _PendingType7:
    ctx: str
    group_id: int
    surface_id: int
    stiffness_scale: float
    stiffness: float | None
    friction_coeff: float
    gap_min: float
    t_start: float
    t_stop: float
    vis_n: float
    vis_t: float
    incremental: bool
    delete_segments_on_fail: bool

    def resolve(
        self, interface_id: int, surfaces: dict[int, ContactSurfaceSpec],
        resolve_grnod: Callable[[int], np.ndarray], resolve_surface_nodes: Callable[[int], np.ndarray],
    ) -> PenaltyContact:
        if self.surface_id not in surfaces:
            raise ValueError(f"{self.ctx}: undefined surface ID={self.surface_id}")
        try:
            slave_nodes = resolve_grnod(self.group_id)
        except KeyError as exc:
            raise ValueError(f"{self.ctx}: undefined node group ID={self.group_id}") from exc
        # TYPE7 has no separate self-contact flag. Distinct group IDs can
        # share vertices, including /GRNOD/NODE against an explicit /SURF/SEG.
        overlap = np.isin(slave_nodes, resolve_surface_nodes(self.surface_id)).any()
        return PenaltyContact(
            surface=surfaces[self.surface_id], slave_nodes=slave_nodes, interface_id=interface_id,
            self_contact=bool(overlap), formulation="reference_gap",
            stiffness_scale=self.stiffness_scale, stiffness=self.stiffness,
            friction_coeff=self.friction_coeff, gap_min=self.gap_min,
            t_start=self.t_start, t_stop=self.t_stop, vis_n=self.vis_n, vis_t=self.vis_t,
            friction_form="incremental" if self.incremental else "viscous",
            delete_segments_on_fail=self.delete_segments_on_fail,
        )


def _parse_type7(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or not 2 <= len(lines) <= 7:
        raise ValueError(f"Expected /INTER/TYPE7/<id>, title and up to six data cards in {ctx}")
    iid = _parse_id(hdr[2], "interface_id", ctx)
    if iid in st.interfaces:
        raise ValueError(f"Duplicate interface ID={iid} in {ctx}")
    # The block reader trims trailing empty cards but preserves interior blanks.
    ids, gaps, limits, params, damping, friction = lines[1:] + [""] * (7 - len(lines))
    gid, sid, istf, ithe, igap, reserved, ibag, idel, icurv, iadm = _parse_row_ints(ids, 10, ctx=ctx)
    if gid <= 0 or sid <= 0:
        raise ValueError(f"Positive node group and surface IDs required in {ctx}")
    fscale, gapmax, fpenmax, itied, ists = _parse_mixed_row(
        gaps, [_F] * 3 + [("blank", 20), _I, _I], ctx=ctx,
    )
    stmin, stmax, size, dtmin, irem_gap, irem_i2 = _parse_mixed_row(limits, [_F] * 4 + [_I] * 2, ctx=ctx)
    stfac, fric, gap, start, stop = _parse_row_floats(params, 5, ctx=ctx)
    ibc, inacti, vis_n, vis_t, bumult = _parse_mixed_row(
        damping, [_I, ("blank", 20), _I] + [_F] * 3, ctx=ctx,
    )
    ifric, ifiltr, freq, iform, sensor, curve, ascale, fric_id = _parse_mixed_row(
        friction, [_I, _I, _F, _I, _I, _I, _F, _I], ctx=ctx,
    )
    for name, value in (
        ("Ithe", ithe), ("Iedge/Multimp", reserved), ("Ibag", ibag),
        ("Icurv", icurv), ("Iadm", iadm), ("Fscale_gap", fscale), ("Gap_max", gapmax),
        ("Fpenmax", fpenmax), ("Itied", itied), ("Ists", ists), ("Stmin", stmin),
        ("Stmax", stmax), ("%mesh_size", size), ("Dtmin", dtmin),
        ("IBC", ibc), ("Bumult", bumult), ("Ifric", ifric),
        ("Ifiltr", ifiltr), ("Xfreq", freq), ("sens_ID", sensor), ("fct_IDF", curve),
        ("AscaleF", ascale), ("fric_ID", fric_id),
    ):
        if value:
            raise ValueError(f"Unsupported {name}={value} in {ctx}")
    # Without /DEFAULT/INTER/TYPE7, definter.F and hm_read_inter_type07.F
    # map explicit Igap/Idel/Inacti=1000 and Irem_i2=3 to internal zero.
    # Both Irem_gap=0 and 1 keep only the unconditional vertex exclusion
    # in engine/source/interfaces/intsort/inter7_candidate_pairs.F90.
    for name, value, supported in (
        ("Istf", istf, (0, 1)), ("Igap", igap, (0, 1000)), ("Idel", idel, (0, 2, 1000)),
        ("Irem_gap", irem_gap, (0, 1)), ("Irem_i2", irem_i2, (0, 3)),
        ("Inacti", inacti, (0, 1000)), ("Iform", iform, (0, 1, 2)),
    ):
        if value not in supported:
            raise ValueError(f"Unsupported {name}={value} in {ctx}")
    if min(stfac, fric, gap, start, stop, vis_n, vis_t) < 0 or (stop and stop <= start):
        raise ValueError(f"Invalid stiffness, friction, gap, damping or time window in {ctx}")
    # hm_read_inter_type07.F:587,642,677. Explicit viscous damping can
    # constrain stability even at zero friction. Incremental friction disables it.
    if iform == 2:
        vis_t = 0.0
    elif fric and not vis_t:
        vis_t = 1.0
    stfac = stfac or 1.0
    st.interfaces[iid] = _PendingType7(
        ctx, gid, sid, stiffness_scale=1.0 if istf else stfac, stiffness=stfac if istf else None,
        friction_coeff=fric, gap_min=gap, t_start=start, t_stop=stop or math.inf,
        vis_n=vis_n or 0.05, vis_t=vis_t, incremental=iform == 2,
        delete_segments_on_fail=idel == 2,
    )


def _parse_surface(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    kind = "/".join(hdr[1:-1]).upper()
    if kind not in ("PART", "PART/EXT", "PART/ALL", "GRSHEL", "SEG"):
        raise ValueError(f"Unsupported surface keyword in {ctx}")
    sid = _parse_id(hdr[-1], "surface_id", ctx)
    if sid in st.surfaces:
        raise ValueError(f"Duplicate surface ID={sid} in {ctx}")
    if len(lines) < 2:
        raise ValueError(f"Expected title and surface members in {ctx}")
    st.surfaces[sid] = kind, lines[1:], ctx


def _parse_grshel(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or len(lines) < 2:
        raise ValueError(f"Expected /GRSHEL/SHEL/<id>, title and shell IDs in {ctx}")
    gid = _parse_id(hdr[2], "shell group ID", ctx)
    if gid in st.shell_groups:
        raise ValueError(f"Duplicate shell group ID={gid} in {ctx}")
    st.shell_groups[gid] = lines[1:], ctx


def _segment_nodes(lines: list[str], node_indices: dict[int, int], ctx: str) -> np.ndarray:
    rows = []
    for line in lines:
        if not line.strip():
            continue
        # The segment label is informational. hm_read_surf.F:303-345 maps
        # omitted N4 to N3, so either representation denotes a triangle.
        label, n1, n2, n3, n4 = _parse_row_ints(line, 5, ctx=ctx)
        if label < 0 or min(n1, n2, n3) <= 0 or n4 < 0:
            raise ValueError(f"Invalid segment or node IDs in {ctx}")
        try:
            rows.append((node_indices[n1], node_indices[n2], node_indices[n3],
                         -1 if n4 in (0, n3) else node_indices[n4]))
        except KeyError as exc:
            raise ValueError(f"{ctx}: undefined segment node {exc.args[0]}") from exc
    return np.asarray(rows, dtype=np.int32)


def _resolve_surfaces(st: _RadState, node_indices: dict[int, int]) -> dict[int, ContactSurfaceSpec]:
    def members(lines: list[str], ctx: str, known: set[int]) -> tuple[int, ...]:
        ids = _parse_id_list_lines(lines, ctx=ctx, known=known)
        if not ids or min(ids) <= 0:
            raise ValueError(f"Expected positive IDs in {ctx}")
        missing = set(ids) - known
        if missing:
            raise ValueError(f"{ctx}: undefined member ID={min(missing)}")
        return tuple(dict.fromkeys(ids))

    shell_ids = {eid for _, eid, _ in st.shells} if st.shell_groups else set()
    groups = {gid: members(lines, ctx, shell_ids) for gid, (lines, ctx) in st.shell_groups.items()}
    surfaces = {}
    for sid, (kind, lines, ctx) in st.surfaces.items():
        if kind == "SEG":
            spec = ContactSurfaceSpec(segments=_segment_nodes(lines, node_indices, ctx))
        elif kind == "GRSHEL":
            gids = members(lines, ctx, set(groups))
            spec = ContactSurfaceSpec(shell_ids=tuple(sorted({eid for gid in gids for eid in groups[gid]})))
        else:
            pids = members(lines, ctx, set(st.model.parts))
            spec = ContactSurfaceSpec(part_ids=pids, include_interior=kind == "PART/ALL")
        surfaces[sid] = spec
    return surfaces
