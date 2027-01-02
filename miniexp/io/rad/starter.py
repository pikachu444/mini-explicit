# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p14_solid.cfg
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p1_shell.cfg
#   - hm_cfg_files/config/CFG/radioss2026/RWALL/plane.cfg
#   - starter/source/properties/solid/hm_read_prop14.F
#   - starter/source/tools/admas/hm_read_admas.F
#   - hm_cfg_files/config/CFG/radioss41/ELEM/truss.cfg
#   - hm_cfg_files/config/CFG/radioss41/ELEM/beam.cfg
#   - hm_cfg_files/config/CFG/radioss41/ELEM/spring.cfg
#   - starter/source/elements/reader/hm_read_solid.F
#   - starter/source/elements/solid/solide/checksvolume.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Starter keywords and deferred mesh, curve and node-group resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from miniexp.io.units import UnitScale, resolve_unit_scale
from miniexp.model import Model, Part, _check_int32_id

from .cards import (
    _parse_bcs_row, _parse_id, _parse_int, _parse_mixed_row, _parse_node_line,
    _parse_row_floats, _parse_row_ints, _parse_unit_triple, _row_ctx,
)
from .cload import _PendingLoad, _parse_cload
from .distributed_loads import (
    _PendingGravity, _PendingPressure, _parse_fixed_skew, _parse_grav, _parse_pload,
)
from .motion import _PendingHistory, _PendingMotion, _parse_motion, _parse_node_history
from .rigid import _PendingRigidBody, _parse_rbody
from .contact import _PendingType7, _parse_grshel, _parse_surface, _parse_type7
from .edge_contact import _PendingType11, _parse_line_edge, _parse_type11
from .symmetric_contact import _PendingSymmetricContact, _parse_symmetric_contact
from .tied import _PendingType2, _parse_type2
from .properties import _parse_prop_shell, _parse_prop_solid, _parse_prop_type6
from .properties_1d import (
    _PendingSpringCurve, _parse_prop_beam, _parse_prop_spr_beam, _parse_prop_spring, _parse_prop_truss,
)
from .materials_shell import _PendingLaw43, _parse_mat_law25, _parse_mat_law32, _parse_mat_law43
from .materials import (
    _PendingLaw28, _PendingLaw36, _PendingLaw70, _PendingViscProny, _parse_fail_johnson, _parse_funct,
    _parse_mat_law28,
    _parse_mat_law1, _parse_mat_law2, _parse_mat_law34, _parse_mat_law36, _parse_mat_law42,
    _parse_mat_law44, _parse_mat_law70, _parse_mat_plas_zeril, _parse_visc_prony,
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
    solid_ismstr: dict[int, int] = field(default_factory=dict)
    pentas: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    bricks: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    tetras10: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    tetras: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    sh3ns: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    shells: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    trusses: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    beams: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    springs: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    directors: dict[int, tuple[int, tuple[float, float, float]]] = field(default_factory=dict)
    spring_curves: list[_PendingSpringCurve] = field(default_factory=list)
    groups: Dict[int, Tuple[str, List[str], str]] = field(default_factory=dict)
    shell_groups: dict[int, tuple[list[str], str]] = field(default_factory=dict)
    surfaces: dict[int, tuple[str, list[str], str]] = field(default_factory=dict)
    edge_lines: dict[int, tuple[list[int], str]] = field(default_factory=dict)
    interfaces: dict[int, _PendingType2 | _PendingType7 | _PendingType11 | _PendingSymmetricContact] = field(default_factory=dict)
    part_ctx: dict[int, str] = field(default_factory=dict)
    property_ctx: dict[int, str] = field(default_factory=dict)
    solid_viscosity: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    failure_ctx: dict[int, str] = field(default_factory=dict)
    added_masses: dict[int, tuple[float, int, str]] = field(default_factory=dict)
    cloads: dict[int, _PendingLoad] = field(default_factory=dict)
    skews: dict[int, np.ndarray] = field(default_factory=dict)
    gravities: dict[int, _PendingGravity] = field(default_factory=dict)
    pressures: dict[int, _PendingPressure] = field(default_factory=dict)
    motions: dict[int, _PendingMotion] = field(default_factory=dict)
    histories: dict[int, _PendingHistory] = field(default_factory=dict)
    rigid_bodies: dict[int, _PendingRigidBody] = field(default_factory=dict)
    bcs_raw: List[Tuple[str, str, int, str]] = field(default_factory=list)  # (tr, rot, gid, ctx)
    inivel_raw: List[Tuple[str, float, float, float, int, str]] = field(default_factory=list)
    rwall_raw: List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float], float, int, str]] = field(
        default_factory=list
    )
    law28_raw: List[_PendingLaw28] = field(default_factory=list)
    law36_raw: List[_PendingLaw36] = field(default_factory=list)
    law43_raw: List[_PendingLaw43] = field(default_factory=list)
    shell_flags: Dict[int, Tuple[int, int]] = field(default_factory=dict)  # raw Ithick, Iplas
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


def _parse_solid_rows(
    st: _RadState, hdr: list[str], lines: list[str], lineno: int,
    keyword: str, node_count: int, records: list[tuple[int, int, list[int]]],
) -> None:
    """Read one ID and all corner nodes from each fixed-width solid record."""
    ctx = st._ctx(hdr, lineno)
    wedge = keyword == "PENTA6"
    if len(hdr) != 2 or (wedge and not lines):
        suffix = " with connectivity" if wedge else ""
        raise ValueError(f"Expected /{keyword}/<part_id>{suffix} in {ctx}")
    pid = _parse_id(hdr[1], "part_id", ctx)
    for i, line in enumerate(lines):
        if not wedge and not line.strip():
            continue
        row = _row_ctx(lines, i, ctx) if wedge else ctx
        eid, *nodes = _parse_row_ints(line, count=node_count + 1, width=10, ctx=row)
        if eid <= 0 or min(nodes) <= 0 or (wedge and len(set(nodes)) != node_count):
            if wedge:
                raise ValueError(f"Incomplete/non-positive or degenerate /PENTA6 record in {row}")
            raise ValueError(f"Incomplete/non-positive /{keyword} record in {row}: {line!r}")
        _check_int32_id(eid, "elem_id", row)
        records.append((pid, eid, nodes))


def _parse_brick(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    _parse_solid_rows(st, hdr, lines, lineno, "BRICK", 8, st.bricks)


def _parse_tetra4(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    _parse_solid_rows(st, hdr, lines, lineno, "TETRA4", 4, st.tetras)


def _parse_penta6(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    """OpenCourant hm_cfg_files/config/CFG/radioss41/ELEM/penta6.cfg."""
    _parse_solid_rows(st, hdr, lines, lineno, "PENTA6", 6, st.pentas)


def _parse_tetra10(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    """OpenCourant hm_cfg_files/config/CFG/radioss41/ELEM/tetra10.cfg."""
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2 or not lines or len(lines) % 2:
        raise ValueError(f"Expected /TETRA10/<part_id> and pairs of ID/connectivity rows in {ctx}")
    pid = _parse_id(hdr[1], "part_id", ctx)
    for i in range(0, len(lines), 2):
        eid, = _parse_row_ints(lines[i], count=1, width=10, ctx=_row_ctx(lines, i, ctx))
        nodes = _parse_row_ints(lines[i+1], count=10, width=10, ctx=_row_ctx(lines, i+1, ctx))
        if eid <= 0 or min(nodes) <= 0:
            raise ValueError(f"Incomplete/non-positive /TETRA10 record in {ctx}")
        _check_int32_id(eid, "elem_id", ctx)
        st.tetras10.append((pid, eid, nodes))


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


def _parse_sh3n(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2:
        raise ValueError(f"Expected /SH3N/<part_id> in {ctx}")
    part_id = _parse_id(hdr[1], "part_id", ctx)
    for ln in lines:
        if not ln.strip():
            continue
        vals = _parse_row_ints(ln, count=4, width=10, ctx=ctx)
        if vals[0] <= 0 or any(nid <= 0 for nid in vals[1:]):
            raise ValueError(f"Incomplete/non-positive /SH3N record in {ctx}: {ln!r}")
        if len(set(vals[1:])) < 3:
            raise ValueError(f"Degenerate /SH3N record in {ctx}: {ln!r}")
        _check_int32_id(vals[0], "elem_id", ctx)
        st.sh3ns.append((part_id, vals[0], vals[1:]))


def _line_records(
    hdr: list[str], lines: list[str], ctx: str, layout: list[tuple[str, int]],
) -> Iterator[tuple[tuple[int, int, list[int]], list[float | int]]]:
    if len(hdr) != 2 or not lines:
        raise ValueError(f"Expected /{hdr[0]}/<part_id> with element records in {ctx}")
    pid = _parse_id(hdr[1], "part_id", ctx)
    for line in lines:
        if not line.strip():
            continue
        eid, n1, n2, *extras = _parse_mixed_row(line, layout, ctx=ctx, required=3)
        if min(eid, n1, n2) <= 0 or (extras and extras[0] < 0):
            raise ValueError(f"Incomplete or invalid element or node IDs in {ctx}")
        _check_int32_id(eid, "elem_id", ctx)
        yield (pid, int(eid), [int(n1), int(n2)]), extras


def _parse_truss(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    for record, _ in _line_records(hdr, lines, st._ctx(hdr, lineno), [("i", 10)] * 3):
        st.trusses.append(record)


def _parse_beam(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    layout = [("i", 10)] * 4 + [("f", 20)] * 3
    for record, (n3, vx, vy, vz) in _line_records(hdr, lines, st._ctx(hdr, lineno), layout):
        if n3 or vx or vy or vz:
            st.directors[record[1]] = (int(n3), (vx, vy, vz))
        st.beams.append(record)


def _parse_spring(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    layout = [("i", 10)] * 7 + [("blank", 20), ("i", 10)]
    for record, (n3, n4, n5, n6, skew) in _line_records(hdr, lines, ctx, layout):
        if n4 or n5 or n6 or skew:
            raise ValueError(f"Unsupported N4/N5/N6 or skew_ID in {ctx}")
        if n3:
            st.directors[record[1]] = (int(n3), (0.0, 0.0, 0.0))
        st.springs.append(record)


def _parse_part(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 2:
        raise ValueError(f"Expected /PART/<part_id> in {ctx}")
    part_id = _parse_id(hdr[1], "part_id", ctx)
    if len(lines) != 2:
        raise ValueError(f"Expected two cards for /PART card in {ctx}")
    name = lines[0].strip() or f"part_{part_id}"
    ctx = _row_ctx(lines, 1, ctx)
    st.part_ctx[part_id] = ctx
    ids = _parse_row_ints(lines[1], count=2, width=10, ctx=ctx)
    if ids[0] <= 0 or ids[1] < 0:
        raise ValueError(f"/PART/{part_id} requires positive prop_id and nonnegative mat_id in {ctx}")
    _check_int32_id(ids[0], "prop_id", ctx)
    _check_int32_id(ids[1], "mat_id", ctx)
    st.model.add_part(Part(part_id=part_id, name=name, property_id=ids[0], material_id=ids[1] or None))


def _parse_grnod(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /GRNOD/<NODE|PART|SURF>/<id> in {ctx}")
    sub = hdr[1].upper()
    gid = _parse_int(hdr[2], ctx=ctx)
    if gid <= 0:
        raise ValueError(f"/GRNOD group ID must be positive in {ctx}")
    if gid in st.groups:
        raise ValueError(f"Duplicate /GRNOD ID={gid} in {ctx}")
    if sub not in ("NODE", "PART", "SURF"):
        raise ValueError(f"Unsupported /GRNOD subtype {sub!r} in {ctx}")
    st.groups[gid] = (sub, lines[1:], ctx)


def _parse_bcs(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(lines) != 2:
        raise ValueError(f"Incomplete /BCS block in {ctx}")
    ctx = _row_ctx(lines, 1, ctx)
    tr_code, rot_code, skew_id, gid = _parse_bcs_row(lines[1], ctx=ctx)
    if len(tr_code) != 3 or any(c not in "01" for c in tr_code):
        raise ValueError(f"Invalid /BCS translational DOF code {tr_code!r} in {ctx}")
    if len(rot_code) != 3 or any(c not in "01" for c in rot_code):
        raise ValueError(f"Invalid /BCS rotational DOF code {rot_code!r} in {ctx}")
    if skew_id != 0:
        raise ValueError(f"/BCS non-zero skew_id={skew_id} is not supported yet in {ctx}")
    if gid <= 0:
        raise ValueError(f"/BCS requires positive grnod_id in {ctx}")
    st.bcs_raw.append((tr_code, rot_code, gid, ctx))


def _parse_inivel(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    sub = hdr[1].upper() if len(hdr) >= 2 else "TRA"
    if sub not in ("TRA", "ROT"):
        raise ValueError(f"Unsupported /INIVEL subtype {hdr[1]!r} in {ctx} (only TRA/ROT supported)")
    if len(lines) not in (2, 3):
        raise ValueError(f"Incomplete /INIVEL block in {ctx}")
    velocity_ctx = _row_ctx(lines, 1, ctx)
    v1, v2, v3, gid, skew_id = _parse_mixed_row(
        lines[1], [("f", 20)] * 3 + [("i", 10)] * 2, ctx=velocity_ctx,
    )
    group_ctx = _row_ctx(lines, len(lines) - 1, ctx)
    if len(lines) == 3:
        if gid:
            raise ValueError(f"Duplicate /INIVEL group ID in {group_ctx}")
        gid, = _parse_row_ints(lines[2], 1, ctx=group_ctx)
    if skew_id != 0:
        raise ValueError(f"/INIVEL non-zero skew_id={skew_id} is not supported yet in {velocity_ctx}")
    if gid <= 0:
        raise ValueError(f"/INIVEL requires positive grnod_id in {group_ctx}")
    st.inivel_raw.append((sub, v1, v2, v3, gid, group_ctx))


def _parse_admas_node(st: _RadState, hdr: list[str], lines: list[str], lineno: int) -> None:
    """ADMAS type 0 specifies mass per node, not the group total (type 1)."""
    ctx = st._ctx(hdr, lineno)
    if len(hdr) != 3 or len(lines) != 2:
        raise ValueError(f"Expected /ADMAS/0/<id>, title and one mass/group row in {ctx}")
    aid = _parse_id(hdr[2], "added mass ID", ctx)
    if aid in st.added_masses:
        raise ValueError(f"Duplicate /ADMAS ID={aid} in {ctx}")
    ctx = _row_ctx(lines, 1, ctx)
    mass, gid = _parse_mixed_row(lines[1], [("f", 20), ("i", 10)], required=2, ctx=ctx)
    if mass <= 0 or gid <= 0:
        raise ValueError(f"Positive mass and node group ID required in {ctx}")
    st.added_masses[aid] = mass, gid, ctx


def _parse_rwall_plane(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = st._ctx(hdr, lineno)
    if len(lines) != 5:
        raise ValueError(f"Incomplete /RWALL/PLANE block in {ctx}")
    wall_id = _parse_id(hdr[2], "wall_id", ctx) if len(hdr) == 3 else 1
    ctx = _row_ctx(lines, 1, ctx)
    node_id, slide, gid, gid_excl = _parse_row_ints(lines[1], 4, ctx=ctx)
    if node_id != 0:
        raise ValueError(f"Moving /RWALL/PLANE (node_id={node_id}) is not supported in {ctx}")
    if slide not in (0, 2):
        raise ValueError(f"Unsupported /RWALL/PLANE Slide={slide} in {ctx} (only 0 or 2 supported)")
    if gid <= 0:
        raise ValueError(f"/RWALL/PLANE requires positive grnd_ID1 in {ctx}")
    if gid_excl != 0:
        raise ValueError(f"/RWALL/PLANE excluded group grnd_ID2={gid_excl} is not supported in {ctx}")
    group_ctx = ctx
    ctx = _row_ctx(lines, 2, st._ctx(hdr, lineno))
    c2 = _parse_row_floats(lines[2], count=3, width=20, ctx=ctx)
    if c2[2] != 0.0:
        raise ValueError(f"Unsupported /RWALL/PLANE diameter={c2[2]} in {ctx}")
    search_d, fric = c2[0], (c2[1] if slide == 2 else 0.0)
    if search_d != 0.0:
        raise ValueError(f"/RWALL/PLANE non-zero search distance d={search_d} is not supported in {ctx}")
    ctx = st._ctx(hdr, lineno)
    m0 = _parse_row_floats(lines[3], count=3, width=20, ctx=_row_ctx(lines, 3, ctx))
    m1 = _parse_row_floats(lines[4], count=3, width=20, ctx=_row_ctx(lines, 4, ctx))
    origin = (m0[0], m0[1], m0[2])
    normal = (m1[0] - m0[0], m1[1] - m0[1], m1[2] - m0[2])
    st.rwall_raw.append((wall_id, origin, normal, fric, gid, group_ctx))


STARTER_PARSERS: Dict[str, StarterParser] = {
    "BEGIN": _parse_begin,
    "END": _parse_noop,
    "TITLE": _parse_title,
    "NODE": _parse_node,
    "BRICK": _parse_brick,
    "PENTA6": _parse_penta6,
    "TETRA4": _parse_tetra4,
    "TETRA10": _parse_tetra10,
    "SHELL": _parse_shell,
    "SH3N": _parse_sh3n,
    "TRUSS": _parse_truss,
    "BEAM": _parse_beam,
    "SPRING": _parse_spring,
    "PART": _parse_part,
    **{f"PROP/{key}": _parse_prop_truss for key in ("TYPE2", "TYPE02", "TRUS", "TRUSS")},
    **{f"PROP/{key}": _parse_prop_beam for key in ("TYPE3", "TYPE03", "BEAM")},
    **{f"PROP/{key}": _parse_prop_spring for key in ("TYPE4", "TYPE04", "SPRING")},
    "PROP/TYPE13": _parse_prop_spr_beam,
    "PROP/SPR_BEAM": _parse_prop_spr_beam,
    "PROP/TYPE6": _parse_prop_type6,
    "PROP/SOLID": _parse_prop_solid,
    "PROP/TYPE14": _parse_prop_solid,
    "PROP/SHELL": _parse_prop_shell,
    "PROP/TYPE1": _parse_prop_shell,
    "PROP/TYPE9": _parse_prop_shell,
    "PROP/SH_ORTH": _parse_prop_shell,
    "PROP/TYPE10": _parse_prop_shell,
    "PROP/SH_COMP": _parse_prop_shell,
    "PROP/TYPE11": _parse_prop_shell,
    "PROP/SH_SANDW": _parse_prop_shell,
    "FUNCT": _parse_funct,
    "CLOAD": _parse_cload,
    "SKEW/FIX": _parse_fixed_skew,
    "GRAV": _parse_grav,
    "PLOAD": _parse_pload,
    "IMPVEL": _parse_motion,
    "IMPDISP": _parse_motion,
    "TH/NODE": _parse_node_history,
    "MAT/LAW1": _parse_mat_law1,
    "MAT/ELAST": _parse_mat_law1,
    "MAT/LAW2": _parse_mat_law2,
    "MAT/PLAS_JOHNS": _parse_mat_law2,
    "MAT/PLAS_ZERIL": _parse_mat_plas_zeril,
    "MAT/LAW25": _parse_mat_law25,
    "MAT/COMPSH": _parse_mat_law25,
    "MAT/LAW28": _parse_mat_law28,
    "MAT/LAW32": _parse_mat_law32,
    "MAT/HILL": _parse_mat_law32,
    "MAT/LAW34": _parse_mat_law34,
    "MAT/BOLTZMAN": _parse_mat_law34,
    "MAT/LAW36": _parse_mat_law36,
    "MAT/PLAS_TAB": _parse_mat_law36,
    "MAT/LAW42": _parse_mat_law42,
    "MAT/OGDEN": _parse_mat_law42,
    "MAT/LAW43": _parse_mat_law43,
    "MAT/HILL_TAB": _parse_mat_law43,
    "MAT/LAW44": _parse_mat_law44,
    "MAT/COWPER": _parse_mat_law44,
    "MAT/LAW70": _parse_mat_law70,
    "MAT/FOAM_TAB": _parse_mat_law70,
    "VISC/PRONY": _parse_visc_prony,
    "FAIL/JOHNSON": _parse_fail_johnson,
    "GRNOD": _parse_grnod,
    "GRSHEL/SHEL": _parse_grshel,
    "SURF": _parse_surface,
    "LINE/EDGE": _parse_line_edge,
    "INTER/TYPE2": _parse_type2,
    "INTER/TYPE7": _parse_type7,
    "INTER/TYPE11": _parse_type11,
    "INTER/TYPE24": _parse_symmetric_contact,
    "INTER/TYPE25": _parse_symmetric_contact,
    "ADMAS/0": _parse_admas_node,
    "RBODY": _parse_rbody,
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
