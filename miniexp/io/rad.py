# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - hm_cfg_files/config/CFG/radioss110/MAT/matl2_plas_johns.cfg
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p14_solid.cfg
#   - hm_cfg_files/config/CFG/radioss2026/RWALL/plane.cfg
#   - starter/source/properties/solid/hm_read_prop14.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Minimal strict Radioss `.rad` starter (`_0000.rad`) & engine (`_0001.rad`) reader.

Unit policy:
  - `/BEGIN` is required and strictly validated (case-sensitive). Only SI units
    `(kg, m, s)` with identical input and work units are supported; non-SI unit
    conversion is a separate future requirement and raises `ValueError`.

Supported Starter keywords (strictly validated; unsupported non-default options raise):
  - /BEGIN (SI `kg m s` input and work units only), /END, /TITLE
  - /NODE
  - /BRICK/<part_id>
  - /PART/<part_id>
  - /PROP/SOLID/<prop_id>, /PROP/TYPE14/<prop_id>
      Card 2 allowlist: Isolid in (0, 1, 24), Ismstr in (0, 2); all other flags
      (Iale, Icpre, Itetra10, Inpts, Itetra4, Iframe, Dn) must be 0/blank.
      Card 3 (optional): qa (quad bulk visc >= 0), qb (lin bulk visc >= 0),
      h (optional HG visc >= 0); lambda_v/mu_v must be 0. Cards 4+ rejected.
      Note: Isolid=24 approximates Radioss HEPH with mini-explicit's combined FB HG
      control (not true HEPH). Isolid=14 (full integration HA8) is NOT supported.
  - /MAT/LAW1/<mat_id>, /MAT/ELAST/<mat_id>
  - /MAT/LAW2/<mat_id>, /MAT/PLAS_JOHNS/<mat_id>
      (Default isotropic JC plastic-rate form only; Iflag/VP/thermal options rejected.)
  - /GRNOD/NODE/<id>, /GRNOD/PART/<id>
  - /INIVEL/TRA/<id> (and /INIVEL)
  - /BCS/<id> (global frame skew_id=0, translational DOFs only; non-zero rot_code rejected)
  - /RWALL/PLANE/<id> (stationary plane, Slide=0 or 2, d=0, grnd_ID2=0)

Supported Engine keywords (strict allowlist; unsupported keywords raise `ValueError`):
  - /RUN/<name>[/<num>] (required, finite positive Tstop)
  - /ANIM/DT (Tstart=0, positive Tfreq)
  - /TFILE (positive Tfreq)
  - /DT (exact keyword only, scale factor in (0, 1], Tmin must be 0; /DT/* subtypes rejected)
  - /PRINT or /PRINT/<int> (diagnostic console frequency only)
  - /END
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from miniexp.model import (
    ElasticMaterial,
    JohnsonCookMaterial,
    Model,
    OutputRequest,
    Part,
    SolidProperty,
)


# ---------------------------------------------------------------------------
# Strict field parsing helpers
# ---------------------------------------------------------------------------


def _parse_float(token: str, default: float = 0.0, *, ctx: str = "") -> float:
    t = token.strip()
    if not t:
        return default
    try:
        val = float(t.replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise ValueError(f"Invalid float token {token!r}{f' in {ctx}' if ctx else ''}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float value {token!r}{f' in {ctx}' if ctx else ''}")
    return val


def _parse_int(token: str, default: int = 0, *, ctx: str = "") -> int:
    t = token.strip()
    if not t:
        return default
    if any(ch in t for ch in (".", "e", "E", "d", "D")):
        raise ValueError(f"Expected integer token, got {token!r}{f' in {ctx}' if ctx else ''}")
    try:
        return int(t)
    except ValueError as exc:
        raise ValueError(f"Invalid integer token {token!r}{f' in {ctx}' if ctx else ''}") from exc


def _parse_row_floats(line: str, count: int, width: int = 20, *, ctx: str = "") -> List[float]:
    if not line.strip():
        return [0.0] * count
    toks = line.split()
    if count == 1:
        if len(toks) > 1:
            raise ValueError(f"Expected 1 float in {ctx}, got {len(toks)}: {line!r}")
        return [_parse_float(toks[0], ctx=ctx)]

    # If line contains packed adjacent fixed-width fields (no whitespace boundary), slice strictly.
    if len(line) > width and (len(toks) < count or any(len(t) > width for t in toks)):
        if len(line) > count * width and line[count * width :].strip():
            raise ValueError(
                f"Unexpected trailing fields beyond {count}x{width} chars in {ctx}: {line!r}"
            )
        fields = [line[i * width : (i + 1) * width] for i in range(count)]
        # Verify fixed-width fields are individually valid single tokens
        vals: List[float] = []
        all_ok = True
        for f in fields:
            fs = f.strip()
            if len(fs.split()) > 1:
                all_ok = False
                break
            vals.append(_parse_float(fs, ctx=ctx) if fs else 0.0)
        if all_ok:
            return vals
        raise ValueError(f"Malformed fixed-width float row in {ctx}: {line!r}")

    # Check if fixed-width slicing produces clean non-cut tokens matching right-aligned columns
    # Packed adjacent fixed-width integer fields (no whitespace boundary)
    if len(line) > width and (len(toks) < count or any(len(t) > width for t in toks)):
        if len(line) > count * width and line[count * width :].strip():
            raise ValueError(
                f"Unexpected trailing fields beyond {count}x{width} chars in {ctx}: {line!r}"
            )
        fields = [line[i * width : (i + 1) * width] for i in range(count)]
        vals: List[int] = []
        all_ok = True
        for f in fields:
            fs = f.strip()
            if len(fs.split()) > 1:
                all_ok = False
                break
            vals.append(_parse_int(fs, ctx=ctx) if fs else 0)
        if all_ok:
            return vals
        raise ValueError(f"Malformed fixed-width int row in {ctx}: {line!r}")

    if len(line) >= width:
        cuts_token = any(
            (i + 1) * width < len(line)
            and not line[(i + 1) * width - 1].isspace()
            and not line[(i + 1) * width].isspace()
            for i in range(count)
        )
        if not cuts_token:
            if len(line) > count * width and line[count * width :].strip():
                raise ValueError(
                    f"Unexpected trailing fields beyond {count}x{width} chars in {ctx}: {line!r}"
                )
            fields = [line[i * width : (i + 1) * width] for i in range(count)]
            if all(len(f.strip().split()) <= 1 for f in fields):
                return [_parse_float(f, ctx=ctx) for f in fields]

    # Whitespace-delimited fallback
    if len(toks) > count:
        raise ValueError(f"Expected at most {count} floats in {ctx}, got {len(toks)}: {line!r}")
    return [_parse_float(toks[i], ctx=ctx) if i < len(toks) else 0.0 for i in range(count)]


def _parse_row_ints(line: str, count: int, width: int = 10, *, ctx: str = "") -> List[int]:
    if not line.strip():
        return [0] * count
    toks = line.split()
    if count == 1:
        if len(toks) > 1:
            raise ValueError(f"Expected 1 int in {ctx}, got {len(toks)}: {line!r}")
        return [_parse_int(toks[0], ctx=ctx)]

    # Packed adjacent fixed-width integer fields (no whitespace boundary)
    if len(line) > width and (len(toks) < count or any(len(t) > width for t in toks)):
        if len(line) > count * width and line[count * width :].strip():
            raise ValueError(
                f"Unexpected trailing fields beyond {count}x{width} chars in {ctx}: {line!r}"
            )
        fields = [line[i * width : (i + 1) * width] for i in range(count)]
        vals: List[int] = []
        all_ok = True
        for f in fields:
            fs = f.strip()
            if len(fs.split()) > 1:
                all_ok = False
                break
            vals.append(_parse_int(fs, ctx=ctx) if fs else 0)
        if all_ok:
            return vals
        raise ValueError(f"Malformed fixed-width int row in {ctx}: {line!r}")

    if len(line) >= width:
        cuts_token = any(
            (i + 1) * width < len(line)
            and not line[(i + 1) * width - 1].isspace()
            and not line[(i + 1) * width].isspace()
            for i in range(count)
        )
        if not cuts_token:
            if len(line) > count * width and line[count * width :].strip():
                raise ValueError(
                    f"Unexpected trailing fields beyond {count}x{width} chars in {ctx}: {line!r}"
                )
            fields = [line[i * width : (i + 1) * width] for i in range(count)]
            if all(len(f.strip().split()) <= 1 for f in fields):
                return [_parse_int(f, ctx=ctx) for f in fields]

    if len(toks) > count:
        raise ValueError(f"Expected at most {count} ints in {ctx}, got {len(toks)}: {line!r}")
    return [_parse_int(toks[i], ctx=ctx) if i < len(toks) else 0 for i in range(count)]


def _parse_node_line(line: str, *, ctx: str = "") -> Tuple[int, float, float, float]:
    # Standard Radioss /NODE: 10-char ID + three 20-char coords
    if len(line) >= 50:
        id_s = line[0:10]
        xs = line[10:30]
        ys = line[30:50]
        zs = line[50:70]
        cuts = any(
            idx < len(line) and not line[idx - 1].isspace() and not line[idx].isspace()
            for idx in (10, 30, 50)
        )
        if not cuts and all(len(s.strip().split()) <= 1 for s in (id_s, xs, ys, zs)):
            return (
                _parse_int(id_s, ctx=ctx),
                _parse_float(xs, ctx=ctx),
                _parse_float(ys, ctx=ctx),
                _parse_float(zs, ctx=ctx),
            )
    toks = line.split()
    if len(toks) < 4:
        raise ValueError(f"Incomplete /NODE line in {ctx}: {line!r}")
    return (
        _parse_int(toks[0], ctx=ctx),
        _parse_float(toks[1], ctx=ctx),
        _parse_float(toks[2], ctx=ctx),
        _parse_float(toks[3], ctx=ctx),
    )


def _parse_id_list_lines(lines: List[str], *, ctx: str = "") -> List[int]:
    ids: List[int] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        toks = s.split()
        if all(len(t) <= 10 for t in toks):
            ids.extend(_parse_int(t, ctx=ctx) for t in toks)
        else:
            for k in range(0, len(ln), 10):
                chunk = ln[k : k + 10].strip()
                if chunk:
                    ids.append(_parse_int(chunk, ctx=ctx))
    return ids


def _split_blocks(text: str) -> List[Tuple[str, int, List[Tuple[int, str]]]]:
    """Split a Radioss file into (header, line_no, [(line_no, raw_line), ...]) blocks.

    Comment lines (`#...`) are stripped. Blank lines *inside* a block are preserved
    so positional title cards cannot be silently collapsed.
    """
    blocks: List[Tuple[str, int, List[Tuple[int, str]]]] = []
    cur_header: Optional[str] = None
    cur_hdr_line = 0
    cur_lines: List[Tuple[int, str]] = []

    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if stripped.startswith("#"):
            continue
        if stripped.startswith("/"):
            if cur_header is not None:
                # Trim trailing blank lines only
                while cur_lines and not cur_lines[-1][1].strip():
                    cur_lines.pop()
                blocks.append((cur_header, cur_hdr_line, cur_lines))
            cur_header = stripped
            cur_hdr_line = lineno
            cur_lines = []
        elif cur_header is not None:
            cur_lines.append((lineno, raw))

    if cur_header is not None:
        while cur_lines and not cur_lines[-1][1].strip():
            cur_lines.pop()
        blocks.append((cur_header, cur_hdr_line, cur_lines))
    return blocks


# ---------------------------------------------------------------------------
# Deferred Starter state
# ---------------------------------------------------------------------------


@dataclass
class _RadState:
    source_name: str = ""
    has_begin: bool = False
    has_title: bool = False
    begin_runname: str = ""
    model: Model = field(default_factory=Model)
    nodes: List[Tuple[int, float, float, float]] = field(default_factory=list)
    bricks: List[Tuple[int, int, List[int]]] = field(default_factory=list)
    grnod_nodes: Dict[int, List[int]] = field(default_factory=dict)
    grnod_parts: Dict[int, List[int]] = field(default_factory=dict)
    grnod_seen: set[int] = field(default_factory=set)
    bcs_raw: List[Tuple[str, int, int]] = field(default_factory=list)  # (dof_code, skew_id, gid)
    inivel_raw: List[Tuple[float, float, float, int]] = field(default_factory=list)
    rwall_raw: List[Tuple[int, Tuple[float, float, float], Tuple[float, float, float], float, int]] = field(
        default_factory=list
    )


StarterParser = Callable[[_RadState, List[str], List[str], int], None]
EngineParser = Callable[[Dict[str, float], List[str], List[str], int], None]


def _ctx(st: _RadState, hdr: List[str], lineno: int) -> str:
    return f"{st.source_name}:{lineno} /{'/'.join(hdr)}"


def _parse_unit_triple(line: str, *, ctx: str) -> Tuple[str, str, str]:
    """Parse 3 Radioss unit strings from a %20s%20s%20s fixed-width or whitespace line."""
    if not line.strip():
        raise ValueError(f"Empty unit specification line in {ctx}")
    if len(line) >= 40:
        cuts = any(
            idx < len(line) and not line[idx - 1].isspace() and not line[idx].isspace()
            for idx in (20, 40)
        )
        if not cuts:
            fields = [line[0:20].strip(), line[20:40].strip(), line[40:60].strip()]
            if all(f and len(f.split()) == 1 for f in fields) and not line[60:].strip():
                return (fields[0], fields[1], fields[2])
    toks = line.split()
    if len(toks) != 3:
        raise ValueError(
            f"Expected exactly 3 unit tokens (mass length time) in {ctx}, got {len(toks)}: {line!r}"
        )
    return (toks[0], toks[1], toks[2])


def _parse_noop(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    return


def _parse_begin(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if st.has_begin:
        raise ValueError(f"Duplicate /BEGIN card in {ctx}")
    if len(hdr) != 1:
        raise ValueError(f"Expected bare /BEGIN header in {ctx}")
    if len(lines) != 4:
        raise ValueError(
            f"Incomplete or unexpected /BEGIN block in {ctx}: expected 4 lines "
            f"(runname, invers/irun, input units, work units), got {len(lines)}"
        )
    runname = lines[0].strip()
    _parse_row_ints(lines[1], count=2, width=10, ctx=ctx)
    in_units = _parse_unit_triple(lines[2], ctx=f"{ctx} (input units)")
    work_units = _parse_unit_triple(lines[3], ctx=f"{ctx} (work units)")
    si = ("kg", "m", "s")
    if in_units != si or work_units != si:
        raise ValueError(
            f"Unsupported unit system in {ctx}: input={in_units}, work={work_units}. "
            f"Only SI {si} with identical input and work units is currently supported "
            f"(non-SI unit conversion is tracked as a future requirement)."
        )
    st.has_begin = True
    st.begin_runname = runname
    st.model.units = work_units


def _parse_title(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    if lines:
        st.has_title = True
        st.model.title = lines[0].strip()


def _parse_node(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    for ln in lines:
        if ln.strip():
            st.nodes.append(_parse_node_line(ln, ctx=ctx))


def _parse_brick(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if len(hdr) != 2:
        raise ValueError(f"Expected /BRICK/<part_id> in {ctx}")
    part_id = _parse_int(hdr[1], ctx=ctx)
    for ln in lines:
        if not ln.strip():
            continue
        vals = _parse_row_ints(ln, count=9, width=10, ctx=ctx)
        if vals[0] <= 0 or any(nid <= 0 for nid in vals[1:9]):
            raise ValueError(f"Incomplete/non-positive /BRICK record in {ctx}: {ln!r}")
        st.bricks.append((part_id, vals[0], vals[1:9]))


def _parse_part(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if len(hdr) != 2:
        raise ValueError(f"Expected /PART/<part_id> in {ctx}")
    part_id = _parse_int(hdr[1], ctx=ctx)
    if len(lines) < 2:
        raise ValueError(f"Incomplete /PART card in {ctx}")
    name = lines[0].strip() or f"part_{part_id}"
    ids = _parse_row_ints(lines[1], count=2, width=10, ctx=ctx)
    if ids[0] <= 0 or ids[1] <= 0:
        raise ValueError(f"/PART/{part_id} requires positive prop_id and mat_id in {ctx}")
    st.model.add_part(Part(part_id=part_id, name=name, property_id=ids[0], material_id=ids[1]))


def _parse_prop_solid(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /PROP/SOLID/<prop_id> (unit IDs not yet supported) in {ctx}")
    prop_id = _parse_int(hdr[2], ctx=ctx)
    if len(lines) < 2:
        raise ValueError(f"Incomplete /PROP/SOLID card in {ctx}")
    name = lines[0].strip() or f"prop_{prop_id}"
    card2 = lines[1]
    # Standard Radioss card 2: 8 x 10-char ints (Isolid..Iframe) + optional 20-char float (Dn)
    dn = 0.0
    if len(card2) >= 80:
        toks = card2.split()
        cuts = any(
            idx < len(card2) and not card2[idx - 1].isspace() and not card2[idx].isspace()
            for idx in (10, 20, 30, 40, 50, 60, 70, 80)
        )
        packed = any(len(t) > 10 for t in toks) or len(toks) < 8
        if not cuts or packed:
            row1 = _parse_row_ints(card2[0:80], count=8, width=10, ctx=ctx)
            dn_str = card2[80:100].strip()
            if len(card2) > 100 and card2[100:].strip():
                raise ValueError(f"Unexpected trailing fields on /PROP/SOLID card 2 in {ctx}: {card2!r}")
            if dn_str:
                dn = _parse_float(dn_str, ctx=ctx)
        else:
            if len(toks) > 9:
                raise ValueError(f"Too many fields on /PROP/SOLID card 2 in {ctx}: {card2!r}")
            row1 = [_parse_int(toks[i], ctx=ctx) if i < min(len(toks), 8) else 0 for i in range(8)]
            if len(toks) == 9:
                dn = _parse_float(toks[8], ctx=ctx)
    else:
        toks = card2.split()
        if len(toks) > 9:
            raise ValueError(f"Too many fields on /PROP/SOLID card 2 in {ctx}: {card2!r}")
        if len(card2) >= 10 and not any(
            (i + 1) * 10 < len(card2)
            and not card2[(i + 1) * 10 - 1].isspace()
            and not card2[(i + 1) * 10].isspace()
            for i in range(8)
        ) and all(len(card2[i * 10 : (i + 1) * 10].strip().split()) <= 1 for i in range(8)):
            row1 = _parse_row_ints(card2, count=8, width=10, ctx=ctx)
        else:
            row1 = [_parse_int(toks[i], ctx=ctx) if i < min(len(toks), 8) else 0 for i in range(8)]
            if len(toks) == 9:
                dn = _parse_float(toks[8], ctx=ctx)

    isolid = row1[0]
    if isolid not in (1, 24):
        raise ValueError(
            f"Unsupported Isolid={isolid} in {ctx} (explicitly required: 1=viscous FB 1-pt, "
            f"24=combined FB 1-pt approximation; 0/blank and Isolid=14 HA8 are NOT supported)"
        )
    ismstr = row1[1]
    if ismstr not in (0, 2):
        raise ValueError(
            f"Unsupported Ismstr={ismstr} in {ctx} (only large-strain default 0 or 2 supported)"
        )
    for flag_name, flag_val in (
        ("Iale", row1[2]),
        ("Icpre", row1[3]),
        ("Itetra10", row1[4]),
        ("Inpts", row1[5]),
        ("Itetra4", row1[6]),
        ("Iframe", row1[7]),
    ):
        if flag_val != 0:
            raise ValueError(
                f"Unsupported /PROP/SOLID option {flag_name}={flag_val} in {ctx}"
            )
    if dn != 0.0:
        raise ValueError(f"Unsupported /PROP/SOLID option Dn={dn} in {ctx}")

    # Standard Radioss card 3 columns: qa, qb, h (hg_visc), Lambda, Mu
    q1, q2, hg_visc = 1.5, 0.06, 0.05
    hg_stiff = 0.0 if isolid == 1 else 0.15
    if len(lines) >= 3 and lines[2].strip():
        row2 = _parse_row_floats(lines[2], count=5, width=20, ctx=ctx)
        if row2[0] < 0.0 or row2[1] < 0.0 or row2[2] < 0.0:
            raise ValueError(
                f"Negative bulk/hourglass viscosity coefficient on /PROP/SOLID card 3 in {ctx}: "
                f"qa={row2[0]}, qb={row2[1]}, h={row2[2]}"
            )
        if row2[0] > 0.0:
            q1 = row2[0]
        if row2[1] > 0.0:
            q2 = row2[1]
        if row2[2] > 0.0:
            hg_visc = row2[2]
        if row2[3] != 0.0 or row2[4] != 0.0:
            raise ValueError(
                f"Navier-Stokes viscosities (lambda_v, mu_v) on card 3 cols 4-5 are unsupported in {ctx}"
            )
    if len(lines) >= 4 and any(extra.strip() for extra in lines[3:]):
        raise ValueError(
            f"Unsupported extra /PROP/SOLID card(s) (deltaT_min/Istrain/Ihkt/Sol2SPH) in {ctx}"
        )
    st.model.add_property(
        SolidProperty(
            prop_id=prop_id,
            name=name,
            hg_visc=hg_visc,
            hg_stiff=hg_stiff,
            q1_quad=q1,
            q2_lin=q2,
            isolid=isolid,
        )
    )


def _parse_mat_law1(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /MAT/LAW1/<mat_id> (unit IDs not yet supported) in {ctx}")
    mat_id = _parse_int(hdr[2], ctx=ctx)
    if len(lines) < 3:
        raise ValueError(f"Incomplete /MAT/LAW1 card in {ctx}")
    name = lines[0].strip() or f"mat_{mat_id}"
    rho = _parse_row_floats(lines[1], count=1, width=20, ctx=ctx)[0]
    e_nu = _parse_row_floats(lines[2], count=2, width=20, ctx=ctx)
    st.model.add_material(ElasticMaterial(mat_id=mat_id, name=name, rho=rho, E=e_nu[0], nu=e_nu[1]))


def _parse_mat_law2(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /MAT/LAW2/<mat_id> (unit IDs not yet supported) in {ctx}")
    mat_id = _parse_int(hdr[2], ctx=ctx)
    if len(lines) < 4:
        raise ValueError(f"Incomplete /MAT/LAW2 card in {ctx}")
    name = lines[0].strip() or f"mat_{mat_id}"
    rho = _parse_row_floats(lines[1], count=1, width=20, ctx=ctx)[0]
    e_nu = _parse_row_floats(lines[2], count=2, width=20, ctx=ctx)
    jc1 = _parse_row_floats(lines[3], count=5, width=20, ctx=ctx)
    if jc1[3] != 0.0:
        raise ValueError(f"/MAT/LAW2 EPS_p_max failure option not supported yet in {ctx}")
    c_val = 0.0
    eps0_dot = 1.0
    if len(lines) >= 5 and lines[4].strip():
        # Columns: c(20), EPS_DOT_0(20), ICC(10), Fsmooth(10), F_cut(20), C_hard(20)
        l4 = lines[4]
        if len(l4) >= 40:
            c_val = _parse_float(l4[0:20], ctx=ctx)
            e0 = _parse_float(l4[20:40], ctx=ctx)
            eps0_dot = e0 if e0 > 0.0 else 1.0
            icc = _parse_int(l4[40:50], ctx=ctx) if len(l4) > 40 else 0
            fsmooth = _parse_int(l4[50:60], ctx=ctx) if len(l4) > 50 else 0
            fcut = _parse_float(l4[60:80], ctx=ctx) if len(l4) > 60 else 0.0
            chard = _parse_float(l4[80:100], ctx=ctx) if len(l4) > 80 else 0.0
            if icc != 0 or fsmooth != 0 or fcut != 0.0 or chard != 0.0:
                raise ValueError(
                    f"Unsupported /MAT/LAW2 options (ICC/Fsmooth/Fcut/Chard) in {ctx}"
                )
        else:
            vals = _parse_row_floats(l4, count=2, width=20, ctx=ctx)
            c_val = vals[0]
            eps0_dot = vals[1] if vals[1] > 0.0 else 1.0
    if len(lines) >= 6 and lines[5].strip():
        raise ValueError(f"/MAT/LAW2 thermal softening card is not supported yet in {ctx}")
    st.model.add_material(
        JohnsonCookMaterial(
            mat_id=mat_id,
            name=name,
            rho=rho,
            E=e_nu[0],
            nu=e_nu[1],
            A=jc1[0],
            B=jc1[1],
            n=jc1[2] if jc1[2] != 0.0 else 1.0,
            eps_max=0.0,
            sigma_max=jc1[4],
            C=c_val,
            eps0_dot=eps0_dot,
        )
    )


def _parse_grnod(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if len(hdr) != 3:
        raise ValueError(f"Expected /GRNOD/<NODE|PART>/<id> in {ctx}")
    sub = hdr[1].upper()
    gid = _parse_int(hdr[2], ctx=ctx)
    if gid <= 0:
        raise ValueError(f"/GRNOD group ID must be positive in {ctx}")
    if gid in st.grnod_seen:
        raise ValueError(f"Duplicate /GRNOD ID={gid} in {ctx}")
    st.grnod_seen.add(gid)
    body = lines[1:] if len(lines) >= 2 else []
    ids = _parse_id_list_lines(body, ctx=ctx)
    if not ids:
        raise ValueError(f"Empty /GRNOD/{sub}/{gid} in {ctx}")
    if sub == "NODE":
        if any(i <= 0 for i in ids):
            raise ValueError(f"Negative/zero node ID in /GRNOD/NODE/{gid} ({ctx})")
        st.grnod_nodes[gid] = ids
    elif sub == "PART":
        if any(i <= 0 for i in ids):
            raise ValueError(f"Negative/excluded part ID unsupported in /GRNOD/PART/{gid} ({ctx})")
        st.grnod_parts[gid] = ids
    else:
        raise ValueError(f"Unsupported /GRNOD subtype {sub!r} in {ctx}")


def _parse_bcs(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if len(lines) < 2:
        raise ValueError(f"Incomplete /BCS block in {ctx}")
    card = lines[1]
    toks = card.split()
    if len(toks) >= 4:
        tr_code = toks[0].zfill(3)
        rot_code = toks[1].zfill(3)
        skew_id = _parse_int(toks[2], ctx=ctx)
        gid = _parse_int(toks[3], ctx=ctx)
    else:
        tr_code = card[0:6].strip().zfill(3)
        rot_code = (card[6:10].strip() or "000").zfill(3)
        skew_id = _parse_int(card[10:20], ctx=ctx)
        gid = _parse_int(card[20:30], ctx=ctx)
    if len(tr_code) != 3 or any(c not in "01" for c in tr_code):
        raise ValueError(f"Invalid /BCS translational DOF code {tr_code!r} in {ctx}")
    if len(rot_code) != 3 or any(c not in "01" for c in rot_code):
        raise ValueError(f"Invalid /BCS rotational DOF code {rot_code!r} in {ctx}")
    if rot_code != "000":
        raise ValueError(
            f"/BCS rotational DOFs ({rot_code}) are not supported for solid-only models yet in {ctx}"
        )
    if skew_id != 0:
        raise ValueError(f"/BCS non-zero skew_id={skew_id} is not supported yet in {ctx}")
    if gid <= 0:
        raise ValueError(f"/BCS requires positive grnod_id in {ctx}")
    st.bcs_raw.append((tr_code, skew_id, gid))


def _parse_inivel(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if len(hdr) >= 2 and hdr[1].upper() != "TRA":
        raise ValueError(f"Unsupported /INIVEL subtype {hdr[1]!r} in {ctx} (only TRA supported)")
    if len(lines) < 2:
        raise ValueError(f"Incomplete /INIVEL block in {ctx}")
    card = lines[1]
    skew_id = 0
    if len(card) >= 60:
        vx = _parse_float(card[0:20], ctx=ctx)
        vy = _parse_float(card[20:40], ctx=ctx)
        vz = _parse_float(card[40:60], ctx=ctx)
        gid_tok = card[60:70].strip()
        if gid_tok:
            gid = _parse_int(gid_tok, ctx=ctx)
            if len(card) > 70 and card[70:80].strip():
                skew_id = _parse_int(card[70:80], ctx=ctx)
        elif len(lines) >= 3 and lines[2].strip():
            gid = _parse_row_ints(lines[2], count=1, width=10, ctx=ctx)[0]
        else:
            gid = 0
    else:
        toks = card.split()
        if len(toks) < 3:
            raise ValueError(f"Incomplete /INIVEL velocities in {ctx}")
        vx, vy, vz = _parse_float(toks[0], ctx=ctx), _parse_float(toks[1], ctx=ctx), _parse_float(toks[2], ctx=ctx)
        if len(toks) >= 4:
            gid = _parse_int(toks[3], ctx=ctx)
            if len(toks) >= 5:
                skew_id = _parse_int(toks[4], ctx=ctx)
        elif len(lines) >= 3 and lines[2].strip():
            gid = _parse_row_ints(lines[2], count=1, width=10, ctx=ctx)[0]
        else:
            gid = 0
    if skew_id != 0:
        raise ValueError(f"/INIVEL non-zero skew_id={skew_id} is not supported yet in {ctx}")
    if gid <= 0:
        raise ValueError(f"/INIVEL requires positive grnod_id in {ctx}")
    st.inivel_raw.append((vx, vy, vz, gid))


def _parse_rwall_plane(st: _RadState, hdr: List[str], lines: List[str], lineno: int) -> None:
    ctx = _ctx(st, hdr, lineno)
    if len(lines) < 5:
        raise ValueError(f"Incomplete /RWALL/PLANE block in {ctx}")
    wall_id = _parse_int(hdr[2], ctx=ctx) if len(hdr) >= 3 else 1
    c1 = _parse_row_ints(lines[1], count=4, width=10, ctx=ctx)
    node_id, slide, gid, gid_excl = c1[0], c1[1], c1[2], c1[3]
    if node_id != 0:
        raise ValueError(f"Moving /RWALL/PLANE (node_id={node_id}) is not supported in {ctx}")
    if slide not in (0, 2):
        raise ValueError(f"Unsupported /RWALL/PLANE Slide={slide} in {ctx} (only 0 or 2 supported)")
    if gid <= 0:
        raise ValueError(f"/RWALL/PLANE requires positive grnd_ID1 in {ctx}")
    if gid_excl != 0:
        raise ValueError(f"/RWALL/PLANE excluded group grnd_ID2={gid_excl} is not supported in {ctx}")
    c2 = _parse_row_floats(lines[2], count=3, width=20, ctx=ctx)
    search_d, fric = c2[0], (c2[1] if slide == 2 else 0.0)
    if search_d != 0.0:
        raise ValueError(f"/RWALL/PLANE non-zero search distance d={search_d} is not supported in {ctx}")
    m0 = _parse_row_floats(lines[3], count=3, width=20, ctx=ctx)
    m1 = _parse_row_floats(lines[4], count=3, width=20, ctx=ctx)
    origin = (m0[0], m0[1], m0[2])
    normal = (m1[0] - m0[0], m1[1] - m0[1], m1[2] - m0[2])
    st.rwall_raw.append((wall_id, origin, normal, fric, gid))


# Extensible Starter keyword dispatch table (M3-M11 register new entries here)
STARTER_PARSERS: Dict[str, StarterParser] = {
    "BEGIN": _parse_begin,
    "END": _parse_noop,
    "TITLE": _parse_title,
    "NODE": _parse_node,
    "BRICK": _parse_brick,
    "PART": _parse_part,
    "PROP/SOLID": _parse_prop_solid,
    "PROP/TYPE14": _parse_prop_solid,
    "MAT/LAW1": _parse_mat_law1,
    "MAT/ELAST": _parse_mat_law1,
    "MAT/LAW2": _parse_mat_law2,
    "MAT/PLAS_JOHNS": _parse_mat_law2,
    "GRNOD": _parse_grnod,
    "BCS": _parse_bcs,
    "INIVEL": _parse_inivel,
    "RWALL/PLANE": _parse_rwall_plane,
}


def _match_starter_parser(parts: List[str]) -> Optional[StarterParser]:
    up = [p.upper() for p in parts]
    # Exact key match checking allowed arities (prevents silently accepting /INIVEL/ROT, /UNIT, etc.)
    if up[0] in ("BEGIN", "END", "TITLE", "NODE"):
        return STARTER_PARSERS[up[0]]
    if up[0] in ("BRICK", "PART", "BCS", "INIVEL"):
        return STARTER_PARSERS[up[0]]
    if up[0] == "GRNOD":
        return STARTER_PARSERS["GRNOD"]
    if len(up) >= 2:
        k2 = f"{up[0]}/{up[1]}"
        if k2 in STARTER_PARSERS:
            return STARTER_PARSERS[k2]
    return None


def _resolve_starter(st: _RadState) -> Model:
    model = st.model
    if not st.has_begin:
        raise ValueError(
            f"{st.source_name}: Radioss starter file is missing required /BEGIN card "
            f"(required to validate SI units)"
        )
    if not st.has_title and st.begin_runname:
        model.title = st.begin_runname
    if not st.nodes:
        raise ValueError(f"{st.source_name}: Radioss starter file contains no /NODE records")

    n_ids = np.array([row[0] for row in st.nodes], dtype=np.int64)
    coords = np.array([[row[1], row[2], row[3]] for row in st.nodes], dtype=np.float64)
    model.add_nodes(coords, node_ids=n_ids)
    nid_to_idx = {int(nid): i for i, nid in enumerate(n_ids)}

    by_part: Dict[int, Tuple[List[int], List[List[int]]]] = {}
    for pid, eid, nlist in st.bricks:
        if pid not in model.parts:
            raise ValueError(f"{st.source_name}: /BRICK/{pid} references undefined part_id={pid}")
        conn_row: List[int] = []
        for n in nlist:
            if n not in nid_to_idx:
                raise ValueError(f"{st.source_name}: /BRICK/{pid} elem {eid} references undefined node {n}")
            conn_row.append(nid_to_idx[n])
        if pid not in by_part:
            by_part[pid] = ([], [])
        by_part[pid][0].append(eid)
        by_part[pid][1].append(conn_row)

    part_to_nodes: Dict[int, np.ndarray] = {}
    for pid, (eids, rows) in by_part.items():
        conn = np.asarray(rows, dtype=np.int32)
        model.add_elements("hex8", part_id=pid, conn=conn, elem_ids=eids)
        part_to_nodes[pid] = np.unique(conn)

    def resolve_grnod(gid: int) -> np.ndarray:
        if gid in st.grnod_nodes:
            out: List[int] = []
            for n in st.grnod_nodes[gid]:
                if n not in nid_to_idx:
                    raise ValueError(f"{st.source_name}: /GRNOD/NODE/{gid} references undefined node {n}")
                out.append(nid_to_idx[n])
            return np.unique(np.asarray(out, dtype=np.int32))
        if gid in st.grnod_parts:
            chunks: List[np.ndarray] = []
            for p in st.grnod_parts[gid]:
                if p not in part_to_nodes:
                    raise ValueError(f"{st.source_name}: /GRNOD/PART/{gid} references empty/undefined part {p}")
                chunks.append(part_to_nodes[p])
            return np.unique(np.concatenate(chunks)).astype(np.int32)
        raise KeyError(f"{st.source_name}: Undefined node group ID={gid}")

    for tr_code, _skew_id, gid in st.bcs_raw:
        nidx = resolve_grnod(gid)
        model.add_bc(
            nidx,
            fix_x=(tr_code[0] == "1"),
            fix_y=(tr_code[1] == "1"),
            fix_z=(tr_code[2] == "1"),
        )

    for vx, vy, vz, gid in st.inivel_raw:
        nidx = resolve_grnod(gid)
        model.add_inivel(nidx, vx=vx, vy=vy, vz=vz)

    for wall_id, origin, normal, fric, gid in st.rwall_raw:
        nidx = resolve_grnod(gid)
        model.add_rwall(origin=origin, normal=normal, friction=fric, node_indices=nidx, wall_id=wall_id)

    return model


# ---------------------------------------------------------------------------
# Engine file parser
# ---------------------------------------------------------------------------


def _eng_run(cfg: Dict[str, float], hdr: List[str], lines: List[str], lineno: int) -> None:
    if cfg["has_run"] != 0.0:
        raise ValueError(f"Engine line {lineno}: duplicate /RUN card")
    non_blank = [ln for ln in lines if ln.strip()]
    if len(non_blank) != 1:
        raise ValueError(f"Engine line {lineno}: /RUN expects exactly 1 data line (Tstop), got {len(non_blank)}")
    t_end = _parse_row_floats(non_blank[0], count=1, width=20, ctx=f"engine:{lineno} /RUN")[0]
    if t_end <= 0.0:
        raise ValueError(f"Engine line {lineno}: /RUN Tstop must be > 0, got {t_end}")
    cfg["t_end"] = t_end
    cfg["has_run"] = 1.0


def _eng_anim_dt(cfg: Dict[str, float], hdr: List[str], lines: List[str], lineno: int) -> None:
    non_blank = [ln for ln in lines if ln.strip()]
    if len(non_blank) != 1:
        raise ValueError(f"Engine line {lineno}: /ANIM/DT expects exactly 1 data line, got {len(non_blank)}")
    vals = _parse_row_floats(non_blank[0], count=2, width=20, ctx=f"engine:{lineno} /ANIM/DT")
    if vals[0] != 0.0:
        raise ValueError(f"Engine line {lineno}: non-zero /ANIM/DT Tstart={vals[0]} unsupported")
    if vals[1] <= 0.0:
        raise ValueError(f"Engine line {lineno}: /ANIM/DT Tfreq must be > 0, got {vals[1]}")
    cfg["dt_vtk"] = vals[1]


def _eng_tfile(cfg: Dict[str, float], hdr: List[str], lines: List[str], lineno: int) -> None:
    non_blank = [ln for ln in lines if ln.strip()]
    if len(non_blank) != 1:
        raise ValueError(f"Engine line {lineno}: /TFILE expects exactly 1 data line, got {len(non_blank)}")
    dt_h = _parse_row_floats(non_blank[0], count=1, width=20, ctx=f"engine:{lineno} /TFILE")[0]
    if dt_h <= 0.0:
        raise ValueError(f"Engine line {lineno}: /TFILE Tfreq must be > 0, got {dt_h}")
    cfg["dt_history"] = dt_h


def _eng_dt(cfg: Dict[str, float], hdr: List[str], lines: List[str], lineno: int) -> None:
    non_blank = [ln for ln in lines if ln.strip()]
    if len(non_blank) != 1:
        raise ValueError(f"Engine line {lineno}: /DT expects exactly 1 data line, got {len(non_blank)}")
    vals = _parse_row_floats(non_blank[0], count=2, width=20, ctx=f"engine:{lineno} /DT")
    if not (0.0 < vals[0] <= 1.0):
        raise ValueError(f"Engine line {lineno}: /DT scale factor must be in (0, 1], got {vals[0]}")
    if vals[1] != 0.0:
        raise ValueError(
            f"Engine line {lineno}: non-zero /DT Tmin={vals[1]} is not supported "
            f"(minimum dt / mass scaling is out of scope)."
        )
    cfg["cfl"] = vals[0]


def _eng_noop(cfg: Dict[str, float], hdr: List[str], lines: List[str], lineno: int) -> None:
    if any(ln.strip() for ln in lines):
        raise ValueError(f"Engine line {lineno}: /{'/'.join(hdr)} does not accept data lines")
    return


ENGINE_PARSERS: Dict[str, EngineParser] = {
    "RUN": _eng_run,
    "ANIM/DT": _eng_anim_dt,
    "TFILE": _eng_tfile,
    "DT": _eng_dt,
    "PRINT": _eng_noop,
    "END": _eng_noop,
}


def _match_engine_parser(parts: List[str]) -> Optional[EngineParser]:
    """Exact keyword/arity allowlist matcher for engine cards (no prefix fallback)."""
    if not parts:
        return None
    up = [p.upper() for p in parts]
    if up[0] == "RUN":
        if len(up) == 2 and up[1]:
            return _eng_run
        if len(up) == 3 and up[1] and up[2].isdigit() and int(up[2]) > 0:
            return _eng_run
        return None
    if up == ["ANIM", "DT"]:
        return _eng_anim_dt
    if up == ["TFILE"]:
        return _eng_tfile
    if up == ["DT"]:
        return _eng_dt
    if up[0] == "PRINT":
        if len(up) == 1:
            return _eng_noop
        if len(up) == 2:
            s = up[1]
            if (s.startswith("-") or s.startswith("+")) and s[1:].isdigit():
                return _eng_noop
            if s.isdigit():
                return _eng_noop
        return None
    if up == ["END"]:
        return _eng_noop
    return None


def load_rad(
    starter_path: str | Path,
    engine_path: Optional[str | Path] = None,
) -> Model:
    """Load a Radioss starter `.rad` file (and optional engine `.rad`) into a `Model`."""
    sp = Path(starter_path)
    st = _RadState(source_name=sp.name)
    for header, lineno, line_pairs in _split_blocks(sp.read_text(encoding="utf-8")):
        if not header.startswith("/"):
            raise ValueError(f"{sp.name}:{lineno}: Malformed starter keyword '{header}'")
        raw_parts = header[1:].split("/")
        if not raw_parts or any(not p.strip() for p in raw_parts):
            raise ValueError(f"{sp.name}:{lineno}: Malformed starter keyword '{header}'")
        parts = [p.strip() for p in raw_parts]
        lines = [raw for _ln, raw in line_pairs]
        parser = _match_starter_parser(parts)
        if parser is not None:
            parser(st, parts, lines, lineno)
        else:
            raise ValueError(
                f"{sp.name}:{lineno}: Unsupported starter keyword '/{header.lstrip('/')}'"
            )

    model = _resolve_starter(st)

    ep = Path(engine_path) if engine_path is not None else None
    if ep is None and sp.name.endswith("_0000.rad"):
        cand = sp.with_name(sp.name[:-9] + "_0001.rad")
        if cand.exists():
            ep = cand

    if ep is not None:
        cfg: Dict[str, float] = {"t_end": 0.0, "cfl": 0.9, "has_run": 0.0}
        for header, lineno, line_pairs in _split_blocks(ep.read_text(encoding="utf-8")):
            if not header.startswith("/"):
                raise ValueError(f"{ep.name}:{lineno}: Malformed engine keyword '{header}'")
            raw_parts = header[1:].split("/")
            if not raw_parts or any(not p.strip() for p in raw_parts):
                raise ValueError(f"{ep.name}:{lineno}: Malformed engine keyword '{header}'")
            parts = [p.strip() for p in raw_parts]
            lines = [raw for _ln, raw in line_pairs]
            eparser = _match_engine_parser(parts)
            if eparser is not None:
                eparser(cfg, parts, lines, lineno)
            else:
                raise ValueError(
                    f"{ep.name}:{lineno}: Unsupported engine keyword '/{header.lstrip('/')}'"
                )
        if cfg["has_run"] == 0.0:
            raise ValueError(f"{ep.name}: Engine deck is missing required /RUN keyword")
        model.output = OutputRequest(
            t_end=cfg["t_end"],
            cfl=cfg.get("cfl", 0.9),
            dt_vtk=cfg.get("dt_vtk"),
            dt_history=cfg.get("dt_history"),
        )

    model.validate()
    return model
