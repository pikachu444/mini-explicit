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

"""Radioss reader for Starter and optional Engine files in consistent units.

Starter: /BEGIN, /END, /TITLE, /NODE, /BRICK, /PENTA6, /TETRA4, /TETRA10, /SHELL, /SH3N, /PART,
/TRUSS, /BEAM, /SPRING, /PROP/TYPE2, TYPE3, TYPE4 and TYPE13,
/PROP/SHELL or /PROP/TYPE1 (Ishell 1/24, Ish3n 1/2), /PROP/SOLID or
/PROP/TYPE14 (Isolid 1 or 24, elastic HEPH and legacy inelastic FB), /FUNCT,
/PROP/TYPE6 with /MAT/LAW28 (aligned Isolid=1 bricks and a common constant stress cap),
/CLOAD (global X/Y/Z time function with unit Ascalex and flat final interval),
/GRAV (global or /SKEW/FIX X/Y/Z), /PLOAD (follower pressure on /SURF/SEG),
/IMPVEL and /IMPDISP (global translation), /TH/NODE (explicit D, V and
constrained REAC components in global coordinates),
/PROP/TYPE9 (SH_ORTH), /PROP/TYPE10 (SH_COMP), /PROP/TYPE11 (SH_SANDW),
/MAT/LAW32 (HILL), /MAT/LAW43 (HILL_TAB), /MAT/LAW25 (COMPSH, Tsai-Wu),
/MAT/LAW1 or /MAT/ELAST, /MAT/LAW2 or /MAT/PLAS_JOHNS, /MAT/PLAS_ZERIL,
/MAT/LAW36 or /MAT/PLAS_TAB (filtered multi-rate on solids), /MAT/LAW44 or /MAT/COWPER, /FAIL/JOHNSON,
/GRNOD/NODE, /GRNOD/PART, /GRNOD/SURF, /ADMAS/0, /RBODY (computed center and inertia),
/INIVEL, /INIVEL/TRA, /BCS, /RWALL/PLANE,
/SURF/PART (also /EXT and TYPE7-only /ALL), /SURF/SEG, /SURF/GRSHEL, /GRSHEL/SHEL,
/INTER/TYPE2 (node group to /SURF/SEG, Spotflag 0 or 5 for zero-offset solids
or shell4 pairs with optional normal offset inside an explicit search length,
Spotflag 25 for isolated zero-offset hex8 penalty ties on exterior parallelograms
with a unique main facet, positive Stfac and Visc, and Istf 1–5 after defaults),
/INTER/TYPE7, /LINE/EDGE with standalone /INTER/TYPE11, and linear surface
contact /INTER/TYPE24 and /INTER/TYPE25 with inactive Iedge (0 or 1000).
/INTER/TYPE25 also accepts Iedge=1 for shell free boundaries on one or two surfaces.
Engine: /RUN/name[/number], /ANIM/DT, /TFILE, /DT, /PRINT[/integer], /END.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, Optional

from miniexp.model import Model, OutputRequest
from miniexp.model.motion import RequestError
from .cards import _CardRows, _parse_mixed_row, _parse_row_floats, _parse_row_ints, _split_blocks
from .engine import ENGINE_PARSERS, _match_engine_parser
from .starter import STARTER_PARSERS, _RadState, _match_starter_parser, _resolve_starter

__all__ = [
    "load_rad", "_parse_row_floats", "_parse_row_ints", "_parse_mixed_row",
    "STARTER_PARSERS", "ENGINE_PARSERS",
]


def _unsupported(parts: list[str], kind: str, path: Path, lineno: int) -> ValueError:
    key = parts[0].upper()
    if key in {"DEF_SOLID", "DEF_SHELL", "ANALY"}:
        reason = "analysis defaults cannot be applied"
    elif key in {"TH", "ANIM", "H3D", "TFILE", "PRINT", "THFILE"}:
        reason = "output request cannot be honored"
    else:
        reason = "keyword or header options outside the supported subset"
    return ValueError(f"{path.name}:{lineno}: Unsupported {kind} keyword '/{'/'.join(parts)}' ({reason})")


def _read_blocks(path: Path, kind: str) -> Iterator[tuple[list[str], int, list[str]]]:
    seen_end = False
    for header, lineno, rows in _split_blocks(path.read_text(encoding="utf-8"), source=path.name):
        if seen_end:
            raise ValueError(f"Unexpected keyword after /END in {path.name}:{lineno}: {header}")
        parts = [part.strip() for part in header[1:].split("/")]
        if not all(parts):
            raise ValueError(f"{path.name}:{lineno}: Malformed {kind} keyword '{header}'")
        seen_end = parts[0].upper() == "END"
        yield parts, lineno, _CardRows(rows)


def load_rad(
    starter_path: str | Path,
    engine_path: Optional[str | Path] = None,
) -> Model:
    """Load a Radioss starter `.rad` file (and optional engine `.rad`) into a `Model`."""
    sp = Path(starter_path)
    st = _RadState(source_name=sp.name)
    for parts, lineno, lines in _read_blocks(sp, "starter"):
        parser = _match_starter_parser(parts)
        if parser is None:
            raise _unsupported(parts, "starter", sp, lineno)
        try:
            parser(st, parts, lines, lineno)
        except ValueError as exc:
            # Some errors come from format-independent model constructors.
            ctx = st._ctx(parts, lineno)
            if ctx in str(exc):
                raise
            raise ValueError(f"{ctx}: {exc}") from exc

    model = _resolve_starter(st)

    ep = Path(engine_path) if engine_path is not None else None
    if ep is None and sp.name.endswith("_0000.rad"):
        cand = sp.with_name(sp.name[:-9] + "_0001.rad")
        if cand.exists():
            ep = cand

    if ep is not None:
        cfg: Dict[str, float] = {}
        for parts, lineno, lines in _read_blocks(ep, "engine"):
            eparser = _match_engine_parser(parts)
            if eparser is None:
                raise _unsupported(parts, "engine", ep, lineno)
            eparser(cfg, parts, lines, f"{ep.name}:{lineno} /{'/'.join(parts)}")
        if "t_end" not in cfg:
            raise ValueError(f"{ep.name}: Engine deck is missing required /RUN keyword")
        model.output = OutputRequest(
            t_end=cfg["t_end"],
            cfl=cfg.get("cfl", 0.9),
            dt_vtk=cfg.get("dt_vtk"),
            dt_history=cfg.get("dt_history"),
        )

    try:
        model.validate()
    except RequestError as exc:
        if exc.request_type == "motion":
            motion = list(st.motions.values())[exc.index]
            ctx = motion.scale_ctx if exc.request_field == "curve" else motion.ctx
        elif exc.request_type == "boundary condition":
            ctx = st.bcs_raw[exc.index][-1]
        elif exc.request_type == "rigid body":
            ctx = list(st.rigid_bodies.values())[exc.index].ctx
        else:
            ctx = list(st.histories.values())[exc.index].ctx
        raise ValueError(f"{ctx}: {exc}") from exc
    return model
