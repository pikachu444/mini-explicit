# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/input/lectur.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Engine control and output requests."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from .cards import _parse_row_floats

EngineParser = Callable[[Dict[str, float], List[str], List[str], int], None]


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
