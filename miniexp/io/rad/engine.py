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
import warnings

from .cards import _parse_row_floats, _row_ctx

EngineParser = Callable[[Dict[str, float], List[str], List[str], str], None]


def _control_row(lines: list[str], count: int, ctx: str) -> tuple[list[float], str]:
    populated = [i for i, line in enumerate(lines) if line.strip()]
    if len(populated) != 1:
        if len(populated) > 1:
            ctx = _row_ctx(lines, populated[1], ctx)
        raise ValueError(f"{ctx}: expected exactly 1 data line, got {len(populated)}")
    i = populated[0]
    ctx = _row_ctx(lines, i, ctx)
    return _parse_row_floats(lines[i], count=count, ctx=ctx), ctx


def _eng_run(cfg: Dict[str, float], hdr: List[str], lines: List[str], ctx: str) -> None:
    if "t_end" in cfg:
        raise ValueError(f"{ctx}: duplicate /RUN card")
    (t_end,), ctx = _control_row(lines, 1, ctx)
    if t_end <= 0.0:
        raise ValueError(f"{ctx}: Tstop must be > 0, got {t_end}")
    cfg["t_end"] = t_end


def _eng_anim_dt(cfg: Dict[str, float], hdr: List[str], lines: List[str], ctx: str) -> None:
    if "dt_vtk" in cfg:
        raise ValueError(f"{ctx}: duplicate /ANIM/DT card")
    (start, freq), ctx = _control_row(lines, 2, ctx)
    if start != 0.0:
        raise ValueError(f"{ctx}: non-zero Tstart={start} unsupported")
    if freq <= 0.0:
        raise ValueError(f"{ctx}: Tfreq must be > 0, got {freq}")
    cfg["dt_vtk"] = freq


def _eng_tfile(cfg: Dict[str, float], hdr: List[str], lines: List[str], ctx: str) -> None:
    if "dt_history" in cfg:
        raise ValueError(f"{ctx}: duplicate /TFILE card")
    (freq,), ctx = _control_row(lines, 1, ctx)
    if freq <= 0.0:
        raise ValueError(f"{ctx}: Tfreq must be > 0, got {freq}")
    cfg["dt_history"] = freq


def _eng_dt(cfg: Dict[str, float], hdr: List[str], lines: List[str], ctx: str) -> None:
    if "cfl" in cfg:
        raise ValueError(f"{ctx}: duplicate /DT card")
    (scale, minimum), ctx = _control_row(lines, 2, ctx)
    if not (0.0 < scale <= 1.0):
        raise ValueError(f"{ctx}: scale factor must be in (0, 1], got {scale}")
    if minimum != 0.0:
        raise ValueError(
            f"{ctx}: non-zero Tmin={minimum} is not supported "
            f"(minimum dt / mass scaling is out of scope)."
        )
    cfg["cfl"] = scale


def _eng_noop(cfg: Dict[str, float], hdr: List[str], lines: List[str], ctx: str) -> None:
    for i, line in enumerate(lines):
        if line.strip():
            raise ValueError(f"{_row_ctx(lines, i, ctx)}: does not accept data lines")
    if hdr[0].upper() == "PRINT":
        warnings.warn(f"{ctx}: native console print frequency is not applied", UserWarning, stacklevel=2)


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
