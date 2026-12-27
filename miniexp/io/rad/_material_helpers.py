# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Shared Starter material cards, e.g. OpenCourant
starter/source/materials/mat/mat036/hm_read_mat36.F and
starter/source/materials/mat/mat034/hm_read_mat34.F.
"""

from typing import List

from .cards import _parse_id, _parse_row_floats

_F = ("f", 20)
_I = ("i", 10)
_BLANK = ("blank", 10)


def _check_cards(lines: List[str], minimum: int, maximum: int, ctx: str) -> None:
    if len(lines) < minimum:
        raise ValueError(f"Incomplete block in {ctx}, expected at least {minimum} cards")
    if any(line.strip() for line in lines[maximum:]):
        raise ValueError(f"Unexpected extra card in {ctx}")


def _material_header(hdr: List[str], lines: List[str], ctx: str) -> tuple[int, str, float]:
    if len(hdr) != 3:
        raise ValueError(f"Expected /MAT/<law>/<mat_id> (unit IDs unsupported) in {ctx}")
    mid = _parse_id(hdr[2], "mat_id", ctx)
    name = lines[0].strip() or f"mat_{mid}"
    rho, = _parse_row_floats(lines[1], 1, ctx=ctx)
    return mid, name, rho
