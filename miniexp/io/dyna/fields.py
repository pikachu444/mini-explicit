# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Strict comma-field readers for LS-DYNA keyword rows."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .cards import Card, Row

# Both solver precisions consume the same input. Half the smallest binary32
# subnormal rounds to zero under round-to-nearest, ties-to-even.
_HALF_MIN = float(np.finfo(np.float32).smallest_subnormal) / 2.
_MAX = float(np.finfo(np.float32).max)


def count(card: Card, n: int) -> None:
    if len(card.rows) != n:
        source = card.rows[n] if len(card.rows) > n else card
        raise source.error(f"{card.keyword} expected {n} rows, got {len(card.rows)}")


def width(row: Row, maximum: int) -> None:
    if len(row.fields) > maximum:
        raise row.error(f"unsupported field {maximum + 1}, expected at most {maximum} fields")


def integer(row: Row, i: int, default: int | None = None) -> int:
    token = row.fields[i] if i < len(row.fields) else ""
    if not token and default is not None:
        return default
    if not re.fullmatch(r"[+-]?[0-9]+", token) or len(token) > 20:
        raise row.error(f"field {i + 1} expected integer, got {token!r}")
    return int(token)


def positive_id(row: Row, i: int) -> int:
    value = integer(row, i)
    if not 0 < value <= 2147483647:
        raise row.error(f"field {i + 1} expected positive int32 ID, got {value}")
    return value


def number(row: Row, i: int, default: float | None = None) -> float:
    token = row.fields[i] if i < len(row.fields) else ""
    if not token and default is not None:
        return default
    if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[EeDd][+-]?[0-9]+)?", token):
        raise row.error(f"field {i + 1} expected number, got {token!r}")
    token = token.lower().replace("d", "e")
    value = float(token)
    if not math.isfinite(value) or (value == 0. and any(c in "123456789" for c in token.split("e")[0])):
        raise row.error(f"field {i + 1} outside float64 range, got {token!r}")
    if value != 0. and not _HALF_MIN < abs(value) <= _MAX:
        raise row.error(f"field {i + 1} outside nonzero float32 range, got {token!r}")
    return value


def zeros(row: Row, start: int, maximum: int) -> None:
    """Permit only blank or zero padding in unsupported inactive fields."""
    width(row, maximum)
    for i in range(start, len(row.fields)):
        if number(row, i, 0.) != 0.:
            raise row.error(f"unsupported nonzero field {i + 1}: {row.fields[i]}")
