# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Source-preserving LS-DYNA comma-format records.

OpenCourant references for the supported subset:
hm_cfg_files/config/CFG/Keyword971/INCLUDE/include.cfg
hm_cfg_files/config/CFG/Keyword971/PARAMETER/parameter.cfg
reader/source/dyna2rad/dyna2rad/_private/convertparameters.cxx
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
import re

from .fields import integer, number


@dataclass(frozen=True)
class _Location:
    path: Path
    line: int

    def error(self, message: str) -> ValueError:
        return ValueError(f"{self.path}:{self.line}: {message}")


@dataclass(frozen=True)
class Row(_Location):
    fields: tuple[str, ...]


@dataclass(frozen=True)
class Card(_Location):
    keyword: str
    rows: tuple[Row, ...]


def _has_title(keyword: str) -> bool:
    return keyword in ("*TITLE", "*PART") or keyword.endswith("_TITLE")


def _numeric_fields(source: str, keyword: str, long: bool, where: _Location) -> tuple[str, ...]:
    # LS-DYNA R17 Vol. I, 2-29 through 2-32. Check original comma fields
    # before parameter substitution so parsing cannot silently widen a token.
    columns = 160 if long else 80
    if len(source) > columns:
        raise where.error(f"{keyword} data exceeds {columns} columns")
    cells = source.split(",")
    for index, cell in enumerate(cells, 1):
        if long:
            limit = 20
        elif keyword == "*NODE":
            limit = 16 if 2 <= index <= 4 else 8
        elif keyword in ("*ELEMENT_SOLID", "*ELEMENT_SHELL", "*ELEMENT_BEAM"):
            limit = 8
        else:
            limit = 10
        if len(cell) > limit:
            raise where.error(f"{keyword} field {index} exceeds width {limit}")
    return tuple(cell.strip() for cell in cells)


def _records(path: Path, *, inherited_long: bool | None = None) -> Iterator[tuple[Card, bool]]:
    fragment = inherited_long is not None
    long = bool(inherited_long)
    keyword = ""
    start = 0
    rows: list[Row] = []
    ended = False
    number = 0
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            where = _Location(path, number)
            try:
                source = raw.decode("utf-8-sig" if number == 1 else "utf-8").rstrip("\r\n")
                text = source.strip()
            except UnicodeDecodeError as exc:
                raise where.error("expected UTF-8 input") from exc
            if not text or text.startswith("$"):
                continue
            if ended:
                raise where.error("unexpected content after *END")
            if not fragment and not start:
                if text.upper() not in ("*KEYWORD", "*KEYWORD LONG=Y"):
                    raise where.error("expected *KEYWORD or *KEYWORD LONG=Y")
                long = text.upper() == "*KEYWORD LONG=Y"
                start = number
                continue
            if text.startswith("*"):
                if keyword:
                    yield Card(path, start, keyword, tuple(rows)), long
                keyword = text.upper()
                start = number
                rows = []
                if keyword == "*END" and not fragment:
                    ended = True
                    keyword = ""
                elif keyword in ("*KEYWORD", "*END") or not re.fullmatch(r"\*[A-Za-z0-9_]+", text):
                    raise where.error(f"unsupported keyword or options {text}")
                continue
            if not keyword:
                raise where.error("data outside a keyword")
            # Titles can contain punctuation and are never parameter expressions.
            if not rows and _has_title(keyword):
                fields = (text,)
            elif keyword == "*INCLUDE":
                fields = tuple(item.strip() for item in text.split(","))
            else:
                fields = _numeric_fields(source, keyword, long, where)
            rows.append(Row(path, number, fields))
    if fragment:
        if not keyword:
            raise _Location(path, 1).error("empty *INCLUDE")
        yield Card(path, start, keyword, tuple(rows)), long
    elif not ended:
        raise _Location(path, number + 1).error("missing *END" if start else "missing *KEYWORD")


def _include(card: Card, root: Path, visited: set[Path]) -> Path:
    if not card.rows:
        raise card.error("*INCLUDE requires one filename")
    if len(card.rows) > 1:
        raise card.rows[1].error("*INCLUDE requires one filename")
    row = card.rows[0]
    if len(row.fields) != 1:
        raise row.error("*INCLUDE requires one filename")
    name = row.fields[0]
    relative = PureWindowsPath(name)
    if (
        not re.fullmatch(r"[A-Za-z0-9_./-]{1,100}", name)
        or relative.anchor or ".." in relative.parts or relative.is_reserved()
    ):
        raise row.error(f"unsupported *INCLUDE filename {name!r}")
    try:
        path = (root / name).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise row.error(f"cannot resolve *INCLUDE {name!r}") from exc
    if not path.is_relative_to(root) or not path.is_file():
        raise row.error(f"*INCLUDE must be a file under {root}")
    if path in visited:
        raise row.error(f"repeated or cyclic *INCLUDE {name!r}")
    visited.add(path)
    return path


def _expand(path: Path) -> Iterator[Card]:
    visited = {path}
    for card, long in _records(path):
        if card.keyword != "*INCLUDE":
            yield card
            continue
        child = _include(card, path.parent, visited)
        try:
            for item, _ in _records(child, inherited_long=long):
                if item.keyword == "*INCLUDE":
                    raise item.error("nested *INCLUDE unsupported")
                yield item
        except OSError as exc:
            raise card.rows[0].error(f"cannot read *INCLUDE {child}") from exc


def _define(row: Row, parameters: dict[str, str]) -> None:
    if len(row.fields) != 2 or not row.fields[0].startswith(("I", "R")):
        raise row.error("expected one *PARAMETER pair Iname,integer or Rname,real")
    key = row.fields[0]
    # LS-DYNA R17 Keyword User's Manual, Vol. I, §§36-2, 36-4 Remark 4
    # and Appendix U. Restrict names to avoid collisions with built-ins.
    if not re.fullmatch(r"[Pp][0-9]{1,7}", key[1:]):
        raise row.error(f"reserved or unsupported *PARAMETER name {key[1:]!r}, require P and 1–7 digits")
    name = key[1:].upper()
    if name in parameters:
        raise row.error(f"duplicate *PARAMETER {name}")
    # Keep real parameters distinct from integer IDs even for integral literals.
    parameters[name] = str(integer(row, 1)) if key[0] == "I" else repr(number(row, 1))


def _substitute(row: Row, parameters: dict[str, str]) -> Row:
    fields = None
    for index, value in enumerate(row.fields):
        if "&" in value:
            if not value.isascii() or not value.startswith("&") or value[1:].upper() not in parameters:
                raise row.error(f"undefined or unsupported parameter reference {value!r}")
            if fields is None:
                fields = list(row.fields)
            fields[index] = parameters[value[1:].upper()]
    if fields is None:
        return row
    return Row(row.path, row.line, tuple(fields))


def read_cards(path: str | Path) -> Iterator[Card]:
    """Resolve prior global numeric parameters in file order across one include level."""
    parameters: dict[str, str] = {}
    for card in _expand(Path(path).resolve()):
        if card.keyword == "*PARAMETER":
            if not card.rows:
                raise card.error("empty *PARAMETER")
            for row in card.rows:
                _define(row, parameters)
            continue
        title = _has_title(card.keyword)
        rows = tuple(
            row if title and index == 0 else _substitute(row, parameters)
            for index, row in enumerate(card.rows)
        )
        yield Card(card.path, card.line, card.keyword, rows)
