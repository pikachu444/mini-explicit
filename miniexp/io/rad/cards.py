# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - hm_cfg_files/config/CFG/radioss110/MAT/matl2_plas_johns.cfg
#   - hm_cfg_files/config/CFG/radioss2025/PROP/prop_p14_solid.cfg
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Shared positional and whitespace-delimited Radioss card parsing."""

from __future__ import annotations

from itertools import accumulate
import math
import re
from typing import Container, List, Literal, Mapping, Optional, Sequence, Tuple, cast

from miniexp.model import _check_int32_id


class _CardRows(list[str]):
    """Keep physical row numbers alongside the positional card strings."""

    def __init__(self, rows: list[tuple[int, str]]) -> None:
        super().__init__(raw for _, raw in rows)
        self.numbers = [number for number, _ in rows]


def _row_ctx(lines: list[str], index: int, ctx: str) -> str:
    """Keep the header location and name even when comments separate rows."""
    if isinstance(lines, _CardRows) and 0 <= index < len(lines):
        return f"{ctx} (data line {lines.numbers[index]})"
    return ctx


def _reject_extra_rows(lines: list[str], maximum: int, ctx: str) -> None:
    for i in range(maximum, len(lines)):
        if lines[i].strip():
            raise ValueError(f"Unexpected extra card in {_row_ctx(lines, i, ctx)}")


def _parse_float(token: str, default: float = 0.0, *, ctx: str = "", allow_underflow: bool = False) -> float:
    t = token.strip()
    if not t:
        return default
    if not t.isascii():
        raise ValueError(f"Invalid float token {token!r}{f' in {ctx}' if ctx else ''}")
    try:
        val = float(t.replace("D", "E").replace("d", "e"))
    except ValueError as exc:
        raise ValueError(f"Invalid float token {token!r}{f' in {ctx}' if ctx else ''}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float value {token!r}{f' in {ctx}' if ctx else ''}")
    if (not allow_underflow and val == 0.0
            and re.search(r"[1-9]", re.split(r"[eEdD]", t, maxsplit=1)[0])):
        raise ValueError(f"Float literal underflowed to zero: {token!r}{f' in {ctx}' if ctx else ''}")
    return val


def _parse_int(token: str, default: int = 0, *, ctx: str = "") -> int:
    t = token.strip()
    if not t:
        return default
    if not re.fullmatch(r"[+-]?[0-9]+", t):
        raise ValueError(f"Expected integer token, got {token!r}{f' in {ctx}' if ctx else ''}")
    try:
        return int(t)
    except ValueError as exc:
        raise ValueError(f"Invalid integer token {token!r}{f' in {ctx}' if ctx else ''}") from exc


def _parse_id(token: str, label: str, ctx: str) -> int:
    val = _check_int32_id(_parse_int(token, ctx=ctx), label, ctx)
    if val <= 0:
        raise ValueError(f"Expected positive {label} in {ctx}")
    return val


def _valid_number(token: str, kind: str) -> bool:
    if not token.strip() or kind == "blank":
        return False
    try:
        if kind == "i":
            _parse_int(token)
        else:
            _parse_float(token, allow_underflow=True)
    except ValueError:
        return False
    return True


def _fixed_fields(
    raw: str, specs: Sequence[Tuple[str, int]], *, ctx: str = "",
) -> Tuple[Optional[List[str]], Optional[str]]:
    """Return positional slices and any token requiring a whole-row comparison."""
    ends = list(accumulate(width for _, width in specs))
    starts = [end - width for (_, width), end in zip(specs, ends)]
    fields = [raw[start:end] for start, end in zip(starts, ends)]
    s = raw.rstrip()
    total_width = ends[-1] if ends else 0
    matches = list(re.finditer(r"\S+", s))
    packed = False
    crowded = next((i for i, field in enumerate(fields) if len(field.split()) > 1), None)
    free = crowded is not None
    # A crowded suffix cannot turn a positional row with omitted internal columns
    # into a free row. Leading indentation on a pure free-format row is allowed.
    if (crowded is not None and any(field.strip() for field in fields[:crowded])
            and any(not field.strip() for field in fields[:crowded])):
        raise ValueError(f"Malformed or mixed-width fixed-format row in {ctx}: {s!r}")
    all_int_shifted = (not free and len(s) > total_width and len(matches) == len(specs)
                       and sum(1 for m in matches if m.start() >= total_width) == 1
                       and all(kind == "i" for kind, _ in specs)
                       # Shifted tokens drift past their own ends. A full
                       # extra column is trailing data, even for a packed row.
                       and all(end < m.end() < end + width
                               for m, end, (_, width) in zip(matches, ends, specs)))
    ambiguous = None
    for match in matches:
        token = match.group()
        for k, end in enumerate(ends):
            if not match.start() < end < match.end():
                continue
            left = specs[k][0]
            if k + 1 == len(specs):
                # A trailing digit on a complete field is extra data. An
                # unfinished exponent or decimal can continue in free format.
                complete = _valid_number(fields[k], left)
                if complete and "0" <= s[end] <= "9":
                    raise ValueError(f"Unexpected trailing fields in {ctx}: {s!r}")
                if (left == "f" and _valid_number(token, "f")
                        and not s[match.end():].strip()
                        and not (any(f.strip() for f in fields[:k]) and any(not f.strip() for f in fields[:k]))
                        and (not complete or s[end] in "eEdD.")):
                    free = True
                continue
            right = specs[k + 1][0]
            # Multiple tokens in the first populated slot establish free format.
            # A decimal crossing into a following spacer (TYPE7 VisS) cannot
            # be two packed fields. The same holds for an indented decimal
            # starting in a spacer when all preceding columns are blank.
            if crowded == k and ((k == 0 and right == "blank")
                                 or (left == "blank" and not s[:starts[k]].strip())):
                continue
            if match.end() < ends[k + 1]:
                # Inspect only the part of this token in the next slot.
                # A later whitespace value there cannot erase a packed flag.
                part = s[end:match.end()]
                # Only a lone left-aligned scientific literal whose exponent
                # digits straddle the boundary, or trailing fractional zeros
                # of a left-aligned decimal, may fall back to free format.
                left_sci = (match.start() == 0 and len(matches) == 1 and left == right == "f"
                            and re.search(r"[eEdD][+-]?[0-9]$", fields[k]) and re.fullmatch(r"[0-9]+", part)
                            and _valid_number(token, "f"))
                left_zeros = (match.start() == 0 and left == right == "f"
                              and "." in fields[k] and part.strip("0") == ""
                              and len(fields[k + 1].split()) > 1)
                # A free row can start with a full int64 ID wider than I10.
                # Require all the other tokens separately, including the real
                # that would otherwise be consumed by the boundary split.
                wide_id = (k == 0 and left == "i" and right == "f" and free
                           and len(matches) == len(specs) and _valid_number(token, "i"))
                if left_sci or left_zeros or wide_id or (all_int_shifted and not packed):
                    free = True
                elif right == "blank" or left == "blank":
                    packed = True
                elif _valid_number(fields[k], left) and _valid_number(part, right):
                    packed = True
                    if _valid_number(token, left):
                        ambiguous = token
                else:
                    free = True
                continue

            if right == "blank" or left == "blank":
                # Never absorb a populated reserved column into its neighbor.
                packed = True
                continue
            pair_ok = _valid_number(fields[k], left) and _valid_number(fields[k + 1], right)
            if right == "i":
                if pair_ok:
                    packed = True
                else:
                    free = True
                continue
            single_ok = _valid_number(token, left)
            if not pair_ok:
                if not single_ok:
                    raise ValueError(f"Invalid packed numeric field in {ctx}: {token!r}")
                free = True
                continue

            packed = True
            if single_ok:
                ambiguous = token

    if packed and free:
        raise ValueError(f"Malformed or mixed-width fixed-format row in {ctx}: {s!r}")
    if free:
        return None, None
    if s[total_width:].strip():
        raise ValueError(f"Unexpected trailing fields in {ctx}: {s!r}")
    return fields, ambiguous


def _parse_mixed_row(
    line: str, specs: Sequence[Tuple[str, int]], *, ctx: str = "", required: int = 0,
    defaults: Optional[Mapping[int, float | int]] = None,
    layout: Literal["auto", "fixed", "free"] = "auto",
    omit_empty: bool = False,
    labels: Sequence[str] = (),
) -> List[float | int]:
    """Compare complete interpretations with identical defaults and required fields.

    For variable-length object lists, omit empty slots while retaining explicit
    zeros so ID validation can distinguish a malformed reference from padding.
    A label column returns its zero-based index in the supplied vocabulary.
    """
    if any(kind not in ("i", "f", "blank", "label") or width <= 0 for kind, width in specs):
        raise ValueError(f"Invalid field specification in {ctx}: {specs!r}")
    raw = line.rstrip("\r\n")
    s = raw.rstrip()
    kinds = [kind for kind, _ in specs if kind != "blank"]
    fallback = defaults or {}

    def value(i: int, kind: str, token: str) -> float | int:
        if kind == "label":
            if token.strip() not in labels:
                raise ValueError(f"Unsupported label {token.strip()!r} in {ctx}, expected one of {labels}")
            return labels.index(token.strip())
        if kind == "f":
            return _parse_float(token, float(fallback.get(i, 0.0)), ctx=ctx)
        return _parse_int(token, int(fallback.get(i, 0)), ctx=ctx)

    def parse(fields: Optional[List[str]]) -> List[float | int]:
        if fields is None:
            tokens = s.split()
            if len(tokens) > len(kinds):
                raise ValueError(f"Unexpected trailing fields in {ctx}: {line!r}")
            tokens.extend([""] * (len(kinds) - len(tokens)))
        else:
            tokens = []
            for (kind, _), field in zip(specs, fields):
                if kind != "blank":
                    tokens.append(field)
                elif field.strip():
                    raise ValueError(f"Expected blank column in {ctx}: {line!r}")
        if any(not token.strip() for token in tokens[:required]):
            raise ValueError(f"Incomplete numeric row in {ctx}: {line!r}")
        return [
            value(i, kind, token)
            for i, (kind, token) in enumerate(zip(kinds, tokens))
            if not omit_empty or token.strip()
        ]

    # Some cards have different field counts in the two layouts. Their
    # caller compares complete results after normalizing those fields.
    if layout == "free":
        return parse(None)
    if layout == "fixed":
        fields = []
        start = 0
        for _, width in specs:
            fields.append(raw[start:start + width])
            start += width
        if raw[start:].strip():
            raise ValueError(f"Unexpected trailing fields in {ctx}: {line!r}")
        return parse(fields)

    fields, ambiguous = _fixed_fields(raw, specs, ctx=ctx)
    if ambiguous is None:
        return parse(fields)
    message = f"Ambiguous packed numeric field in {ctx}: {ambiguous!r}"
    try:
        fixed = parse(fields)
        free = parse(None)
    except ValueError as exc:
        raise ValueError(message) from exc
    if fixed != free:
        raise ValueError(message)
    return fixed


def _parse_row_floats(
    line: str, count: int, width: int = 20, *, ctx: str = "",
    defaults: Optional[Mapping[int, float | int]] = None, fixed_width: bool = False,
) -> List[float]:
    """Use explicit positional parsing only when the caller knows the format."""
    if fixed_width:
        if width <= 0 or count < 0:
            raise ValueError(f"Invalid fixed row dimensions in {ctx}")
        if line[count * width:].strip():
            raise ValueError(f"Unexpected trailing fields in {ctx}: {line!r}")
        fallback = defaults or {}
        return [
            _parse_float(line[i * width:(i + 1) * width], float(fallback.get(i, 0.0)), ctx=ctx)
            for i in range(count)
        ]
    return cast(List[float], _parse_mixed_row(line, [("f", width)] * count, ctx=ctx, defaults=defaults))


def _parse_row_ints(line: str, count: int, width: int = 10, *, ctx: str = "") -> List[int]:
    return cast(List[int], _parse_mixed_row(line, [("i", width)] * count, ctx=ctx))


def _parse_bcs_row(line: str, *, ctx: str) -> tuple[str, str, int, int]:
    """Read independent XYZ switches, or two codes in a whitespace row.

    OpenCourant hm_cfg_files/config/CFG/radioss51/LOADS/bcs.cfg:98 uses
    six %1d fields. A populated positional group anchors this layout even
    when blank switches would also yield four whitespace-separated tokens.
    """
    switches = [("i", 1)] * 3
    tail = [("i", 10)] * 2
    try:
        values = _parse_mixed_row(
            line, [("blank", 3), *switches, ("blank", 1), *switches, *tail],
            layout="fixed", ctx=ctx,
        )
    except ValueError:
        values = None
    if values is not None and values[-1]:
        tr = "".join(map(str, values[:3]))
        rot = "".join(map(str, values[3:6]))
        return tr, rot, int(values[6]), int(values[7])
    tr, rot, skew, gid = _parse_mixed_row(line, [("i", 10)] * 4, layout="free", ctx=ctx, required=4)
    return str(tr).zfill(3), str(rot).zfill(3), int(skew), int(gid)


def _parse_ibc_row(
    line: str, tail: Sequence[Tuple[str, int]], *, ctx: str = "",
) -> List[float | int]:
    """Read a free IBC integer or three positional switches in columns 8–10.

    OpenCourant hm_cfg_files/config/CFG/radioss2023/INTER/inter_type24.cfg:617
    and radioss2026/INTER/inter_type25.cfg:646 use %7s%1d%1d%1d. A blank
    between switches must never move the Z switch into the next field.
    """
    # Even a completely blank first field can be free-format indentation.
    # Parse the original row twice so a switch cannot slide into damping.
    try:
        free = _parse_mixed_row(line, [("i", 10), *tail], ctx=ctx, layout="free")
    except ValueError:
        free = None
    try:
        x, y, z, *rest = _parse_mixed_row(
            line, [("blank", 7), ("i", 1), ("i", 1), ("i", 1), *tail], ctx=ctx, layout="fixed",
        )
        if any(flag not in (0, 1) for flag in (x, y, z)):
            raise ValueError(f"Invalid IBC switches in {ctx}: {line!r}")
        fixed = [4 * x + 2 * y + z, *rest]
    except ValueError:
        if free is None:
            raise
        return free
    if free is not None and fixed != free:
        raise ValueError(f"Ambiguous fixed/free IBC row in {ctx}: {line!r} gives {fixed} or {free}")
    return fixed


def _parse_node_line(line: str, *, ctx: str = "") -> Tuple[int, float, float, float]:
    nid, x, y, z = _parse_mixed_row(line, [("i", 10)] + [("f", 20)] * 3, ctx=ctx, required=4)
    # External node IDs remain int64 until translated to local array indices.
    if not 1 <= nid <= 2**63 - 1:
        raise ValueError(f"Expected a positive int64 node ID in {ctx}, got {nid}")
    return int(nid), x, y, z


def _parse_id_list_lines(
    lines: List[str], *, ctx: str = "", known: Optional[Container[int]] = None,
) -> List[int]:
    """Resolve full-width ID runs against the mesh when available."""
    ids: List[int] = []
    for line in lines:
        s = line.rstrip()
        for match in re.finditer(r"\S+", s):
            token = match.group()
            if len(token) <= 10 or match.end() % 10:
                ids.append(_parse_int(token, ctx=ctx))
                continue
            # Only the first ID may be short. Slice the run itself so a
            # neighboring whitespace ID cannot change its interpretation.
            first = match.start()
            packed = [_parse_int(s[max(first, end - 10):end], ctx=ctx)
                      for end in range((first // 10 + 1) * 10, match.end() + 1, 10)]
            if known is not None and re.fullmatch(r"\+?\d+", token) and int(token) in known:
                if all(n > 0 and n in known for n in packed):
                    raise ValueError(f"Ambiguous packed IDs in {ctx}: {token!r}")
                ids.append(int(token))
            else:
                ids.extend(packed)
    return ids


def _split_blocks(text: str, *, source: str = "") -> List[Tuple[str, int, List[Tuple[int, str]]]]:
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
        elif stripped:
            location = f"{source}:{lineno}" if source else f"Line {lineno}"
            raise ValueError(f"{location}: Unexpected orphan data before first keyword: {raw!r}")

    if cur_header is not None:
        while cur_lines and not cur_lines[-1][1].strip():
            cur_lines.pop()
        blocks.append((cur_header, cur_hdr_line, cur_lines))
    return blocks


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
