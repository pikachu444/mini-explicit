# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - starter/source/general_controls/computation/unit_code.F
#   - starter/source/general_controls/computation/hm_read_unit.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Commercial OpenRadioss / LS-DYNA compatible unit system conversion table.

Consistent unit systems (`in_units == work_units`, e.g., `(kg, m, s)`,
`(Mg, mm, s)`, `(t, mm, s)`, `(g, mm, ms)`, `(kg, mm, ms)`) run with exact
identity scaling (no floating-point conversion noise).

When `in_units != work_units`, Radioss Starter cards are converted from
`in_units` to `work_units` using:
  f_m = mass_in_kg(in_m) / mass_in_kg(work_m)
  f_l = len_in_m(in_l) / len_in_m(work_l)
  f_t = time_in_s(in_t) / time_in_s(work_t)
Engine cards (`/RUN`, `/ANIM/DT`, `/TFILE`, `/DT`) remain in `work_units`,
matching OpenRadioss behavior.

Case-sensitive SI prefixes follow `unit_code.F:98-157`. Ambiguous tokens
such as `"ton"` (short vs long vs metric) or wrong-case `"KG"` are rejected
explicitly with `ValueError`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

# Exact OpenCourant unit_code.F:98-147 prefix multipliers (case-sensitive).
_SI_PREFIXES: Dict[str, float] = {
    "y": 1e-24,
    "z": 1e-21,
    "a": 1e-18,
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "mu": 1e-6,
    "m": 1e-3,
    "c": 1e-2,
    "d": 1e-1,
    "": 1.0,
    "da": 10.0,
    "h": 100.0,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
    "P": 1e15,
    "E": 1e18,
    "Z": 1e21,
    "Y": 1e24,
}

# Explicit unambiguous non-SI aliases commonly used in commercial CAE decks.
_MASS_ALIASES_KG: Dict[str, float] = {
    "t": 1000.0,
    "tonne": 1000.0,
}

_LENGTH_ALIASES_M: Dict[str, float] = {
    "in": 0.0254,
    "ft": 0.3048,
}


def parse_unit_factor(token: str, kind: str, *, ctx: str = "") -> float:
    """Parse a Radioss unit token into SI base units (kg, m, s).

    Accepts exact SI prefixes (`unit_code.F`), unambiguous aliases (`t`, `tonne`,
    `in`, `ft`), or positive finite numeric scale factors (already relative to
    SI `kg`/`m`/`s`, matching `unit_code.F:53-55`).
    """
    t = token.strip()
    if not t:
        raise ValueError(f"Empty {kind} unit token{f' in {ctx}' if ctx else ''}")

    # Numeric multiplier (Fortran D/d exponent accepted)
    try:
        num = float(t.replace("D", "E").replace("d", "e"))
    except ValueError:
        num = None
    if num is not None:
        if not math.isfinite(num) or num <= 0.0:
            raise ValueError(
                f"Unit scale factor must be finite and positive for {kind}, got {token!r}"
                f"{f' in {ctx}' if ctx else ''}"
            )
        return num

    if kind == "mass":
        if t in _MASS_ALIASES_KG:
            return _MASS_ALIASES_KG[t]
        if t.endswith("g") and len(t) <= 3:
            prefix = t[:-1]
            if prefix in _SI_PREFIXES:
                return _SI_PREFIXES[prefix] * 1e-3  # g -> kg
    elif kind == "length":
        if t in _LENGTH_ALIASES_M:
            return _LENGTH_ALIASES_M[t]
        if t.endswith("m") and len(t) <= 3:
            prefix = t[:-1]
            if prefix in _SI_PREFIXES:
                return _SI_PREFIXES[prefix]
    elif kind == "time":
        if t.endswith("s") and len(t) <= 3:
            prefix = t[:-1]
            if prefix in _SI_PREFIXES:
                return _SI_PREFIXES[prefix]
    else:
        raise ValueError(f"Unknown unit dimension kind {kind!r}")

    raise ValueError(
        f"Unsupported or ambiguous {kind} unit token {token!r}"
        f"{f' in {ctx}' if ctx else ''} (e.g. use 't'/'tonne'/'Mg' instead of 'ton')"
    )


@dataclass(frozen=True)
class UnitScale:
    """Multiplicative conversion factors from `in_units` to `work_units`."""

    in_units: Tuple[str, str, str]
    work_units: Tuple[str, str, str]
    mass: float = 1.0
    length: float = 1.0
    time: float = 1.0

    @property
    def is_identity(self) -> bool:
        return self.mass == 1.0 and self.length == 1.0 and self.time == 1.0

    @property
    def velocity(self) -> float:
        return self.length / self.time

    @property
    def area(self) -> float:
        return self.length ** 2

    @property
    def second_moment(self) -> float:
        return self.length ** 4

    @property
    def inertia(self) -> float:
        return self.mass * self.area

    @property
    def stiffness(self) -> float:
        return self.force / self.length

    @property
    def damping(self) -> float:
        return self.stiffness * self.time

    @property
    def rot_stiffness(self) -> float:
        return self.force * self.length

    @property
    def rot_damping(self) -> float:
        return self.rot_stiffness * self.time

    @property
    def density(self) -> float:
        return self.mass / (self.length ** 3)

    @property
    def force(self) -> float:
        return self.mass * self.length / (self.time ** 2)

    @property
    def stress(self) -> float:
        # Pa = M / (L * T^2)
        return self.mass / (self.length * (self.time ** 2))

    @property
    def energy(self) -> float:
        return self.mass * (self.length ** 2) / (self.time ** 2)

    @property
    def strain_rate(self) -> float:
        # [T^-1]
        return 1.0 / self.time


def resolve_unit_scale(
    in_units: Tuple[str, str, str],
    work_units: Tuple[str, str, str],
    *,
    ctx: str = "",
) -> UnitScale:
    """Validate both unit triples and return conversion factors `in_units -> work_units`."""
    m_in = parse_unit_factor(in_units[0], "mass", ctx=f"{ctx} (input mass)")
    l_in = parse_unit_factor(in_units[1], "length", ctx=f"{ctx} (input length)")
    t_in = parse_unit_factor(in_units[2], "time", ctx=f"{ctx} (input time)")

    m_wk = parse_unit_factor(work_units[0], "mass", ctx=f"{ctx} (work mass)")
    l_wk = parse_unit_factor(work_units[1], "length", ctx=f"{ctx} (work length)")
    t_wk = parse_unit_factor(work_units[2], "time", ctx=f"{ctx} (work time)")

    f_m = 1.0 if m_in == m_wk else m_in / m_wk
    f_l = 1.0 if l_in == l_wk else l_in / l_wk
    f_t = 1.0 if t_in == t_wk else t_in / t_wk
    return UnitScale(
        in_units=in_units,
        work_units=work_units,
        mass=f_m,
        length=f_l,
        time=f_t,
    )
