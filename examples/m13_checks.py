# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Physical response checks shared by M13 execution and offline verification."""

import math


def check_response(case: str, precision: str, q: dict[str, float]) -> None:
    """Reconstruct both diagnostics from the emitted binary64 energy channels."""
    if not 0 < q["dt_s"] <= 1.e-6 or q["ke0_j"] <= 0 or q["mass_kg"] <= 0:
        raise ValueError("invalid dt_s, ke0_j or mass_kg")
    if case == "basic":
        # Earlier reports only stored the Z component, the sole constrained axis.
        q.setdefault("base_constraint_error_m", q["base_dz_m"])
        if q["external_work_j"] != 0 or q["contact_work_j"] != 0:
            raise ValueError("unexpected work in basic model")
    # EnergyHistory.append has no wall, friction or tie terms in these decks.
    balanced = q["ke_j"] + q["ie_j"] + q["hg_j"] - q["external_work_j"] - q["contact_work_j"]
    if q["balance_error_j"] != balanced - q["ke0_j"] or q["balance_ratio"] != balanced / q["ke0_j"]:
        raise ValueError("inconsistent balance_error_j or balance_ratio")
    errors = _physical_failures(case, precision, q)
    if errors:
        raise ValueError(f"invalid physical response {errors}")


def _physical_failures(case: str, precision: str, q: dict[str, float]) -> list[str]:
    single = precision == "float32"
    failures = [k for k, v in q.items() if not math.isfinite(v)]
    for key in ("ke_j", "ie_j"):
        if q[key] <= 0:
            failures.append(key)
    expected = -50e-6 if case == "basic" else -10e-6
    if abs(q["dz_m"] - expected) > (2e-4 if single else 1e-9) * abs(expected):
        failures.append("dz_m")
    if q["base_dz_m"] != 0:
        failures.append("base_dz_m")
    if q["base_constraint_error_m"] != 0:
        failures.append("base_constraint_error_m")
    if case == "basic":
        # The base is stationary. It carries half a layer of lumped mass.
        for key, value in (("mass_kg", 0.4992), ("ke0_j", 620.88)):
            if abs(q[key] - value) > (2e-5 if single else 1e-10) * abs(value):
                failures.append(key)
        if abs(q["balance_ratio"] - 1) > 0.01:
            failures.append("balance_ratio")
    else:
        if q["external_work_j"] <= 0 or q["pz_kg_m_s"] >= 0:
            failures.append("contact transfer")
        # KE lags the work clock by dt/2. Drive work uses dx = dt*v_new.
        if abs(q["balance_error_j"]) > 0.05 * abs(q["external_work_j"]):
            failures.append("balance_error_j")
    return failures
