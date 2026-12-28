# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/output/sortie_main.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure-Python energy balance history records and CSV exporter (Warp-free)."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, List, Optional

_DEFAULT_OUTPUT_SINK_FACTORY: Optional[Callable[[str], Any]] = None


def register_output_sink_factory(factory: Callable[[str], Any]) -> None:
    """Register the default OutputSink factory used when `output.output_dir` is set."""
    global _DEFAULT_OUTPUT_SINK_FACTORY
    _DEFAULT_OUTPUT_SINK_FACTORY = factory


def get_default_output_sink_factory() -> Optional[Callable[[str], Any]]:
    """Return the currently registered default OutputSink factory, if any."""
    return _DEFAULT_OUTPUT_SINK_FACTORY


@dataclass
class EnergyRecord:
    """Single time-history energy balance sample.

    `total_energy` and `energy_ratio` preserve pure mechanical conservation
    (`KE + IE + HG - W_ext`) without absorbing wall or penalty contact work.
    `energy_balance_ratio` accounts separately for signed normal and frictional
    work of both rigid walls and penalty interfaces.

    At Step 4b and final synchronization, the central-difference integrator
    samples KE(t - dt/2) using the last step size. W_ext uses dx = dt * v_new,
    so single-step energy ratios under load can differ from unity by O(dt).
    """

    cycle: int
    time: float
    dt: float
    kinetic_energy: float
    internal_energy: float
    hourglass_energy: float
    external_work: float
    total_energy: float
    energy_ratio: float
    rwall_normal_work: float = 0.0
    rwall_friction_work: float = 0.0
    energy_balance_ratio: float = 1.0
    contact_normal_work: float = 0.0
    contact_friction_work: float = 0.0


@dataclass
class EnergyHistory:
    """In-memory and CSV-exportable energy history table."""

    records: List[EnergyRecord] = field(default_factory=list)

    def append(
        self,
        cycle: int,
        time: float,
        dt: float,
        kinetic_energy: float,
        internal_energy: float = 0.0,
        hourglass_energy: float = 0.0,
        external_work: float = 0.0,
        initial_energy: Optional[float] = None,
        rwall_normal_work: float = 0.0,
        rwall_friction_work: float = 0.0,
        contact_normal_work: float = 0.0,
        contact_friction_work: float = 0.0,
    ) -> EnergyRecord:
        """Record staggered central-difference KE(t - dt/2) with work through time t.

        W_ext uses dx = dt * v_new. This timing difference can contribute
        an O(dt) discrepancy to either single-step ratio under load.
        With zero reference energy each ratio is unity for a zero numerator
        and undefined (NaN) otherwise. Reject overflow before publishing a sample.
        """
        total = kinetic_energy + internal_energy + hourglass_energy - external_work
        balanced = total - (rwall_normal_work + rwall_friction_work + contact_normal_work + contact_friction_work)
        ref = (
            initial_energy
            if initial_energy is not None
            else (self.records[0].total_energy if self.records else total)
        )
        if not math.isfinite(total):
            raise RuntimeError(f"Nonfinite diagnostic total energy at cycle={cycle}")
        if not math.isfinite(balanced):
            raise RuntimeError(f"Nonfinite diagnostic balanced energy at cycle={cycle}")
        if not math.isfinite(ref):
            raise RuntimeError(f"Nonfinite diagnostic reference energy at cycle={cycle}")
        if ref != 0.0:
            ratio = total / ref
            bal_ratio = balanced / ref
            if not math.isfinite(ratio):
                raise RuntimeError(f"Nonfinite diagnostic energy ratio at cycle={cycle}")
            if not math.isfinite(bal_ratio):
                raise RuntimeError(f"Nonfinite diagnostic energy balance ratio at cycle={cycle}")
        else:
            ratio = 1.0 if abs(total) == 0.0 else float("nan")
            bal_ratio = 1.0 if abs(balanced) == 0.0 else float("nan")
        rec = EnergyRecord(
            cycle=int(cycle),
            time=float(time),
            dt=float(dt),
            kinetic_energy=float(kinetic_energy),
            internal_energy=float(internal_energy),
            hourglass_energy=float(hourglass_energy),
            external_work=float(external_work),
            total_energy=float(total),
            energy_ratio=float(ratio),
            rwall_normal_work=float(rwall_normal_work),
            rwall_friction_work=float(rwall_friction_work),
            energy_balance_ratio=float(bal_ratio),
            contact_normal_work=float(contact_normal_work),
            contact_friction_work=float(contact_friction_work),
        )
        self.records.append(rec)
        return rec

    def write_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    "cycle",
                    "time",
                    "dt",
                    "kinetic_energy",
                    "internal_energy",
                    "hourglass_energy",
                    "external_work",
                    "rwall_normal_work",
                    "rwall_friction_work",
                    "total_energy",
                    "energy_ratio",
                    "energy_balance_ratio",
                    "contact_normal_work",
                    "contact_friction_work",
                ]
            )
            for r in self.records:
                writer.writerow(
                    [
                        r.cycle,
                        f"{r.time:.17e}",
                        f"{r.dt:.17e}",
                        f"{r.kinetic_energy:.17e}",
                        f"{r.internal_energy:.17e}",
                        f"{r.hourglass_energy:.17e}",
                        f"{r.external_work:.17e}",
                        f"{r.rwall_normal_work:.17e}",
                        f"{r.rwall_friction_work:.17e}",
                        f"{r.total_energy:.17e}",
                        f"{r.energy_ratio:.17e}",
                        f"{r.energy_balance_ratio:.17e}",
                        f"{r.contact_normal_work:.17e}",
                        f"{r.contact_friction_work:.17e}",
                    ]
                )
        return out
