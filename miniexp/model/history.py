# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/output/sortie_main.F
#   - engine/source/output/th/hist2.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Pure-Python energy balance history records and CSV exporter (Warp-free)."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Callable, List, Optional

# Effective KE, two angular momenta, accumulated work and two peak residuals.
TIED_HISTORY_SLOTS = 10
PENALTY_TIED_HISTORY_SLOTS = 2

_DEFAULT_OUTPUT_SINK_FACTORY: Optional[Callable[[str], Any]] = None


def register_output_sink_factory(factory: Callable[[str], Any]) -> None:
    """Register the default OutputSink factory used when `output.output_dir` is set."""
    global _DEFAULT_OUTPUT_SINK_FACTORY
    _DEFAULT_OUTPUT_SINK_FACTORY = factory


def get_default_output_sink_factory() -> Optional[Callable[[str], Any]]:
    """Return the currently registered default OutputSink factory, if any."""
    return _DEFAULT_OUTPUT_SINK_FACTORY


@dataclass(frozen=True)
class NodeHistorySample:
    """A global translational sample in working units for an external node ID.

    Displacement is relative to the reference at time zero. Velocity is at
    time - dt/2. Reaction acts on the model at time - dt in the last accepted
    kick. Impulse sums reaction * kick_dt and work sums reaction * drift by
    component. The initial reaction, impulse and work are zero. Unrequested
    axes of these three vectors are zero placeholders. Displacement and
    velocity include all axes.
    """

    cycle: int
    time: float
    dt: float
    kick_dt: float
    node_id: int
    displacement: tuple[float, float, float]
    velocity: tuple[float, float, float]
    reaction: tuple[float, float, float]
    impulse: tuple[float, float, float]
    work: tuple[float, float, float]


@dataclass
class EnergyRecord:
    """Single time-history energy balance sample.

    `total_energy` and `energy_ratio` include KE + IE + HG - W_ext plus
    penalty tie spring energy and cumulative dashpot dissipation, when present.
    `energy_balance_ratio` accounts separately for signed normal and frictional
    work of rigid walls and unilateral contact interfaces.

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
    effective_kinetic_energy: float | None = None
    effective_balance_error: float = 0.0
    angular_momentum: tuple[float, float, float] = (0., 0., 0.)
    effective_angular_momentum: tuple[float, float, float] = (0., 0., 0.)
    tied_work: float = 0.0
    tied_position_residual: float = 0.0
    tied_velocity_residual: float = 0.0
    tied_elastic: float | None = None
    tied_dissipation: float = 0.

    @property
    def lumping_energy_gap(self) -> float:
        """Effective minus physical KE, distinct from the work of the tie."""
        if self.effective_kinetic_energy is None:
            return 0.
        return self.effective_kinetic_energy - self.kinetic_energy

    @property
    def angular_momentum_gap(self) -> tuple[float, float, float]:
        """Effective minus physical angular momentum about the global origin."""
        return tuple(a - b for a, b in zip(self.effective_angular_momentum, self.angular_momentum))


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
        tied: Optional[tuple[float, ...]] = None,
        penalty_tied: Optional[tuple[float, float]] = None,
    ) -> EnergyRecord:
        """Record staggered central-difference KE(t - dt/2) with work through time t.

        W_ext uses dx = dt * v_new. This timing difference can contribute
        an O(dt) discrepancy to either single-step ratio under load.
        With zero reference energy each ratio is unity for a zero numerator
        and undefined (NaN) otherwise. Reject overflow before publishing a sample.
        """
        total = kinetic_energy + internal_energy + hourglass_energy - external_work
        if penalty_tied is not None:
            if (tied is not None or len(penalty_tied) != PENALTY_TIED_HISTORY_SLOTS
                    or not all(math.isfinite(x) and x >= 0. for x in penalty_tied)):
                raise RuntimeError(f"Invalid penalty tie diagnostics at cycle={cycle}")
            # Recoverable energy plus irreversible heat through t. This pair
            # is internal to the system and never enters contact work again.
            total += sum(penalty_tied)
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
        if penalty_tied is not None:
            rec.tied_elastic, rec.tied_dissipation = penalty_tied
        if tied is not None:
            if len(tied) != TIED_HISTORY_SLOTS or not all(map(math.isfinite, tied)):
                raise RuntimeError(f"Invalid tied diagnostics at cycle={cycle}")
            rec.effective_kinetic_energy = tied[0]
            rec.angular_momentum = tied[1:4]
            rec.effective_angular_momentum = tied[4:7]
            rec.tied_work, rec.tied_position_residual, rec.tied_velocity_residual = tied[7:]
            # The initial velocity may be affine on the main face, hence even
            # the initial effective KE can differ from its physical counterpart.
            first = self.records[0] if self.records else rec
            rec.effective_balance_error = (
                (balanced - ref) + (rec.lumping_energy_gap - first.lumping_energy_gap) - rec.tied_work
            )
            if not all(map(math.isfinite, (rec.effective_balance_error, *rec.angular_momentum_gap))):
                raise RuntimeError(f"Nonfinite effective balance at cycle={cycle}")
        self.records.append(rec)
        return rec

    def write_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            tied = bool(self.records and self.records[0].effective_kinetic_energy is not None)
            penalty = bool(self.records and self.records[0].tied_elastic is not None)
            extra = [
                "effective_kinetic_energy", "lumping_energy_gap", "effective_balance_error",
                "tied_work", "tied_position_residual", "tied_velocity_residual",
                *(f"{key}_{axis}" for key in ("angular_momentum", "effective_angular_momentum",
                                              "angular_momentum_gap") for axis in "xyz"),
            ] if tied else []
            if penalty:
                extra = ["tied_elastic", "tied_dissipation"]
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
                    *extra,
                ]
            )
            for r in self.records:
                values = [
                    r.effective_kinetic_energy, r.lumping_energy_gap, r.effective_balance_error,
                    r.tied_work, r.tied_position_residual, r.tied_velocity_residual,
                    *r.angular_momentum, *r.effective_angular_momentum, *r.angular_momentum_gap,
                ] if tied else []
                if penalty:
                    values = [r.tied_elastic, r.tied_dissipation]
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
                        *(f"{value:.17e}" for value in values),
                    ]
                )
        return out
