# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retain every synchronized drift endpoint without exporting VTK fields."""

from collections.abc import Callable

import numpy as np
import warp as wp

from miniexp import EnergyHistory, Solver
from miniexp.solver import RunResult


class ReplaySolver(Solver):
    """Use the Step 4b energy clock, including the final force evaluation."""

    batch_size = 128

    def replay(self, observe: Callable[..., None], **fields: wp.array) -> RunResult:
        assert self.config.energy_log_every == 1 and self.output.output_dir is None
        self._observe = observe
        # Solver.run records the initial energy separately, before the first kick.
        observe(0., **{key: value.numpy().copy() for key, value in fields.items()})
        self._sources = dict(fields, ke=self.ke_buf, energy=self.energy_buf)
        self._buffers = {
            key: wp.empty((self.batch_size, len(value)), dtype=value.dtype, device=self.device)
            for key, value in self._sources.items()
        }
        self._clock: list[tuple[int, float, float]] = []
        result = super().run()
        self._flush(result.energy_history)
        return result

    def _record_energies(
        self, history: EnergyHistory, initial_energy: float, cycle: int, time: float, dt: float,
    ) -> None:
        if cycle == 0:
            # The final evaluation replaces the initial record on a zero-step run.
            super()._record_energies(history, initial_energy, cycle, time, dt)
            return
        self._launch_kinetic_energy()
        row = len(self._clock)
        for key, source in self._sources.items():
            wp.copy(self._buffers[key], source, dest_offset=row * len(source), count=len(source))
        self._clock.append((cycle, time, dt))
        if len(self._clock) == self.batch_size:
            self._flush(history)

    def _flush(self, history: EnergyHistory) -> None:
        if not self._clock:
            return
        # CPU numpy views alias the staging arrays. Observers may keep frames
        # across batches, including the previous endpoint of a swept interval.
        data = {key: buf.numpy() for key, buf in self._buffers.items()}
        if self.device == "cpu":
            data = {key: value.copy() for key, value in data.items()}
        ke, energy = data.pop("ke"), data.pop("energy")
        initial = history.records[0].kinetic_energy
        for i, (cycle, time, dt) in enumerate(self._clock):
            assert cycle == len(history.records) and np.isfinite(ke[i, 0])
            self._append_energies(history, initial, cycle, time, dt, float(ke[i, 0]), energy[i])
            self._observe(time, **{key: value[i] for key, value in data.items()})
        self._clock.clear()
