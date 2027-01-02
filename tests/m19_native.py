# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the installed OpenCourant tools against QA inputs in an isolated folder."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from examples.bench_m13 import _sample_vram
from miniexp import RunResult, STATUS_OK
from test_m7_native import ROOT


@contextmanager
def sample_vram(device: str, memory: dict) -> Iterator[None]:
    """Missing NVML is a measurement gap. Never retry or mask a failed solve."""
    with ExitStack() as stack:
        try:
            stack.enter_context(_sample_vram(device, memory))
        except (OSError, RuntimeError) as exc:
            unavailable = (isinstance(exc, OSError)
                           or str(exc) == "NVML initialization failed"
                           or str(exc).startswith("NVML device not found on "))
            if not device.startswith("cuda") or not unavailable:
                raise
            memory.update(sampled_peak_vram=None, samples=0, reason=f"NVML unavailable: {exc}")
        yield
        # Only a normal solve reaches this handler. On failure the enclosing
        # ExitStack unwinds with the original exception outside both handlers.
        try:
            stack.close()
        except RuntimeError as exc:
            if not device.startswith("cuda") or str(exc) != "NVML sampling failed":
                raise
            memory.update(sampled_peak_vram=None, samples=0, reason=str(exc))


def check_result(result: RunResult, device: str, precision: str) -> None:
    """The M19 common controls have no deletion or device fallback."""
    assert (result.device, result.precision) == (device, precision)
    assert result.status_code == STATUS_OK and result.reached_t_end
    assert result.cycles > 0 and np.isfinite(result.final_time)
    for name in ("x", "x0", "v", "mass"):
        assert np.isfinite(getattr(result, name)).all(), name
    if result.omega is not None:
        assert np.isfinite(result.omega).all(), "omega"
    size = sum(len(conn) for _, conn in result.cell_blocks)
    assert size > 0 and result.cell_fields["active"].shape == (size,)
    for name, values in result.cell_fields.items():
        assert values.shape[0] == size and np.isfinite(values).all(), name
    np.testing.assert_array_equal(result.cell_fields["active"], 1)


def _run(folder: Path, name: str, *args: str) -> None:
    env = dict(os.environ, OPENRADIOSS_PATH=str(ROOT), RAD_CFG_PATH=str(ROOT / "hm_cfg_files"),
               OMP_NUM_THREADS="1")
    libs = ("intelOneAPI_runtime", "hm_reader", "h3d/lib")
    env["PATH"] = os.pathsep.join([*(str(ROOT / "extlib" / lib / "win64") for lib in libs),
                                   str(ROOT / "exec"), env["PATH"]])
    start = perf_counter()
    result = subprocess.run([str(ROOT / "exec" / f"{name}_win64.exe"), *args],
                            cwd=folder, env=env, capture_output=True, timeout=90)
    print(folder.name, name, "seconds", perf_counter() - start)
    assert result.returncode == 0, result.stdout[-1000:] + result.stderr[-1000:]
