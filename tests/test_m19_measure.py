# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M19 must preserve solver failures even when NVML is unavailable."""

from collections.abc import Iterator
from contextlib import contextmanager

import pytest

import m19_native

pytestmark = pytest.mark.host


@pytest.mark.parametrize("failure", [
    OSError("missing NVML library"),
    RuntimeError("NVML initialization failed"),
    RuntimeError("NVML device not found on b'01:00.0'"),
    RuntimeError("NVML sampling failed"),
])
def test_missing_measurement_runs_once(monkeypatch: pytest.MonkeyPatch, failure: Exception) -> None:
    @contextmanager
    def sampler(device: str, memory: dict) -> Iterator[None]:
        if str(failure) == "NVML sampling failed":
            yield
            memory.update(samples=1, sampled_peak_vram=1024)
        raise failure

    monkeypatch.setattr(m19_native, "_sample_vram", sampler)
    memory = {}
    runs = 0
    with m19_native.sample_vram("cuda:0", memory):
        runs += 1
    assert runs == 1 and memory["sampled_peak_vram"] is None and memory["samples"] == 0
    assert str(failure) in memory["reason"]


@pytest.mark.parametrize("available", [True, False])
@pytest.mark.parametrize("failure", [OSError("missing file"), RuntimeError("NVML sampling failed"),
                                    RuntimeError("NVML initialization failed")])
def test_solver_failure_propagates(monkeypatch: pytest.MonkeyPatch, available: bool, failure: Exception) -> None:
    @contextmanager
    def sampler(device: str, memory: dict) -> Iterator[None]:
        if not available:
            raise RuntimeError("NVML initialization failed")
        yield

    monkeypatch.setattr(m19_native, "_sample_vram", sampler)
    with pytest.raises(type(failure)) as caught:
        with m19_native.sample_vram("cuda:0", {}):
            raise failure
    assert caught.value is failure


@pytest.mark.parametrize("at_entry", [True, False])
def test_other_runtime_error_propagates(monkeypatch: pytest.MonkeyPatch, at_entry: bool) -> None:
    @contextmanager
    def sampler(device: str, memory: dict) -> Iterator[None]:
        if not at_entry:
            yield
        raise RuntimeError("CUDA error")

    monkeypatch.setattr(m19_native, "_sample_vram", sampler)
    with pytest.raises(RuntimeError, match="CUDA error"):
        with m19_native.sample_vram("cuda:0", {}):
            assert not at_entry
