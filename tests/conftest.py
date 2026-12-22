"""Shared pytest fixtures for mini-explicit tests."""

from __future__ import annotations

import pytest
import warp as wp

from miniexp.precision import ensure_warp_init


def _available_devices() -> list[str]:
    ensure_warp_init()
    devs = ["cpu"]
    if wp.is_cuda_available():
        devs.append("cuda:0")
    return devs


@pytest.fixture(params=_available_devices())
def device(request: pytest.FixtureRequest) -> str:
    return request.param
