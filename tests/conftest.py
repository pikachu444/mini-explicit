"""Shared pytest fixtures for mini-explicit tests."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import uuid4

import pytest
import warp as wp

from miniexp.precision import ensure_warp_init


def _configure_warp_cache() -> None:
    if "WARP_CACHE_PATH" in os.environ:
        return
    cache = Path(__file__).resolve().parents[1] / ".warp_cache"
    version_dir = cache / wp.config.version
    try:
        version_dir.mkdir(parents=True, exist_ok=True)
        # Warp appends its version to WARP_CACHE_PATH. ACLs can differ there.
        # tempfile can repeatedly retry PermissionError on Windows.
        probe = version_dir / f".probe-{os.getpid()}-{uuid4().hex}"
        fd = os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            if os.write(fd, b"1") != 1:
                return
        finally:
            try:
                os.close(fd)
            finally:
                probe.unlink()
    except OSError:
        return
    os.environ["WARP_CACHE_PATH"] = str(cache)


def _available_devices() -> list[str]:
    _configure_warp_cache()
    ensure_warp_init()
    devs = ["cpu"]
    if wp.is_cuda_available():
        devs.append("cuda:0")
    return devs


@pytest.fixture(params=_available_devices())
def device(request: pytest.FixtureRequest) -> str:
    return request.param
