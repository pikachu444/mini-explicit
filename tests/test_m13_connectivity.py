# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Preserve the original scaling deck's node, element and local corner order."""

import numpy as np
import pytest

from examples.bench_scaling import _build_box_model


@pytest.mark.host
@pytest.mark.parametrize("nx,ny,nz", [(1, 1, 1), (2, 3, 5), (4, 1, 2)])
def test_box_numbering(nx: int, ny: int, nz: int) -> None:
    model = _build_box_model(nx, ny, nz, cycles=1)

    def idx(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    expected = [
        [idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
         idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
        for i in range(nx) for j in range(ny) for k in range(nz)
    ]
    mesh, = model.element_meshes
    np.testing.assert_array_equal(mesh.conn, np.asarray(expected, dtype=np.int32), strict=True)
    axes = [np.linspace(0., .04, size + 1) for size in (nx, ny, nz)]
    np.testing.assert_array_equal(model.nodes, [[x, y, z] for x in axes[0] for y in axes[1] for z in axes[2]])


@pytest.mark.host
def test_box_rejects_wrapped_indices_before_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_allocation(*args, **kwargs) -> None:
        pytest.fail("Expected rejection before mesh allocation")

    monkeypatch.setattr(np, "meshgrid", unexpected_allocation)
    with pytest.raises(ValueError, match="int32 connectivity"):
        _build_box_model(2048, 2048, 512, cycles=1)
