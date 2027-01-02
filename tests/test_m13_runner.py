# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check M13 diagnostics and memory guards without launching Warp."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from examples import bench_m13
from examples.m13_models import _mixed
from miniexp.model.history import EnergyHistory
from miniexp.resources import DeviceMemoryInfo, HostMemoryInfo
from miniexp.solver import RunResult

pytestmark = pytest.mark.host


def test_build_guard_blocks_before_allocation(tmp_path: Path) -> None:
    dev = DeviceMemoryInfo("cpu", "CPU", False, 2**32, 2**28)
    with (patch.object(bench_m13, "query_device_memory", return_value=dev),
          patch.object(bench_m13, "query_host_memory", return_value=HostMemoryInfo(2**32, 2**28)),
          patch("examples.m13_models.build_model") as build):
        with pytest.raises(MemoryError, match="before model construction"):
            bench_m13.run_case("basic", "cpu", "float32", tmp_path / "run.json")
        build.assert_not_called()


def test_basic_reference_and_nonfinite_gate() -> None:
    q = dict(mass_kg=.4992, ke0_j=620.88, ke_j=600., ie_j=20.88, balance_ratio=1.,
             base_dz_m=0., base_constraint_error_m=0., dz_m=-50e-6)
    assert not bench_m13._physical_failures("basic", "float64", q)
    q.update(ke0_j=624., base_dz_m=1e-12, ie_j=float("nan"), balance_ratio=1.02)
    assert set(bench_m13._physical_failures("basic", "float64", q)) == {
        "ke0_j", "base_dz_m", "ie_j", "balance_ratio",
    }


def test_relative_error_uses_declared_reference_magnitude() -> None:
    q = dict(mass_kg=.4992 * (1 + 2.00001e-5), ke0_j=620.88 * (1 + 2.00001e-5),
             ke_j=600., ie_j=20.88, balance_ratio=1., base_dz_m=0.,
             base_constraint_error_m=0., dz_m=-50.e-6)
    assert bench_m13._physical_failures("basic", "float32", q) == ["mass_kg", "ke0_j"]
    q.update(dz_m=-1.e-5 * (1 + .00020003), external_work_j=1., pz_kg_m_s=-1.,
             balance_error_j=0.)
    assert bench_m13._physical_failures("mixed", "float32", q) == ["dz_m"]


def test_mixed_excludes_tool_momentum_and_accounts_for_contact() -> None:
    model = _mixed(3)
    history = EnergyHistory()
    history.append(0, 0., 0., kinetic_energy=2.)
    history.append(1, 1e-6, 1e-6, kinetic_energy=2., internal_energy=.75,
                   external_work=1., contact_normal_work=-.25)
    result = RunResult(1, 1e-6, "cpu", "float64", model.nodes.copy(), model.nodes,
                       np.zeros_like(model.nodes), np.ones(model.num_nodes), history)
    result.x[-1, 2] -= 10e-6
    result.v[model.rigid_bodies[0].node_indices, 2] = -10.
    result.v[-1, 2] = -10.
    q = bench_m13._response(model, result)
    assert q["pz_kg_m_s"] == 0 and q["balance_error_j"] == 0
    assert bench_m13._physical_failures("mixed", "float64", q) == ["contact transfer"]
    q["pz_kg_m_s"] = -1.
    assert not bench_m13._physical_failures("mixed", "float64", q)
    q["balance_error_j"] = -.051
    assert bench_m13._physical_failures("mixed", "float64", q) == ["balance_error_j"]
    result.x[0, 0] += 1.e-9
    assert bench_m13._response(model, result)["base_constraint_error_m"] == 1.e-9
