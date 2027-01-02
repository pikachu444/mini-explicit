# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""M13 comparison gates on synthetic reports without launching Warp kernels."""

import json
from itertools import product
from pathlib import Path

import pytest

from examples.m13_compare import verify

pytestmark = pytest.mark.host


def _balance(q: dict) -> None:
    energy = q["ke_j"] + q["ie_j"] + q["hg_j"] - q["external_work_j"] - q["contact_work_j"]
    q.update(balance_ratio=energy / q["ke0_j"], balance_error_j=energy - q["ke0_j"])


@pytest.fixture
def campaign(tmp_path: Path) -> Path:
    for case, device, precision, mode in product(
        ("basic", "mixed"), ("cpu", "cuda:0"), ("float32", "float64"), ("cold", "warm")
    ):
        basic = case == "basic"
        elements = 1_000_000 if basic else 100_000
        memory = dict(available_ram=5000, free_device=3000, peak_ram=500, peak_pool=None,
                      estimated=400, estimated_per_element=400 / elements)
        if device != "cpu":
            memory.update(peak_pool=300, sampled_peak_vram=500, samples=5)
        contact = 0. if basic else .1
        qoi = dict(mass_kg=.4992 if basic else .2484, ke0_j=620.88 if basic else 1.,
                   ke_j=600. if basic else 1., ie_j=20.88 if basic else .5,
                   hg_j=0., pz_kg_m_s=-1., dz_m=-50.e-6 if basic else -10.e-6,
                   base_dz_m=0., dt_s=1.e-8, external_work_j=0. if basic else 2.,
                   contact_work_j=0. if basic else -1.5)
        if not basic:
            qoi["base_constraint_error_m"] = 0.
        _balance(qoi)
        report = dict(
            hardware=device, python="3.12.14", warp="1.20.1",
            case=case, device=device, precision=precision, requested_device=device,
            requested_precision=precision, status=0, failures=[], reached_t_end=True,
            elements=elements, nodes=1_030_301 if basic else 112_212,
            final_time_s=1.e-6, cycles=17, memory=memory, qoi=qoi,
            timing=dict(build_s=.1, mapping_s=.2, run_s=1.1, stepping_s=1., assembly_s=.5,
                        integration_s=.1, output_s=.1, csv_s=.01, ms_per_cycle=1000 / 17,
                        contact_mapping_s=contact, contact_s=contact, search_s=contact, bvh_s=contact),
        )
        path = tmp_path / f"pre_{case}_{device[:3]}_{precision}_{mode}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
    return tmp_path / "pre_mixed_cud_float32_warm.json"


def test_inventory(campaign: Path) -> None:
    assert not verify(campaign.parent, "pre")
    copy = campaign.with_stem(campaign.stem + "_copy")
    copy.write_bytes(campaign.read_bytes())
    assert "duplicate" in verify(campaign.parent, "pre")[0]
    campaign.unlink()
    assert "missing" in verify(campaign.parent, "pre")[0]


@pytest.mark.parametrize("device", ["cpu", "cud"])
@pytest.mark.parametrize("key,value", [
    ("bvh_s", .11), ("contact_s", .09), ("assembly_s", 100000.), ("assembly_s", .82),
    ("assembly_s", .805),
])
def test_stage_time_bounds(campaign: Path, device: str, key: str, value: float) -> None:
    path = campaign.with_name(f"pre_mixed_{device}_float32_warm.json")
    data = json.loads(path.read_bytes())
    data["timing"][key] = value
    path.write_text(json.dumps(data), encoding="utf-8")
    within_cuda_margin = device == "cud" and value == .805
    assert bool(verify(campaign.parent, "pre")) != within_cuda_margin


@pytest.mark.parametrize("field,value", [
    ("python", "3.13"), ("warp", "1.21"), ("hardware", "different"),
    ("requested_device", "cpu"), ("device", "cpu"), ("case", "basic"),
    ("precision", "float64"), ("reached_t_end", False), ("failures", ["balance"]),
    ("status", 1), ("final_time_s", .9e-6), ("cycles", 0), ("timing", {"run_s": float("inf")}),
])
def test_invalid_report(campaign: Path, field: str, value: object) -> None:
    data = json.loads(campaign.read_bytes())
    data[field] = value
    campaign.write_text(json.dumps(data), encoding="utf-8")
    assert verify(campaign.parent, "pre")


@pytest.mark.parametrize("key", ["ke_j", "ie_j", "pz_kg_m_s", "external_work_j"])
def test_comparison_references(campaign: Path, key: str) -> None:
    data = json.loads(campaign.read_bytes())
    for factor, count in [(1.0001, 0), (1.0003, 2), (1.003, 3), (float("nan"), 1)]:
        changed = dict(data, qoi={**data["qoi"], key: data["qoi"][key] * factor})
        _balance(changed["qoi"])
        campaign.write_text(json.dumps(changed), encoding="utf-8")
        errors = verify(campaign.parent, "pre")
        assert len(errors) == count
        assert all(key in error for error in errors)


def test_displacement_parity_inside_absolute_motion_gate(campaign: Path) -> None:
    for device, factor in (("cpu", .99985), ("cud", 1.00015)):
        path = campaign.with_name(f"pre_mixed_{device}_float32_warm.json")
        data = json.loads(path.read_bytes())
        data["qoi"]["dz_m"] *= factor
        path.write_text(json.dumps(data), encoding="utf-8")
    errors = verify(campaign.parent, "pre")
    assert len(errors) == 1 and "dz_m" in errors[0]


@pytest.mark.parametrize("group,key,value", [
    ("qoi", "hg_j", 1.), ("qoi", "base_constraint_error_m", None), ("qoi", "dt_s", 0.),
    ("qoi", "balance_ratio", 1.1), ("qoi", "balance_error_j", .01),
    ("qoi", "dz_m", -8.e-6), ("qoi", "base_dz_m", 1.e-9),
    ("timing", "integration_s", None), ("timing", "assembly_s", -1.),
    ("timing", "contact_s", 0.), ("timing", "ms_per_cycle", 1.),
    ("timing", "run_s", 1.2), ("timing", "contact_mapping_s", .21),
    ("memory", "peak_pool", 0), ("memory", "peak_ram", -1),
    ("memory", "sampled_peak_vram", None), ("memory", "samples", .5),
    ("memory", "estimated_per_element", 1.),
])
def test_incomplete_or_inconsistent_measurements(campaign: Path, group: str, key: str,
                                                value: float | None) -> None:
    data = json.loads(campaign.read_bytes())
    if value is None:
        del data[group][key]
    else:
        data[group][key] = value
    campaign.write_text(json.dumps(data), encoding="utf-8")
    assert verify(campaign.parent, "pre")


@pytest.mark.parametrize("case,key,value", [
    ("basic", "mass_kg", 1.), ("basic", "hg_j", 20.), ("basic", "base_dz_m", 1.e-9),
    ("mixed", "contact_work_j", -2.), ("mixed", "pz_kg_m_s", 0.),
])
def test_consistent_but_unphysical_campaign(campaign: Path, case: str, key: str, value: float) -> None:
    for path in campaign.parent.glob(f"pre_{case}_*.json"):
        data = json.loads(path.read_bytes())
        data["qoi"][key] = value
        _balance(data["qoi"])
        path.write_text(json.dumps(data), encoding="utf-8")
    assert len(verify(campaign.parent, "pre")) == 8
