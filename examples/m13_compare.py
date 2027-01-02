# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify a complete M13 campaign. Cache state is identified by filename."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

from examples.m13_checks import check_response


SIZES = {"basic": (1_000_000, 1_030_301), "mixed": (100_000, 112_212)}
TOLERANCE = {"float32": 2.e-4, "float64": 1.e-9}
DEVICES = ("cpu", "cuda:0")
CACHES = ("cold", "warm")


def _fields(case: str) -> tuple[str, ...]:
    common = ("ke_j", "ie_j", "pz_kg_m_s", "dz_m")
    return common + ("external_work_j",) if case == "mixed" else common


def _check_measurements(data: dict, case: str, device: str) -> None:
    timing, memory = data["timing"], data["memory"]
    for key in ("build_s", "mapping_s", "run_s", "stepping_s", "assembly_s",
                "integration_s", "output_s", "csv_s", "ms_per_cycle"):
        if timing[key] <= 0:
            raise ValueError(f"invalid timing.{key}")
    for key in ("contact_mapping_s", "contact_s", "search_s", "bvh_s"):
        if timing[key] < 0 or (timing[key] == 0) != (case == "basic"):
            raise ValueError(f"invalid timing.{key} for {case}")
    if timing["ms_per_cycle"] != 1.e3 * timing["stepping_s"] / data["cycles"]:
        raise ValueError("inconsistent ms_per_cycle")
    if not math.isclose(timing["run_s"], timing["stepping_s"] + timing["output_s"]):
        raise ValueError("inconsistent run_s")
    if timing["contact_mapping_s"] > timing["mapping_s"]:
        raise ValueError("contact_mapping_s exceeds mapping_s")
    if not timing["bvh_s"] <= timing["search_s"] <= timing["contact_s"]:
        raise ValueError("inconsistent nested contact timings")
    # CPU spans share the host clock. Allow 1% only for the comparison of
    # summed CUDA event durations with the independent host wall clock.
    budget = timing["stepping_s"] * (1.0 if device == "cpu" else 1.01)
    if timing["assembly_s"] + timing["integration_s"] + timing["contact_s"] > budget:
        raise ValueError("disjoint stage times exceed stepping budget")
    counts = ["available_ram", "free_device", "peak_ram", "estimated"]
    if device == "cpu":
        if memory["peak_pool"] is not None or "sampled_peak_vram" in memory or "samples" in memory:
            raise ValueError("unexpected CUDA telemetry for CPU")
    else:
        counts.extend(("peak_pool", "sampled_peak_vram", "samples"))
    for key in counts:
        if type(memory[key]) is not int or memory[key] <= 0:
            raise ValueError(f"invalid memory.{key}")
    if memory["estimated_per_element"] != memory["estimated"] / data["elements"]:
        raise ValueError("inconsistent estimated_per_element")


def _read(path: Path, case: str, device: str, precision: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("failures") != []:
        raise ValueError(f"failed run {data.get('failures') if isinstance(data, dict) else None}")
    elements, nodes = SIZES[case]
    expected = dict(case=case, device=device, requested_device=device,
                    precision=precision, requested_precision=precision,
                    elements=elements, nodes=nodes, reached_t_end=True,
                    status=0, final_time_s=1.e-6)
    for key, value in expected.items():
        if type(data[key]) is not type(value) or data[key] != value:
            raise ValueError(f"{key}={data[key]!r}, expected {value!r}")
    if type(data["cycles"]) is not int or not 0 < data["cycles"] <= 1000:
        raise ValueError("invalid cycle count")
    qoi = data["qoi"]
    if not isinstance(qoi, dict) or not set(_fields(case)).issubset(qoi):
        raise ValueError("missing physical response")
    for group in ("qoi", "timing", "memory"):
        if not isinstance(data[group], dict) or not data[group]:
            raise ValueError(f"missing {group}")
        for key, value in data[group].items():
            if key == "peak_pool" and group == "memory" and device == "cpu" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"invalid {group}.{key}")
    _check_measurements(data, case, device)
    check_response(case, precision, qoi)
    for key in ("hardware", "python", "warp"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"missing {key}")
    return data


def verify(directory: Path, prefix: str) -> list[str]:
    errors = []
    files = {path.name for path in directory.iterdir()
             if path.name.startswith(prefix + "_") and path.suffix == ".json"}
    rows = {}
    environment = {}
    for case, device, precision, cache in product(SIZES, DEVICES, TOLERANCE, CACHES):
        name = f"{prefix}_{case}_{device[:3]}_{precision}_{cache}.json"
        if name not in files:
            errors.append(f"missing {name}")
            continue
        files.remove(name)
        try:
            data = _read(directory / name, case, device, precision)
            for field in ("hardware", "python", "warp"):
                key = device if field == "hardware" else field
                if environment.setdefault(key, data[field]) != data[field]:
                    raise ValueError(f"inconsistent {field} {data[field]!r}")
            rows[case, device, precision, cache] = data["qoi"]
        except (OSError, ValueError, KeyError, OverflowError) as exc:
            errors.append(f"{name} {exc}")
    errors.extend(f"unexpected or duplicate report {name}" for name in sorted(files))

    for (case, device, precision, cache), response in rows.items():
        references = []
        if cache == "warm":
            references.append((device, precision, "cold", TOLERANCE[precision]))
        if device != "cpu":
            references.append(("cpu", precision, cache, TOLERANCE[precision]))
        if precision == "float32":
            references.append(("cpu", "float64", cache, .002))
        for dev, prec, mode, limit in references:
            reference = rows.get((case, dev, prec, mode))
            if reference is None:
                continue  # Missing and invalid reports already block the campaign.
            for key in _fields(case):
                actual, target = response[key], reference[key]
                if abs(actual - target) > limit * abs(target):
                    errors.append(f"{case} {device} {precision} {cache} {key}={actual} "
                                  f"vs {dev} {prec} {mode} {target} (limit {limit:g})")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--prefix", required=True)
    args = parser.parse_args()
    errors = verify(args.directory, args.prefix)
    if errors:
        raise SystemExit("\n".join(errors))
    print("PASS: 16 M13 runs and physical response comparisons")


if __name__ == "__main__":
    main()
