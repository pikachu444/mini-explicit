# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Inventory unmodified OpenCourant miniqa inputs without launching a solver."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

from miniexp.io.rad import load_rad


@dataclass(frozen=True)
class DeckResult:
    starter: str
    starter_sha256: str
    engine_sha256: str | None
    reader_error: str | None
    model_returned: bool
    integration: str = "not run"
    physics: str = "unverified"


def inventory(root: Path) -> list[DeckResult]:
    """Keep the reader's first diagnostic; validation is part of load_rad."""
    starters = sorted(root.rglob("*_0000.rad"))
    if not starters:
        raise ValueError(f"No *_0000.rad files under {root}")

    results = []
    for starter in starters:
        engine = starter.with_name(starter.name.removesuffix("_0000.rad") + "_0001.rad")
        error = None
        try:
            load_rad(starter)
        except (ValueError, KeyError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        results.append(DeckResult(
            starter.relative_to(root).as_posix(),
            sha256(starter.read_bytes()).hexdigest(),
            sha256(engine.read_bytes()).hexdigest() if engine.is_file() else None,
            error,
            error is None,
        ))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("miniqa", type=Path)
    args = parser.parse_args()
    results = inventory(args.miniqa)
    print(json.dumps({
        "starters": len(results),
        "paired_engines": sum(r.engine_sha256 is not None for r in results),
        "models_returned": sum(r.model_returned for r in results),
        "decks": [asdict(r) for r in results],
    }, indent=2))


if __name__ == "__main__":
    main()
