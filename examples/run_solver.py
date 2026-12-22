# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generic CLI runner for Radioss `.rad` decks."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from miniexp import Solver, SolverConfig
from miniexp.io.rad import load_rad


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Radioss .rad deck with mini-explicit.")
    parser.add_argument("starter", help="Path to starter deck (*_0000.rad)")
    parser.add_argument("engine", nargs="?", default=None, help="Path to engine deck (*_0001.rad)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda:0"])
    parser.add_argument("--precision", default=None, choices=["float64", "float32"])
    parser.add_argument("--out", default=None, help="Output directory for .vtu/.pvd and energy.csv")
    args = parser.parse_args()

    model = load_rad(args.starter, args.engine)
    if args.out is not None and model.output is not None:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        model.output.output_dir = str(args.out)

    solver = Solver(model, SolverConfig(device=args.device, precision=args.precision))
    t0 = time.perf_counter()
    res = solver.run()
    elapsed = time.perf_counter() - t0

    rec = res.energy_history.records[-1]
    print(
        f"DONE | title={model.title} | device={res.device} | prec={res.precision} | "
        f"cycles={res.cycles} | t={res.final_time:.6e} s | elapsed={elapsed:.3f} s"
    )
    print(
        f"ENERGY | KE={rec.kinetic_energy:.6f} J | IE={rec.internal_energy:.6f} J | "
        f"HG={rec.hourglass_energy:.6f} J | ratio={rec.energy_ratio:.6f}"
    )
    if res.vtk_pvd_path:
        print(f"VTK: {res.vtk_pvd_path}")
    if res.energy_csv_path:
        print(f"CSV: {res.energy_csv_path}")


if __name__ == "__main__":
    main()
