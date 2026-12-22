# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generic CLI runner for Radioss `.rad` decks."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from miniexp import STATUS_MAX_CYCLES, STATUS_OK, Solver, SolverConfig
from miniexp.io.rad import load_rad


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Radioss .rad deck with mini-explicit.")
    parser.add_argument("starter", help="Path to starter deck (*_0000.rad)")
    parser.add_argument("engine", nargs="?", default=None, help="Path to engine deck (*_0001.rad)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda:0"])
    parser.add_argument("--precision", default=None, choices=["float64", "float32"])
    parser.add_argument("--out", default=None, help="Output directory for .vtu/.pvd and energy.csv")
    parser.add_argument("--max-cycles", type=int, default=None, help="Optional maximum cycle cap")
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        model = load_rad(args.starter, args.engine)
        if model.output is None or model.output.t_end <= 0.0:
            raise ValueError("Engine deck with positive /RUN Tstop is required to run the solver.")
        if args.max_cycles is not None:
            model.output.max_cycles = args.max_cycles
        if args.out is not None:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            model.output.output_dir = str(args.out)
        t_target = model.output.t_end
        solver = Solver(model, SolverConfig(device=args.device, precision=args.precision))
        res = solver.run()
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        title = model.title if "model" in locals() else Path(args.starter).name
        print(f"FAILED | title={title} | elapsed={elapsed:.3f} s | error={exc}", file=sys.stderr)
        sys.exit(1)
    elapsed = time.perf_counter() - t0

    if res.status_code == STATUS_OK and res.reached_t_end:
        banner = "COMPLETED"
        exit_code = 0
    elif res.status_code == STATUS_MAX_CYCLES:
        banner = "STOPPED"
        exit_code = 2
    else:
        banner = "FAILED"
        exit_code = 1

    stream = sys.stdout if exit_code != 1 else sys.stderr
    rec = res.energy_history.records[-1]
    print(
        f"{banner} | title={model.title} | device={res.device} | prec={res.precision} | "
        f"cycles={res.cycles} | t={res.final_time:.6e}/{t_target:.6e} s | "
        f"status={res.status_code} ({res.termination_reason}) | elapsed={elapsed:.3f} s",
        file=stream,
    )
    print(
        f"ENERGY | KE={rec.kinetic_energy:.6f} J | IE={rec.internal_energy:.6f} J | "
        f"HG={rec.hourglass_energy:.6f} J | W_ext={rec.external_work:.6f} J | "
        f"W_rwall_n={rec.rwall_normal_work:.6f} J | W_rwall_f={rec.rwall_friction_work:.6f} J | "
        f"ratio={rec.energy_ratio:.6f} | bal_ratio={rec.energy_balance_ratio:.6f}",
        file=stream,
    )
    if res.vtk_pvd_path:
        print(f"VTK: {res.vtk_pvd_path}", file=stream)
    if res.energy_csv_path:
        print(f"CSV: {res.energy_csv_path}", file=stream)
    if exit_code != 0:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
