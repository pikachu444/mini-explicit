# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generate and run the M2 Taylor bar Radioss `.rad` deck."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from examples.taylor_bar.mesh import generate_quarter_cylinder_hex8
from miniexp import Solver, SolverConfig
from miniexp.io.rad import load_rad


def _fmt_ids_10(ids: np.ndarray) -> str:
    arr = [int(i) for i in ids]
    return "\n".join("".join(f"{x:10d}" for x in arr[k : k + 10]) for k in range(0, len(arr), 10))


def write_taylor_bar_rad(target_dir: Path | None = None) -> tuple[Path, Path]:
    out_dir = target_dir or Path(__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes, conn = generate_quarter_cylinder_hex8(
        radius=0.0032, length=0.0324, n_radial=3, n_arc=3, n_axial=48
    )
    sym_x = np.where(np.abs(nodes[:, 0]) < 1e-10)[0] + 1
    sym_y = np.where(np.abs(nodes[:, 1]) < 1e-10)[0] + 1
    all_nids = np.arange(1, nodes.shape[0] + 1)

    starter = [
        "#RADIOSS STARTER",
        "/BEGIN",
        "taylor_bar",
        "      2026         0",
        "                  kg                   m                   s",
        "                  kg                   m                   s",
        "/TITLE",
        "taylor_bar_copper",
        "/PART/1",
        "rod",
        "         1         1",
        "/PROP/SOLID/1",
        "solid_hex8",
        "#   Isolid    Ismstr               Icpre  Itetra10     Inpts   Itetra4    Iframe",
        "        24         2                                                           0",
        "#                 qa                  qb",
        f"{1.5:20.6f}{0.06:20.6f}",
        "/MAT/LAW2/1",
        "copper_epp",
        "#              RHO_I",
        f"{8970.0:20.12e}",
        "#                  E                  Nu",
        f"{110.0e9:20.12e}{0.3:20.12e}",
        "#                  a                   b                   n           EPS_p_max            SIG_max0",
        f"{314.0e6:20.12e}{0.0:20.12e}{1.0:20.12e}{0.0:20.12e}{0.0:20.12e}",
        "#                  c           EPS_DOT_0",
        f"{0.0:20.12e}{1.0:20.12e}",
        "/NODE",
    ]
    for i, (x, y, z) in enumerate(nodes, start=1):
        starter.append(f"{i:10d}{x:20.12e}{y:20.12e}{z:20.12e}")
    starter.append("/BRICK/1")
    for e, row in enumerate(conn, start=1):
        starter.append(f"{e:10d}" + "".join(f"{int(n) + 1:10d}" for n in row))
    starter += [
        "/GRNOD/NODE/1",
        "sym_x_nodes",
        _fmt_ids_10(sym_x),
        "/GRNOD/NODE/2",
        "sym_y_nodes",
        _fmt_ids_10(sym_y),
        "/GRNOD/NODE/3",
        "all_nodes",
        _fmt_ids_10(all_nids),
        "/BCS/1",
        "sym_x",
        "   100 000         0         1",
        "/BCS/2",
        "sym_y",
        "   010 000         0         2",
        "/INIVEL/TRA/1",
        "init_vel",
        f"{0.0:20.12e}{0.0:20.12e}{-227.0:20.12e}{3:10d}",
        "/RWALL/PLANE/1",
        "ground_wall",
        "#  node_ID     Slide  grnd_ID1  grnd_ID2",
        "         0         0         3         0",
        "#                  d                fric            Diameter",
        f"{0.0:20.6f}{'':20s}{0.0:20.6f}",
        "#                 XM                  YM                  ZM",
        f"{0.0:20.12e}{0.0:20.12e}{0.0:20.12e}",
        "#                XM1                 YM1                 ZM1",
        f"{0.0:20.12e}{0.0:20.12e}{1.0:20.12e}",
        "/END",
    ]
    engine = [
        "/RUN/taylor_bar/1",
        f"{8.0e-5:20.12e}",
        "/ANIM/DT",
        f"{0.0:20.12e}{1.0e-5:20.12e}",
        "/TFILE",
        f"{2.0e-6:20.12e}",
        "/PRINT/-100",
        "/END",
    ]
    sp = out_dir / "taylor_bar_0000.rad"
    ep = out_dir / "taylor_bar_0001.rad"
    sp.write_text("\n".join(starter) + "\n", encoding="utf-8")
    ep.write_text("\n".join(engine) + "\n", encoding="utf-8")
    return sp, ep


def main() -> None:
    sp, ep = write_taylor_bar_rad()
    model = load_rad(sp, ep)
    out_dir = Path(__file__).parent / "output"
    model.output.output_dir = str(out_dir)  # type: ignore[union-attr]
    t0 = time.perf_counter()
    res = Solver(model, SolverConfig(device="auto")).run()
    elapsed = time.perf_counter() - t0
    Lf = (res.x[:, 2].max() - res.x[:, 2].min()) * 1000.0
    Rf = np.hypot(res.x[:, 0], res.x[:, 1]).max() * 1000.0
    rec = res.energy_history.records[-1]
    print(
        f"[Taylor .rad {res.device}] cycles={res.cycles} elapsed={elapsed:.3f}s "
        f"Lf={Lf:.3f}mm dL={32.4 - Lf:.3f}mm Rf={Rf:.3f}mm dR={Rf - 3.2:.3f}mm "
        f"E_ratio={rec.energy_ratio:.5f}"
    )


if __name__ == "__main__":
    main()
