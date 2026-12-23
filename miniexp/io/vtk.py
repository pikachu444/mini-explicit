# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reference: OpenCourant (https://github.com/OpenCourant/OpenCourant)
#   - engine/source/output/sortie_main.F
# Original OpenRadioss / OpenCourant work copyright Altair Engineering Inc.,
# Siemens (2026), and OpenCourant contributors under GNU AGPL v3.

"""Zero-dependency VTK XML (.vtu / .pvd) and energy history CSV writers."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import xml.etree.ElementTree as ET

import numpy as np

VTK_CELL_TYPES: Dict[str, int] = {
    "vertex": 1,
    "line2": 3,
    "tri3": 5,
    "quad4": 9,
    "tet4": 10,
    "hex8": 12,
}


def _format_array(arr: np.ndarray) -> str:
    flat = np.ascontiguousarray(arr).ravel()
    if np.issubdtype(flat.dtype, np.integer):
        return " ".join(np.char.mod("%d", flat))
    if flat.dtype == np.float32:
        return " ".join(f"{float(v):.9g}" for v in flat)
    return " ".join(f"{float(v):.17g}" for v in flat)


def _vtk_type_name(dtype: np.dtype) -> str:
    if dtype == np.float64:
        return "Float64"
    if dtype == np.float32:
        return "Float32"
    if dtype == np.int32:
        return "Int32"
    if dtype == np.int64:
        return "Int64"
    if dtype == np.uint8:
        return "UInt8"
    return "Float64"


@dataclass
class EnergyRecord:
    """Single time-history energy balance sample.

    `total_energy` and `energy_ratio` preserve pure mechanical conservation
    (`KE + IE + HG - W_ext`) without absorbing rigid wall dissipation.
    `energy_balance_ratio` accounts separately for normal and frictional rigid
    wall work (`total_energy - (W_rwall_n + W_rwall_f)`).

    At Step 4b and final synchronization, leapfrog samples KE(t - dt/2)
    using the last step size. W_ext uses dx = dt * v_new, so single-step
    energy ratios under load can differ from unity by O(dt).
    """

    cycle: int
    time: float
    dt: float
    kinetic_energy: float
    internal_energy: float
    hourglass_energy: float
    external_work: float
    total_energy: float
    energy_ratio: float
    rwall_normal_work: float = 0.0
    rwall_friction_work: float = 0.0
    energy_balance_ratio: float = 1.0


@dataclass
class EnergyHistory:
    """In-memory and CSV-exportable energy history table."""

    records: List[EnergyRecord] = field(default_factory=list)

    def append(
        self,
        cycle: int,
        time: float,
        dt: float,
        kinetic_energy: float,
        internal_energy: float = 0.0,
        hourglass_energy: float = 0.0,
        external_work: float = 0.0,
        initial_energy: Optional[float] = None,
        rwall_normal_work: float = 0.0,
        rwall_friction_work: float = 0.0,
    ) -> EnergyRecord:
        """Record staggered leapfrog KE(t - dt/2) with work through time t.

        W_ext uses dx = dt * v_new. This timing difference can contribute
        an O(dt) discrepancy to either single-step ratio under load.
        """
        total = kinetic_energy + internal_energy + hourglass_energy - external_work
        total_with_rwall = total - (rwall_normal_work + rwall_friction_work)
        ref = (
            initial_energy
            if initial_energy is not None
            else (self.records[0].total_energy if self.records else total)
        )
        if abs(ref) > 0.0:
            ratio = total / ref
            bal_ratio = total_with_rwall / ref
        else:
            ratio = 1.0 if abs(total) == 0.0 else float("nan")
            bal_ratio = 1.0 if abs(total_with_rwall) == 0.0 else float("nan")
        rec = EnergyRecord(
            cycle=int(cycle),
            time=float(time),
            dt=float(dt),
            kinetic_energy=float(kinetic_energy),
            internal_energy=float(internal_energy),
            hourglass_energy=float(hourglass_energy),
            external_work=float(external_work),
            total_energy=float(total),
            energy_ratio=float(ratio),
            rwall_normal_work=float(rwall_normal_work),
            rwall_friction_work=float(rwall_friction_work),
            energy_balance_ratio=float(bal_ratio),
        )
        self.records.append(rec)
        return rec

    def write_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow(
                [
                    "cycle",
                    "time",
                    "dt",
                    "kinetic_energy",
                    "internal_energy",
                    "hourglass_energy",
                    "external_work",
                    "rwall_normal_work",
                    "rwall_friction_work",
                    "total_energy",
                    "energy_ratio",
                    "energy_balance_ratio",
                ]
            )
            for r in self.records:
                writer.writerow(
                    [
                        r.cycle,
                        f"{r.time:.17e}",
                        f"{r.dt:.17e}",
                        f"{r.kinetic_energy:.17e}",
                        f"{r.internal_energy:.17e}",
                        f"{r.hourglass_energy:.17e}",
                        f"{r.external_work:.17e}",
                        f"{r.rwall_normal_work:.17e}",
                        f"{r.rwall_friction_work:.17e}",
                        f"{r.total_energy:.17e}",
                        f"{r.energy_ratio:.17e}",
                        f"{r.energy_balance_ratio:.17e}",
                    ]
                )
        return out


class VtkWriter:
    """Writes UnstructuredGrid `.vtu` snapshots and a `.pvd` time series."""

    def __init__(self, output_dir: str | Path, prefix: str = "step") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self._frames: List[tuple[float, str]] = []

    def write_vtu(
        self,
        step_index: int,
        time: float,
        points: np.ndarray,
        cell_blocks: Sequence[tuple[str, np.ndarray]] = (),
        point_data: Optional[Dict[str, np.ndarray]] = None,
        cell_data: Optional[Dict[str, np.ndarray]] = None,
    ) -> Path:
        pts = np.asarray(points, dtype=np.float64)
        n_pts = pts.shape[0]

        if cell_blocks:
            conn_chunks: List[np.ndarray] = []
            size_chunks: List[np.ndarray] = []
            type_chunks: List[np.ndarray] = []
            for elem_type, conn in cell_blocks:
                vtk_type = VTK_CELL_TYPES[elem_type]
                c_arr = np.ascontiguousarray(conn, dtype=np.int32)
                n_c, npe = c_arr.shape
                conn_chunks.append(c_arr.ravel())
                size_chunks.append(np.full(n_c, npe, dtype=np.int32))
                type_chunks.append(np.full(n_c, vtk_type, dtype=np.uint8))
            conn_arr = np.concatenate(conn_chunks)
            off_arr = np.cumsum(np.concatenate(size_chunks), dtype=np.int32)
            typ_arr = np.concatenate(type_chunks)
        else:
            conn_arr = np.arange(n_pts, dtype=np.int32)
            off_arr = np.arange(1, n_pts + 1, dtype=np.int32)
            typ_arr = np.full(n_pts, VTK_CELL_TYPES["vertex"], dtype=np.uint8)

        n_cells = int(typ_arr.shape[0])

        root = ET.Element(
            "VTKFile",
            attrib={
                "type": "UnstructuredGrid",
                "version": "1.0",
                "byte_order": "LittleEndian",
            },
        )
        ug = ET.SubElement(root, "UnstructuredGrid")
        piece = ET.SubElement(
            ug,
            "Piece",
            attrib={"NumberOfPoints": str(n_pts), "NumberOfCells": str(n_cells)},
        )

        # Points
        points_el = ET.SubElement(piece, "Points")
        pts_da = ET.SubElement(
            points_el,
            "DataArray",
            attrib={
                "type": "Float64",
                "NumberOfComponents": "3",
                "format": "ascii",
            },
        )
        pts_da.text = _format_array(pts)

        # Cells
        cells_el = ET.SubElement(piece, "Cells")
        for name, arr in (
            ("connectivity", conn_arr),
            ("offsets", off_arr),
            ("types", typ_arr),
        ):
            da = ET.SubElement(
                cells_el,
                "DataArray",
                attrib={
                    "type": _vtk_type_name(arr.dtype),
                    "Name": name,
                    "format": "ascii",
                },
            )
            da.text = _format_array(arr)

        # PointData
        if point_data:
            pd_el = ET.SubElement(piece, "PointData")
            for name, arr in point_data.items():
                a = np.asarray(arr)
                if a.shape[0] != n_pts:
                    raise ValueError(
                        f"PointData {name!r} length {a.shape[0]} != NumberOfPoints {n_pts}"
                    )
                n_comp = 1 if a.ndim == 1 else int(np.prod(a.shape[1:]))
                da = ET.SubElement(
                    pd_el,
                    "DataArray",
                    attrib={
                        "type": _vtk_type_name(a.dtype),
                        "Name": name,
                        "NumberOfComponents": str(n_comp),
                        "format": "ascii",
                    },
                )
                da.text = _format_array(a)

        # CellData
        if cell_data:
            cd_el = ET.SubElement(piece, "CellData")
            for name, arr in cell_data.items():
                a = np.asarray(arr)
                if a.shape[0] != n_cells:
                    raise ValueError(
                        f"CellData {name!r} length {a.shape[0]} != NumberOfCells {n_cells}"
                    )
                n_comp = 1 if a.ndim == 1 else int(np.prod(a.shape[1:]))
                da = ET.SubElement(
                    cd_el,
                    "DataArray",
                    attrib={
                        "type": _vtk_type_name(a.dtype),
                        "Name": name,
                        "NumberOfComponents": str(n_comp),
                        "format": "ascii",
                    },
                )
                da.text = _format_array(a)

        filename = f"{self.prefix}_{step_index:04d}.vtu"
        out_path = self.output_dir / filename
        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        tree.write(out_path, encoding="utf-8", xml_declaration=True)
        self._frames.append((float(time), filename))
        return out_path

    def write_pvd(self, filename: str = "series.pvd") -> Path:
        root = ET.Element(
            "VTKFile",
            attrib={
                "type": "Collection",
                "version": "1.0",
                "byte_order": "LittleEndian",
            },
        )
        col = ET.SubElement(root, "Collection")
        for t, fname in self._frames:
            ET.SubElement(
                col,
                "DataSet",
                attrib={
                    "timestep": f"{t:.17e}",
                    "group": "",
                    "part": "0",
                    "file": fname,
                },
            )
        out_path = self.output_dir / filename
        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        tree.write(out_path, encoding="utf-8", xml_declaration=True)
        return out_path
