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
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from miniexp.model.history import EnergyHistory, EnergyRecord

if TYPE_CHECKING:
    from miniexp.model import NodeHistorySample

VTK_CELL_TYPES: Dict[str, int] = {
    "vertex": 1,
    "line2": 3,
    "truss": 3,
    "beam": 3,
    "spring": 3,
    "tri3": 5,
    "quad4": 9,
    "shell4": 9,
    "tet4": 10,
    "tet10": 24,
    "penta6": 13,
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

    def write_frame(
        self,
        step_index: int,
        time: float,
        points: np.ndarray,
        cell_blocks: Sequence[tuple[str, np.ndarray]] = (),
        point_data: Optional[Dict[str, np.ndarray]] = None,
        cell_data: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """OutputSink adapter writing one `.vtu` snapshot."""
        self.write_vtu(
            step_index=step_index,
            time=time,
            points=points,
            cell_blocks=cell_blocks,
            point_data=point_data,
            cell_data=cell_data,
        )

    def write_node_history(
        self,
        samples: Sequence[NodeHistorySample],
        fields: dict[int, set[str]],
    ) -> Path:
        """Write requested fields with cumulative impulse and work for each reaction.

        A blank cell means the channel was not requested for this node.
        """
        requested = set().union(*fields.values())
        columns = []
        for kind in ("displacement", "velocity", "reaction", "impulse", "work"):
            channel = "reaction" if kind in ("impulse", "work") else kind
            for j, axis in enumerate("xyz"):
                key = f"{channel}_{axis}"
                if key in requested:
                    columns.append((f"{kind}_{axis}", key, kind, j))
        path = self.output_dir / "node_history.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["cycle", "time", "dt", "kick_dt", "node_id", *(c[0] for c in columns)])
            for s in samples:
                names = fields[s.node_id]
                values = [getattr(s, kind)[j] if key in names else "" for _, key, kind, j in columns]
                writer.writerow([s.cycle, s.time, s.dt, s.kick_dt, s.node_id, *values])
        return path

    def finalize(self, history: EnergyHistory) -> tuple[Optional[Path], Optional[Path]]:
        """OutputSink adapter writing the `.pvd` series and `energy.csv`."""
        pvd_path = self.write_pvd()
        csv_path = history.write_csv(self.output_dir / "energy.csv")
        return pvd_path, csv_path
