# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Source-aware references shared by keyword families."""

from __future__ import annotations

from dataclasses import dataclass, field

from miniexp.model import Model
from .cards import Row


@dataclass
class State:
    model: Model
    nodes: dict[int, int] = field(default_factory=dict)
    sets: dict[int, list[int]] = field(default_factory=dict)
    element_ids: set[int] = field(default_factory=set)
    elastic_ids: set[int] = field(default_factory=set)
    request_rows: dict[str, list[Row]] = field(default_factory=dict)
    moving: set[int] = field(default_factory=set)
    curve_rows: dict[int, tuple[Row, ...]] = field(default_factory=dict)
    heph: dict[int, bool] = field(default_factory=dict)

    def node(self, row: Row, nid: int) -> int:
        if nid not in self.nodes:
            raise row.error(f"unknown node ID {nid}")
        return self.nodes[nid]

    def group(self, row: Row, sid: int) -> list[int]:
        if sid not in self.sets:
            raise row.error(f"unknown node set ID {sid}")
        return self.sets[sid]

    def record(self, kind: str, row: Row) -> None:
        self.request_rows.setdefault(kind, []).append(row)
