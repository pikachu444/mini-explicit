# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Directional storage and launches for signed surface contact.

OpenCourant engine/source/interfaces/intsort/i24sto.F and i25sto.F,
starter/source/interfaces/inter3d1/i24sti3.F, i25sti3.F and remn_self24.F.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import warp as wp

from miniexp.contact._surface_kernels import detach_slaves, refresh_shell_nodes, shell_vertex_normals
from miniexp.contact._symmetric_kernels import get_symmetric_initial_kernel, get_symmetric_kernel, release_spring_pairs
from miniexp.contact.surface import ContactFacets, ContactSurface, checked_contact_values
from miniexp.model import ElementBlock, Model, PenaltyContact
from miniexp.model.contact import (
    ContactDirection, ExtractedSurface, resolve_contact_directions, secondary_stiffness,
)
from miniexp.precision import Precision
from miniexp.model.shell_edges import unified_shells
from miniexp.contact._shell_edges import ShellEdges
from miniexp.contact.shell_contact import ShellContactHandler


def _nodal_max(data: ExtractedSurface, values: np.ndarray, count: int) -> np.ndarray:
    """Reduce facet quantities without including the padded triangle index."""
    result = np.zeros(count)
    face, corner = np.nonzero(data.conn >= 0)
    np.maximum.at(result, data.conn[face, corner], values[face])
    return result


def _solid_components(conn: np.ndarray) -> np.ndarray:
    """Label edge-connected facets, independently of part and parent IDs."""
    face, corner = np.nonzero(conn >= 0)
    size = np.where(conn[face, 3] < 0, 3, 4)
    start, end = conn[face, corner], conn[face, (corner + 1) % size]
    lo, hi = np.minimum(start, end), np.maximum(start, end)
    order = np.lexsort((lo, hi))
    left, right = order[:-1], order[1:]
    same = (lo[left] == lo[right]) & (hi[left] == hi[right])
    a, b = face[left[same]], face[right[same]]
    # Join larger roots to smaller roots, compressing each path between
    # passes. No Python object per edge on a large solid skin.
    labels = np.arange(len(conn), dtype=np.int32)
    while a.size:
        u, v = labels[a], labels[b]
        np.minimum.at(labels, np.maximum(u, v), np.minimum(u, v))
        while np.any(labels != labels[labels]):
            labels = labels[labels]
        separate = labels[a] != labels[b]
        a, b = a[separate], b[separate]
    return labels


class _Direction:
    """One physical main skin and one distinct set of secondary nodes."""

    def __init__(
        self, model: Model, direction: ContactDirection, blocks: Sequence[ElementBlock],
        block_states: Sequence[tuple[Any, Any]], x: wp.array, v: wp.array, prec: Precision,
        initial_count: np.ndarray, free_massless: np.ndarray, status: wp.array, coordinates: np.ndarray,
    ) -> None:
        spec, data, other = direction.spec, direction.main, direction.secondary
        self.spec = spec
        nodes = spec.slave_nodes
        main_gap = _nodal_max(data, data.half_thickness, model.num_nodes)
        main_gap = np.minimum(main_gap * spec.gap_scale, spec.gap_max_main)
        self.secondary_shell = other is not None and bool(np.any(other.half_thickness))
        slave_gap = np.zeros(len(nodes))
        slave_stiffness = secondary_stiffness(model, spec, blocks, coordinates=coordinates)
        if other is not None:
            slave_gap = _nodal_max(other, other.half_thickness, model.num_nodes)[nodes]
            slave_gap = np.minimum(slave_gap * spec.gap_scale, spec.gap_max_secondary)

        def upload(values: np.ndarray, field: str) -> wp.array:
            return wp.array(checked_contact_values(values, field, prec), dtype=prec.wp_float, device=x.device)

        self.slave_nodes = wp.array(nodes, dtype=wp.int32, device=x.device, copy=True)
        self.main_gap = upload(main_gap, "main half gap")
        self.slave_gap = upload(slave_gap, "secondary half gap")
        self.slave_stiffness = upload(slave_stiffness, "secondary stiffness")
        shells = bool(np.any(data.half_thickness))
        self.components = (wp.empty(0, dtype=wp.int32, device=x.device) if shells else
                           wp.array(_solid_components(data.conn), dtype=wp.int32, device=x.device))
        if shells:
            search_depth = np.full(len(data.conn), main_gap.max() + slave_gap.max())
        else:
            # Stop short of the midplane of parallel opposing skins. V/A
            # bounds the search; it contributes nothing to penetration.
            search_depth = 0.45 * data.depth
        self.surface = ContactSurface(
            model, spec, blocks, block_states, x, v, prec, free_massless, self.slave_nodes, status,
            data=data, search_depth=search_depth, secondary_margin=0.0 if shells else float(slave_gap.max()),
        )
        self.pair_ptr = self.pair_ids = None
        if direction.pair_exclusions is not None:
            ptr, ids = direction.pair_exclusions
            self.pair_ptr = wp.array(ptr, dtype=wp.int64, device=x.device)
            self.pair_ids = wp.array(ids, dtype=wp.int32, device=x.device)
        self.spring_owners = None
        if direction.spring_owners is not None:
            block, owners = direction.spring_owners
            self.spring_owners = wp.array(owners, dtype=wp.int32, device=x.device)
            self.spring_active = block_states[block][1].active
        group = not spec.self_contact and spec.secondary_surface is None
        self.group_facets = None
        if group and other is not None:
            self.group_facets = ContactFacets(
                other, spec, blocks, block_states, prec, x.device, model.num_nodes, group=True,
            )
        self.initial_count = (wp.array(initial_count[nodes], dtype=wp.int32, device=x.device)
                              if spec.delete_segments_on_fail and group else None)
        self.normals = wp.empty(model.num_nodes if shells and spec.requires_vertex_normals else 0,
                                dtype=wp.vec3d, device=x.device)
        self.kernel = get_symmetric_kernel(prec, spec.requires_vertex_normals)
        if prec.wp_float == wp.float32:
            self._exact_geometry = main_gap, slave_gap, search_depth

    @property
    def candidate_csr(self) -> tuple[wp.array, wp.array]:
        if self.pair_ptr is None:
            return self.surface.excluded_csr_indptr, self.surface.excluded_csr_indices
        return self.pair_ptr, self.pair_ids

    def bind_secondary(
        self, reverse: _Direction, x: wp.array, status: wp.array, bc_mask: wp.array,
        reference: tuple[wp.array, wp.vec3d] | None,
    ) -> None:
        """Resolve opposition only after both sides exist, including during packing checks."""
        other = (reverse.surface if self.spec.self_contact or self.spec.secondary_surface is not None
                 else self.group_facets)
        if other is None:
            # An unattached cloud has no incident normals. Never borrow the
            # main surface simply because this interface has a single pass.
            empty = wp.empty(0, dtype=wp.int32, device=x.device)
            self.opposition = (wp.empty((0, 4), dtype=wp.int32, device=x.device),
                               wp.empty(0, dtype=wp.int64, device=x.device), empty, empty)
        else:
            self.opposition = (other.conn, other.excluded_csr_indptr, other.excluded_csr_indices, other.seg_active)
        if reference is not None:
            original, error = reference
            main_gap, slave_gap, search_depth = self._exact_geometry
            del self._exact_geometry
            self.update_normals(x, status)
            surf = self.surface
            exact_normals = wp.empty_like(self.normals)
            self.update_normals(original, status, exact_normals)
            wp.launch(
                get_symmetric_initial_kernel(self.spec.requires_vertex_normals), dim=len(self.slave_nodes), device=x.device,
                inputs=[surf.bvh.id, surf.reference_node, surf.conn, *self.candidate_csr,
                        surf.search_depth, self.slave_nodes,
                        original, x, self.main_gap,
                        self.slave_gap, status, self.normals, error,
                        wp.array(main_gap, dtype=wp.float64, device=x.device),
                        wp.array(slave_gap, dtype=wp.float64, device=x.device), exact_normals,
                        surf.seg_active, *self.opposition, self.secondary_shell, surf.half_thickness,
                        wp.array(search_depth, dtype=wp.float64, device=x.device), bc_mask, self.components],
            )
            code = int(status.numpy()[0])
            if code:
                raise ValueError(f"Initial signed contact geometry changed in float32 (status={code}). "
                                 "Use float64 or shift the origin.")

    def refresh(self, facets: ContactFacets, *, secondary: bool) -> None:
        gap = self.slave_gap if secondary else self.main_gap
        cap = self.spec.gap_max_secondary if secondary else self.spec.gap_max_main
        wp.launch(refresh_shell_nodes, dim=len(gap), device=facets.device,
                  inputs=[self.slave_nodes, facets.excluded_csr_indptr, facets.excluded_csr_indices,
                          facets.seg_active, facets.half_thickness, facets.stiffness,
                          gap, self.slave_stiffness, wp.float64(self.spec.gap_scale), wp.float64(cap),
                          secondary, self.spec.stiffness_mode >= 2])

    def update_normals(self, x: wp.array, status: wp.array, out: wp.array | None = None) -> None:
        if len(self.normals):
            surf = self.surface
            wp.launch(shell_vertex_normals, dim=len(self.normals), device=x.device,
                      inputs=[x, surf.conn, surf.seg_active, surf.excluded_csr_indptr,
                              surf.excluded_csr_indices, self.normals if out is None else out, status])


def symmetric_handler(
    model: Model, spec: PenaltyContact, blocks: Sequence[ElementBlock],
    block_states: Sequence[tuple[Any, Any]], x: wp.array, v: wp.array, prec: Precision,
    initial_count: np.ndarray, free_massless: np.ndarray, status: wp.array, *, bc_mask: wp.array,
) -> SymmetricContactHandler | ShellContactHandler:
    for field in ("vis_n", "friction_coeff"):
        checked_contact_values(getattr(spec, field), field, prec)
    coordinates = model.nodes
    sides = resolve_contact_directions(model, spec, blocks, coordinates)
    if spec.edge_mode and unified_shells(sides):
        return ShellContactHandler(model, spec, blocks, block_states, x, v, prec, free_massless,
                                   status, coordinates, sides[0])
    return SymmetricContactHandler(model, spec, blocks, block_states, x, v, prec, initial_count,
                                   free_massless, status, bc_mask, coordinates, sides)


class SymmetricContactHandler:
    """A single interface owns both traversals and one instantaneous potential."""

    def __init__(
        self, model: Model, spec: PenaltyContact, blocks: Sequence[ElementBlock],
        block_states: Sequence[tuple[Any, Any]], x: wp.array, v: wp.array, prec: Precision,
        initial_count: np.ndarray, free_massless: np.ndarray, status: wp.array, bc_mask: wp.array,
        coordinates: np.ndarray, sides: tuple[ContactDirection, ...],
    ) -> None:
        self.spec = spec
        self.fully_excluded = all(side.fully_excluded for side in sides)
        self.directions = tuple(
            _Direction(model, direction, blocks, block_states, x, v, prec,
                       initial_count, free_massless, status, coordinates)
            for direction in sides
        )
        # With a solid on either side there is no shell-shell pair. Retain
        # the signed solid law and expose only the shell side's topology.
        if spec.edge_mode:
            self.edges = next((ShellEdges(side.main, d.surface)
                               for side, d in zip(sides, self.directions)
                               if np.any(side.main.half_thickness)), None)
        reference = None
        if prec.wp_float == wp.float32:
            error = np.max(np.abs(coordinates - coordinates.astype(np.float32)), axis=0)
            reference = wp.array(coordinates, dtype=wp.vec3d, device=x.device), wp.vec3d(*error)
        for direction, reverse in zip(self.directions, reversed(self.directions)):
            direction.bind_secondary(reverse, x, status, bc_mask, reference)
        self.elastic_energy = wp.zeros(1, dtype=wp.float64, device=x.device)
        # Linear contact has no singular-gap cutoff or incremental friction slots.
        self.deactivations = None
        self._empty_ids = wp.empty((0, 4), dtype=wp.int32, device=x.device)
        self._empty_ft = wp.empty((0, 4), dtype=prec.wp_vec3, device=x.device)

    def apply(
        self, cycle: int, time: float, dt_old: float, dt12: float, horizon: wp.array, deleted: bool,
        x: wp.array, v: wp.array, mass: wp.array, status: wp.array,
        normal: wp.array, friction: wp.array, nodal_k: wp.array, dt_min: wp.array,
        node_elem_count: wp.array, nodal_kc: wp.array,
        start: wp.array, predicted: wp.array, bc_mask: wp.array,
        event: float | None, prior_n: wp.array, prior_t: wp.array, sweep: bool, wall_bounds: wp.array,
    ) -> None:
        spec = self.spec
        if not sweep:
            self.elastic_energy.zero_()
        active = spec.t_start <= time <= spec.t_stop and not (sweep and time == spec.t_stop)
        phases = 0 if event is None else int(event > spec.t_start) + 2 * int(event < spec.t_stop)
        if deleted and spec.delete_segments_on_fail:
            # Both skins must be current before either traversal inspects
            # the opposite side's surviving faces.
            for direction in self.directions:
                direction.surface.sync_owners()
        for direction, reverse in zip(self.directions, reversed(self.directions)):
            surf = direction.surface
            if deleted and direction.spring_owners is not None:
                # Refresh even outside the time window, before the post-deletion
                # force pass and the subsequent swept stability bound.
                wp.launch(release_spring_pairs, dim=len(direction.spring_owners), device=x.device,
                          inputs=[direction.spring_owners, direction.spring_active, direction.pair_ids])
            if deleted and spec.delete_segments_on_fail:
                direction.refresh(surf, secondary=False)
                if spec.self_contact or spec.secondary_surface is not None:
                    direction.refresh(reverse.surface, secondary=True)
                else:
                    if direction.group_facets is not None:
                        direction.group_facets.sync_owners()
                        direction.refresh(direction.group_facets, secondary=True)
                    wp.launch(detach_slaves, dim=len(direction.slave_nodes), device=x.device,
                              inputs=[direction.slave_nodes, direction.initial_count, node_elem_count,
                                      surf.seg_active, self._empty_ids, self._empty_ids, self._empty_ft])
            if active or deleted:
                surf.update(x, start, predicted, horizon, 0 if sweep else cycle, deleted, status, wall_bounds)
            if not active:
                continue
            if not sweep:
                direction.update_normals(x, status)
            scalar = surf.prec.wp_float
            wp.launch(
                direction.kernel, dim=len(direction.slave_nodes), device=x.device,
                inputs=[
                    surf.bvh.id, surf.reference_node, surf.conn, surf.seg_active,
                    *direction.candidate_csr, surf.search_depth,
                    surf.stiffness, direction.slave_nodes, x, v, mass, status, wp.float64(dt_old),
                    scalar(spec.vis_n), scalar(spec.friction_coeff), normal, friction, nodal_k, dt_min,
                    horizon, nodal_kc, start, predicted, bc_mask, phases, prior_n, prior_t, sweep,
                    wall_bounds, direction.main_gap, direction.slave_gap, direction.slave_stiffness,
                    spec.stiffness_mode, wp.float64(spec.stiffness_min), wp.float64(spec.stiffness_max),
                    wp.float64(spec.stiffness or 0.0), direction.normals, self.elastic_energy,
                    *direction.opposition, direction.secondary_shell, surf.half_thickness, direction.components,
                ],
            )
