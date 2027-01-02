# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Device-side owner synchronization and conservative moving contact bounds."""

from functools import lru_cache
from typing import Any

import warp as wp

from miniexp.contact._projection import get_projection
from miniexp.contact._status import report_contact_error
from miniexp.precision import Precision, get_precision

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

# OpenCourant engine/source/interfaces/int07/i7for3.F:219-223,934-970.
FLOAT32_CUTOFF = 5.0e-4


@wp.func
def incident(
    indptr: wp.array(dtype=wp.int64), indices: wp.array(dtype=wp.int32), n: int, s: int,
):
    # OpenCourant engine/source/interfaces/intsort/inter7_candidate_pairs.F90:227-247.
    # Rows are short and sorted. A neighbouring facet sharing some other
    # vertex remains eligible even if it belongs to the very same part.
    i = indptr[n]
    while i < indptr[n + 1]:
        if indices[i] >= s:
            return indices[i] == s
        i += wp.int64(1)
    return False


@wp.kernel(enable_backward=False)
def shell_vertex_normals(
    x: wp.array(dtype=Any), conn: wp.array2d(dtype=wp.int32),
    active: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int64),
    indices: wp.array(dtype=wp.int32), normals: wp.array(dtype=wp.vec3d),
    status: wp.array(dtype=wp.int32),
):
    """Area-weighted live directors for OpenCourant engine/source/interfaces/int24/i24dst3.F:673-740."""
    n = wp.tid()
    first = wp.vec3d()
    total = wp.vec3d()
    i = offsets[n]
    while i < offsets[n + 1]:
        s = indices[i]
        i += wp.int64(1)
        if active[s] == 0:
            continue
        c = conn[s, 2]
        d = conn[s, 3]
        if d < 0:
            d = c
        face = wp.cross(wp.vec3d(x[c]) - wp.vec3d(x[conn[s, 0]]),
                        wp.vec3d(x[d]) - wp.vec3d(x[conn[s, 1]]))
        if not wp.isfinite(face) or wp.length_sq(face) == wp.float64(0.0):
            report_contact_error(status, 8)
            return
        # The same physical shell patch can have opposite input winding.
        # Orient each contribution to the first surviving incident face.
        if wp.length_sq(first) == wp.float64(0.0):
            first = face
        if wp.dot(first, face) < wp.float64(0.0):
            face = -face
        total += face
    normals[n] = wp.normalize(total)


@wp.kernel(enable_backward=False)
def refresh_shell_nodes(
    nodes: wp.array(dtype=wp.int32), offsets: wp.array(dtype=wp.int64),
    indices: wp.array(dtype=wp.int32), active: wp.array(dtype=wp.int32),
    half: wp.array(dtype=Any), stiffness: wp.array(dtype=Any),
    gap: wp.array(dtype=Any), secondary_k: wp.array(dtype=Any),
    scale: wp.float64, cap: wp.float64, secondary: bool, paired: bool,
):
    """Refresh maximum half-gap and mean shell stiffness (starter/source/elements/initia/spmd_msin.F)."""
    i = wp.tid()
    n = i
    if secondary:
        n = nodes[i]
        if n < 0:
            return
        if offsets[n] == offsets[n + 1]:
            return  # Already detached or an independent point mass.
    j = offsets[n]
    h = wp.float64(0.0)
    k_sum = wp.float64(0.0)
    count = int(0)
    while j < offsets[n + 1]:
        s = indices[j]
        if active[s] != 0:
            h = wp.max(h, wp.float64(half[s]))
            k_sum += wp.float64(stiffness[s])
            count += 1
        j += wp.int64(1)
    gap[i] = type(gap[i])(wp.min(cap, scale * h))
    if secondary:
        if paired:
            secondary_k[i] = type(secondary_k[i])(k_sum / wp.float64(wp.max(1, count)))
        if count == 0:
            # Other, unselected elements may still carry positive mass.
            nodes[i] = -1


@wp.kernel(enable_backward=False)
def sync_active(
    owners: wp.array2d(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    seg_active: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    seg_active[owners[i, 0]] = active[owners[i, 1]]


@wp.func
def clear_friction_slot(
    i: int, j: int, slot_seg_id: wp.array2d(dtype=wp.int32),
    slot_side: wp.array2d(dtype=wp.int32), slot_ft: wp.array2d(dtype=Any),
):
    slot_seg_id[i, j] = -1
    slot_side[i, j] = 0
    slot_ft[i, j] = type(slot_ft[i, j])()


@wp.kernel(enable_backward=False)
def detach_slaves(
    nodes: wp.array(dtype=wp.int32),
    initial_count: wp.array(dtype=wp.int32),
    count: wp.array(dtype=wp.int32),
    active: wp.array(dtype=wp.int32),
    slot_seg_id: wp.array2d(dtype=wp.int32),
    slot_side: wp.array2d(dtype=wp.int32),
    slot_ft: wp.array2d(dtype=Any),
):
    # OpenCourant engine/source/interfaces/interf/check_nodal_state.F:80-103.
    # A standalone point mass had no incident elements to lose.
    i = wp.tid()
    n = nodes[i]
    if n >= 0 and initial_count[i] > 0 and count[n] == 0:
        nodes[i] = -1
    # OpenCourant engine/source/interfaces/interf/check_surface_state.F:166-204.
    # Also invalidate a surviving secondary's history on a deleted facet,
    # including when the current time is outside the force window.
    if slot_seg_id.shape[0] > 0:
        for j in range(4):
            s = slot_seg_id[i, j]
            if nodes[i] < 0 or (s >= 0 and active[s] == 0):
                clear_friction_slot(i, j, slot_seg_id, slot_side, slot_ft)


@lru_cache(maxsize=2)
def get_bounds_kernel(prec: Precision):
    vec = prec.wp_vec3
    scalar = prec.wp_float

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def bounds(
        x: wp.array(dtype=vec),
        v: wp.array(dtype=wp.vec3d),
        predicted: wp.array(dtype=wp.vec3d),
        reference_node: int,
        conn: wp.array2d(dtype=wp.int32),
        seg_active: wp.array(dtype=wp.int32),
        gap: wp.array(dtype=scalar),
        half_thickness: wp.array(dtype=scalar),
        secondary_margin: scalar,
        horizon: wp.array(dtype=scalar),
        lower: wp.array(dtype=wp.vec3f),
        upper: wp.array(dtype=wp.vec3f),
        status: wp.array(dtype=wp.int32),
        wall_bounds: wp.array(dtype=wp.vec2d),
    ):
        s = wp.tid()
        if seg_active[s] == 0:
            # Empty/inverted boxes can poison LBVH centroid normalization.
            lower[s] = wp.vec3f(0.0)
            upper[s] = wp.vec3f(0.0)
            return
        origin = wp.vec3d(x[reference_node])
        drift = v[reference_node]
        lo = wp.vec3d(x[conn[s, 0]]) - origin
        hi = lo
        # Convex shape weights bound the entire swept patch by its vertices.
        # Pad before narrowing, including subtraction/addition and cast error.
        margin = wp.float64(2.0) * wp.float64(gap[s]) + wp.float64(half_thickness[s]) + wp.float64(secondary_margin)
        for a in range(4):
            n = conn[s, a]
            if n >= 0:
                pos = wp.vec3d(x[n]) - origin
                travel = wp.float64(horizon[0]) * (v[n] - drift)
                kick = wp.float64(horizon[0]) * (predicted[n] - predicted[reference_node])
                vertex_margin = margin
                if horizon[0] > scalar(0.0) and wall_bounds.shape[0] > 0:
                    wall = wall_bounds[n]
                    vertex_margin += wall[0] + wp.float64(horizon[0]) * wall[1]
                for k in range(3):
                    size = wp.abs(pos[k]) + wp.abs(travel[k]) + wp.abs(kick[k]) + vertex_margin
                    if not wp.isfinite(size):
                        report_contact_error(status, 9)
                        lower[s] = wp.vec3f(0.0)
                        upper[s] = wp.vec3f(0.0)
                        return
                    pad = vertex_margin + wp.float64(9.5367431640625e-7) * size
                    lo[k] = wp.min(lo[k], pos[k] + wp.min(wp.float64(0.0), wp.min(travel[k], kick[k])) - pad)
                    hi[k] = wp.max(hi[k], pos[k] + wp.max(wp.float64(0.0), wp.max(travel[k], kick[k])) + pad)
        # The refit runs before the next status read. Never submit an
        # invalid box to Warp, even on a step which will be aborted.
        if not wp.isfinite(wp.vec3f(lo)) or not wp.isfinite(wp.vec3f(hi)):
            report_contact_error(status, 9)
            lower[s] = wp.vec3f(0.0)
            upper[s] = wp.vec3f(0.0)
            return
        lower[s] = wp.vec3f(lo)
        upper[s] = wp.vec3f(hi)

    return bounds


@lru_cache(maxsize=2)
def get_initial_separation_kernel(self_contact: bool):
    """Compare the same bilinear/triangular projection before and after coordinate packing."""
    project = get_projection(get_precision("float64"))

    @wp.kernel(module="unique", enable_backward=False, module_options={"fuse_fp": False, "enable_backward": False})
    def check(
        bvh_id: wp.uint64, reference_node: int, conn: wp.array2d(dtype=wp.int32),
        indptr: wp.array(dtype=wp.int64), indices: wp.array(dtype=wp.int32),
        slaves: wp.array(dtype=wp.int32), original: wp.array(dtype=wp.vec3d),
        packed: wp.array(dtype=wp.vec3f), gap: wp.array(dtype=wp.float32),
        original_gap: wp.float64, master_error: wp.vec3d,
        hyperbolic: bool, status: wp.array(dtype=wp.int32),
    ):
        n = slaves[wp.tid()]
        # A material point on a packed patch shifts by a convex combination
        # of its vertex errors. Widen the query by that bound plus this
        # slave's error so both original and packed near pairs are visited.
        point = wp.vec3d(packed[n]) - wp.vec3d(packed[reference_node])
        pad = master_error + wp.abs(wp.vec3d(packed[n]) - original[n])
        lower = wp.vec3f(point - pad)
        upper = wp.vec3f(point + pad)
        if not wp.isfinite(lower) or not wp.isfinite(upper):
            report_contact_error(status, 9)
            return
        query = wp.bvh_query_aabb(bvh_id, lower, upper)
        s = int(0)
        while wp.bvh_query_next(query, s):
            if wp.static(self_contact):
                if incident(indptr, indices, n, s):
                    continue
            a = conn[s, 0]
            b = conn[s, 1]
            c = conn[s, 2]
            d = wp.max(conn[s, 3], 0)
            count = 3 if conn[s, 3] < 0 else 4
            delta, face, weights = project(
                wp.vec3d(packed[n]), wp.vec3d(packed[a]), wp.vec3d(packed[b]),
                wp.vec3d(packed[c]), wp.vec3d(packed[d]), count,
            )
            exact, normal, w = project(original[n], original[a], original[b], original[c], original[d], count)
            # The penalty kernel keeps the packed geometry's projection
            # in double precision through branch selection.
            distance = wp.length(delta)
            before = wp.length(exact)
            # Apply the same float32 singularity rule to both geometries
            # to distinguish genuine cutoff events from packing artifacts.
            zero = wp.float64(0.0)
            cutoff = wp.float64(FLOAT32_CUTOFF) if hyperbolic else zero
            packed_gap = wp.float64(gap[s])
            if (wp.dot(face, face) == zero or wp.dot(normal, normal) == zero
                    or not wp.isfinite(distance) or not wp.isfinite(before)
                    or (before == zero) != (distance == zero)
                    or (before < cutoff * original_gap) != (distance < cutoff * packed_gap)
                    or (before < original_gap) != (distance < packed_gap)):
                report_contact_error(status, 8)
                return

    return check
