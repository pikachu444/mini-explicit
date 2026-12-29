# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Signed facet projections for the two symmetric penalty formulations.

OpenCourant engine/source/interfaces/int24/i24dst3.F:673-740,957-991,1031-1036,1384-1406
and engine/source/interfaces/int25/i25dst3_3.F:150-275,338-349,885-918.
"""

from functools import lru_cache
from typing import Any

import warp as wp

from miniexp.contact._surface_kernels import incident

wp.set_module_options({"fuse_fp": False, "enable_backward": False})

D = wp.float64
Corners = wp.types.matrix(shape=(4, 3), dtype=wp.float64)


@wp.func
def excluded(indptr: wp.array(dtype=wp.int64), indices: wp.array(dtype=wp.int32), n: int, s: int):
    # The host expands the incidence row with all parent vertices, including
    # the nodes opposite a thin skin (starter/source/interfaces/inter3d1/remn_self24.F).
    if indptr.shape[0] == 0:
        return False
    return incident(indptr, indices, n, s)


@wp.func
def _fan(points: Corners, count: int, ids: wp.vec4i):
    # Local coordinates are relative to the secondary. Each triangle is
    # (center, edge start, edge end). For a tri the "center" is vertex 3.
    center = points[2]
    pieces = int(1)
    if count == 4:
        center = D(0.25) * ((points[0] + points[2]) + (points[1] + points[3]))
        pieces = 4
    best = D(0.0)
    best_lo = int(0)
    best_hi = int(0)
    inside = bool(False)
    weights = wp.vec4d()
    normal = wp.vec3d()
    signed = D(0.0)
    for i in range(pieces):
        j = (i + 1) % 4
        b = points[i] - center
        c = points[j] - center
        cross = wp.cross(b, c)
        area = wp.length(cross)
        if area <= D(8.0e-16) * wp.length(b) * wp.length(c) or not wp.isfinite(area):
            return wp.vec3d(), wp.vec4d(), D(0.0), False, D(0.0)
        axis = cross / area
        # Cross products avoid cancellation in normal equations on skewed
        # faces. Only admit an outside foot within arithmetic uncertainty.
        lb = wp.dot(wp.cross(c, center), axis) / area
        lc = wp.dot(wp.cross(center, b), axis) / area
        la = D(1.0) - (lb + lc)
        eps = D(7.105427357601002e-15) * (D(1.0) + wp.length(center) * (wp.length(b) + wp.length(c)) / area)
        valid = wp.min(la, wp.min(lb, lc)) >= -eps
        height = -wp.dot(center, axis)
        distance = wp.abs(height)
        if valid:
            lb = wp.clamp(lb, D(0.0), D(1.0))
            lc = wp.clamp(lc, D(0.0), D(1.0) - lb)
            la = wp.max(D(0.0), D(1.0) - (lb + lc))
        else:
            # Keep the nearest boundary feature. Its eligibility depends
            # on the physical side of the *unoffset* facet.
            first = points[i]
            edge = points[j] - first
            lc = wp.clamp(-wp.dot(first, edge) / wp.dot(edge, edge), D(0.0), D(1.0))
            lb = D(1.0) - lc
            la = D(0.0)
            distance = wp.length(first + lc * edge)
            # On a warped quad the closest point can be on an internal
            # spoke of its fan, including the common centroid itself.
            ub = wp.clamp(-wp.dot(center, b) / wp.dot(b, b), D(0.0), D(1.0))
            uc = wp.clamp(-wp.dot(center, c) / wp.dot(c, c), D(0.0), D(1.0))
            db = wp.length(center + ub * b)
            dc = wp.length(center + uc * c)
            if db < distance or dc < distance:
                lb = ub if db < dc else D(0.0)
                lc = uc if dc <= db else D(0.0)
                la = D(1.0) - (lb + lc)
                distance = wp.min(db, dc)
            # Only the interior of a quad spoke belongs to the face. The
            # other two sides of a triangle are both exterior boundaries.
            if count == 4 and la > eps:
                valid = True
                # A spoke is shared by two fan triangles. Neither plane
                # normal need pass through the closest point on the spoke.
                if distance > D(0.0):
                    height = -distance if height < D(0.0) else distance
                    axis = -(center + lb * b + lc * c) / height
        # A warped fan may have two equally close plane feet with distinct
        # normals. Prefer a valid foot, then its unordered global edge key,
        # so rotating the facet connectivity cannot change the normal.
        lo = wp.min(ids[i], ids[j])
        hi = wp.max(ids[i], ids[j])
        earlier = lo < best_lo or (lo == best_lo and hi < best_hi)
        prefer = (valid and not inside) or (valid == inside and earlier)
        if i == 0 or distance < best or (distance == best and prefer):
            inside = valid
            best = distance
            best_lo = lo
            best_hi = hi
            normal = axis
            signed = height
            weights = wp.vec4d(lb, lc, la, D(0.0))
            if count == 4:
                weights = wp.vec4d(D(0.25) * la)
                weights[i] += lb
                weights[j] += lc
    return normal, weights, signed, inside, best


@wp.func
def _line_foot(points: Corners, count: int, ids: wp.vec4i, line: wp.vec3d):
    # Drop the component along the force line. Barycentric coordinates
    # of the projected origin then locate its physical fan intersection.
    flat = Corners()
    for a in range(count):
        flat[a] = points[a] - wp.dot(points[a], line) * line
    axis, h, unused_h, inside, unused_d = _fan(flat, count, ids)
    return h, inside and wp.dot(axis, line) > D(0.0)


@wp.func
def _physical_foot(points: Corners, count: int, w: wp.vec4d):
    foot = wp.vec3d()
    for a in range(count):
        foot += w[a] * points[a]
    return foot


@lru_cache(maxsize=2)
def get_signed_projection(offset: bool):

    @wp.func
    def project(
        x: wp.array(dtype=Any), n: int, ids: wp.vec4i, nodal_gap: wp.array(dtype=Any),
        secondary_gap: D, normals: wp.array(dtype=wp.vec3d), two_sided: bool,
        bc_mask: wp.array(dtype=wp.int32),
    ):
        count = 3 if ids[3] < 0 else 4
        points = Corners()
        gaps = wp.vec4d()
        largest = D(0.0)
        for a in range(count):
            j = ids[a]
            points[a] = wp.vec3d(x[j]) - wp.vec3d(x[n])
            gaps[a] = secondary_gap + D(nodal_gap[j])
            largest = wp.max(largest, gaps[a])
        axis, w, signed, inside, distance = _fan(points, count, ids)
        side = D(1.0)
        if two_sided and signed < D(0.0):
            side = D(-1.0)
        axis *= side
        signed *= side
        gap = wp.dot(gaps, w)
        if not inside and not two_sided and signed < D(0.0):
            # Under a shared guide or plane-strain constraint, a tilted
            # rim's normal foot may leave every incident face. Intersect
            # along the normal projected into the common free subspace.
            # The actual moving footprint must still contain this foot.
            fixed = bc_mask[n] & 7
            for a in range(count):
                fixed = fixed & bc_mask[ids[a]]
            if fixed > 0 and fixed < 7:
                line = axis
                for k in range(3):
                    if (fixed & (1 << k)) != 0:
                        line[k] = D(0.0)
                line = wp.normalize(line)
                h, intersects = _line_foot(points, count, ids, line)
                if intersects:
                    along = D(0.0)
                    for a in range(count):
                        along -= h[a] * wp.dot(points[a], line)
                    return line, h, along - gap, True, wp.abs(along), largest
        if wp.static(offset):
            if two_sided:
                # The offset footprint may extend beyond the physical rim
                # or leave a wedge inside it. Choose the offset feature first.
                shifted = Corners()
                for a in range(count):
                    direction = normals[ids[a]]
                    if wp.dot(axis, direction) < D(0.0):
                        direction = -direction
                    shifted[a] = points[a] + gaps[a] * direction
                face, w_off, clearance, inside_off, unused = _fan(shifted, count, ids)
                axis = side * face
                clearance *= side
                if not inside_off:
                    # Round the offset boundary about its physical feature.
                    # The force and the reaction share the same radial line.
                    foot = _physical_foot(points, count, w_off)
                    radial = wp.length(foot)
                    if radial > D(0.0):
                        return -foot / radial, w_off, radial - wp.dot(gaps, w_off), True, radial, largest
                    return wp.vec3d(), w_off, clearance, False, radial, largest
                if clearance < D(0.0):
                    # i24for3.F:3452-3466,4469-4490 scatters H_j F. Our
                    # translational work and force must use a common foot
                    # on the midsurface, collinear with the offset normal.
                    w_off, intersects = _line_foot(points, count, ids, face)
                    if not intersects:
                        # The projected fan clamps a missed ray to its nearest
                        # boundary. Keep offset clearance, but rotate the force
                        # through that physical foot to preserve zero moment.
                        foot = _physical_foot(points, count, w_off)
                        axis = -wp.normalize(foot)
                return axis, w_off, clearance, True, distance, largest
        # i25dst3_3.F:170-190 uses radial distance on the front side.
        # Its 45 degree rule at :193-248 bounds a blended normal, never
        # the contact domain. Round the edge in place of sharp clipping.
        if not inside and (two_sided or signed > D(0.0)) and gap > D(0.0) and distance > D(0.0):
            foot = _physical_foot(points, count, w)
            return -foot / distance, w, distance - gap, True, distance, largest
        clearance = signed - gap
        if wp.static(not offset):
            # BB = -signed. Behind the plane use BB, never the unsigned
            # Euclidean distance. The zero-gap branch must admit penetration.
            if signed >= D(0.0):
                clearance = distance - gap
        return axis, w, clearance, inside, distance, largest

    return project
