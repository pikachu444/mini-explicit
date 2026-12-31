# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed shell features on the unshifted triangular fan.

OpenCourant starter/source/interfaces/inter3d1/i25neigh.F:805-818 defines
Iedge=1 on free borders. A fan spoke is internal to the represented face,
never a perimeter history key. See engine/source/interfaces/int25/i25dst3e.F.
"""

from typing import Any

import warp as wp

from miniexp.contact._edge_geometry import closest_points
from miniexp.contact._penalty_kernels import _contains, _nodes
from miniexp.contact._shell_separation import _triangle
from miniexp.contact._status import STATUS_CONTACT_EDGE, report_contact_error
from miniexp.contact._symmetric_projection import Corners, _fan, _physical_foot

wp.set_module_options({"fuse_fp": False, "enable_backward": False})
D = wp.float64
_BARY_EPS = wp.constant(D(7.105427357601002e-15))
_LENGTH_EPS = wp.constant(D(1.4210854715202004e-14))


@wp.struct
class Foot:
    distance: D
    avg_axis: wp.vec3d
    unit_axis: wp.vec3d
    a: wp.vec4d
    b: wp.vec4d
    ga: Corners
    gb: Corners
    edge_mask: int
    tolerance: D
    count: int
    rank: int


@wp.func
def _local_corners(x: wp.array(dtype=Any), ids: wp.vec4i, n: int, origin: wp.vec3d):
    points = Corners()
    for i in range(n):
        points[i] = wp.vec3d(x[ids[i]]) - origin
    return points


@wp.func
def _diameter(points: Corners, n: int):
    longest = D(0.0)
    for i in range(n):
        for j in range(i):
            longest = wp.max(longest, wp.length_sq(points[i] - points[j]))
    return wp.sqrt(longest)


@wp.func
def _convex_plane(points: Corners):
    # Cyclic relabeling preserves both the diagonal cross and the set of
    # tests. Use the target's own scale so a distant or much larger source
    # cannot flatten a resolved crease.
    normal = wp.normalize(wp.cross(points[2] - points[0], points[3] - points[1]))
    tolerance = _LENGTH_EPS * _diameter(points, 4)
    for j in range(4):
        u = points[(j + 1) % 4] - points[j]
        v = points[(j + 3) % 4] - points[j]
        if wp.abs(wp.dot(u, normal)) > tolerance or wp.dot(wp.cross(u, v), normal) <= D(0.0):
            return wp.vec3d()
    return normal


@wp.func
def _consider(best: Foot, d: D, axis: wp.vec3d, a: wp.vec4d, b: wp.vec4d,
              bit: int, rank: int, collect: bool):
    if not collect:
        if best.count == 0 or d < best.distance:
            best.distance = d
            best.count = 1
        return best

    # Compare to the fixed minimum, never to the last accepted witness.
    # Distinct normals at a crease still own all tied perimeter histories.
    if wp.abs(d - best.distance) <= best.tolerance:
        best.edge_mask = best.edge_mask | bit
        if best.count == 0 or rank > best.rank:
            best.a = a
            best.b = b
            best.avg_axis = axis
            best.ga = wp.outer(a, axis)
            best.gb = wp.outer(b, axis)
            best.count = 1
            best.rank = rank
        elif rank == best.rank:
            best.count += 1
            best.a += a
            best.b += b
            best.avg_axis += axis
            best.ga += wp.outer(a, axis)
            best.gb += wp.outer(b, axis)
    return best


@wp.func
def _basis(i: int):
    if i == 4:
        return wp.vec4d(D(0.25))
    # Assign every lane. A sparse indexed write into a default-constructed
    # loop temporary can retain earlier iterations in generated CUDA.
    return wp.vec4d(D(i == 0), D(i == 1), D(i == 2), D(i == 3))


@wp.func
def _point(points: Corners, i: int):
    if i == 4:
        return D(0.25) * ((points[0] + points[2]) + (points[1] + points[3]))
    return points[i]


@wp.func
def _descends_along_edge(
    src: Corners, n: int, i: int, tri: Corners, bary: wp.vec4d, tolerance: D,
):
    # An endpoint near a grazing crossing can miss the minimum by O(angle²)
    # in distance but O(angle) in direction. At an open triangle edge v,
    # project each outgoing segment u perpendicular to v before testing the
    # distance derivative. Cross products avoid subtracting parallel vectors.
    for j in range(3):
        k = (j + 1) % 3
        if bary[j] > _BARY_EPS and bary[(j + 2) % 3] <= _BARY_EPS:
            v = tri[k] - tri[j]
            r = wp.cross(v, -tri[j])
            for side in range(2):
                neighbor = (i + n - 1) % n if side == 0 else (i + 1) % n
                u = src[neighbor] - src[i]
                if bary[k] <= _BARY_EPS:
                    # At a target vertex the full outgoing direction is feasible.
                    if wp.dot(-tri[j], u) < -tolerance * wp.length(u):
                        return True
                else:
                    c = wp.cross(v, u)
                    if wp.dot(r, c) < -tolerance * wp.length(v) * wp.length(c):
                        return True
    return False


@wp.func
def _descends_from_spoke(points: Corners, center: wp.vec3d, spoke: int, weight: D, tolerance: D):
    # Coordinates are relative to the source. Moving the target q towards
    # a corner p decreases half the squared distance if q.(p-q) < 0.
    # At the common center all four rays are feasible. Else only the two
    # adjacent triangles meet the spoke, including at its outer endpoint.
    tangent = points[spoke] - center
    q = center + weight * tangent
    for j in range(4):
        if weight <= _BARY_EPS or j == (spoke + 1) % 4 or j == (spoke + 3) % 4:
            ray = points[j] - q
            if weight > _BARY_EPS and weight < D(1.0) - _BARY_EPS:
                # Both directions along an open spoke are feasible. Test
                # the perpendicular descent so the same length tolerance
                # applies here and when comparing physical feet.
                ray = wp.cross(wp.cross(tangent, ray), tangent)
            if wp.dot(q, ray) < -tolerance * wp.length(ray):
                return True
    return False


@wp.func
def _vertices(
    src: Corners, target: Corners, n: int, dst: wp.vec4i, reverse: bool,
    best: Foot, collect: bool, status: wp.array(dtype=int),
):
    ns = 3 if n == 3 else 5
    nd = 3 if dst[3] < 0 else 4
    pieces = 1 if nd == 3 else 4
    plane = wp.vec3d()
    if collect and nd == 4:
        plane = _convex_plane(target)
    unique = wp.length_sq(plane) > D(0.0)
    for i in range(ns):
        points = Corners()
        origin = _point(src, i)
        for j in range(nd):
            points[j] = target[j] - origin
        h = _basis(i)
        feet = Corners()
        seen = int(0)
        residual = D(-1.0)
        nearest_weights = wp.vec4d()
        nearest_axis = wp.vec3d()
        nearest_rank = int(0)
        nearest_distance = D(0.0)
        for k in range(pieces):
            # Use only the closed single-triangle projection. A quad-wide
            # _fan call would discard tied feet by dense node number.
            tri = _triangle(points, nd, k)
            normal, bary, signed, inside, d = _fan(tri, 3, dst)
            if not wp.isfinite(normal) or wp.length_sq(normal) == D(0.0) or not wp.isfinite(d):
                report_contact_error(status, 8)
                continue
            if collect and wp.abs(d - best.distance) > best.tolerance:
                continue
            w = bary
            if nd == 4:
                if collect and wp.min(bary[0], bary[1]) <= _BARY_EPS:
                    spoke = k if bary[0] > bary[1] else (k + 1) % 4
                    weight = wp.max(bary[0], bary[1])
                    if _descends_from_spoke(points, tri[2], spoke, weight, best.tolerance):
                        continue
                w = wp.vec4d(D(0.25) * bary[2])
                w[k] += bary[0]
                w[(k + 1) % 4] += bary[1]
            # Remove roundoff support on unrelated nodes, then restore unity.
            for j in range(nd):
                if wp.abs(w[j]) <= _BARY_EPS:
                    w[j] = D(0.0)
            w = w / (w[0] + w[1] + w[2] + w[3])
            q = _physical_foot(points, nd, w)
            if collect and nd == 4 and not unique:
                # A plane foot and its neighboring spoke projection can
                # coincide within length uncertainty even when their local
                # barycentric classifications differ. Keep distinct crease feet.
                duplicate = bool(False)
                for j in range(seen):
                    if wp.length(q - feet[j]) <= best.tolerance:
                        duplicate = True
                if duplicate:
                    continue
                feet[seen] = q
                seen += 1
            axis = -wp.normalize(q)
            rank = 1 if i == 4 else 3
            if collect and i != 4:
                if _descends_along_edge(src, n, i, tri, bary, best.tolerance):
                    rank = 0
            if unique:
                # A convex planar set has one nearest point per source.
                # Adding the common squared gap can round away the in-plane
                # residual. At equal residuals preserve any feasible descent.
                r = wp.length_sq(wp.cross(q, plane))
                if residual < D(0.0) or r < residual or (r == residual and rank < nearest_rank):
                    residual = r
                    nearest_weights = w
                    nearest_axis = axis
                    nearest_rank = rank
                    nearest_distance = d
            elif reverse:
                best = _consider(best, d, -axis, w, h, 0, rank, collect)
            else:
                best = _consider(best, d, axis, h, w, 0, rank, collect)
        if residual >= D(0.0):
            if reverse:
                best = _consider(best, nearest_distance, -nearest_axis, nearest_weights, h, 0, nearest_rank, collect)
            else:
                best = _consider(best, nearest_distance, nearest_axis, h, nearest_weights, 0, nearest_rank, collect)
    return best


@wp.func
def eligible(a: int, b: int, split: int, conn: wp.array2d(dtype=int)):
    if split == 0:
        if a <= b:
            return False
        first = _nodes(conn, a)
        for j in range(4):
            if conn[b, j] >= 0 and _contains(first, conn[b, j]):
                return False
        return True
    return a >= split and b < split


@wp.func
def _segment(points: Corners, i: int, n: int):
    start = i % n
    end = (i + 1) % n if i < n else 4
    return _point(points, start), _point(points, end), _basis(start), _basis(end)


@wp.func
def _rim_descends(points: Corners, n: int, i: int, weight: D, axis: wp.vec3d, tolerance: D):
    # The segment solve covers motion along the rim. Test the adjacent
    # triangle too. At an endpoint the neighboring triangle also contributes
    # its outgoing rim, which can descend even when the center recedes.
    end = (i + 1) % n
    inward = _point(points, (i + 2) % 3 if n == 3 else 4)
    if wp.dot(axis, (inward - points[end]) - weight * (points[i] - points[end])) < -tolerance:
        return True
    if n == 4:
        if weight <= _BARY_EPS and wp.dot(axis, points[(i + 2) % n] - points[end]) < -tolerance:
            return True
        if weight >= D(1.0) - _BARY_EPS and wp.dot(axis, points[(i + 3) % n] - points[i]) < -tolerance:
            return True
    return False


@wp.func
def classify(
    x: wp.array(dtype=Any), a: int, b: int, conn: wp.array2d(dtype=int),
    edges: wp.array2d(dtype=int), free: wp.array(dtype=int), status: wp.array(dtype=int),
):
    first = _nodes(conn, a)
    second = _nodes(conn, b)
    na = 3 if first[3] < 0 else 4
    nb = 3 if second[3] < 0 else 4
    sa = 3 if na == 3 else 8
    sb = 3 if nb == 3 else 8
    # Form both centroids only after removing the same translation.
    # Otherwise a rounded world-space centroid can win the minimum alone.
    origin = wp.vec3d(x[first[0]])
    left = _local_corners(x, first, na, origin)
    right = _local_corners(x, second, nb, origin)
    best = Foot()
    # Use a dynamic loop so Warp emits the feature search only once.
    phase = int(0)
    while phase < 2:
        collect = phase == 1
        if collect:
            scale = wp.max(_diameter(left, na), _diameter(right, nb))
            # Geometry operations above and below are binary64 even for packed x.
            best.tolerance = _LENGTH_EPS * wp.max(scale, best.distance)
            best.count = 0
        for i in range(sa):
            ea = edges[a, i % na]
            if i < na and free[ea] == 0:
                continue
            a0, a1, ha0, ha1 = _segment(left, i, na)
            for j in range(sb):
                eb = edges[b, j % nb]
                if j < nb and free[eb] == 0:
                    continue
                b0, b1, hb0, hb1 = _segment(right, j, nb)
                u, v, axis, d = closest_points(a0, a1, b0, b1)
                # A parallel overlap has two extremal projections. Its midpoint
                # commutes with rigid motions, unlike a world-coordinate ordering.
                da = a0 - a1
                db = b0 - b1
                if wp.length_sq(wp.cross(da, db)) == D(0.0):
                    s = wp.dot(b0 - a1, da) / wp.length_sq(da)
                    t = wp.dot(b1 - a1, da) / wp.length_sq(da)
                    lo = wp.max(D(0.0), wp.min(s, t))
                    hi = wp.min(D(1.0), wp.max(s, t))
                    if hi > lo:
                        u = (lo + hi) * D(0.5)
                        v = wp.clamp(wp.dot((a1 - b1) + u * da, db) / wp.length_sq(db), D(0.0), D(1.0))
                ha = u * ha0 + (D(1.0) - u) * ha1
                hb = v * hb0 + (D(1.0) - v) * hb1
                rim = i < na and j < nb
                bit = int(0)
                if rim and collect and wp.abs(d - best.distance) <= best.tolerance:
                    # Rank and history require the same stationary rim pair.
                    if (not _rim_descends(left, na, i, u, axis, best.tolerance)
                            and not _rim_descends(right, nb, j, v, -axis, best.tolerance)):
                        bit = 1 << (4 * i + j)
                best = _consider(best, d, axis, ha, hb, bit, 2 if bit != 0 else 0, collect)
        best = _vertices(left, right, na, second, False, best, collect, status)
        best = _vertices(right, left, nb, first, True, best, collect, status)
        phase += 1
    if best.count > 0:
        best.a = best.a / D(best.count)
        best.b = best.b / D(best.count)
        # The Clarke gradient averages each complete w_i*n. Normalizing
        # it would increase work along a crease. Only kinematics and the
        # separation certificate need a unit direction.
        best.ga = best.ga / D(best.count)
        best.gb = best.gb / D(best.count)
        best.avg_axis = best.avg_axis / D(best.count)
        if wp.length_sq(best.avg_axis) <= _BARY_EPS * _BARY_EPS and best.distance > D(0.0):
            report_contact_error(status, STATUS_CONTACT_EDGE)
        best.unit_axis = wp.normalize(best.avg_axis)
    return best
