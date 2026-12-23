# Copyright (C) 2026 mini-explicit contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reusable structured quarter-cylinder hex8 and tet4 mesh generators for Taylor bar benchmark."""

from __future__ import annotations

import numpy as np

from miniexp import (
    JohnsonCookMaterial,
    Model,
    OutputRequest,
    Part,
    SolidProperty,
)


def generate_quarter_cylinder_hex8(
    radius: float = 0.0032,
    length: float = 0.0324,
    n_radial: int = 3,
    n_arc: int = 3,
    n_axial: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a butterfly-grid (O-grid) quarter-cylinder hex8 mesh in +x, +y, +z.

    Symmetry planes: x = 0 and y = 0.
    Impact face: z = 0. Free end: z = length.

    For n_radial = n_arc = 3, n_axial = 36:
      - Cross-section has 3*3 (core) + 2*3*3 (rim) = 27 quads? Wait:
        Standard O-grid quarter disk has:
        - Core square: nr x nr quads mapped smoothly to radius fraction f_core
        - Two outer sectors wrapping +x and +y faces: nr x n_ring quads each
      With core_n = n_radial and ring_n = n_radial:
        27 quads * 36 axial layers = 972 elements (or 6*6 -> 1296? let's compute exact).
      With core_n = 4, ring_n = 2, n_axial = 36:
        (4*4 + 2*4*2) = 32 quads * 36 = 1152 elems.
      With core_n = 3, ring_n = 3, n_axial = 48:
        27 * 48 = 1296 elems!
    """
    # Build 2D O-grid quarter disk (x >= 0, y >= 0) with exact positive Jacobian quads.
    # Topology:
    #   Core: (n_arc + 1) x (n_arc + 1) grid in [0, c] x [0, c]
    #   Right rim: connects core right edge (i = n_arc, j = 0..n_arc) radially to arc theta in [0, pi/4]
    #   Top rim:   connects core top edge   (j = n_arc, i = 0..n_arc) radially to arc theta in [pi/4, pi/2]
    f_core = 0.55
    c = f_core * radius
    # Mild circular bow on core corner so quads are very well shaped
    core_nodes: list[tuple[float, float]] = []
    core_idx = np.zeros((n_arc + 1, n_arc + 1), dtype=np.int32)

    pts_2d: list[tuple[float, float]] = []

    def add_pt(x: float, y: float) -> int:
        idx = len(pts_2d)
        pts_2d.append((float(x), float(y)))
        return idx

    # Core nodes
    for j in range(n_arc + 1):
        eta = j / n_arc  # [0, 1]
        for i in range(n_arc + 1):
            xi = i / n_arc  # [0, 1]
            # Smoothly curve the outer boundary of core toward a circle of radius c
            r_box = max(xi, eta)
            if r_box == 0.0:
                x, y = 0.0, 0.0
            else:
                norm_l2 = np.hypot(xi, eta)
                # Blend square and circle near boundary (alpha=0.55 for clean angles)
                blend = 0.45 * r_box
                s = (1.0 - blend) + blend * (r_box / norm_l2)
                x = c * xi * s
                y = c * eta * s
            core_idx[i, j] = add_pt(x, y)

    quads_2d: list[tuple[int, int, int, int]] = []
    for j in range(n_arc):
        for i in range(n_arc):
            quads_2d.append(
                (core_idx[i, j], core_idx[i + 1, j], core_idx[i + 1, j + 1], core_idx[i, j + 1])
            )

    # Outer rim: Right sector (theta from 0 to pi/4), starting from core right edge
    right_idx = np.zeros((n_radial + 1, n_arc + 1), dtype=np.int32)
    right_idx[0, :] = core_idx[n_arc, :]
    corner_arc_nodes = np.zeros(n_radial + 1, dtype=np.int32)
    corner_arc_nodes[0] = core_idx[n_arc, n_arc]

    for kr in range(1, n_radial + 1):
        t = kr / n_radial
        for j in range(n_arc + 1):
            x0, y0 = pts_2d[core_idx[n_arc, j]]
            theta = (np.pi / 4.0) * (j / n_arc)
            x1 = radius * np.cos(theta)
            y1 = radius * np.sin(theta)
            x = (1.0 - t) * x0 + t * x1
            y = (1.0 - t) * y0 + t * y1
            idx = add_pt(x, y)
            right_idx[kr, j] = idx
            if j == n_arc:
                corner_arc_nodes[kr] = idx

    for kr in range(n_radial):
        for j in range(n_arc):
            quads_2d.append(
                (
                    right_idx[kr, j],
                    right_idx[kr + 1, j],
                    right_idx[kr + 1, j + 1],
                    right_idx[kr, j + 1],
                )
            )

    # Outer rim: Top sector (theta from pi/2 down to pi/4), starting from core top edge
    top_idx = np.zeros((n_radial + 1, n_arc + 1), dtype=np.int32)
    top_idx[0, :] = core_idx[:, n_arc]
    for kr in range(1, n_radial + 1):
        t = kr / n_radial
        top_idx[kr, n_arc] = corner_arc_nodes[kr]
        for i in range(n_arc):
            x0, y0 = pts_2d[core_idx[i, n_arc]]
            theta = (np.pi / 2.0) - (np.pi / 4.0) * (i / n_arc)
            x1 = radius * np.cos(theta)
            y1 = radius * np.sin(theta)
            x = (1.0 - t) * x0 + t * x1
            y = (1.0 - t) * y0 + t * y1
            top_idx[kr, i] = add_pt(x, y)

    for kr in range(n_radial):
        for i in range(n_arc):
            # Counter-clockwise orientation in (+x, +y):
            # (i, kr) -> (i+1, kr) -> (i+1, kr+1) -> (i, kr+1)
            quads_2d.append(
                (
                    top_idx[kr, i],
                    top_idx[kr, i + 1],
                    top_idx[kr + 1, i + 1],
                    top_idx[kr + 1, i],
                )
            )

    pts_2d_arr = np.asarray(pts_2d, dtype=np.float64)
    n2d = pts_2d_arr.shape[0]
    zs = np.linspace(0.0, length, n_axial + 1)

    nodes_3d = np.zeros(((n_axial + 1) * n2d, 3), dtype=np.float64)
    for k, z in enumerate(zs):
        s = k * n2d
        nodes_3d[s : s + n2d, 0] = pts_2d_arr[:, 0]
        nodes_3d[s : s + n2d, 1] = pts_2d_arr[:, 1]
        nodes_3d[s : s + n2d, 2] = z

    conn = np.zeros((n_axial * len(quads_2d), 8), dtype=np.int32)
    e = 0
    for k in range(n_axial):
        b0 = k * n2d
        b1 = (k + 1) * n2d
        for q0, q1, q2, q3 in quads_2d:
            conn[e, 0] = b0 + q0
            conn[e, 1] = b0 + q1
            conn[e, 2] = b0 + q2
            conn[e, 3] = b0 + q3
            conn[e, 4] = b1 + q0
            conn[e, 5] = b1 + q1
            conn[e, 6] = b1 + q2
            conn[e, 7] = b1 + q3
            e += 1

    # Verify all 2D quads are positively oriented (CCW)
    for e_i in range(len(quads_2d)):
        p = nodes_3d[conn[e_i, :4], :2]
        cross = (p[1, 0] - p[0, 0]) * (p[3, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[3, 0] - p[0, 0])
        if cross <= 0.0:
            raise RuntimeError(f"Inverted 2D quad at index {e_i}: cross={cross}")

    return nodes_3d, conn


def hex_layer_prism_to_tet4(nodes: np.ndarray, hexes: np.ndarray) -> np.ndarray:
    """Split an extruded quad grid into conformal tetrahedra without new nodes.

    Dompierre's ordered prism split connects the lower copy of the smaller
    vertex ID to the upper copy of the larger ID on every vertical face.
    The layer offset preserves the global 2D ordering, even at sector seams.
    """
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    bottom = hexes[:, triangles].reshape(-1, 3)
    top = hexes[:, triangles + 4].reshape(-1, 3)
    order = np.argsort(bottom, axis=1)
    a, b, c = np.take_along_axis(bottom, order, axis=1).T
    u, v, w = np.take_along_axis(top, order, axis=1).T
    tets = np.stack([(a, b, c, w), (a, b, w, v), (a, u, v, w)], axis=2)
    conn = np.ascontiguousarray(tets.transpose(1, 2, 0).reshape(-1, 4), dtype=np.int32)

    def six_volumes() -> np.ndarray:
        p, q, r, s = (nodes[col] for col in conn.T)
        return np.einsum("ij,ij->i", q - p, np.cross(r - p, s - p))

    # Correct winding only after choosing diagonals, preserving all face sets.
    flip = six_volumes() < 0
    conn[flip, 1:3] = conn[flip, 2:0:-1]
    volumes = six_volumes()
    if not np.all(np.isfinite(volumes) & (volumes > 0)):
        raise ValueError("Prism split produced a non-positive or non-finite tetrahedron")
    return conn


def generate_quarter_cylinder_tet4(
    radius: float = 0.0032, length: float = 0.0324,
    n_radial: int = 3, n_arc: int = 3, n_axial: int = 36,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate six conformal tetrahedra per O-grid hexahedron."""
    nodes, hexes = generate_quarter_cylinder_hex8(radius, length, n_radial, n_arc, n_axial)
    return nodes, hex_layer_prism_to_tet4(nodes, hexes)


def build_taylor_bar_tet4_model(
    n_radial: int = 3, n_arc: int = 3, n_axial: int = 48,
    q1_quad: float = 1.5, q2_lin: float = 0.06,
    t_end: float = 8.0e-5, cfl: float = 0.9, output_dir: str | None = None,
) -> Model:
    """Copper impact on the same nodes, with constant-strain tetrahedra."""
    nodes, conn = generate_quarter_cylinder_tet4(n_radial=n_radial, n_arc=n_arc, n_axial=n_axial)
    prop = SolidProperty(1, name="solid_tet4", itetra4=1000, q1_quad=q1_quad, q2_lin=q2_lin)
    return _build_impact_model(nodes, conn, "tet4", prop, t_end, cfl, output_dir)


def build_taylor_bar_model(
    n_radial: int = 3,
    n_arc: int = 3,
    n_axial: int = 48,
    hg_visc: float = 0.05,
    hg_stiff: float = 0.15,
    q1_quad: float = 1.5,
    q2_lin: float = 0.06,
    t_end: float = 8.0e-5,
    cfl: float = 0.9,
    output_dir: str | None = None,
) -> Model:
    """Build the Abaqus/Issue #1 Taylor bar model (copper rod, quarter symmetry).

    Parameters from Issue #1 §6.1:
      L = 32.4 mm, R = 3.2 mm, v0 = -227 m/s
      E = 110 GPa, nu = 0.3, rho = 8970 kg/m^3, sigma_y = 314 MPa (perfect plasticity)
      t_end = 80 us
    """
    nodes, conn = generate_quarter_cylinder_hex8(
        radius=0.0032,
        length=0.0324,
        n_radial=n_radial,
        n_arc=n_arc,
        n_axial=n_axial,
    )

    prop = SolidProperty(
        1, name="solid_hex8", hg_visc=hg_visc, hg_stiff=hg_stiff, q1_quad=q1_quad, q2_lin=q2_lin,
    )
    return _build_impact_model(nodes, conn, "hex8", prop, t_end, cfl, output_dir)


def _build_impact_model(
    nodes: np.ndarray, conn: np.ndarray, family: str, prop: SolidProperty,
    t_end: float, cfl: float, output_dir: str | None,
) -> Model:
    m = Model(title="taylor_bar_copper")
    nidx = m.add_nodes(nodes)
    m.add_material(
        JohnsonCookMaterial(
            mat_id=1,
            name="copper_epp",
            rho=8970.0,
            E=110.0e9,
            nu=0.3,
            A=314.0e6,
            B=0.0,
            n=1.0,
            C=0.0,
            eps0_dot=1.0,
        )
    )
    m.add_property(prop)
    m.add_part(Part(part_id=1, name="rod", material_id=1, property_id=1))
    m.add_elements(family, part_id=1, conn=conn)

    # Symmetry planes
    sym_x = np.where(np.abs(nodes[:, 0]) < 1e-10)[0].astype(np.int32)
    sym_y = np.where(np.abs(nodes[:, 1]) < 1e-10)[0].astype(np.int32)
    m.add_bc(sym_x, fix_x=True)
    m.add_bc(sym_y, fix_y=True)

    # Initial velocity vz = -227 m/s
    m.add_inivel(nidx, vx=0.0, vy=0.0, vz=-227.0)

    # Rigid frictionless wall at z = 0, normal +z
    m.add_rwall(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), friction=0.0)

    m.output = OutputRequest(
        t_end=t_end,
        cfl=cfl,
        dt_history=2.0e-6,
        dt_vtk=1.0e-5 if output_dir else None,
        output_dir=output_dir,
    )
    return m


def _generate_circular_ogrid_hex8(
    radius: float = 0.0032,
    length: float = 0.0324,
    n_radial: int = 6,
    n_arc: int = 3,
    n_axial: int = 60,
    f_core: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a smooth elliptical-core O-grid quarter-cylinder with uniform rim thickness."""
    c = f_core * radius
    core_idx = np.zeros((n_arc + 1, n_arc + 1), dtype=np.int32)
    pts_2d: list[tuple[float, float]] = []

    def add_pt(x: float, y: float) -> int:
        idx = len(pts_2d)
        pts_2d.append((float(x), float(y)))
        return idx

    # Smooth elliptical mapping of [0, 1]^2 onto quarter disk of radius c
    for j in range(n_arc + 1):
        eta = j / n_arc
        for i in range(n_arc + 1):
            xi = i / n_arc
            x = c * xi * float(np.sqrt(max(0.0, 1.0 - 0.5 * eta * eta)))
            y = c * eta * float(np.sqrt(max(0.0, 1.0 - 0.5 * xi * xi)))
            core_idx[i, j] = add_pt(x, y)

    quads_2d: list[tuple[int, int, int, int]] = []
    for j in range(n_arc):
        for i in range(n_arc):
            quads_2d.append(
                (core_idx[i, j], core_idx[i + 1, j], core_idx[i + 1, j + 1], core_idx[i, j + 1])
            )

    # Outer rim: Right sector (theta from 0 to pi/4)
    right_idx = np.zeros((n_radial + 1, n_arc + 1), dtype=np.int32)
    right_idx[0, :] = core_idx[n_arc, :]
    corner_arc_nodes = np.zeros(n_radial + 1, dtype=np.int32)
    corner_arc_nodes[0] = core_idx[n_arc, n_arc]
    for kr in range(1, n_radial + 1):
        t = kr / n_radial
        for j in range(n_arc + 1):
            x0, y0 = pts_2d[core_idx[n_arc, j]]
            theta = float(np.arctan2(y0, x0))
            x1, y1 = radius * float(np.cos(theta)), radius * float(np.sin(theta))
            idx = add_pt((1.0 - t) * x0 + t * x1, (1.0 - t) * y0 + t * y1)
            right_idx[kr, j] = idx
            if j == n_arc:
                corner_arc_nodes[kr] = idx
    for kr in range(n_radial):
        for j in range(n_arc):
            quads_2d.append(
                (
                    right_idx[kr, j],
                    right_idx[kr + 1, j],
                    right_idx[kr + 1, j + 1],
                    right_idx[kr, j + 1],
                )
            )

    # Outer rim: Top sector (theta from pi/2 down to pi/4)
    top_idx = np.zeros((n_radial + 1, n_arc + 1), dtype=np.int32)
    top_idx[0, :] = core_idx[:, n_arc]
    for kr in range(1, n_radial + 1):
        t = kr / n_radial
        top_idx[kr, n_arc] = corner_arc_nodes[kr]
        for i in range(n_arc):
            x0, y0 = pts_2d[core_idx[i, n_arc]]
            theta = float(np.arctan2(y0, x0))
            x1, y1 = radius * float(np.cos(theta)), radius * float(np.sin(theta))
            top_idx[kr, i] = add_pt((1.0 - t) * x0 + t * x1, (1.0 - t) * y0 + t * y1)
    for kr in range(n_radial):
        for i in range(n_arc):
            quads_2d.append(
                (
                    top_idx[kr, i],
                    top_idx[kr, i + 1],
                    top_idx[kr + 1, i + 1],
                    top_idx[kr + 1, i],
                )
            )

    pts_2d_arr = np.asarray(pts_2d, dtype=np.float64)
    n2d = pts_2d_arr.shape[0]
    zs = np.linspace(0.0, length, n_axial + 1)

    nodes_3d = np.zeros(((n_axial + 1) * n2d, 3), dtype=np.float64)
    for k, z in enumerate(zs):
        s = k * n2d
        nodes_3d[s : s + n2d, 0] = pts_2d_arr[:, 0]
        nodes_3d[s : s + n2d, 1] = pts_2d_arr[:, 1]
        nodes_3d[s : s + n2d, 2] = z

    conn = np.zeros((n_axial * len(quads_2d), 8), dtype=np.int32)
    e = 0
    for k in range(n_axial):
        b0 = k * n2d
        b1 = (k + 1) * n2d
        for q0, q1, q2, q3 in quads_2d:
            conn[e, 0] = b0 + q0
            conn[e, 1] = b0 + q1
            conn[e, 2] = b0 + q2
            conn[e, 3] = b0 + q3
            conn[e, 4] = b1 + q0
            conn[e, 5] = b1 + q1
            conn[e, 6] = b1 + q2
            conn[e, 7] = b1 + q3
            e += 1

    # Verify all 2D quads are positively oriented (CCW)
    for e_i in range(len(quads_2d)):
        p = nodes_3d[conn[e_i, :4], :2]
        cross = (p[1, 0] - p[0, 0]) * (p[3, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[3, 0] - p[0, 0])
        if cross <= 0.0:
            raise RuntimeError(f"Inverted 2D circular O-grid quad at index {e_i}: cross={cross}")

    return nodes_3d, conn


def build_taylor_bar_abaqus_model(
    n_radial: int = 6,
    n_arc: int = 3,
    n_axial: int = 60,
    f_core: float = 0.35,
    hg_visc: float = 0.05,
    hg_stiff: float = 0.15,
    q1_quad: float = 1.5,
    q2_lin: float = 0.06,
    t_end: float = 8.0e-5,
    cfl: float = 0.9,
    output_dir: str | None = None,
) -> tuple[Model, int, int]:
    """Build the Abaqus 1.3.10-matched 2,700-element Taylor bar model.

    Differs from `build_taylor_bar_model` (1,296-elem rigid-wall OpenCourant deck)
    to match the official Abaqus 3D C3D8R specification:
      - 2,700 hex8 elements on a smooth circular O-grid: (3*3 + 2*3*6) * 60 = 2,700
      - Symmetry planes: x = 0 (fix_x), y = 0 (fix_y)
      - Impact face: z = 0 fixed axially (fix_z=True), NO rigid wall
      - Initial velocity vz = -227 m/s applied ONLY to z > 0 nodes

    Returns (model, edge_y_node_idx, top_center_node_idx), where:
      - edge_y_node_idx is at (0, R0, 0) (Abaqus Table 2 node 91 equivalent)
      - top_center_node_idx is at (0, 0, L0)
    """
    radius = 0.0032
    length = 0.0324
    nodes, conn = _generate_circular_ogrid_hex8(
        radius=radius,
        length=length,
        n_radial=n_radial,
        n_arc=n_arc,
        n_axial=n_axial,
        f_core=f_core,
    )

    m = Model(title="taylor_bar_abaqus_2700")
    m.add_nodes(nodes)
    m.add_material(
        JohnsonCookMaterial(
            mat_id=1,
            name="copper_epp",
            rho=8970.0,
            E=110.0e9,
            nu=0.3,
            A=314.0e6,
            B=0.0,
            n=1.0,
            C=0.0,
            eps0_dot=1.0,
        )
    )
    m.add_property(
        SolidProperty(
            prop_id=1,
            name="solid_hex8",
            hg_visc=hg_visc,
            hg_stiff=hg_stiff,
            q1_quad=q1_quad,
            q2_lin=q2_lin,
        )
    )
    m.add_part(Part(part_id=1, name="rod", material_id=1, property_id=1))
    m.add_elements("hex8", part_id=1, conn=conn)

    sym_x = np.where(np.abs(nodes[:, 0]) < 1e-10)[0].astype(np.int32)
    sym_y = np.where(np.abs(nodes[:, 1]) < 1e-10)[0].astype(np.int32)
    base_z = np.where(np.abs(nodes[:, 2]) < 1e-12)[0].astype(np.int32)
    moving = np.where(nodes[:, 2] > 1e-12)[0].astype(np.int32)

    m.add_bc(sym_x, fix_x=True)
    m.add_bc(sym_y, fix_y=True)
    m.add_bc(base_z, fix_z=True)
    m.add_inivel(moving, vx=0.0, vy=0.0, vz=-227.0)

    edge_y_dist = np.linalg.norm(nodes - np.array([0.0, radius, 0.0]), axis=1)
    edge_y_idx = int(np.argmin(edge_y_dist))
    if edge_y_dist[edge_y_idx] > 1e-9:
        raise RuntimeError(f"Could not locate (0, R0, 0) node; min dist={edge_y_dist[edge_y_idx]}")

    top_c_dist = np.linalg.norm(nodes - np.array([0.0, 0.0, length]), axis=1)
    top_c_idx = int(np.argmin(top_c_dist))
    if top_c_dist[top_c_idx] > 1e-9:
        raise RuntimeError(f"Could not locate (0, 0, L0) node; min dist={top_c_dist[top_c_idx]}")

    m.output = OutputRequest(
        t_end=t_end,
        cfl=cfl,
        dt_history=2.0e-6,
        dt_vtk=1.0e-5 if output_dir else None,
        output_dir=output_dir,
    )
    return m, edge_y_idx, top_c_idx
