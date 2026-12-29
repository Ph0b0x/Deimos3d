"""Reusable procedural 3D geometry primitives (plane, grid, cube, sphere, boxes, starfield)."""

import math
from typing import Tuple

import numpy as np


def create_plane(size: float = 10.0, subdivisions: int = 8) -> np.ndarray:
    """Create a horizontal XZ ground plane at y=0 with layout (pos3, normal3, uv2)."""
    half = size * 0.5
    n = max(int(subdivisions), 1)
    verts = []
    for i in range(n):
        u0, u1 = i / n, (i + 1) / n
        x0, x1 = -half + u0 * size, -half + u1 * size
        for j in range(n):
            v0, v1 = j / n, (j + 1) / n
            z0, z1 = -half + v0 * size, -half + v1 * size
            p00 = (x0, 0.0, z0, 0.0, 1.0, 0.0, u0, v0)
            p10 = (x1, 0.0, z0, 0.0, 1.0, 0.0, u1, v0)
            p11 = (x1, 0.0, z1, 0.0, 1.0, 0.0, u1, v1)
            p01 = (x0, 0.0, z1, 0.0, 1.0, 0.0, u0, v1)
            # CCW when viewed from +Y
            verts.extend([p00, p01, p11, p00, p11, p10])
    return np.array(verts, dtype=np.float32)


def create_grid(size: float = 10.0, divisions: int = 10) -> np.ndarray:
    """Create line-segment vertices (pos3) for an XZ reference grid at y=0."""
    half = size * 0.5
    n = max(int(divisions), 1)
    pts = []
    for i in range(n + 1):
        t = -half + (i / n) * size
        pts.extend([(t, 0.0, -half), (t, 0.0, half)])
        pts.extend([(-half, 0.0, t), (half, 0.0, t)])
    return np.array(pts, dtype=np.float32)


def create_cube(size: float = 1.0) -> np.ndarray:
    """Create a CCW outward-facing cube centered at origin with layout (pos3, normal3, uv2)."""
    h = size * 0.5
    faces = [
        ((0, 0, 1), [(-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h)]),
        ((0, 0, -1), [(h, -h, -h), (-h, -h, -h), (-h, h, -h), (h, h, -h)]),
        ((1, 0, 0), [(h, -h, h), (h, -h, -h), (h, h, -h), (h, h, h)]),
        ((-1, 0, 0), [(-h, -h, -h), (-h, -h, h), (-h, h, h), (-h, h, -h)]),
        ((0, 1, 0), [(-h, h, h), (h, h, h), (h, h, -h), (-h, h, -h)]),
        ((0, -1, 0), [(-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h)]),
    ]
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    verts = []
    for (nx, ny, nz), quad in faces:
        for idx in (0, 1, 2, 0, 2, 3):
            px, py, pz = quad[idx]
            u, v = uvs[idx]
            verts.append((px, py, pz, nx, ny, nz, u, v))
    return np.array(verts, dtype=np.float32)


def create_uv_sphere(
    radius: float = 1.0, stacks: int = 40, slices: int = 64, include_uv: bool = False
) -> np.ndarray:
    """Create a CCW outward-facing UV sphere with layout (pos3, normal3[, uv2])."""
    verts = []
    for i in range(stacks):
        phi0 = math.pi * i / stacks
        phi1 = math.pi * (i + 1) / stacks
        v0, v1 = 1.0 - (i / stacks), 1.0 - ((i + 1) / stacks)
        for j in range(slices):
            theta0 = 2.0 * math.pi * j / slices
            theta1 = 2.0 * math.pi * (j + 1) / slices
            u0, u1 = j / slices, (j + 1) / slices

            def pt(phi, theta, u, v):
                sp, cp = math.sin(phi), math.cos(phi)
                st, ct = math.sin(theta), math.cos(theta)
                nx, ny, nz = sp * ct, cp, sp * st
                if include_uv:
                    return (nx * radius, ny * radius, nz * radius, nx, ny, nz, u, v)
                return (nx * radius, ny * radius, nz * radius, nx, ny, nz)

            p00 = pt(phi0, theta0, u0, v0)
            p10 = pt(phi1, theta0, u0, v1)
            p11 = pt(phi1, theta1, u1, v1)
            p01 = pt(phi0, theta1, u1, v0)

            if i > 0:
                verts.extend([p00, p01, p11])
            if i < stacks - 1:
                verts.extend([p00, p11, p10])
    return np.array(verts, dtype=np.float32)


def build_box_mesh(
    center: Tuple[float, float, float],
    size: Tuple[float, float, float],
    color: Tuple[float, float, float],
    emissive: float = 0.0,
) -> list:
    """Return list of (px, py, pz, nx, ny, nz, r, g, b, emissive) vertices for a CCW box."""
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    r, g, b = color
    faces = [
        ((0, 0, 1), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ((1, 0, 0), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
        ((-1, 0, 0), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
        ((0, 1, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    out = []
    for (nx, ny, nz), quad in faces:
        p0, p1, p2, p3 = [(cx + x, cy + y, cz + z) for (x, y, z) in quad]
        for tri in ((p0, p1, p2), (p0, p2, p3)):
            for px, py, pz in tri:
                out.append((px, py, pz, nx, ny, nz, r, g, b, emissive))
    return out


def create_starfield(count: int = 1800, seed: int = 777, radius: float = 48.0) -> np.ndarray:
    """Create uniformly distributed sky-sphere stars with layout (pos3, color3, size1)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1.0, 1.0, count)
    theta = rng.uniform(0.0, 2.0 * math.pi, count)
    s = np.sqrt(1.0 - u * u)
    pos = np.column_stack((s * np.cos(theta), u, s * np.sin(theta))) * radius

    tint = rng.uniform(0.0, 1.0, count)
    r = np.where(tint > 0.7, 1.0, 0.80 + 0.20 * tint)
    g = 0.85 + 0.15 * rng.uniform(0.0, 1.0, count)
    b = np.where(tint < 0.3, 1.0, 0.80 + 0.20 * (1.0 - tint))
    brightness = rng.uniform(0.35, 1.0, count) ** 1.4
    size = rng.uniform(1.2, 3.2, count)
    return np.column_stack((pos, r * brightness, g * brightness, b * brightness, size)).astype(
        np.float32
    )
