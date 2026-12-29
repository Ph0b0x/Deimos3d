"""3D Raycasting, analytical intersection helpers, and lightweight Node3D colliders."""

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np

from .math3d import normalize3

if TYPE_CHECKING:
    from .debug_draw import DebugDraw
    from .scene.node import Node3D


@dataclass
class Ray:
    """3D ray defined by an origin point and a unit direction vector."""

    origin: np.ndarray
    direction: np.ndarray

    def __post_init__(self):
        self.origin = np.asarray(self.origin, dtype=np.float32)
        self.direction = normalize3(self.direction)

    def point_at(self, t: float) -> np.ndarray:
        return (self.origin + self.direction * float(t)).astype(np.float32)


@dataclass
class RaycastHit:
    """Result of a ray intersecting a scene node or collider."""

    node: Optional["Node3D"]
    distance: float
    point: np.ndarray
    normal: np.ndarray
    collider: Optional["Collider"] = None


@dataclass
class OverlapResult:
    """Result of two colliders overlapping (push-out normal points from node_b toward node_a)."""

    node_a: Optional["Node3D"]
    node_b: Optional["Node3D"]
    normal: np.ndarray
    penetration: float
    point: np.ndarray


def screen_to_ray(
    screen_x: float,
    screen_y: float,
    win_w: int,
    win_h: int,
    view: np.ndarray,
    proj: np.ndarray,
) -> Ray:
    """Unproject 2D window pixel coordinates (top-left origin) into a world-space 3D Ray."""
    w = max(float(win_w), 1.0)
    h = max(float(win_h), 1.0)
    ndc_x = (2.0 * float(screen_x)) / w - 1.0
    ndc_y = 1.0 - (2.0 * float(screen_y)) / h

    inv_vp = np.linalg.inv((proj @ view).astype(np.float64))
    near_clip = np.array([ndc_x, ndc_y, -1.0, 1.0], dtype=np.float64)
    far_clip = np.array([ndc_x, ndc_y, 1.0, 1.0], dtype=np.float64)

    near_w = inv_vp @ near_clip
    far_w = inv_vp @ far_clip
    near_pos = near_w[:3] / (near_w[3] if abs(near_w[3]) > 1e-9 else 1.0)
    far_pos = far_w[:3] / (far_w[3] if abs(far_w[3]) > 1e-9 else 1.0)

    return Ray(
        origin=near_pos.astype(np.float32),
        direction=(far_pos - near_pos).astype(np.float32),
    )


def ray_intersect_plane(
    ray: Ray,
    plane_point: Sequence[float],
    plane_normal: Sequence[float],
    double_sided: bool = True,
) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """Intersect a ray with an infinite plane. Returns (distance, hit_point, hit_normal) or None."""
    p0 = np.asarray(plane_point, dtype=np.float32)
    n = normalize3(plane_normal)
    denom = float(np.dot(ray.direction, n))
    if abs(denom) < 1e-6:
        return None
    if not double_sided and denom > 0.0:
        return None
    t = float(np.dot(p0 - ray.origin, n)) / denom
    if t < 1e-5:
        return None
    hit_n = -n if denom > 0.0 else n
    return t, ray.point_at(t), hit_n


def ray_intersect_sphere(
    ray: Ray,
    center: Sequence[float],
    radius: float,
) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """Intersect a ray with a sphere. Returns (distance, hit_point, hit_normal) or None."""
    c = np.asarray(center, dtype=np.float32)
    r = float(radius)
    oc = ray.origin - c
    b = float(np.dot(oc, ray.direction))
    c_term = float(np.dot(oc, oc)) - r * r
    disc = b * b - c_term
    if disc < 0.0:
        return None
    sq = math.sqrt(disc)
    t = -b - sq
    if t < 1e-5:
        t = -b + sq
        if t < 1e-5:
            return None
    pt = ray.point_at(t)
    n = normalize3(pt - c)
    if float(np.dot(n, ray.direction)) > 0.0:
        n = -n
    return t, pt, n


def _slab_intersect_local(
    origin: np.ndarray,
    direction: np.ndarray,
    box_min: np.ndarray,
    box_max: np.ndarray,
) -> Optional[Tuple[float, np.ndarray]]:
    """Local-space slab AABB test supporting unnormalized `direction`. Returns (t, local_normal)."""
    t_near = -1e30
    t_far = 1e30
    near_axis = -1
    near_sign = 0.0
    far_axis = -1
    far_sign = 0.0

    for i in range(3):
        d = float(direction[i])
        o = float(origin[i])
        bmin = float(box_min[i])
        bmax = float(box_max[i])
        if abs(d) < 1e-8:
            if o < bmin or o > bmax:
                return None
            continue
        inv_d = 1.0 / d
        t1 = (bmin - o) * inv_d
        t2 = (bmax - o) * inv_d
        s1, s2 = -1.0, 1.0
        if t1 > t2:
            t1, t2 = t2, t1
            s1, s2 = s2, s1
        if t1 > t_near:
            t_near = t1
            near_axis = i
            near_sign = s1
        if t2 < t_far:
            t_far = t2
            far_axis = i
            far_sign = s2
        if t_near > t_far:
            return None

    if t_far < 1e-5:
        return None

    n = np.zeros(3, dtype=np.float32)
    if t_near >= 1e-5:
        t = t_near
        if near_axis >= 0:
            n[near_axis] = near_sign
    else:
        t = t_far
        if far_axis >= 0:
            n[far_axis] = -far_sign
    return float(t), n


def ray_intersect_aabb(
    ray: Ray,
    box_min: Sequence[float],
    box_max: Sequence[float],
) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """Intersect a ray with a world-space AABB. Returns (distance, hit_point, hit_normal) or None."""
    bmin = np.asarray(box_min, dtype=np.float32)
    bmax = np.asarray(box_max, dtype=np.float32)
    res = _slab_intersect_local(ray.origin, ray.direction, bmin, bmax)
    if res is None:
        return None
    t, n = res
    return t, ray.point_at(t), n


def _transform_ray_to_local(
    ray: Ray, world_matrix: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Transform a world ray into local space without normalizing local direction so `t` stays world-space."""
    try:
        inv_m = np.linalg.inv(world_matrix.astype(np.float64))
    except np.linalg.LinAlgError:
        return None
    o4 = inv_m @ np.array([ray.origin[0], ray.origin[1], ray.origin[2], 1.0], dtype=np.float64)
    d4 = inv_m @ np.array([ray.direction[0], ray.direction[1], ray.direction[2], 0.0], dtype=np.float64)
    return o4[:3].astype(np.float32), d4[:3].astype(np.float32), inv_m[:3, :3].astype(np.float32)


def _plane_tangent_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = normalize3(normal)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(n[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    u = normalize3(np.cross(ref, n))
    v = normalize3(np.cross(n, u))
    return u, v


class Collider:
    """Base lightweight picking/collision volume attachable to any Node3D."""

    def __init__(
        self,
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        enabled: bool = True,
        layer: int = 0,
    ):
        self.center = np.asarray(center, dtype=np.float32)
        self.enabled = enabled
        self.layer = layer

    def intersect(
        self, ray: Ray, world_matrix: np.ndarray
    ) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
        raise NotImplementedError

    def draw_debug(
        self,
        debug: "DebugDraw",
        world_matrix: np.ndarray,
        color: Tuple[float, float, float, float] = (0.25, 1.0, 0.55, 0.9),
        depth_test: bool = True,
    ) -> None:
        raise NotImplementedError


class SphereCollider(Collider):
    """Sphere collider in node-local space (supports translation, rotation, and scale)."""

    def __init__(
        self,
        radius: float = 0.5,
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        enabled: bool = True,
        layer: int = 0,
    ):
        super().__init__(center=center, enabled=enabled, layer=layer)
        self.radius = float(radius)

    def intersect(
        self, ray: Ray, world_matrix: np.ndarray
    ) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
        xf = _transform_ray_to_local(ray, world_matrix)
        if xf is None:
            return None
        lo, ld, inv_rot = xf
        oc = lo - self.center
        a = float(np.dot(ld, ld))
        if a < 1e-10:
            return None
        b = float(np.dot(oc, ld))
        c = float(np.dot(oc, oc)) - self.radius * self.radius
        disc = b * b - a * c
        if disc < 0.0:
            return None
        sq = math.sqrt(disc)
        t = (-b - sq) / a
        if t < 1e-5:
            t = (-b + sq) / a
            if t < 1e-5:
                return None
        local_hit = lo + ld * t
        local_n = normalize3(local_hit - self.center)
        world_n = normalize3(inv_rot.T @ local_n)
        if float(np.dot(world_n, ray.direction)) > 0.0:
            world_n = -world_n
        return float(t), ray.point_at(t), world_n

    def draw_debug(
        self,
        debug: "DebugDraw",
        world_matrix: np.ndarray,
        color: Tuple[float, float, float, float] = (0.30, 0.92, 1.0, 0.9),
        depth_test: bool = True,
    ) -> None:
        debug.sphere(
            center=self.center,
            radius=self.radius * 1.008,
            matrix=world_matrix,
            color=color,
            depth_test=depth_test,
        )


class BoxCollider(Collider):
    """Local-space AABB collider (exact Oriented Bounding Box under node rotation & scale)."""

    def __init__(
        self,
        size: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        enabled: bool = True,
        layer: int = 0,
    ):
        super().__init__(center=center, enabled=enabled, layer=layer)
        self.size = np.asarray(size, dtype=np.float32)

    @property
    def half_extents(self) -> np.ndarray:
        return self.size * 0.5

    def intersect(
        self, ray: Ray, world_matrix: np.ndarray
    ) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
        xf = _transform_ray_to_local(ray, world_matrix)
        if xf is None:
            return None
        lo, ld, inv_rot = xf
        he = self.half_extents
        res = _slab_intersect_local(lo, ld, self.center - he, self.center + he)
        if res is None:
            return None
        t, local_n = res
        world_n = normalize3(inv_rot.T @ local_n)
        return float(t), ray.point_at(t), world_n

    def draw_debug(
        self,
        debug: "DebugDraw",
        world_matrix: np.ndarray,
        color: Tuple[float, float, float, float] = (0.25, 1.0, 0.55, 0.9),
        depth_test: bool = True,
    ) -> None:
        debug.box(
            center=self.center,
            size=self.size * 1.008,
            matrix=world_matrix,
            color=color,
            depth_test=depth_test,
        )


class PlaneCollider(Collider):
    """Bounded or infinite plane collider in node-local space (great for ground picking)."""

    def __init__(
        self,
        normal: Tuple[float, float, float] = (0.0, 1.0, 0.0),
        center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        half_size: Optional[Tuple[float, float]] = None,
        double_sided: bool = True,
        enabled: bool = True,
        layer: int = 0,
    ):
        super().__init__(center=center, enabled=enabled, layer=layer)
        self.normal = normalize3(normal)
        self.half_size = half_size
        self.double_sided = double_sided

    def intersect(
        self, ray: Ray, world_matrix: np.ndarray
    ) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
        xf = _transform_ray_to_local(ray, world_matrix)
        if xf is None:
            return None
        lo, ld, inv_rot = xf
        denom = float(np.dot(ld, self.normal))
        if abs(denom) < 1e-6:
            return None
        if not self.double_sided and denom > 0.0:
            return None
        t = float(np.dot(self.center - lo, self.normal)) / denom
        if t < 1e-5:
            return None
        local_hit = lo + ld * t
        if self.half_size is not None:
            u, v = _plane_tangent_basis(self.normal)
            rel = local_hit - self.center
            if abs(float(np.dot(rel, u))) > self.half_size[0]:
                return None
            if abs(float(np.dot(rel, v))) > self.half_size[1]:
                return None
        local_n = -self.normal if denom > 0.0 else self.normal
        world_n = normalize3(inv_rot.T @ local_n)
        return float(t), ray.point_at(t), world_n

    def draw_debug(
        self,
        debug: "DebugDraw",
        world_matrix: np.ndarray,
        color: Tuple[float, float, float, float] = (0.55, 0.78, 1.0, 0.65),
        depth_test: bool = True,
    ) -> None:
        hs = self.half_size if self.half_size is not None else (5.0, 5.0)
        debug.plane(
            center=self.center,
            normal=self.normal,
            half_size=hs,
            matrix=world_matrix,
            color=color,
            depth_test=depth_test,
        )


# =============================================================================
# Collider-vs-Collider Overlap & Bounding Helpers (Game Physics / Triggers)
# =============================================================================
def world_sphere_of(collider: Collider, world_matrix: np.ndarray) -> Tuple[np.ndarray, float]:
    """Compute world-space bounding sphere `(center, radius)` for a Collider."""
    center_w = (world_matrix[:3, :3] @ collider.center + world_matrix[:3, 3]).astype(np.float32)
    scales = np.linalg.norm(world_matrix[:3, :3], axis=0)
    max_s = float(np.max(scales))
    if isinstance(collider, SphereCollider):
        return center_w, collider.radius * max_s
    if isinstance(collider, BoxCollider):
        he = collider.half_extents * scales
        return center_w, float(np.linalg.norm(he))
    return center_w, 1e4


def world_aabb_of(collider: Collider, world_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute tight world-space AABB `(box_min, box_max)` for a Collider."""
    center_w = (world_matrix[:3, :3] @ collider.center + world_matrix[:3, 3]).astype(np.float32)
    if isinstance(collider, SphereCollider):
        max_s = float(np.max(np.linalg.norm(world_matrix[:3, :3], axis=0)))
        r = collider.radius * max_s
        ext = np.array([r, r, r], dtype=np.float32)
        return center_w - ext, center_w + ext
    if isinstance(collider, BoxCollider):
        he = collider.half_extents
        abs_m = np.abs(world_matrix[:3, :3])
        ext = (abs_m @ he).astype(np.float32)
        return center_w - ext, center_w + ext
    if isinstance(collider, PlaneCollider):
        hs = collider.half_size if collider.half_size is not None else (50.0, 50.0)
        u, v = _plane_tangent_basis(collider.normal)
        ext_local = np.abs(u) * hs[0] + np.abs(v) * hs[1] + np.abs(collider.normal) * 0.02
        ext = (np.abs(world_matrix[:3, :3]) @ ext_local).astype(np.float32)
        return center_w - ext, center_w + ext
    return center_w - 0.5, center_w + 0.5


def overlap_sphere_sphere(
    c1: Sequence[float], r1: float, c2: Sequence[float], r2: float
) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
    """Test two spheres. Returns `(normal_from_2_to_1, penetration, contact_point)` or None."""
    p1 = np.asarray(c1, dtype=np.float32)
    p2 = np.asarray(c2, dtype=np.float32)
    diff = p1 - p2
    dist2 = float(np.dot(diff, diff))
    rsum = float(r1) + float(r2)
    if dist2 >= rsum * rsum:
        return None
    dist = math.sqrt(dist2)
    if dist > 1e-6:
        n = (diff / dist).astype(np.float32)
    else:
        n = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    pen = rsum - dist
    pt = (p2 + n * (float(r2) - pen * 0.5)).astype(np.float32)
    return n, pen, pt


def overlap_aabb_aabb(
    min1: Sequence[float], max1: Sequence[float], min2: Sequence[float], max2: Sequence[float]
) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
    """Test two world-space AABBs. Returns `(push_normal_2_to_1, penetration, contact_point)` or None."""
    a0, a1 = np.asarray(min1, dtype=np.float32), np.asarray(max1, dtype=np.float32)
    b0, b1 = np.asarray(min2, dtype=np.float32), np.asarray(max2, dtype=np.float32)
    ov = np.minimum(a1, b1) - np.maximum(a0, b0)
    if np.any(ov <= 0.0):
        return None
    axis = int(np.argmin(ov))
    pen = float(ov[axis])
    ca = (a0 + a1) * 0.5
    cb = (b0 + b1) * 0.5
    n = np.zeros(3, dtype=np.float32)
    n[axis] = 1.0 if ca[axis] >= cb[axis] else -1.0
    pt = ((np.maximum(a0, b0) + np.minimum(a1, b1)) * 0.5).astype(np.float32)
    return n, pen, pt


def overlap_sphere_aabb(
    center: Sequence[float], radius: float, box_min: Sequence[float], box_max: Sequence[float]
) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
    """Test sphere vs AABB. Returns `(normal_from_box_to_sphere, penetration, contact_point)` or None."""
    c = np.asarray(center, dtype=np.float32)
    b0 = np.asarray(box_min, dtype=np.float32)
    b1 = np.asarray(box_max, dtype=np.float32)
    r = float(radius)
    closest = np.clip(c, b0, b1)
    diff = c - closest
    dist2 = float(np.dot(diff, diff))
    if dist2 >= r * r:
        return None
    dist = math.sqrt(dist2)
    if dist > 1e-6:
        n = (diff / dist).astype(np.float32)
        pen = r - dist
        return n, pen, closest.astype(np.float32)
    # Sphere center is inside the AABB: push out along shallowest face
    d_lo = c - b0
    d_hi = b1 - c
    margins = np.concatenate((d_lo, d_hi))
    idx = int(np.argmin(margins))
    n = np.zeros(3, dtype=np.float32)
    if idx < 3:
        n[idx] = -1.0
    else:
        n[idx - 3] = 1.0
    pen = float(margins[idx]) + r
    return n, pen, closest.astype(np.float32)


def _overlap_sphere_obb(
    sphere_center: np.ndarray, sphere_radius: float, box: BoxCollider, box_world: np.ndarray
) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
    """Exact Sphere vs rotated/scaled BoxCollider (OBB) overlap test."""
    try:
        inv_m = np.linalg.inv(box_world.astype(np.float64))
    except np.linalg.LinAlgError:
        return None
    sc4 = inv_m @ np.array([sphere_center[0], sphere_center[1], sphere_center[2], 1.0], dtype=np.float64)
    local_c = sc4[:3].astype(np.float32)
    he = box.half_extents
    local_closest = np.clip(local_c, box.center - he, box.center + he)
    world_closest = (box_world[:3, :3] @ local_closest + box_world[:3, 3]).astype(np.float32)
    diff = sphere_center - world_closest
    dist2 = float(np.dot(diff, diff))
    r = float(sphere_radius)
    if dist2 >= r * r:
        return None
    dist = math.sqrt(dist2)
    if dist > 1e-6:
        n = (diff / dist).astype(np.float32)
        return n, r - dist, world_closest
    # Center inside box -> push along local nearest face
    d_lo = local_c - (box.center - he)
    d_hi = (box.center + he) - local_c
    margins = np.concatenate((d_lo, d_hi))
    idx = int(np.argmin(margins))
    ln = np.zeros(3, dtype=np.float32)
    if idx < 3:
        ln[idx] = -1.0
    else:
        ln[idx - 3] = 1.0
    wn = normalize3(inv_m[:3, :3].T.astype(np.float32) @ ln)
    return wn, r, world_closest


def colliders_overlap(node_a: "Node3D", node_b: "Node3D") -> Optional[OverlapResult]:
    """Test whether two Node3Ds with enabled colliders overlap in world space."""
    ca, cb = node_a.collider, node_b.collider
    if ca is None or cb is None or not ca.enabled or not cb.enabled:
        return None

    ma, mb = node_a.world_matrix, node_b.world_matrix
    if isinstance(ca, SphereCollider) and isinstance(cb, SphereCollider):
        c1, r1 = world_sphere_of(ca, ma)
        c2, r2 = world_sphere_of(cb, mb)
        res = overlap_sphere_sphere(c1, r1, c2, r2)
    elif isinstance(ca, SphereCollider) and isinstance(cb, BoxCollider):
        c1, r1 = world_sphere_of(ca, ma)
        res = _overlap_sphere_obb(c1, r1, cb, mb)
    elif isinstance(ca, BoxCollider) and isinstance(cb, SphereCollider):
        c2, r2 = world_sphere_of(cb, mb)
        r_inv = _overlap_sphere_obb(c2, r2, ca, ma)
        res = (-r_inv[0], r_inv[1], r_inv[2]) if r_inv is not None else None
    else:
        min1, max1 = world_aabb_of(ca, ma)
        min2, max2 = world_aabb_of(cb, mb)
        res = overlap_aabb_aabb(min1, max1, min2, max2)

    if res is None:
        return None
    n, pen, pt = res
    return OverlapResult(node_a=node_a, node_b=node_b, normal=n, penetration=pen, point=pt)
