"""Immediate-mode batched 3D DebugDraw renderer (lines, rays, axes, boxes, spheres, colliders)."""

import math
from typing import List, Optional, Sequence, Tuple, Union, TYPE_CHECKING

import moderngl
import numpy as np

from .math3d import normalize3
from .raycast import Ray

if TYPE_CHECKING:
    from .scene.node import Node3D
    from .scene.scene import Scene

DEBUG_LINE_VERT = """
#version 330 core

in vec3 in_pos;
in vec4 in_color;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec4 v_color;

void main() {
    v_color = in_color;
    gl_Position = u_proj * u_view * vec4(in_pos, 1.0);
}
"""

DEBUG_LINE_FRAG = """
#version 330 core

in vec4 v_color;
out vec4 frag_color;

void main() {
    frag_color = v_color;
}
"""


def _rgba(color: Sequence[float]) -> Tuple[float, float, float, float]:
    if len(color) == 3:
        return (float(color[0]), float(color[1]), float(color[2]), 1.0)
    return (float(color[0]), float(color[1]), float(color[2]), float(color[3]))


def _xform_point(pt: Sequence[float], matrix: Optional[np.ndarray]) -> np.ndarray:
    p = np.asarray(pt, dtype=np.float32)
    if matrix is None:
        return p
    return (matrix[:3, :3] @ p + matrix[:3, 3]).astype(np.float32)


class DebugDraw:
    """Immediate-mode 3D debug wireframe/gizmo renderer batched into a single dynamic VBO.

    Supports both depth-tested lines (default) and X-ray overlay lines (`depth_test=False`).
    Automatically rendered and cleared each frame by SceneRenderer right before the 2D UI pass.
    """

    def __init__(self, ctx: moderngl.Context, initial_capacity: int = 4096):
        self.ctx = ctx
        self.program = ctx.program(vertex_shader=DEBUG_LINE_VERT, fragment_shader=DEBUG_LINE_FRAG)
        self._capacity = max(initial_capacity, 256)
        self._vbo = ctx.buffer(reserve=self._capacity * 7 * 4, dynamic=True)
        self._vao = ctx.vertex_array(self.program, [(self._vbo, "3f 4f", "in_pos", "in_color")])
        self._depth_floats: List[float] = []
        self._xray_floats: List[float] = []

    def clear(self) -> None:
        self._depth_floats.clear()
        self._xray_floats.clear()

    def _bucket(self, depth_test: bool) -> List[float]:
        return self._depth_floats if depth_test else self._xray_floats

    def line(
        self,
        start: Sequence[float],
        end: Sequence[float],
        color: Sequence[float] = (1.0, 0.90, 0.25, 1.0),
        depth_test: bool = True,
    ) -> None:
        r, g, b, a = _rgba(color)
        buf = self._bucket(depth_test)
        buf.extend(
            (
                float(start[0]), float(start[1]), float(start[2]), r, g, b, a,
                float(end[0]), float(end[1]), float(end[2]), r, g, b, a,
            )
        )

    def ray(
        self,
        origin_or_ray: Union[Ray, Sequence[float]],
        direction: Optional[Sequence[float]] = None,
        length: float = 10.0,
        color: Sequence[float] = (1.0, 0.35, 0.35, 1.0),
        depth_test: bool = True,
    ) -> None:
        if isinstance(origin_or_ray, Ray):
            orig = origin_or_ray.origin
            d = origin_or_ray.direction
        else:
            orig = np.asarray(origin_or_ray, dtype=np.float32)
            d = normalize3(direction if direction is not None else (0.0, 0.0, -1.0))
        end = orig + d * float(length)
        self.line(orig, end, color=color, depth_test=depth_test)

    def cross(
        self,
        point: Sequence[float],
        size: float = 0.14,
        color: Sequence[float] = (1.0, 0.95, 0.30, 1.0),
        depth_test: bool = True,
    ) -> None:
        px, py, pz = float(point[0]), float(point[1]), float(point[2])
        s = float(size)
        self.line((px - s, py, pz), (px + s, py, pz), color=color, depth_test=depth_test)
        self.line((px, py - s, pz), (px, py + s, pz), color=color, depth_test=depth_test)
        self.line((px, py, pz - s), (px, py, pz + s), color=color, depth_test=depth_test)

    def axes(
        self,
        origin: Sequence[float] = (0.0, 0.0, 0.0),
        size: float = 1.0,
        matrix: Optional[np.ndarray] = None,
        depth_test: bool = True,
    ) -> None:
        """Draw RGB X/Y/Z coordinate axes at `origin` or transformed by `matrix`."""
        s = float(size)
        o = _xform_point(origin, matrix)
        ox = np.asarray(origin, dtype=np.float32)
        px = _xform_point(ox + np.array([s, 0.0, 0.0], dtype=np.float32), matrix)
        py = _xform_point(ox + np.array([0.0, s, 0.0], dtype=np.float32), matrix)
        pz = _xform_point(ox + np.array([0.0, 0.0, s], dtype=np.float32), matrix)
        self.line(o, px, color=(1.0, 0.25, 0.25, 1.0), depth_test=depth_test)
        self.line(o, py, color=(0.25, 1.0, 0.35, 1.0), depth_test=depth_test)
        self.line(o, pz, color=(0.30, 0.60, 1.0, 1.0), depth_test=depth_test)

    def aabb(
        self,
        box_min: Sequence[float],
        box_max: Sequence[float],
        color: Sequence[float] = (0.25, 1.0, 0.55, 0.95),
        depth_test: bool = True,
    ) -> None:
        bmin = np.asarray(box_min, dtype=np.float32)
        bmax = np.asarray(box_max, dtype=np.float32)
        center = (bmin + bmax) * 0.5
        size = bmax - bmin
        self.box(center=center, size=size, matrix=None, color=color, depth_test=depth_test)

    def box(
        self,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        size: Sequence[float] = (1.0, 1.0, 1.0),
        matrix: Optional[np.ndarray] = None,
        color: Sequence[float] = (0.25, 1.0, 0.55, 0.95),
        depth_test: bool = True,
    ) -> None:
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        hx, hy, hz = float(size[0]) * 0.5, float(size[1]) * 0.5, float(size[2]) * 0.5
        corners = [
            _xform_point((cx - hx, cy - hy, cz - hz), matrix),
            _xform_point((cx + hx, cy - hy, cz - hz), matrix),
            _xform_point((cx + hx, cy + hy, cz - hz), matrix),
            _xform_point((cx - hx, cy + hy, cz - hz), matrix),
            _xform_point((cx - hx, cy - hy, cz + hz), matrix),
            _xform_point((cx + hx, cy - hy, cz + hz), matrix),
            _xform_point((cx + hx, cy + hy, cz + hz), matrix),
            _xform_point((cx - hx, cy + hy, cz + hz), matrix),
        ]
        edges = (
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        )
        for a, b in edges:
            self.line(corners[a], corners[b], color=color, depth_test=depth_test)

    def sphere(
        self,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        radius: float = 0.5,
        matrix: Optional[np.ndarray] = None,
        color: Sequence[float] = (0.30, 0.92, 1.0, 0.95),
        segments: int = 28,
        depth_test: bool = True,
    ) -> None:
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        r = float(radius)
        n = max(int(segments), 8)
        step = (2.0 * math.pi) / n
        for plane in range(3):
            prev = None
            for i in range(n + 1):
                ang = i * step
                c, s = math.cos(ang) * r, math.sin(ang) * r
                if plane == 0:
                    pt = _xform_point((cx + c, cy + s, cz), matrix)
                elif plane == 1:
                    pt = _xform_point((cx + c, cy, cz + s), matrix)
                else:
                    pt = _xform_point((cx, cy + c, cz + s), matrix)
                if prev is not None:
                    self.line(prev, pt, color=color, depth_test=depth_test)
                prev = pt

    def plane(
        self,
        center: Sequence[float] = (0.0, 0.0, 0.0),
        normal: Sequence[float] = (0.0, 1.0, 0.0),
        half_size: Tuple[float, float] = (5.0, 5.0),
        matrix: Optional[np.ndarray] = None,
        color: Sequence[float] = (0.55, 0.78, 1.0, 0.65),
        depth_test: bool = True,
    ) -> None:
        c = np.asarray(center, dtype=np.float32)
        n = normalize3(normal)
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(n[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        u = normalize3(np.cross(ref, n)) * float(half_size[0])
        v = normalize3(np.cross(n, u)) * float(half_size[1])
        p0 = _xform_point(c - u - v, matrix)
        p1 = _xform_point(c + u - v, matrix)
        p2 = _xform_point(c + u + v, matrix)
        p3 = _xform_point(c - u + v, matrix)
        self.line(p0, p1, color=color, depth_test=depth_test)
        self.line(p1, p2, color=color, depth_test=depth_test)
        self.line(p2, p3, color=color, depth_test=depth_test)
        self.line(p3, p0, color=color, depth_test=depth_test)
        # Short normal arrow at center
        p_mid = _xform_point(c, matrix)
        p_tip = _xform_point(c + n * 0.45, matrix)
        self.line(p_mid, p_tip, color=color, depth_test=depth_test)

    def collider(
        self,
        node: "Node3D",
        color: Optional[Sequence[float]] = None,
        depth_test: bool = True,
    ) -> None:
        if node.collider is None or not node.collider.enabled:
            return
        if color is not None:
            node.collider.draw_debug(self, node.world_matrix, color=_rgba(color), depth_test=depth_test)
        else:
            node.collider.draw_debug(self, node.world_matrix, depth_test=depth_test)

    def all_colliders(
        self,
        scene: "Scene",
        selected_node: Optional["Node3D"] = None,
        hovered_node: Optional["Node3D"] = None,
        depth_test: bool = True,
    ) -> None:
        """Draw debug wireframes for every enabled collider in `scene`."""
        for node in scene.world.walk(include_hidden=False):
            if node.collider is None or not node.collider.enabled:
                continue
            if node is selected_node:
                self.collider(node, color=(1.0, 0.85, 0.20, 1.0), depth_test=False)
                self.axes(size=0.85, matrix=node.world_matrix, depth_test=False)
            elif node is hovered_node:
                self.collider(node, color=(0.45, 0.96, 1.0, 0.95), depth_test=depth_test)
            else:
                self.collider(node, color=(0.25, 0.90, 0.50, 0.55), depth_test=depth_test)

    def _upload_and_draw(self, floats: List[float]) -> None:
        vert_count = len(floats) // 7
        if vert_count <= 0:
            return
        if vert_count > self._capacity:
            self._capacity = max(vert_count, self._capacity * 2)
            self._vao.release()
            self._vbo.release()
            self._vbo = self.ctx.buffer(reserve=self._capacity * 7 * 4, dynamic=True)
            self._vao = self.ctx.vertex_array(
                self.program, [(self._vbo, "3f 4f", "in_pos", "in_color")]
            )
        arr = np.asarray(floats, dtype=np.float32)
        self._vbo.write(arr.tobytes())
        self._vao.render(moderngl.LINES, vertices=vert_count)

    def render(self, view_bytes: bytes, proj_bytes: bytes, auto_clear: bool = True) -> None:
        if not self._depth_floats and not self._xray_floats:
            return
        self.program["u_view"].write(view_bytes)
        self.program["u_proj"].write(proj_bytes)

        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.ctx.disable(moderngl.CULL_FACE)
        self.ctx.depth_mask = False

        if self._depth_floats:
            self.ctx.enable(moderngl.DEPTH_TEST)
            self.ctx.depth_func = "<="
            self._upload_and_draw(self._depth_floats)

        if self._xray_floats:
            self.ctx.disable(moderngl.DEPTH_TEST)
            self._upload_and_draw(self._xray_floats)

        self.ctx.depth_mask = True
        self.ctx.depth_func = "<"
        if auto_clear:
            self.clear()

    def release(self) -> None:
        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._vbo is not None:
            self._vbo.release()
            self._vbo = None
        if self.program is not None:
            self.program.release()
            self.program = None
