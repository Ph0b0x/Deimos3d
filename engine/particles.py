"""GPU-rendered Particle System: vectorized NumPy simulation + single-batch HDR point-sprite billboards."""

import math
from typing import Optional, Sequence, Tuple

import moderngl
import numpy as np

from .math3d import mat4_identity, normalize3, to_gl_bytes
from .scene.entities import RenderableNode
from .scene.mesh import Material, Mesh
from .scene.transform import Transform

PARTICLE_VERT = """
#version 330 core

in vec3 in_pos;
in vec4 in_color;
in float in_size;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_proj_scale;

out vec4 v_color;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    vec4 view_pos = u_view * world;
    v_color = in_color;
    gl_Position = u_proj * view_pos;
    float dist = max(-view_pos.z, 0.12);
    gl_PointSize = clamp((in_size * u_proj_scale) / dist, 1.5, 160.0);
}
"""

PARTICLE_FRAG = """
#version 330 core

in vec4 v_color;
uniform int u_shape;  // 0=glow, 1=spark, 2=smoke

out vec4 frag_color;

void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;
    float r = sqrt(r2);

    float mask = 1.0;
    if (u_shape == 1) {
        // Sharp glowing spark core + crisp halo
        float core = exp(-r2 * 8.0);
        float halo = pow(max(1.0 - r, 0.0), 2.4) * 0.65;
        mask = clamp(core + halo, 0.0, 1.0);
    } else if (u_shape == 2) {
        // Soft cloud/smoke puff
        mask = pow(max(1.0 - r2, 0.0), 1.65) * 0.72;
    } else {
        // Smooth radial energy/fire glow
        mask = exp(-r2 * 3.6) * (1.0 - r2);
    }

    float a = v_color.a * mask;
    if (a < 0.004) discard;
    frag_color = vec4(v_color.rgb * mask, a);
}
"""

_SHAPE_MAP = {"glow": 0, "spark": 1, "smoke": 2}


class ParticleEmitterNode(RenderableNode):
    """Scene-graph GPU particle emitter with vectorized NumPy simulation and HDR bloom support."""

    def __init__(
        self,
        ctx: moderngl.Context,
        name: str = "ParticleEmitter",
        max_particles: int = 1024,
        emit_rate: float = 45.0,
        direction: Tuple[float, float, float] = (0.0, 1.0, 0.0),
        spread_deg: float = 28.0,
        speed_range: Tuple[float, float] = (1.2, 2.8),
        lifetime_range: Tuple[float, float] = (0.6, 1.4),
        size_start: float = 0.28,
        size_end: float = 0.04,
        gravity: Tuple[float, float, float] = (0.0, -2.5, 0.0),
        drag: float = 0.4,
        color_start: Tuple[float, float, float, float] = (1.0, 0.72, 0.25, 1.0),
        color_end: Tuple[float, float, float, float] = (1.0, 0.18, 0.04, 0.0),
        hdr_intensity: float = 2.2,
        blend_mode: str = "additive",
        shape: str = "glow",
        spawn_radius: float = 0.08,
        world_space: bool = True,
        floor_y: Optional[float] = None,
        bounce: float = 0.45,
        render_order: int = 80,
        transform: Optional[Transform] = None,
        seed: int = 42,
    ):
        self.max_particles = max(int(max_particles), 16)
        self.emit_rate = float(emit_rate)
        self.direction = normalize3(direction)
        self.spread_deg = float(spread_deg)
        self.speed_range = (float(speed_range[0]), float(speed_range[1]))
        self.lifetime_range = (float(lifetime_range[0]), float(lifetime_range[1]))
        self.size_start = float(size_start)
        self.size_end = float(size_end)
        self.gravity = np.asarray(gravity, dtype=np.float32)
        self.drag = float(drag)
        self.color_start = np.asarray(color_start, dtype=np.float32)
        self.color_end = np.asarray(color_end, dtype=np.float32)
        self.hdr_intensity = float(hdr_intensity)
        self.shape = shape
        self.spawn_radius = float(spawn_radius)
        self.world_space = bool(world_space)
        self.floor_y = floor_y
        self.bounce = float(bounce)
        self.emitting = True

        # Vectorized particle pool
        n = self.max_particles
        self._pos = np.zeros((n, 3), dtype=np.float32)
        self._vel = np.zeros((n, 3), dtype=np.float32)
        self._age = np.zeros(n, dtype=np.float32)
        self._life = np.ones(n, dtype=np.float32)
        self._c0 = np.tile(self.color_start, (n, 1)).astype(np.float32)
        self._c1 = np.tile(self.color_end, (n, 1)).astype(np.float32)
        self._s0 = np.full(n, self.size_start, dtype=np.float32)
        self._s1 = np.full(n, self.size_end, dtype=np.float32)
        self._alive = np.zeros(n, dtype=bool)
        self._emit_accum = 0.0
        self._rng = np.random.default_rng(seed)
        self.active_count = 0

        # Pre-allocate dynamic GPU vertex buffer: (pos3, color4, size1) = 8 floats/particle
        init_buf = np.zeros((n, 8), dtype=np.float32)
        mesh = Mesh(
            ctx,
            init_buf,
            "3f 4f 1f",
            ("in_pos", "in_color", "in_size"),
            primitive=moderngl.POINTS,
        )
        prog = ctx.program(vertex_shader=PARTICLE_VERT, fragment_shader=PARTICLE_FRAG)
        mat = Material(
            program=prog,
            render_order=render_order,
            blend_mode=blend_mode,
            cull_face="none",
            depth_test=True,
            depth_write=False,
            on_bind=self._bind_particles,
            owns_program=True,
        )
        super().__init__(
            name=name,
            mesh=mesh,
            material=mat,
            transform=transform,
            writes_depth_prepass=False,
            casts_shadow=False,
        )
        self._ident_bytes = to_gl_bytes(mat4_identity())

    def _bind_particles(self, prog: moderngl.Program, rctx: dict) -> None:
        if self.world_space:
            prog["u_model"].write(self._ident_bytes)
        fb_h = float(rctx["fb_size"][1])
        proj_y = float(rctx["proj"][1, 1])
        prog["u_proj_scale"].value = fb_h * 0.5 * proj_y
        prog["u_shape"].value = _SHAPE_MAP.get(self.shape, 0)

    def clear(self) -> None:
        self._alive[:] = False
        self.active_count = 0

    def _sample_cone_dirs(self, count: int, base_dir: np.ndarray, spread_deg: float) -> np.ndarray:
        if spread_deg >= 179.0:
            # Uniform directions on full sphere
            z = self._rng.uniform(-1.0, 1.0, size=count).astype(np.float32)
            phi = self._rng.uniform(0.0, 2.0 * math.pi, size=count).astype(np.float32)
            r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
            return np.column_stack((r * np.cos(phi), z, r * np.sin(phi))).astype(np.float32)

        d = normalize3(base_dir)
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(d[1])) > 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        u = normalize3(np.cross(ref, d))
        v = normalize3(np.cross(d, u))

        cos_max = math.cos(math.radians(max(spread_deg, 0.1)))
        cos_t = self._rng.uniform(cos_max, 1.0, size=count).astype(np.float32)
        sin_t = np.sqrt(np.maximum(1.0 - cos_t * cos_t, 0.0))
        phi = self._rng.uniform(0.0, 2.0 * math.pi, size=count).astype(np.float32)
        dirs = (
            d[None, :] * cos_t[:, None]
            + u[None, :] * (sin_t * np.cos(phi))[:, None]
            + v[None, :] * (sin_t * np.sin(phi))[:, None]
        )
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        return (dirs / np.maximum(norms, 1e-6)).astype(np.float32)

    def burst(
        self,
        count: int,
        position: Optional[Sequence[float]] = None,
        speed_scale: float = 1.0,
        color_start: Optional[Sequence[float]] = None,
        color_end: Optional[Sequence[float]] = None,
        spread_deg: Optional[float] = None,
        size_scale: float = 1.0,
    ) -> int:
        """Spawn `count` particles immediately (ideal for explosions, hit sparks, and pickups)."""
        free_idx = np.nonzero(~self._alive)[0]
        if free_idx.size == 0 or count <= 0:
            return 0
        n = min(int(count), int(free_idx.size))
        slots = free_idx[:n]

        if position is not None:
            origin = np.asarray(position, dtype=np.float32)
        elif self.world_space:
            origin = self.world_matrix[:3, 3].copy()
        else:
            origin = np.zeros(3, dtype=np.float32)

        # Spawn jitter inside sphere volume
        if self.spawn_radius > 1e-5:
            off = self._rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32)
            ol = np.linalg.norm(off, axis=1, keepdims=True)
            rad = (self._rng.uniform(0.0, 1.0, size=(n, 1)).astype(np.float32) ** (1.0 / 3.0)) * self.spawn_radius
            spawn_pos = origin[None, :] + (off / np.maximum(ol, 1e-6)) * rad
        else:
            spawn_pos = np.broadcast_to(origin, (n, 3)).copy()

        base_dir = self.direction
        if self.world_space and position is None:
            base_dir = normalize3(self.world_matrix[:3, :3] @ self.direction)

        sp = self.spread_deg if spread_deg is None else float(spread_deg)
        dirs = self._sample_cone_dirs(n, base_dir, sp)
        speeds = self._rng.uniform(self.speed_range[0], self.speed_range[1], size=(n, 1)).astype(np.float32)
        speeds *= float(speed_scale)

        self._pos[slots] = spawn_pos
        self._vel[slots] = dirs * speeds
        self._age[slots] = 0.0
        self._life[slots] = self._rng.uniform(
            self.lifetime_range[0], self.lifetime_range[1], size=n
        ).astype(np.float32)
        c0 = np.asarray(color_start, dtype=np.float32) if color_start is not None else self.color_start
        c1 = np.asarray(color_end, dtype=np.float32) if color_end is not None else self.color_end
        self._c0[slots] = c0
        self._c1[slots] = c1
        self._s0[slots] = self.size_start * float(size_scale)
        self._s1[slots] = self.size_end * float(size_scale)
        self._alive[slots] = True
        return n

    def update(self, dt: float) -> None:
        """Advance particle physics, spawn continuous stream particles, and upload compact GPU VBO."""
        dt = float(dt)
        if self.emitting and self.emit_rate > 0.0:
            self._emit_accum += self.emit_rate * dt
            to_spawn = int(self._emit_accum)
            if to_spawn > 0:
                self._emit_accum -= to_spawn
                self.burst(to_spawn)

        alive_idx = np.nonzero(self._alive)[0]
        if alive_idx.size == 0:
            self.active_count = 0
            return

        self._age[alive_idx] += dt
        still = self._age[alive_idx] < self._life[alive_idx]
        dead_idx = alive_idx[~still]
        if dead_idx.size > 0:
            self._alive[dead_idx] = False

        idx = alive_idx[still]
        if idx.size == 0:
            self.active_count = 0
            return

        # Integrate velocity & position (vectorized)
        if self.drag > 1e-5:
            damp = math.exp(-self.drag * dt)
            self._vel[idx] *= damp
        self._vel[idx] += self.gravity[None, :] * dt
        self._pos[idx] += self._vel[idx] * dt

        # Optional floor bounce for physical sparks
        if self.floor_y is not None:
            hit = self._pos[idx, 1] < self.floor_y
            if np.any(hit):
                h_idx = idx[hit]
                self._pos[h_idx, 1] = self.floor_y
                self._vel[h_idx, 1] = np.abs(self._vel[h_idx, 1]) * self.bounce
                self._vel[h_idx, 0] *= 0.82
                self._vel[h_idx, 2] *= 0.82

        # Interpolate color-over-life & size-over-life and pack GPU VBO slice
        t = np.clip(self._age[idx] / np.maximum(self._life[idx], 1e-5), 0.0, 1.0)[:, None]
        col = self._c0[idx] * (1.0 - t) + self._c1[idx] * t
        col[:, :3] *= self.hdr_intensity
        size = (self._s0[idx] * (1.0 - t[:, 0]) + self._s1[idx] * t[:, 0])[:, None]

        packed = np.hstack((self._pos[idx], col, size)).astype(np.float32)
        self.active_count = int(idx.size)
        self.mesh.vbo.write(np.ascontiguousarray(packed).tobytes())

    @classmethod
    def fire(cls, ctx: moderngl.Context, name: str = "FireEmitter", **kwargs) -> "ParticleEmitterNode":
        defaults = dict(
            max_particles=600,
            emit_rate=95.0,
            direction=(0.0, 1.0, 0.0),
            spread_deg=22.0,
            speed_range=(1.1, 2.5),
            lifetime_range=(0.45, 1.05),
            size_start=0.42,
            size_end=0.06,
            gravity=(0.0, 1.6, 0.0),
            drag=0.7,
            color_start=(1.0, 0.78, 0.28, 0.95),
            color_end=(0.95, 0.14, 0.02, 0.0),
            hdr_intensity=2.4,
            blend_mode="additive",
            shape="glow",
            spawn_radius=0.18,
        )
        defaults.update(kwargs)
        return cls(ctx, name=name, **defaults)

    @classmethod
    def sparks(cls, ctx: moderngl.Context, name: str = "SparksEmitter", **kwargs) -> "ParticleEmitterNode":
        defaults = dict(
            max_particles=1200,
            emit_rate=0.0,
            direction=(0.0, 1.0, 0.0),
            spread_deg=180.0,
            speed_range=(2.2, 6.2),
            lifetime_range=(0.45, 1.15),
            size_start=0.22,
            size_end=0.04,
            gravity=(0.0, -9.2, 0.0),
            drag=0.55,
            color_start=(1.0, 0.92, 0.55, 1.0),
            color_end=(1.0, 0.28, 0.05, 0.0),
            hdr_intensity=3.2,
            blend_mode="additive",
            shape="spark",
            spawn_radius=0.05,
            floor_y=0.03,
            bounce=0.52,
        )
        defaults.update(kwargs)
        return cls(ctx, name=name, **defaults)

    @classmethod
    def smoke(cls, ctx: moderngl.Context, name: str = "SmokeEmitter", **kwargs) -> "ParticleEmitterNode":
        defaults = dict(
            max_particles=400,
            emit_rate=22.0,
            direction=(0.0, 1.0, 0.0),
            spread_deg=26.0,
            speed_range=(0.45, 1.05),
            lifetime_range=(1.4, 2.6),
            size_start=0.25,
            size_end=0.85,
            gravity=(0.25, 0.45, 0.0),
            drag=0.35,
            color_start=(0.55, 0.60, 0.68, 0.42),
            color_end=(0.25, 0.28, 0.34, 0.0),
            hdr_intensity=1.0,
            blend_mode="alpha",
            shape="smoke",
            spawn_radius=0.14,
            render_order=75,
        )
        defaults.update(kwargs)
        return cls(ctx, name=name, **defaults)
