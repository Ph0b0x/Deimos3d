"""GPU SkyboxNode: procedural atmospheric gradient + HDR sun disc + stars, or cubemap texture."""

from typing import Optional, Tuple

import moderngl
import numpy as np

from .entities import RenderableNode
from .mesh import Material, Mesh

SKYBOX_VERT = """
#version 330 core

in vec2 in_pos;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_dir;

void main() {
    // Reconstruct exact world-space ray from NDC near-plane pixel (immune to near/far clipping)
    vec4 view_pos = inverse(u_proj) * vec4(in_pos, -1.0, 1.0);
    vec3 view_dir = view_pos.xyz / view_pos.w;
    v_dir = transpose(mat3(u_view)) * view_dir;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

PROCEDURAL_SKY_FRAG = """
#version 330 core

in vec3 v_dir;

uniform vec3 u_sun_dir;
uniform vec3 u_zenith_color;
uniform vec3 u_horizon_color;
uniform vec3 u_ground_color;
uniform vec3 u_sun_color;
uniform float u_sun_intensity;
uniform float u_sun_size;
uniform float u_star_intensity;

out vec4 frag_color;

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

void main() {
    vec3 dir = normalize(v_dir);
    vec3 sun_d = normalize(u_sun_dir);
    float y = dir.y;

    // Sky hemisphere gradient vs ground hemisphere
    float up_t = pow(clamp(y, 0.0, 1.0), 0.52);
    vec3 sky = mix(u_horizon_color, u_zenith_color, up_t);
    float down_t = pow(clamp(-y, 0.0, 1.0), 0.45);
    vec3 col = (y >= 0.0) ? sky : mix(u_horizon_color * 0.65, u_ground_color, down_t);

    // Warm horizon Mie scatter glow toward the sun
    float sun_dot = max(dot(dir, sun_d), 0.0);
    float horizon_glow = exp(-abs(y) * 5.0) * pow(sun_dot, 3.0) * 0.45;
    col += u_sun_color * horizon_glow;

    // Crisp HDR sun disc + soft solar halo (naturally blooms when HDR post-processing is enabled)
    float halo = pow(sun_dot, 28.0) * 0.55 + pow(sun_dot, 180.0) * 1.1;
    float disc = smoothstep(1.0 - u_sun_size * 0.0045, 1.0 - u_sun_size * 0.0018, sun_dot);
    float above_horizon = smoothstep(-0.08, 0.04, y);
    col += u_sun_color * (halo + disc * 3.8) * u_sun_intensity * above_horizon;

    // Subtle procedural stars high in the sky
    if (u_star_intensity > 0.01 && y > 0.02) {
        vec3 cell = floor(dir * 210.0);
        float h = hash31(cell);
        if (h > 0.9968) {
            float tw = (h - 0.9968) / 0.0032;
            col += vec3(0.85, 0.92, 1.0) * (tw * tw * u_star_intensity * smoothstep(0.02, 0.35, y));
        }
    }

    frag_color = vec4(col, 1.0);
}
"""

CUBEMAP_SKY_FRAG = """
#version 330 core

in vec3 v_dir;
uniform samplerCube u_cubemap;
uniform float u_exposure;

out vec4 frag_color;

void main() {
    frag_color = vec4(texture(u_cubemap, normalize(v_dir)).rgb * u_exposure, 1.0);
}
"""


def _skybox_quad_positions() -> np.ndarray:
    """Fullscreen NDC quad (6 vertices, 2 floats each)."""
    verts = [
        (-1.0, -1.0),
        ( 1.0, -1.0),
        ( 1.0,  1.0),
        (-1.0, -1.0),
        ( 1.0,  1.0),
        (-1.0,  1.0),
    ]
    return np.array(verts, dtype=np.float32)


class SkyboxNode(RenderableNode):
    """GPU Skybox node added to `scene.environment.add_sky(...)`.

    Supports procedural atmospheric sky (automatically synced to the scene's DirectionalLight)
    or an explicit `moderngl.TextureCube`.
    """

    def __init__(
        self,
        ctx: moderngl.Context,
        zenith_color: Tuple[float, float, float] = (0.04, 0.11, 0.28),
        horizon_color: Tuple[float, float, float] = (0.34, 0.50, 0.72),
        ground_color: Tuple[float, float, float] = (0.06, 0.07, 0.10),
        sun_color: Tuple[float, float, float] = (1.0, 0.88, 0.68),
        sun_intensity: float = 1.25,
        sun_size: float = 1.0,
        star_intensity: float = 0.55,
        cubemap: Optional[moderngl.TextureCube] = None,
        name: str = "Skybox",
    ):
        self.zenith_color = zenith_color
        self.horizon_color = horizon_color
        self.ground_color = ground_color
        self.sun_color = sun_color
        self.sun_intensity = float(sun_intensity)
        self.sun_size = float(sun_size)
        self.star_intensity = float(star_intensity)
        self.cubemap = cubemap
        self.cubemap_exposure = 1.0

        mesh = Mesh(ctx, _skybox_quad_positions(), "2f", ("in_pos",))
        frag = CUBEMAP_SKY_FRAG if cubemap is not None else PROCEDURAL_SKY_FRAG
        prog = ctx.program(vertex_shader=SKYBOX_VERT, fragment_shader=frag)
        mat = Material(
            program=prog,
            render_order=-1000,
            blend_mode="none",
            cull_face="none",
            depth_test=False,
            depth_write=False,
            on_bind=self._bind_sky,
            owns_program=True,
        )
        super().__init__(
            name=name,
            mesh=mesh,
            material=mat,
            writes_depth_prepass=False,
            casts_shadow=False,
        )

    def set_preset(self, preset: str) -> None:
        """Apply a built-in sky mood preset: 'dusk', 'day', or 'night'."""
        if preset == "day":
            self.zenith_color = (0.07, 0.22, 0.55)
            self.horizon_color = (0.48, 0.68, 0.90)
            self.ground_color = (0.10, 0.12, 0.16)
            self.sun_color = (1.0, 0.96, 0.84)
            self.sun_intensity = 1.35
            self.star_intensity = 0.05
        elif preset == "night":
            self.zenith_color = (0.01, 0.02, 0.06)
            self.horizon_color = (0.05, 0.08, 0.16)
            self.ground_color = (0.02, 0.02, 0.04)
            self.sun_color = (0.65, 0.78, 1.0)
            self.sun_intensity = 0.65
            self.star_intensity = 1.6
        else:  # "dusk"
            self.zenith_color = (0.03, 0.08, 0.22)
            self.horizon_color = (0.58, 0.30, 0.22)
            self.ground_color = (0.05, 0.05, 0.08)
            self.sun_color = (1.0, 0.76, 0.44)
            self.sun_intensity = 1.45
            self.star_intensity = 0.75

    def _bind_sky(self, prog: moderngl.Program, rctx: dict) -> None:
        if self.cubemap is not None:
            self.cubemap.use(location=0)
            prog["u_cubemap"].value = 0
            prog["u_exposure"].value = self.cubemap_exposure
        else:
            prog["u_sun_dir"].value = rctx["sun_dir"]
            prog["u_zenith_color"].value = self.zenith_color
            prog["u_horizon_color"].value = self.horizon_color
            prog["u_ground_color"].value = self.ground_color
            prog["u_sun_color"].value = self.sun_color
            prog["u_sun_intensity"].value = self.sun_intensity
            prog["u_sun_size"].value = self.sun_size
            prog["u_star_intensity"].value = self.star_intensity
