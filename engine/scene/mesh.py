"""Mesh geometry container and Material definitions (Custom, LitMaterial, Unlit, Line)."""

from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple, Union

import moderngl
import numpy as np

from ..assets import load_obj_arrays
from ..procedural.primitives import create_cube, create_grid, create_plane, create_uv_sphere

# =============================================================================
# Built-in Standard Shaders (Lit Blinn-Phong, Unlit, Line)
# =============================================================================
LIT_VERT = """
#version 330 core

in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_light_space;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec4 v_light_space_pos;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world_pos = world.xyz;
    v_normal = normalize(mat3(transpose(inverse(u_model))) * in_normal);
    v_uv = in_uv;
    v_light_space_pos = u_light_space * world;
    gl_Position = u_proj * u_view * world;
}
"""

LIT_FRAG = """
#version 330 core

in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec4 v_light_space_pos;

uniform vec3 u_color;
uniform float u_alpha;
uniform float u_shininess;
uniform float u_specular;
uniform vec3 u_emissive;
uniform int u_use_texture;
uniform sampler2D u_tex;

uniform int u_shadow_enabled;
uniform float u_shadow_bias;
uniform float u_shadow_strength;
uniform sampler2D u_shadow_map;

uniform vec3 u_cam_pos;
uniform vec3 u_ambient;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_color;
uniform int u_num_points;
uniform vec3 u_point_pos[4];
uniform vec3 u_point_color[4];
uniform float u_point_radius[4];

out vec4 frag_color;

float compute_shadow(vec4 ls_pos, vec3 N, vec3 L) {
    if (u_shadow_enabled == 0) return 0.0;
    vec3 proj = ls_pos.xyz / max(ls_pos.w, 1e-6);
    proj = proj * 0.5 + 0.5;
    if (proj.z > 1.0 || proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0) {
        return 0.0;
    }
    float ndotl = max(dot(N, L), 0.0);
    float bias = max(u_shadow_bias * (1.0 - ndotl), u_shadow_bias * 0.35);
    vec2 texel = 1.0 / vec2(textureSize(u_shadow_map, 0));
    float shadow = 0.0;
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            float pcf_depth = texture(u_shadow_map, proj.xy + vec2(x, y) * texel).r;
            shadow += (proj.z - bias > pcf_depth) ? 1.0 : 0.0;
        }
    }
    return (shadow / 9.0) * u_shadow_strength;
}

void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec4 tex_col = (u_use_texture > 0) ? texture(u_tex, v_uv) : vec4(1.0);
    vec3 albedo = u_color * tex_col.rgb;

    vec3 L = normalize(u_sun_dir);
    float diff = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), u_shininess) * u_specular * step(0.0, dot(N, L));

    float shadow = compute_shadow(v_light_space_pos, N, L);
    float sun_vis = 1.0 - shadow;
    vec3 total = albedo * u_ambient + (albedo * diff + vec3(spec)) * u_sun_color * sun_vis + u_emissive;

    for (int i = 0; i < 4; ++i) {
        if (i >= u_num_points) break;
        vec3 to_l = u_point_pos[i] - v_world_pos;
        float dist = length(to_l);
        float atten = clamp(1.0 - dist / max(u_point_radius[i], 0.001), 0.0, 1.0);
        atten = atten * atten;
        vec3 lp = to_l / max(dist, 1e-5);
        float pd = max(dot(N, lp), 0.0);
        vec3 ph = normalize(lp + V);
        float ps = pow(max(dot(N, ph), 0.0), u_shininess) * u_specular;
        total += (albedo * pd + vec3(ps)) * u_point_color[i] * atten;
    }

    frag_color = vec4(total, u_alpha * tex_col.a);
}
"""

UNLIT_VERT = """
#version 330 core

in vec3 in_pos;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

void main() {
    gl_Position = u_proj * u_view * u_model * vec4(in_pos, 1.0);
}
"""

UNLIT_FRAG = """
#version 330 core

uniform vec4 u_color;
out vec4 frag_color;

void main() {
    frag_color = u_color;
}
"""


class Mesh:
    """GPU vertex buffer + attribute layout wrapper with factory helpers for primitives & .OBJ."""

    def __init__(
        self,
        ctx: moderngl.Context,
        data: np.ndarray,
        layout: str,
        attributes: Sequence[str],
        primitive: int = moderngl.TRIANGLES,
        depth_layout: Optional[str] = None,
    ):
        self.ctx = ctx
        self.layout = layout
        self.attributes = tuple(attributes)
        self.primitive = primitive
        self.depth_layout = depth_layout
        arr = np.ascontiguousarray(data, dtype=np.float32)
        self.vertex_count = int(arr.shape[0])
        self.vbo = ctx.buffer(arr.tobytes())

    def update(self, data: np.ndarray) -> None:
        arr = np.ascontiguousarray(data, dtype=np.float32)
        self.vertex_count = int(arr.shape[0])
        raw = arr.tobytes()
        if len(raw) == self.vbo.size:
            self.vbo.write(raw)
        else:
            self.vbo.release()
            self.vbo = self.ctx.buffer(raw)

    def make_vao(self, program: moderngl.Program) -> moderngl.VertexArray:
        tokens = self.layout.split()
        out_fmt = []
        out_attrs = []
        attr_idx = 0
        for tok in tokens:
            if tok.endswith("x"):
                out_fmt.append(tok)
            else:
                name = self.attributes[attr_idx]
                attr_idx += 1
                if name in program:
                    out_fmt.append(tok)
                    out_attrs.append(name)
                else:
                    count = int(tok[:-1]) if len(tok) > 1 else 1
                    out_fmt.append(f"{count * 4}x")
        return self.ctx.vertex_array(program, [(self.vbo, " ".join(out_fmt), *out_attrs)])

    def make_depth_vao(self, depth_program: moderngl.Program) -> moderngl.VertexArray:
        if self.depth_layout is not None:
            return self.ctx.vertex_array(depth_program, [(self.vbo, self.depth_layout, "in_pos")])
        # Infer stride bytes from layout assuming float32 columns
        parts = self.layout.split()
        total_bytes = 0
        for p in parts:
            if p.endswith("f"):
                total_bytes += int(p[:-1]) * 4
            elif p.endswith("x"):
                total_bytes += int(p[:-1])
        pad = max(total_bytes - 12, 0)
        fmt = f"3f {pad}x" if pad > 0 else "3f"
        return self.ctx.vertex_array(depth_program, [(self.vbo, fmt, "in_pos")])

    @classmethod
    def plane(cls, ctx: moderngl.Context, size: float = 10.0, subdivisions: int = 8) -> "Mesh":
        return cls(ctx, create_plane(size, subdivisions), "3f 3f 2f", ("in_pos", "in_normal", "in_uv"))

    @classmethod
    def grid(cls, ctx: moderngl.Context, size: float = 10.0, divisions: int = 10) -> "Mesh":
        return cls(ctx, create_grid(size, divisions), "3f", ("in_pos",), primitive=moderngl.LINES)

    @classmethod
    def cube(cls, ctx: moderngl.Context, size: float = 1.0) -> "Mesh":
        return cls(ctx, create_cube(size), "3f 3f 2f", ("in_pos", "in_normal", "in_uv"))

    @classmethod
    def sphere(
        cls,
        ctx: moderngl.Context,
        radius: float = 1.0,
        stacks: int = 40,
        slices: int = 64,
        include_uv: bool = True,
    ) -> "Mesh":
        data = create_uv_sphere(radius, stacks, slices, include_uv=include_uv)
        if include_uv:
            return cls(ctx, data, "3f 3f 2f", ("in_pos", "in_normal", "in_uv"))
        return cls(ctx, data, "3f 3f", ("in_pos", "in_normal"))

    @classmethod
    def from_obj(cls, ctx: moderngl.Context, path: Union[str, Path]) -> "Mesh":
        return cls(ctx, load_obj_arrays(path), "3f 3f 2f", ("in_pos", "in_normal", "in_uv"))

    @classmethod
    def from_gltf(cls, ctx: moderngl.Context, path: Union[str, Path]) -> "Mesh":
        from ..gltf_loader import load_gltf_arrays

        return cls(ctx, load_gltf_arrays(path), "3f 3f 2f", ("in_pos", "in_normal", "in_uv"))

    def save_obj(self, path: Union[str, Path], name: Optional[str] = None) -> Path:
        from ..exporters import save_obj

        return save_obj(path, self, name=name)

    def release(self) -> None:
        if self.vbo is not None:
            self.vbo.release()
            self.vbo = None


class Material:
    """Render state + GLSL program + optional per-draw uniform binder callback."""

    def __init__(
        self,
        program: moderngl.Program,
        render_order: int = 0,
        blend_mode: str = "alpha",   # "alpha" | "additive" | "none"
        cull_face: str = "back",     # "back" | "front" | "none"
        depth_test: bool = True,
        depth_write: bool = True,
        wireframe: bool = False,
        on_bind: Optional[Callable] = None,
        owns_program: bool = False,
    ):
        self.program = program
        self.render_order = render_order
        self.blend_mode = blend_mode
        self.cull_face = cull_face
        self.depth_test = depth_test
        self.depth_write = depth_write
        self.wireframe = wireframe
        self.on_bind = on_bind
        self.owns_program = owns_program

    def apply_state(self, ctx: moderngl.Context) -> None:
        if self.depth_test:
            ctx.enable(moderngl.DEPTH_TEST)
        else:
            ctx.disable(moderngl.DEPTH_TEST)
        ctx.depth_mask = self.depth_write

        if self.cull_face == "none":
            ctx.disable(moderngl.CULL_FACE)
        else:
            ctx.enable(moderngl.CULL_FACE)
            ctx.front_face = "ccw"
            ctx.cull_face = self.cull_face

        if self.blend_mode == "additive":
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE
        elif self.blend_mode == "alpha":
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        else:
            ctx.disable(moderngl.BLEND)

        ctx.wireframe = self.wireframe

    def bind(self, render_ctx: dict) -> None:
        if self.on_bind is not None:
            self.on_bind(self.program, render_ctx)

    def set_program(self, new_program: moderngl.Program, owns_program: Optional[bool] = None) -> None:
        """Swap the underlying GLSL program (used by ShaderWatcher hot-reload)."""
        if self.owns_program and self.program is not None and self.program is not new_program:
            self.program.release()
        self.program = new_program
        if owns_program is not None:
            self.owns_program = owns_program

    def release(self) -> None:
        if self.owns_program and self.program is not None:
            self.program.release()
            self.program = None


class LitMaterial(Material):
    """Built-in Blinn-Phong lit material supporting Scene lights, PCF shadows, emissive HDR, & diffuse texture."""

    def __init__(
        self,
        ctx: moderngl.Context,
        color: Tuple[float, float, float] = (0.75, 0.78, 0.85),
        alpha: float = 1.0,
        shininess: float = 36.0,
        specular: float = 0.35,
        emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        receives_shadow: bool = True,
        texture: Optional[moderngl.Texture] = None,
        render_order: int = 0,
        cull_face: str = "back",
        program: Optional[moderngl.Program] = None,
    ):
        owns = program is None
        prog = program if program is not None else ctx.program(vertex_shader=LIT_VERT, fragment_shader=LIT_FRAG)
        self.color = color
        self.alpha = alpha
        self.shininess = shininess
        self.specular = specular
        self.emissive = emissive
        self.receives_shadow = receives_shadow
        self.texture = texture
        super().__init__(
            program=prog,
            render_order=render_order,
            blend_mode="alpha",
            cull_face=cull_face,
            depth_test=True,
            depth_write=(alpha >= 0.999),
            on_bind=self._bind_lit,
            owns_program=owns,
        )

    def _bind_lit(self, prog: moderngl.Program, rctx: dict) -> None:
        prog["u_color"].value = self.color
        prog["u_alpha"].value = self.alpha
        prog["u_shininess"].value = self.shininess
        prog["u_specular"].value = self.specular
        if "u_emissive" in prog:
            prog["u_emissive"].value = self.emissive
        if self.texture is not None:
            self.texture.use(location=2)
            prog["u_tex"].value = 2
            prog["u_use_texture"].value = 1
        else:
            prog["u_use_texture"].value = 0

        if "u_light_space" in prog and "light_space_bytes" in rctx:
            prog["u_light_space"].write(rctx["light_space_bytes"])
        if "u_shadow_enabled" in prog:
            shadow_active = bool(self.receives_shadow and rctx.get("shadow_enabled", False))
            prog["u_shadow_enabled"].value = 1 if shadow_active else 0
            if shadow_active:
                shadow_map = rctx.get("shadow_map")
                if shadow_map is not None:
                    shadow_map.bind_texture(location=3)
                    prog["u_shadow_map"].value = 3
                prog["u_shadow_bias"].value = float(rctx.get("shadow_bias", 0.0022))
                prog["u_shadow_strength"].value = float(rctx.get("shadow_strength", 0.82))

        prog["u_cam_pos"].value = tuple(rctx["cam_pos"].tolist())
        prog["u_ambient"].value = rctx["ambient_rgb"]
        prog["u_sun_dir"].value = rctx["sun_dir"]
        prog["u_sun_color"].value = rctx["sun_rgb"]

        pts = rctx["point_lights"][:4]
        prog["u_num_points"].value = len(pts)
        p_pos = [(0.0, 0.0, 0.0)] * 4
        p_col = [(0.0, 0.0, 0.0)] * 4
        p_rad = [1.0] * 4
        for idx, pl in enumerate(pts):
            pos = pl.world_matrix[:3, 3]
            p_pos[idx] = (float(pos[0]), float(pos[1]), float(pos[2]))
            col = pl.color * pl.intensity
            p_col[idx] = (float(col[0]), float(col[1]), float(col[2]))
            p_rad[idx] = pl.radius
        prog["u_point_pos"].value = p_pos
        prog["u_point_color"].value = p_col
        prog["u_point_radius"].value = p_rad


class UnlitMaterial(Material):
    """Built-in flat-color material for lines, grids, debug markers, and emissive shapes."""

    def __init__(
        self,
        ctx: moderngl.Context,
        color: Tuple[float, float, float, float] = (0.45, 0.72, 1.0, 0.35),
        render_order: int = 50,
        depth_test: bool = True,
        depth_write: bool = False,
        program: Optional[moderngl.Program] = None,
    ):
        owns = program is None
        prog = program if program is not None else ctx.program(vertex_shader=UNLIT_VERT, fragment_shader=UNLIT_FRAG)
        self.color = color
        super().__init__(
            program=prog,
            render_order=render_order,
            blend_mode="alpha",
            cull_face="none",
            depth_test=depth_test,
            depth_write=depth_write,
            on_bind=self._bind_unlit,
            owns_program=owns,
        )

    def _bind_unlit(self, prog: moderngl.Program, _rctx: dict) -> None:
        prog["u_color"].value = self.color
