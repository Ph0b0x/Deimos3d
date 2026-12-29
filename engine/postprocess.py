"""GPU HDR Post-Processing pipeline: Float16 HDR FBO, Bloom (bright-pass + Gaussian blur), ACES Tone-Mapping & Vignette."""

from dataclasses import dataclass
from typing import Optional

import moderngl
import numpy as np


@dataclass
class PostProcessConfig:
    """Per-scene post-processing parameters (opt-in via `enabled=True`)."""

    enabled: bool = False
    bloom_enabled: bool = True
    bloom_threshold: float = 1.05
    bloom_soft_knee: float = 0.45
    bloom_intensity: float = 0.65
    bloom_passes: int = 5
    exposure: float = 1.18
    tone_mapping: str = "aces"  # "aces" | "reinhard" | "none"
    vignette: float = 0.26
    gamma: float = 1.0


FS_QUAD_VERT = """
#version 330 core

in vec2 in_pos;
in vec2 in_uv;

out vec2 v_uv;

void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BRIGHT_PASS_FRAG = """
#version 330 core

in vec2 v_uv;
uniform sampler2D u_hdr_tex;
uniform float u_threshold;
uniform float u_knee;

out vec4 frag_color;

void main() {
    vec3 col = texture(u_hdr_tex, v_uv).rgb;
    float lum = max(col.r, max(col.g, col.b));
    float knee = max(u_threshold * u_knee, 1e-4);
    float soft = clamp(lum - u_threshold + knee, 0.0, 2.0 * knee);
    soft = (soft * soft) / (4.0 * knee + 1e-5);
    float contrib = max(soft, lum - u_threshold) / max(lum, 1e-5);
    frag_color = vec4(col * max(contrib, 0.0), 1.0);
}
"""

BLUR_FRAG = """
#version 330 core

in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_texel_step;

out vec4 frag_color;

void main() {
    // 9-tap separable Gaussian blur
    const float w0 = 0.2270270270;
    const float w1 = 0.1945945946;
    const float w2 = 0.1216216216;
    const float w3 = 0.0540540541;
    const float w4 = 0.0162162162;

    vec3 acc = texture(u_tex, v_uv).rgb * w0;
    acc += texture(u_tex, v_uv + u_texel_step * 1.0).rgb * w1;
    acc += texture(u_tex, v_uv - u_texel_step * 1.0).rgb * w1;
    acc += texture(u_tex, v_uv + u_texel_step * 2.0).rgb * w2;
    acc += texture(u_tex, v_uv - u_texel_step * 2.0).rgb * w2;
    acc += texture(u_tex, v_uv + u_texel_step * 3.0).rgb * w3;
    acc += texture(u_tex, v_uv - u_texel_step * 3.0).rgb * w3;
    acc += texture(u_tex, v_uv + u_texel_step * 4.0).rgb * w4;
    acc += texture(u_tex, v_uv - u_texel_step * 4.0).rgb * w4;
    frag_color = vec4(acc, 1.0);
}
"""

COMPOSITE_FRAG = """
#version 330 core

in vec2 v_uv;
uniform sampler2D u_hdr_tex;
uniform sampler2D u_bloom_tex;
uniform int u_bloom_enabled;
uniform float u_bloom_intensity;
uniform float u_exposure;
uniform int u_tonemap_mode;  // 0=none, 1=reinhard, 2=aces
uniform float u_vignette;
uniform float u_gamma;

out vec4 frag_color;

vec3 aces_filmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 hdr = texture(u_hdr_tex, v_uv).rgb;
    if (u_bloom_enabled != 0) {
        hdr += texture(u_bloom_tex, v_uv).rgb * u_bloom_intensity;
    }

    vec3 mapped = max(hdr * u_exposure, vec3(0.0));
    if (u_tonemap_mode == 2) {
        mapped = aces_filmic(mapped);
    } else if (u_tonemap_mode == 1) {
        mapped = mapped / (mapped + vec3(1.0));
    } else {
        mapped = clamp(mapped, 0.0, 1.0);
    }

    // Subtle radial vignette
    if (u_vignette > 0.001) {
        vec2 centered = v_uv * 2.0 - 1.0;
        float vig = 1.0 - dot(centered, centered) * u_vignette * 0.42;
        mapped *= clamp(vig, 0.0, 1.0);
    }

    // Gamma encode
    float inv_g = 1.0 / max(u_gamma, 0.1);
    mapped = pow(max(mapped, vec3(0.0)), vec3(inv_g));
    frag_color = vec4(mapped, 1.0);
}
"""


class PostProcessor:
    """Auto-resizing HDR Float16 FBO + half-res ping-pong Bloom + ACES Tone-Mapping."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int):
        self.ctx = ctx
        self.width = max(width, 1)
        self.height = max(height, 1)

        self.bright_prog = ctx.program(vertex_shader=FS_QUAD_VERT, fragment_shader=BRIGHT_PASS_FRAG)
        self.blur_prog = ctx.program(vertex_shader=FS_QUAD_VERT, fragment_shader=BLUR_FRAG)
        self.comp_prog = ctx.program(vertex_shader=FS_QUAD_VERT, fragment_shader=COMPOSITE_FRAG)

        quad = np.array(
            [
                -1.0, -1.0, 0.0, 0.0,
                 1.0, -1.0, 1.0, 0.0,
                 1.0,  1.0, 1.0, 1.0,
                -1.0, -1.0, 0.0, 0.0,
                 1.0,  1.0, 1.0, 1.0,
                -1.0,  1.0, 0.0, 1.0,
            ],
            dtype=np.float32,
        )
        self.quad_vbo = ctx.buffer(quad.tobytes())
        self.bright_vao = ctx.vertex_array(self.bright_prog, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.blur_vao = ctx.vertex_array(self.blur_prog, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])
        self.comp_vao = ctx.vertex_array(self.comp_prog, [(self.quad_vbo, "2f 2f", "in_pos", "in_uv")])

        self.hdr_tex = None
        self.hdr_depth = None
        self.hdr_fbo = None
        self.bloom_tex = [None, None]
        self.bloom_fbo = [None, None]
        self.bloom_w = 1
        self.bloom_h = 1
        self._allocate(self.width, self.height)

    def _release_fbos(self) -> None:
        for obj in (self.hdr_fbo, self.hdr_tex, self.hdr_depth):
            if obj is not None:
                obj.release()
        self.hdr_fbo = self.hdr_tex = self.hdr_depth = None
        for i in range(2):
            if self.bloom_fbo[i] is not None:
                self.bloom_fbo[i].release()
                self.bloom_fbo[i] = None
            if self.bloom_tex[i] is not None:
                self.bloom_tex[i].release()
                self.bloom_tex[i] = None

    def _allocate(self, width: int, height: int) -> None:
        self._release_fbos()
        self.width = max(width, 1)
        self.height = max(height, 1)
        self.bloom_w = max(self.width // 2, 1)
        self.bloom_h = max(self.height // 2, 1)

        self.hdr_tex = self.ctx.texture((self.width, self.height), components=4, dtype="f2")
        self.hdr_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.hdr_tex.repeat_x = False
        self.hdr_tex.repeat_y = False
        self.hdr_depth = self.ctx.depth_renderbuffer((self.width, self.height))
        self.hdr_fbo = self.ctx.framebuffer(
            color_attachments=[self.hdr_tex], depth_attachment=self.hdr_depth
        )

        for i in range(2):
            tex = self.ctx.texture((self.bloom_w, self.bloom_h), components=4, dtype="f2")
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            self.bloom_tex[i] = tex
            self.bloom_fbo[i] = self.ctx.framebuffer(color_attachments=[tex])

    def resize(self, width: int, height: int) -> None:
        if max(width, 1) != self.width or max(height, 1) != self.height:
            self._allocate(width, height)

    def bind_hdr_target(self) -> None:
        self.hdr_fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)

    def apply(self, cfg: PostProcessConfig, target_fbo: Optional[moderngl.Framebuffer] = None) -> None:
        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND)
        ctx.wireframe = False

        bloom_idx = 0
        if cfg.bloom_enabled:
            # 1. Bright-pass extraction into bloom_fbo[0] (half-res)
            self.bloom_fbo[0].use()
            ctx.viewport = (0, 0, self.bloom_w, self.bloom_h)
            self.hdr_tex.use(location=0)
            self.bright_prog["u_hdr_tex"].value = 0
            self.bright_prog["u_threshold"].value = float(cfg.bloom_threshold)
            self.bright_prog["u_knee"].value = float(cfg.bloom_soft_knee)
            self.bright_vao.render(moderngl.TRIANGLES)

            # 2. Separable ping-pong Gaussian blur
            passes = max(int(cfg.bloom_passes), 1)
            self.blur_prog["u_tex"].value = 0
            dx = 1.0 / float(self.bloom_w)
            dy = 1.0 / float(self.bloom_h)
            for _ in range(passes):
                # Horizontal: 0 -> 1
                self.bloom_fbo[1].use()
                self.bloom_tex[0].use(location=0)
                self.blur_prog["u_texel_step"].value = (dx, 0.0)
                self.blur_vao.render(moderngl.TRIANGLES)
                # Vertical: 1 -> 0
                self.bloom_fbo[0].use()
                self.bloom_tex[1].use(location=0)
                self.blur_prog["u_texel_step"].value = (0.0, dy)
                self.blur_vao.render(moderngl.TRIANGLES)
            bloom_idx = 0

        # 3. Composite HDR + Bloom -> ACES Tone-Map + Vignette + Gamma -> target_fbo
        (target_fbo if target_fbo is not None else ctx.screen).use()
        ctx.viewport = (0, 0, self.width, self.height)
        self.hdr_tex.use(location=0)
        self.bloom_tex[bloom_idx].use(location=4)
        self.comp_prog["u_hdr_tex"].value = 0
        self.comp_prog["u_bloom_tex"].value = 4
        self.comp_prog["u_bloom_enabled"].value = 1 if cfg.bloom_enabled else 0
        self.comp_prog["u_bloom_intensity"].value = float(cfg.bloom_intensity)
        self.comp_prog["u_exposure"].value = float(cfg.exposure)
        mode_map = {"none": 0, "reinhard": 1, "aces": 2}
        self.comp_prog["u_tonemap_mode"].value = mode_map.get(cfg.tone_mapping, 2)
        self.comp_prog["u_vignette"].value = float(cfg.vignette)
        self.comp_prog["u_gamma"].value = float(cfg.gamma)
        self.comp_vao.render(moderngl.TRIANGLES)

    def release(self) -> None:
        self._release_fbos()
        for obj in (
            self.bright_vao,
            self.blur_vao,
            self.comp_vao,
            self.quad_vbo,
            self.bright_prog,
            self.blur_prog,
            self.comp_prog,
        ):
            obj.release()
