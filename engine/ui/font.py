"""Pre-baked GPU ASCII font atlas for zero-stall real-time text rendering."""

from typing import Tuple

import moderngl
import pygame

GLYPH_VERT = """
#version 330 core

in vec2 in_pos;
in vec2 in_uv;
in vec3 in_color;

out vec2 v_uv;
out vec3 v_color;

void main() {
    v_uv = in_uv;
    v_color = in_color;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

GLYPH_FRAG = """
#version 330 core

in vec2 v_uv;
in vec3 v_color;
uniform sampler2D u_atlas;

out vec4 frag_color;

void main() {
    vec4 s = texture(u_atlas, v_uv);
    frag_color = vec4(v_color * s.rgb, s.a);
}
"""


class GlyphFontAtlas:
    """Pre-baked GPU ASCII font atlas for zero-stall real-time HUD text updates."""

    def __init__(self, ctx: moderngl.Context, font: pygame.font.Font):
        chars = [chr(c) for c in range(32, 127)]
        rendered = {ch: font.render(ch, True, (255, 255, 255)) for ch in chars}
        self.cell_h = max(s.get_height() for s in rendered.values())
        pad = 2
        cols = 16
        cell_w = max(s.get_width() for s in rendered.values()) + pad * 2
        rows = (len(chars) + cols - 1) // cols
        atlas_w = cols * cell_w
        atlas_h = rows * (self.cell_h + pad * 2)

        surf = pygame.Surface((atlas_w, atlas_h), pygame.SRCALPHA)
        self.glyphs = {}
        for idx, ch in enumerate(chars):
            gs = rendered[ch]
            col = idx % cols
            row = idx // cols
            x = col * cell_w + pad
            y = row * (self.cell_h + pad * 2) + pad
            surf.blit(gs, (x, y))
            gw, gh = gs.get_size()
            u0 = x / atlas_w
            u1 = (x + gw) / atlas_w
            v1 = 1.0 - (y / atlas_h)
            v0 = 1.0 - ((y + gh) / atlas_h)
            self.glyphs[ch] = (gw, gh, u0, v0, u1, v1)

        raw = pygame.image.tostring(surf, "RGBA", True)
        self.texture = ctx.texture((atlas_w, atlas_h), 4, raw)
        self.texture.filter = (moderngl.LINEAR, moderngl.LINEAR)

    def append_text_quads(
        self,
        out_verts: list,
        text: str,
        x_px: float,
        y_px: float,
        color: Tuple[float, float, float],
        win_size: Tuple[int, int],
    ) -> float:
        win_w, win_h = max(win_size[0], 1), max(win_size[1], 1)
        r, g, b = color
        cx = x_px
        for ch in text:
            info = self.glyphs.get(ch) or self.glyphs[" "]
            gw, gh, u0, v0, u1, v1 = info
            if ch != " " and gw > 0 and gh > 0:
                x0 = -1.0 + 2.0 * (cx / win_w)
                x1 = -1.0 + 2.0 * ((cx + gw) / win_w)
                y1 = 1.0 - 2.0 * (y_px / win_h)
                y0 = 1.0 - 2.0 * ((y_px + gh) / win_h)
                out_verts.extend([
                    x0, y0, u0, v0, r, g, b,
                    x1, y0, u1, v0, r, g, b,
                    x1, y1, u1, v1, r, g, b,
                    x0, y0, u0, v0, r, g, b,
                    x1, y1, u1, v1, r, g, b,
                    x0, y1, u0, v1, r, g, b,
                ])
            cx += gw
        return cx - x_px

    def release(self) -> None:
        self.texture.release()
