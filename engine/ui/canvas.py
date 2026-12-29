"""UICanvas: manages anchored interactive Panels + zero-stall GPU TelemetryPanel."""

from typing import List, Sequence, Tuple

import moderngl
import numpy as np
import pygame

from .font import GLYPH_FRAG, GLYPH_VERT, GlyphFontAtlas
from .widgets import Panel, TextInput, UIFonts

QUAD_VERT = """
#version 330 core

in vec2 in_pos;
in vec2 in_uv;

out vec2 v_uv;

void main() {
    v_uv = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

QUAD_FRAG = """
#version 330 core

in vec2 v_uv;
uniform sampler2D u_tex;

out vec4 frag_color;

void main() {
    frag_color = texture(u_tex, v_uv);
}
"""


class UICanvas:
    """2D UI layer overlaid on the 3D scene: interactive Panels + zero-stall GPU telemetry."""

    def __init__(self, ctx: moderngl.Context, font_family: str = "Menlo,Monaco,DejaVu Sans Mono"):
        self.ctx = ctx
        self.fonts = UIFonts(font_family)
        self.quad_prog = ctx.program(vertex_shader=QUAD_VERT, fragment_shader=QUAD_FRAG)
        self.glyph_prog = ctx.program(vertex_shader=GLYPH_VERT, fragment_shader=GLYPH_FRAG)

        # Pre-baked GPU font atlases for zero-stall real-time telemetry updates
        self.atlas_big = GlyphFontAtlas(ctx, self.fonts.big)
        self.atlas_small = GlyphFontAtlas(ctx, self.fonts.body)

        self.stats_bg_tex = None
        self.stats_bg_size = (0, 0)
        self.stats_bg_vbo = ctx.buffer(reserve=6 * 4 * 4)
        self.stats_bg_vao = ctx.vertex_array(
            self.quad_prog, [(self.stats_bg_vbo, "2f 2f", "in_pos", "in_uv")]
        )

        self.max_glyph_verts = 6 * 320
        self.big_vbo = ctx.buffer(reserve=self.max_glyph_verts * 7 * 4, dynamic=True)
        self.big_vao = ctx.vertex_array(
            self.glyph_prog, [(self.big_vbo, "2f 2f 3f", "in_pos", "in_uv", "in_color")]
        )
        self.big_vert_count = 0

        self.small_vbo = ctx.buffer(reserve=self.max_glyph_verts * 7 * 4, dynamic=True)
        self.small_vao = ctx.vertex_array(
            self.glyph_prog, [(self.small_vbo, "2f 2f 3f", "in_pos", "in_uv", "in_color")]
        )
        self.small_vert_count = 0

        self.panels: List[Panel] = []
        self._last_win_size = (0, 0)

    def add_panel(self, panel: Panel) -> Panel:
        panel._vbo = self.ctx.buffer(reserve=6 * 4 * 4)
        panel._vao = self.ctx.vertex_array(
            self.quad_prog, [(panel._vbo, "2f 2f", "in_pos", "in_uv")]
        )
        panel.dirty = True
        self.panels.append(panel)
        return panel

    def remove_panel(self, panel: Panel) -> None:
        if panel in self.panels:
            self.panels.remove(panel)
            panel.release()

    def clear_telemetry(self) -> None:
        """Hide and clear the top-left GPU telemetry card."""
        self.big_vert_count = 0
        self.small_vert_count = 0
        if self.stats_bg_tex is not None:
            self.stats_bg_tex.release()
            self.stats_bg_tex = None
            self.stats_bg_size = (0, 0)

    def clear(self) -> None:
        """Release all active panels and clear telemetry (used when switching scenes)."""
        for p in self.panels:
            p.release()
        self.panels.clear()
        self.clear_telemetry()

    def _write_quad(
        self, vbo: moderngl.Buffer, x_px: float, y_px: float, w: int, h: int, win_size: Tuple[int, int]
    ) -> None:
        win_w, win_h = max(win_size[0], 1), max(win_size[1], 1)
        x0 = -1.0 + 2.0 * (x_px / win_w)
        x1 = -1.0 + 2.0 * ((x_px + w) / win_w)
        y1 = 1.0 - 2.0 * (y_px / win_h)
        y0 = 1.0 - 2.0 * ((y_px + h) / win_h)

        quad = np.array(
            [
                x0, y0, 0.0, 0.0,
                x1, y0, 1.0, 0.0,
                x1, y1, 1.0, 1.0,
                x0, y0, 0.0, 0.0,
                x1, y1, 1.0, 1.0,
                x0, y1, 0.0, 1.0,
            ],
            dtype=np.float32,
        )
        vbo.write(quad.tobytes())

    def _ensure_stats_backdrop(self, w: int, h: int, win_size: Tuple[int, int]) -> None:
        if self.stats_bg_tex is None or w > self.stats_bg_size[0] or h != self.stats_bg_size[1]:
            bw = max(w, 460)
            surf = pygame.Surface((bw, h), pygame.SRCALPHA)
            pygame.draw.rect(surf, (8, 12, 22, 188), (0, 0, bw, h), border_radius=10)
            pygame.draw.rect(surf, (80, 150, 235, 115), (0, 0, bw, h), width=1, border_radius=10)
            raw = pygame.image.tostring(surf, "RGBA", True)
            if self.stats_bg_tex is not None:
                self.stats_bg_tex.release()
            self.stats_bg_tex = self.ctx.texture((bw, h), 4, raw)
            self.stats_bg_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.stats_bg_size = (bw, h)
        self._write_quad(
            self.stats_bg_vbo, 16.0, 16.0, self.stats_bg_size[0], self.stats_bg_size[1], win_size
        )

    def set_telemetry(
        self,
        header: str,
        lines: Sequence[Tuple[str, Tuple[float, float, float]]],
        win_size: Tuple[int, int],
        header_color: Tuple[float, float, float] = (0.43, 0.96, 0.76),
    ) -> None:
        """Zero-stall GPU VBO update for the top-left real-time telemetry card."""
        pad_x, pad_y = 14.0, 10.0
        base_x = 16.0 + pad_x
        y = 16.0 + pad_y

        big_verts: list = []
        max_w = self.atlas_big.append_text_quads(big_verts, header, base_x, y, header_color, win_size)
        y += self.atlas_big.cell_h + 4.0

        small_verts: list = []
        for text, color in lines:
            lw = self.atlas_small.append_text_quads(small_verts, text, base_x, y, color, win_size)
            if lw > max_w:
                max_w = lw
            y += self.atlas_small.cell_h + 4.0

        card_w = int(max_w + pad_x * 2) + 8
        card_h = int(self.atlas_big.cell_h + len(lines) * (self.atlas_small.cell_h + 4.0) + pad_y * 2)
        self._ensure_stats_backdrop(card_w, card_h, win_size)

        self.big_vert_count = min(len(big_verts) // 7, self.max_glyph_verts)
        if self.big_vert_count > 0:
            arr = np.array(big_verts[: self.big_vert_count * 7], dtype=np.float32)
            self.big_vbo.write(arr.tobytes())

        self.small_vert_count = min(len(small_verts) // 7, self.max_glyph_verts)
        if self.small_vert_count > 0:
            arr = np.array(small_verts[: self.small_vert_count * 7], dtype=np.float32)
            self.small_vbo.write(arr.tobytes())

    def _sync_panel(self, panel: Panel, win_size: Tuple[int, int], resized: bool) -> None:
        if panel.dirty or panel._tex is None:
            surf = panel.layout_and_render_surface(self.fonts)
            w, h = surf.get_size()
            raw = pygame.image.tostring(surf, "RGBA", True)
            if panel._tex is None or panel._tex_size != (w, h):
                if panel._tex is not None:
                    panel._tex.release()
                panel._tex = self.ctx.texture((w, h), 4, raw)
                panel._tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
                panel._tex_size = (w, h)
            else:
                panel._tex.write(raw)
            ox, oy = panel.compute_screen_origin(w, h, win_size)
            panel.screen_rect = pygame.Rect(ox, oy, w, h)
            self._write_quad(panel._vbo, float(ox), float(oy), w, h, win_size)
            panel.dirty = False
        elif (resized or panel._position_dirty) and panel._tex is not None:
            w, h = panel._tex_size
            ox, oy = panel.compute_screen_origin(w, h, win_size)
            panel.screen_rect = pygame.Rect(ox, oy, w, h)
            self._write_quad(panel._vbo, float(ox), float(oy), w, h, win_size)
            panel._position_dirty = False

    def has_focused_input(self) -> bool:
        for p in self.panels:
            if not p.visible:
                continue
            for w in p.widgets:
                if isinstance(w, TextInput) and w.focused:
                    return True
        return False

    def handle_event(self, event: pygame.event.Event, win_size: Tuple[int, int]) -> bool:
        """Route mouse/keyboard events to visible UI panels. Returns True if consumed by UI."""
        resized = win_size != self._last_win_size
        for p in self.panels:
            if p.visible:
                self._sync_panel(p, win_size, resized)

        if event.type == pygame.KEYDOWN:
            for p in reversed(self.panels):
                if not p.visible:
                    continue
                for w in p.widgets:
                    if w.visible and w.on_key_down(event):
                        return True
            return False

        if event.type == pygame.MOUSEBUTTONDOWN:
            mx, my = event.pos
            for p in reversed(self.panels):
                if not p.visible:
                    continue
                if p.screen_rect.collidepoint(mx, my):
                    # Bring clicked panel to front (z-order focus for overlapping draggable panels)
                    if p is not self.panels[-1]:
                        self.panels.remove(p)
                        self.panels.append(p)
                    lx, ly = mx - p.screen_rect.x, my - p.screen_rect.y
                    if p.handle_header_mouse_down((lx, ly), (mx, my), event.button):
                        return True
                    if not p.collapsed:
                        for w in p.widgets:
                            if w.visible and w.on_mouse_down((lx, ly), event.button):
                                return True
                    # Clicking on panel background still blocks clicks from reaching 3D world
                    return True
            return False

        if event.type == pygame.MOUSEBUTTONUP:
            mx, my = event.pos
            consumed = False
            for p in reversed(self.panels):
                if not p.visible:
                    continue
                if p.handle_header_mouse_up(event.button):
                    consumed = True
                if not p.collapsed:
                    lx, ly = mx - p.screen_rect.x, my - p.screen_rect.y
                    for w in p.widgets:
                        if w.visible and w.on_mouse_up((lx, ly), event.button):
                            consumed = True
            return consumed

        if event.type == pygame.MOUSEMOTION:
            mx, my = event.pos
            consumed = False
            for p in reversed(self.panels):
                if not p.visible:
                    continue
                lx, ly = mx - p.screen_rect.x, my - p.screen_rect.y
                if p.handle_header_mouse_move((lx, ly), (mx, my), win_size):
                    consumed = True
                if not p.collapsed:
                    for w in p.widgets:
                        if w.visible and w.on_mouse_move((lx, ly)):
                            consumed = True
            return consumed

        return False

    def render(self, win_size: Tuple[int, int]) -> None:
        resized = win_size != self._last_win_size
        self._last_win_size = win_size

        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA

        # Zero-stall GPU telemetry card
        if self.stats_bg_tex is not None:
            self.stats_bg_tex.use(location=0)
            self.quad_prog["u_tex"].value = 0
            self.stats_bg_vao.render(moderngl.TRIANGLES)
        if self.big_vert_count > 0:
            self.atlas_big.texture.use(location=0)
            self.glyph_prog["u_atlas"].value = 0
            self.big_vao.render(moderngl.TRIANGLES, vertices=self.big_vert_count)
        if self.small_vert_count > 0:
            self.atlas_small.texture.use(location=0)
            self.glyph_prog["u_atlas"].value = 0
            self.small_vao.render(moderngl.TRIANGLES, vertices=self.small_vert_count)

        # Modular interactive panels
        for p in self.panels:
            if not p.visible:
                continue
            self._sync_panel(p, win_size, resized)
            if p._tex is not None:
                p._tex.use(location=0)
                self.quad_prog["u_tex"].value = 0
                p._vao.render(moderngl.TRIANGLES)

    def release(self) -> None:
        for p in self.panels:
            p.release()
        self.panels.clear()
        if self.stats_bg_tex is not None:
            self.stats_bg_tex.release()
        self.atlas_big.release()
        self.atlas_small.release()
        for obj in (
            self.stats_bg_vao,
            self.stats_bg_vbo,
            self.big_vao,
            self.big_vbo,
            self.small_vao,
            self.small_vbo,
            self.glyph_prog,
            self.quad_prog,
        ):
            obj.release()
