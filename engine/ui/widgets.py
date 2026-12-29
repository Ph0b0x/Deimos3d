"""Modular interactive 2D UI widgets: Panel (collapsible/draggable), Label, Image, Button, Toggle, Slider, TextInput, ProgressBar, Dropdown, ColorPicker."""

import colorsys
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pygame


class UIFonts:
    """Shared font set created once by UICanvas and passed to widgets during layout/draw."""

    def __init__(self, family: str = "Menlo,Monaco,DejaVu Sans Mono"):
        self.big = pygame.font.SysFont(family, 19, bold=True)
        self.title = pygame.font.SysFont(family, 13, bold=True)
        self.body = pygame.font.SysFont(family, 13)
        self.small = pygame.font.SysFont(family, 12)


class UIWidget:
    """Base interactive 2D widget placed inside a Panel."""

    def __init__(self):
        self.panel: Optional["Panel"] = None
        self.rect = pygame.Rect(0, 0, 0, 0)  # Local rect inside parent Panel
        self.hovered = False
        self.visible = True

    def mark_dirty(self) -> None:
        if self.panel is not None:
            self.panel.dirty = True

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        return (100, 22)

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        pass

    def on_mouse_move(self, local_pos: Tuple[int, int]) -> bool:
        now_hover = self.rect.collidepoint(local_pos)
        if now_hover != self.hovered:
            self.hovered = now_hover
            self.mark_dirty()
        return False

    def on_mouse_down(self, local_pos: Tuple[int, int], button: int) -> bool:
        return False

    def on_mouse_up(self, local_pos: Tuple[int, int], button: int) -> bool:
        return False

    def on_key_down(self, event: pygame.event.Event) -> bool:
        return False


class Divider(UIWidget):
    """Subtle horizontal separator line."""

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        return (40, 8)

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        y = self.rect.y + self.rect.height // 2
        pygame.draw.line(
            surf, (80, 150, 235, 70), (self.rect.x, y), (self.rect.right, y), 1
        )


class Label(UIWidget):
    """Text label with optional left shortcut badge (e.g. 'Left Drag' | 'Rotate Planet')."""

    def __init__(
        self,
        text: str,
        badge: Optional[str] = None,
        color: Tuple[int, int, int] = (210, 224, 242),
        bold: bool = False,
        badge_width: int = 86,
    ):
        super().__init__()
        self._text = text
        self.badge = badge
        self.color = color
        self.bold = bold
        self.badge_width = badge_width

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, val: str) -> None:
        if val != self._text:
            self._text = val
            self.mark_dirty()

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        f = fonts.title if self.bold else fonts.body
        ts = f.render(self._text, True, self.color)
        w = ts.get_width() + (self.badge_width + 10 if self.badge else 0)
        return (w, max(ts.get_height() + 4, 20))

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        x = self.rect.x
        y = self.rect.y + 2
        if self.badge:
            bs = fonts.title.render(self.badge, True, (110, 245, 195))
            pygame.draw.rect(
                surf,
                (28, 44, 72, 185),
                (x, self.rect.y, self.badge_width, self.rect.height - 2),
                border_radius=4,
            )
            surf.blit(bs, (x + 6, y))
            x += self.badge_width + 10
        f = fonts.title if self.bold else fonts.body
        ts = f.render(self._text, True, self.color)
        surf.blit(ts, (x, y))


class ImageWidget(UIWidget):
    """Displays a loaded PNG/JPG image or procedural pygame.Surface inside a Panel."""

    def __init__(
        self,
        source: Union[str, Path, pygame.Surface],
        size: Optional[Tuple[int, int]] = None,
        border_color: Optional[Tuple[int, int, int, int]] = (80, 150, 235, 120),
    ):
        super().__init__()
        if isinstance(source, pygame.Surface):
            base = source.convert_alpha() if pygame.display.get_surface() else source.copy()
        else:
            raw = pygame.image.load(str(source))
            base = raw.convert_alpha() if pygame.display.get_surface() else raw
        if size is not None:
            self.surface = pygame.transform.smoothscale(base, size)
        else:
            self.surface = base
        self.border_color = border_color

    def set_surface(self, surf: pygame.Surface) -> None:
        self.surface = surf
        self.mark_dirty()

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        return self.surface.get_size()

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        surf.blit(self.surface, (self.rect.x, self.rect.y))
        if self.border_color is not None:
            pygame.draw.rect(
                surf,
                self.border_color,
                (self.rect.x, self.rect.y, self.surface.get_width(), self.surface.get_height()),
                width=1,
                border_radius=4,
            )


class Button(UIWidget):
    """Clickable button with hover feedback and optional shortcut key badge."""

    def __init__(
        self,
        label: str,
        on_click: Optional[Callable[[], None]] = None,
        badge: Optional[str] = None,
        badge_width: int = 86,
    ):
        super().__init__()
        self._label = label
        self.on_click = on_click
        self.badge = badge
        self.badge_width = badge_width

    @property
    def label(self) -> str:
        return self._label

    @label.setter
    def label(self, val: str) -> None:
        if val != self._label:
            self._label = val
            self.mark_dirty()

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        ts = fonts.body.render(self._label, True, (235, 242, 255))
        w = ts.get_width() + 18 + (self.badge_width + 8 if self.badge else 0)
        return (w, max(ts.get_height() + 8, 24))

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        bg = (42, 72, 118, 220) if self.hovered else (22, 36, 62, 195)
        border = (110, 245, 195, 190) if self.hovered else (80, 145, 225, 110)
        pygame.draw.rect(surf, bg, self.rect, border_radius=5)
        pygame.draw.rect(surf, border, self.rect, width=1, border_radius=5)

        x = self.rect.x + 6
        ty = self.rect.y + (self.rect.height - fonts.body.get_height()) // 2
        if self.badge:
            bs = fonts.title.render(self.badge, True, (110, 245, 195))
            pygame.draw.rect(
                surf,
                (14, 24, 42, 210),
                (x, self.rect.y + 3, self.badge_width - 6, self.rect.height - 6),
                border_radius=3,
            )
            surf.blit(bs, (x + 5, ty))
            x += self.badge_width + 2
        ts = fonts.body.render(self._label, True, (235, 244, 255))
        surf.blit(ts, (x, ty))

    def on_mouse_down(self, local_pos: Tuple[int, int], button: int) -> bool:
        if button == 1 and self.rect.collidepoint(local_pos):
            if self.on_click is not None:
                self.on_click()
            return True
        return False


class Toggle(UIWidget):
    """Clickable ON/OFF toggle row with optional shortcut badge."""

    def __init__(
        self,
        label: str,
        value: bool = True,
        on_change: Optional[Callable[[bool], None]] = None,
        badge: Optional[str] = None,
        badge_width: int = 86,
    ):
        super().__init__()
        self.label = label
        self._value = bool(value)
        self.on_change = on_change
        self.badge = badge
        self.badge_width = badge_width

    @property
    def value(self) -> bool:
        return self._value

    @value.setter
    def value(self, val: bool) -> None:
        b = bool(val)
        if b != self._value:
            self._value = b
            self.mark_dirty()

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        ts = fonts.body.render(self.label, True, (235, 242, 255))
        w = ts.get_width() + 58 + (self.badge_width + 8 if self.badge else 0)
        return (w, max(ts.get_height() + 8, 24))

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        bg = (36, 58, 96, 210) if self.hovered else (18, 28, 48, 170)
        border = (110, 245, 195, 165) if self.hovered else (70, 120, 190, 90)
        pygame.draw.rect(surf, bg, self.rect, border_radius=5)
        pygame.draw.rect(surf, border, self.rect, width=1, border_radius=5)

        x = self.rect.x + 6
        ty = self.rect.y + (self.rect.height - fonts.body.get_height()) // 2
        if self.badge:
            bs = fonts.title.render(self.badge, True, (110, 245, 195))
            pygame.draw.rect(
                surf,
                (14, 24, 42, 210),
                (x, self.rect.y + 3, self.badge_width - 6, self.rect.height - 6),
                border_radius=3,
            )
            surf.blit(bs, (x + 5, ty))
            x += self.badge_width + 2

        ts = fonts.body.render(self.label, True, (226, 236, 250))
        surf.blit(ts, (x, ty))

        # Right-aligned ON/OFF pill
        pill_w, pill_h = 36, self.rect.height - 8
        pill_x = self.rect.right - pill_w - 6
        pill_y = self.rect.y + 4
        pill_col = (46, 175, 130, 235) if self._value else (58, 68, 86, 210)
        pygame.draw.rect(surf, pill_col, (pill_x, pill_y, pill_w, pill_h), border_radius=4)
        st = fonts.small.render("ON" if self._value else "OFF", True, (245, 252, 255))
        surf.blit(
            st,
            (pill_x + (pill_w - st.get_width()) // 2, pill_y + (pill_h - st.get_height()) // 2),
        )

    def on_mouse_down(self, local_pos: Tuple[int, int], button: int) -> bool:
        if button == 1 and self.rect.collidepoint(local_pos):
            self._value = not self._value
            self.mark_dirty()
            if self.on_change is not None:
                self.on_change(self._value)
            return True
        return False


class Slider(UIWidget):
    """Interactive draggable floating-point slider widget."""

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        value: float,
        on_change: Optional[Callable[[float], None]] = None,
        fmt: str = "{:.2f}",
    ):
        super().__init__()
        self.label = label
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self._value = max(self.min_val, min(self.max_val, float(value)))
        self.on_change = on_change
        self.fmt = fmt
        self.dragging = False

    @property
    def value(self) -> float:
        return self._value

    @value.setter
    def value(self, val: float) -> None:
        clamped = max(self.min_val, min(self.max_val, float(val)))
        if abs(clamped - self._value) > 1e-6:
            self._value = clamped
            self.mark_dirty()

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        return (220, fonts.small.get_height() + 18)

    def _track_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x + 4, self.rect.bottom - 10, self.rect.width - 8, 6)

    def _set_from_x(self, mx: int) -> None:
        tr = self._track_rect()
        t = (mx - tr.x) / max(tr.width, 1)
        t = max(0.0, min(1.0, t))
        new_v = self.min_val + t * (self.max_val - self.min_val)
        if abs(new_v - self._value) > 1e-5:
            self._value = new_v
            self.mark_dirty()
            if self.on_change is not None:
                self.on_change(self._value)

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        lbl = fonts.small.render(self.label, True, (205, 222, 244))
        val_s = fonts.small.render(self.fmt.format(self._value), True, (110, 245, 195))
        surf.blit(lbl, (self.rect.x + 2, self.rect.y))
        surf.blit(val_s, (self.rect.right - val_s.get_width() - 2, self.rect.y))

        tr = self._track_rect()
        pygame.draw.rect(surf, (24, 38, 64, 220), tr, border_radius=3)
        span = max(self.max_val - self.min_val, 1e-6)
        ratio = (self._value - self.min_val) / span
        fill_w = max(4, int(tr.width * ratio))
        pygame.draw.rect(surf, (80, 190, 240, 235), (tr.x, tr.y, fill_w, tr.height), border_radius=3)
        knob_x = tr.x + int(tr.width * ratio)
        knob_col = (145, 255, 215, 255) if (self.hovered or self.dragging) else (225, 240, 255, 245)
        pygame.draw.circle(surf, knob_col, (knob_x, tr.centery), 6)

    def on_mouse_down(self, local_pos: Tuple[int, int], button: int) -> bool:
        if button == 1 and self.rect.collidepoint(local_pos):
            self.dragging = True
            self._set_from_x(local_pos[0])
            self.mark_dirty()
            return True
        return False

    def on_mouse_move(self, local_pos: Tuple[int, int]) -> bool:
        super().on_mouse_move(local_pos)
        if self.dragging:
            self._set_from_x(local_pos[0])
            return True
        return False

    def on_mouse_up(self, local_pos: Tuple[int, int], button: int) -> bool:
        if button == 1 and self.dragging:
            self.dragging = False
            self.mark_dirty()
            return True
        return False


class ProgressBar(UIWidget):
    """Progress indicator bar with label, percentage readout, and customizable accent color."""

    def __init__(
        self,
        label: str = "Progress",
        value: float = 0.0,
        fill_color: Tuple[int, int, int] = (72, 218, 172),
        show_percent: bool = True,
        bar_height: int = 10,
    ):
        super().__init__()
        self._label = label
        self._value = max(0.0, min(1.0, float(value)))
        self._fill_color = fill_color
        self.show_percent = show_percent
        self.bar_height = max(int(bar_height), 6)

    @property
    def label(self) -> str:
        return self._label

    @label.setter
    def label(self, val: str) -> None:
        if val != self._label:
            self._label = val
            self.mark_dirty()

    @property
    def value(self) -> float:
        return self._value

    @value.setter
    def value(self, val: float) -> None:
        clamped = max(0.0, min(1.0, float(val)))
        if abs(clamped - self._value) >= 0.002 or (clamped in (0.0, 1.0) and clamped != self._value):
            self._value = clamped
            self.mark_dirty()

    @property
    def fill_color(self) -> Tuple[int, int, int]:
        return self._fill_color

    @fill_color.setter
    def fill_color(self, col: Tuple[int, int, int]) -> None:
        if col != self._fill_color:
            self._fill_color = col
            self.mark_dirty()

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        top_h = fonts.small.get_height() + 5 if (self._label or self.show_percent) else 0
        return (220, top_h + self.bar_height + 4)

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        y = self.rect.y
        if self._label or self.show_percent:
            if self._label:
                ls = fonts.small.render(self._label, True, (205, 222, 244))
                surf.blit(ls, (self.rect.x + 2, y))
            if self.show_percent:
                ps = fonts.small.render(f"{int(round(self._value * 100)):3d}%", True, (110, 245, 195))
                surf.blit(ps, (self.rect.right - ps.get_width() - 2, y))
            y += fonts.small.get_height() + 5

        bar_rect = pygame.Rect(self.rect.x + 2, y, self.rect.width - 4, self.bar_height)
        pygame.draw.rect(surf, (18, 30, 52, 230), bar_rect, border_radius=4)
        pygame.draw.rect(surf, (75, 135, 205, 110), bar_rect, width=1, border_radius=4)

        fill_w = int((bar_rect.width - 2) * self._value)
        if fill_w > 0:
            r, g, b = self._fill_color
            fill_rect = pygame.Rect(bar_rect.x + 1, bar_rect.y + 1, fill_w, bar_rect.height - 2)
            pygame.draw.rect(surf, (r, g, b, 240), fill_rect, border_radius=3)
            # Subtle top highlight sheen
            hi_rect = pygame.Rect(fill_rect.x, fill_rect.y, fill_rect.width, max(2, fill_rect.height // 3))
            pygame.draw.rect(
                surf,
                (min(r + 45, 255), min(g + 45, 255), min(b + 45, 255), 140),
                hi_rect,
                border_radius=2,
            )


class Dropdown(UIWidget):
    """Expandable option selector with inline dropdown menu and hover selection."""

    def __init__(
        self,
        label: str,
        options: Sequence[str],
        selected_index: int = 0,
        on_change: Optional[Callable[[int, str], None]] = None,
    ):
        super().__init__()
        self.label = label
        self._options: List[str] = list(options) if options else ["(none)"]
        self._selected = max(0, min(len(self._options) - 1, int(selected_index)))
        self.on_change = on_change
        self.open = False
        self._hovered_option: int = -1
        self._row_h = 24

    @property
    def selected_index(self) -> int:
        return self._selected

    @selected_index.setter
    def selected_index(self, idx: int) -> None:
        clamped = max(0, min(len(self._options) - 1, int(idx)))
        if clamped != self._selected:
            self._selected = clamped
            self.mark_dirty()

    @property
    def selected_option(self) -> str:
        return self._options[self._selected]

    def set_options(self, options: Sequence[str], selected_index: int = 0) -> None:
        self._options = list(options) if options else ["(none)"]
        self._selected = max(0, min(len(self._options) - 1, int(selected_index)))
        self.open = False
        self.mark_dirty()

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        lw = fonts.small.size(self.label)[0] if self.label else 0
        opt_w = max(fonts.body.size(o)[0] for o in self._options) + 34
        w = max(220, lw + opt_w + 18)
        h = self._row_h + (len(self._options) * 22 + 4 if self.open else 0)
        return (w, h)

    def _header_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x, self.rect.y, self.rect.width, self._row_h)

    def _option_rect(self, idx: int) -> pygame.Rect:
        return pygame.Rect(self.rect.x + 4, self.rect.y + self._row_h + 2 + idx * 22, self.rect.width - 8, 20)

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        hr = self._header_rect()
        bg = (36, 62, 104, 220) if (self.hovered or self.open) else (20, 32, 56, 195)
        border = (110, 245, 195, 185) if (self.hovered or self.open) else (80, 145, 225, 110)
        pygame.draw.rect(surf, bg, hr, border_radius=5)
        pygame.draw.rect(surf, border, hr, width=1, border_radius=5)

        ty = hr.y + (hr.height - fonts.small.get_height()) // 2
        if self.label:
            ls = fonts.small.render(self.label, True, (175, 198, 226))
            surf.blit(ls, (hr.x + 8, ty))

        val_txt = fonts.body.render(self.selected_option, True, (238, 246, 255))
        vy = hr.y + (hr.height - val_txt.get_height()) // 2
        surf.blit(val_txt, (hr.right - val_txt.get_width() - 24, vy))

        # Chevron arrow
        cx, cy = hr.right - 12, hr.centery
        if self.open:
            pts = [(cx - 4, cy + 2), (cx + 4, cy + 2), (cx, cy - 3)]
        else:
            pts = [(cx - 4, cy - 2), (cx + 4, cy - 2), (cx, cy + 3)]
        pygame.draw.polygon(surf, (110, 245, 195), pts)

        if self.open:
            list_bg = pygame.Rect(
                self.rect.x + 2,
                self.rect.y + self._row_h + 1,
                self.rect.width - 4,
                len(self._options) * 22 + 3,
            )
            pygame.draw.rect(surf, (12, 20, 36, 240), list_bg, border_radius=5)
            pygame.draw.rect(surf, (80, 150, 235, 120), list_bg, width=1, border_radius=5)

            for i, opt in enumerate(self._options):
                orr = self._option_rect(i)
                if i == self._hovered_option:
                    pygame.draw.rect(surf, (46, 82, 134, 220), orr, border_radius=4)
                elif i == self._selected:
                    pygame.draw.rect(surf, (28, 54, 88, 210), orr, border_radius=4)
                if i == self._selected:
                    pygame.draw.rect(
                        surf, (110, 245, 195, 240), (orr.x + 3, orr.y + 3, 3, orr.height - 6), border_radius=1
                    )
                col = (110, 245, 195) if i == self._selected else (225, 235, 248)
                osurf = fonts.small.render(opt, True, col)
                surf.blit(osurf, (orr.x + 12, orr.y + (orr.height - osurf.get_height()) // 2))

    def on_mouse_move(self, local_pos: Tuple[int, int]) -> bool:
        super().on_mouse_move(local_pos)
        if self.open:
            new_hov = -1
            for i in range(len(self._options)):
                if self._option_rect(i).collidepoint(local_pos):
                    new_hov = i
                    break
            if new_hov != self._hovered_option:
                self._hovered_option = new_hov
                self.mark_dirty()
        elif self._hovered_option != -1:
            self._hovered_option = -1
        return False

    def on_mouse_down(self, local_pos: Tuple[int, int], button: int) -> bool:
        if button != 1:
            return False
        if self._header_rect().collidepoint(local_pos):
            self.open = not self.open
            self._hovered_option = -1
            self.mark_dirty()
            return True
        if self.open:
            for i in range(len(self._options)):
                if self._option_rect(i).collidepoint(local_pos):
                    changed = i != self._selected
                    self._selected = i
                    self.open = False
                    self._hovered_option = -1
                    self.mark_dirty()
                    if changed and self.on_change is not None:
                        self.on_change(self._selected, self._options[self._selected])
                    return True
            # Click outside options closes dropdown
            self.open = False
            self.mark_dirty()
        return False


class ColorPicker(UIWidget):
    """Expandable HSV ColorPicker with 2D Sat/Val square, Hue slider, and quick color presets."""

    PRESETS: Tuple[Tuple[float, float, float], ...] = (
        (0.95, 0.36, 0.26),  # Coral
        (0.98, 0.74, 0.22),  # Gold
        (0.24, 0.86, 0.56),  # Emerald
        (0.22, 0.84, 0.96),  # Cyan
        (0.32, 0.54, 0.98),  # Cobalt
        (0.68, 0.40, 0.96),  # Violet
        (0.96, 0.34, 0.68),  # Magenta
        (0.92, 0.94, 0.98),  # Pearl
    )

    def __init__(
        self,
        label: str = "Color",
        color: Tuple[float, float, float] = (0.24, 0.82, 0.95),
        on_change: Optional[Callable[[Tuple[float, float, float]], None]] = None,
        expanded: bool = False,
    ):
        super().__init__()
        self.label = label
        self.on_change = on_change
        self.expanded = bool(expanded)
        r, g, b = (max(0.0, min(1.0, float(c))) for c in color)
        self._h, self._s, self._v = colorsys.rgb_to_hsv(r, g, b)
        self._drag_mode: Optional[str] = None  # "sv" | "hue" | None
        self._sv_cache: Optional[pygame.Surface] = None
        self._sv_cache_key: Optional[Tuple[int, int, int]] = None
        self._hue_cache: Optional[pygame.Surface] = None
        self._hue_cache_w: int = 0
        self._header_h = 24
        self._sv_h = 88
        self._hue_h = 14
        self._swatch_h = 18

    @property
    def color(self) -> Tuple[float, float, float]:
        return colorsys.hsv_to_rgb(self._h, self._s, self._v)

    @color.setter
    def color(self, rgb: Tuple[float, float, float]) -> None:
        r, g, b = (max(0.0, min(1.0, float(c))) for c in rgb)
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        if abs(h - self._h) > 1e-4 or abs(s - self._s) > 1e-4 or abs(v - self._v) > 1e-4:
            self._h, self._s, self._v = h, s, v
            self.mark_dirty()

    @property
    def rgb255(self) -> Tuple[int, int, int]:
        r, g, b = self.color
        return (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))

    @property
    def hex_str(self) -> str:
        r, g, b = self.rgb255
        return f"#{r:02X}{g:02X}{b:02X}"

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        if not self.expanded:
            return (220, self._header_h)
        return (220, self._header_h + 6 + self._sv_h + 8 + self._hue_h + 8 + self._swatch_h + 4)

    def _header_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x, self.rect.y, self.rect.width, self._header_h)

    def _sv_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x + 4, self.rect.y + self._header_h + 6, self.rect.width - 8, self._sv_h)

    def _hue_rect(self) -> pygame.Rect:
        sv = self._sv_rect()
        return pygame.Rect(sv.x, sv.bottom + 8, sv.width, self._hue_h)

    def _swatch_rect(self, idx: int) -> pygame.Rect:
        hr = self._hue_rect()
        n = len(self.PRESETS)
        gap = 4
        sw = max(12, (hr.width - gap * (n - 1)) // n)
        return pygame.Rect(hr.x + idx * (sw + gap), hr.bottom + 8, sw, self._swatch_h)

    def _ensure_sv_surface(self, w: int, h: int) -> pygame.Surface:
        hue_key = int(round(self._h * 360.0))
        key = (w, h, hue_key)
        if self._sv_cache is not None and self._sv_cache_key == key:
            return self._sv_cache
        # Vectorized SV square generation in NumPy (sub-millisecond)
        hr, hg, hb = colorsys.hsv_to_rgb(self._h, 1.0, 1.0)
        sx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        vy = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None, None]
        pure = np.array([hr, hg, hb], dtype=np.float32)[None, None, :]
        rgb = ((1.0 - sx) + sx * pure) * vy
        arr = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        # pygame.surfarray expects (W, H, 3)
        surf = pygame.surfarray.make_surface(np.transpose(arr, (1, 0, 2)))
        self._sv_cache = surf
        self._sv_cache_key = key
        return surf

    def _ensure_hue_surface(self, w: int, h: int) -> pygame.Surface:
        if self._hue_cache is not None and self._hue_cache_w == w:
            return self._hue_cache
        hs = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)
        cols = np.array([colorsys.hsv_to_rgb(float(hv), 1.0, 1.0) for hv in hs], dtype=np.float32)
        arr = np.clip(cols * 255.0, 0, 255).astype(np.uint8)
        grid = np.repeat(arr[:, None, :], h, axis=1)  # (W, H, 3)
        self._hue_cache = pygame.surfarray.make_surface(grid)
        self._hue_cache_w = w
        return self._hue_cache

    def _emit(self) -> None:
        self.mark_dirty()
        if self.on_change is not None:
            self.on_change(self.color)

    def _update_sv(self, local_pos: Tuple[int, int]) -> None:
        sv = self._sv_rect()
        self._s = max(0.0, min(1.0, (local_pos[0] - sv.x) / max(sv.width - 1, 1)))
        self._v = max(0.0, min(1.0, 1.0 - (local_pos[1] - sv.y) / max(sv.height - 1, 1)))
        self._emit()

    def _update_hue(self, local_pos: Tuple[int, int]) -> None:
        hr = self._hue_rect()
        self._h = max(0.0, min(0.9999, (local_pos[0] - hr.x) / max(hr.width - 1, 1)))
        self._emit()

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        hdr = self._header_rect()
        bg = (36, 58, 96, 210) if (self.hovered or self.expanded) else (18, 28, 48, 175)
        border = (110, 245, 195, 175) if (self.hovered or self.expanded) else (70, 120, 190, 95)
        pygame.draw.rect(surf, bg, hdr, border_radius=5)
        pygame.draw.rect(surf, border, hdr, width=1, border_radius=5)

        ls = fonts.small.render(self.label, True, (215, 228, 246))
        surf.blit(ls, (hdr.x + 8, hdr.y + (hdr.height - ls.get_height()) // 2))

        swatch = pygame.Rect(hdr.right - 40, hdr.y + 4, 34, hdr.height - 8)
        pygame.draw.rect(surf, (*self.rgb255, 255), swatch, border_radius=4)
        pygame.draw.rect(surf, (235, 245, 255, 180), swatch, width=1, border_radius=4)

        hs = fonts.small.render(self.hex_str, True, (150, 182, 215))
        surf.blit(hs, (swatch.x - hs.get_width() - 8, hdr.y + (hdr.height - hs.get_height()) // 2))

        if not self.expanded:
            return

        # 2D Saturation / Value square
        sv = self._sv_rect()
        surf.blit(self._ensure_sv_surface(sv.width, sv.height), (sv.x, sv.y))
        pygame.draw.rect(surf, (110, 165, 235, 140), sv, width=1)
        cx = sv.x + int(self._s * (sv.width - 1))
        cy = sv.y + int((1.0 - self._v) * (sv.height - 1))
        pygame.draw.circle(surf, (10, 14, 22), (cx, cy), 6, width=2)
        pygame.draw.circle(surf, (255, 255, 255), (cx, cy), 5, width=2)

        # Horizontal Hue bar
        hr = self._hue_rect()
        surf.blit(self._ensure_hue_surface(hr.width, hr.height), (hr.x, hr.y))
        pygame.draw.rect(surf, (110, 165, 235, 140), hr, width=1)
        hx = hr.x + int(self._h * (hr.width - 1))
        pygame.draw.rect(surf, (255, 255, 255), (hx - 3, hr.y - 2, 6, hr.height + 4), width=2, border_radius=2)

        # Quick preset swatches
        for i, prgb in enumerate(self.PRESETS):
            sr = self._swatch_rect(i)
            c255 = (int(prgb[0] * 255), int(prgb[1] * 255), int(prgb[2] * 255), 255)
            pygame.draw.rect(surf, c255, sr, border_radius=3)
            pygame.draw.rect(surf, (220, 235, 255, 120), sr, width=1, border_radius=3)

    def on_mouse_down(self, local_pos: Tuple[int, int], button: int) -> bool:
        if button != 1:
            return False
        if self._header_rect().collidepoint(local_pos):
            self.expanded = not self.expanded
            self.mark_dirty()
            return True
        if not self.expanded:
            return False
        if self._sv_rect().collidepoint(local_pos):
            self._drag_mode = "sv"
            self._update_sv(local_pos)
            return True
        if self._hue_rect().collidepoint(local_pos):
            self._drag_mode = "hue"
            self._update_hue(local_pos)
            return True
        for i, prgb in enumerate(self.PRESETS):
            if self._swatch_rect(i).collidepoint(local_pos):
                self._h, self._s, self._v = colorsys.rgb_to_hsv(*prgb)
                self._emit()
                return True
        return False

    def on_mouse_move(self, local_pos: Tuple[int, int]) -> bool:
        super().on_mouse_move(local_pos)
        if self._drag_mode == "sv":
            self._update_sv(local_pos)
            return True
        if self._drag_mode == "hue":
            self._update_hue(local_pos)
            return True
        return False

    def on_mouse_up(self, local_pos: Tuple[int, int], button: int) -> bool:
        if button == 1 and self._drag_mode is not None:
            self._drag_mode = None
            return True
        return False


class TextInput(UIWidget):
    """Focusable keyboard text input field (used for seeds, naming, search, etc.)."""

    def __init__(
        self,
        placeholder: str = "",
        value: str = "",
        max_len: int = 24,
        on_submit: Optional[Callable[[str], None]] = None,
        on_cancel: Optional[Callable[[], None]] = None,
    ):
        super().__init__()
        self.placeholder = placeholder
        self._value = value
        self.max_len = max_len
        self.on_submit = on_submit
        self.on_cancel = on_cancel
        self.focused = False

    @property
    def value(self) -> str:
        return self._value

    @value.setter
    def value(self, val: str) -> None:
        if val != self._value:
            self._value = val
            self.mark_dirty()

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        return (320, fonts.big.get_height() + 12)

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        bg = (20, 34, 58, 235)
        border = (110, 245, 195, 220) if self.focused else (80, 140, 210, 120)
        pygame.draw.rect(surf, bg, self.rect, border_radius=6)
        pygame.draw.rect(surf, border, self.rect, width=1, border_radius=6)
        if self._value or self.focused:
            txt = f"> {self._value}{'_' if self.focused else ''}"
            col = (110, 245, 195)
        else:
            txt = f"> {self.placeholder}"
            col = (125, 145, 175)
        ts = fonts.big.render(txt, True, col)
        ty = self.rect.y + (self.rect.height - ts.get_height()) // 2
        surf.blit(ts, (self.rect.x + 8, ty))

    def on_mouse_down(self, local_pos: Tuple[int, int], button: int) -> bool:
        if button == 1 and self.rect.collidepoint(local_pos):
            self.focused = True
            self.mark_dirty()
            return True
        return False

    def on_key_down(self, event: pygame.event.Event) -> bool:
        if not self.focused:
            return False
        if event.key == pygame.K_ESCAPE:
            self.focused = False
            self.mark_dirty()
            if self.on_cancel is not None:
                self.on_cancel()
            return True
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            val = self._value
            self.focused = False
            self.mark_dirty()
            if self.on_submit is not None:
                self.on_submit(val)
            return True
        if event.key == pygame.K_BACKSPACE:
            self._value = self._value[:-1]
            self.mark_dirty()
            return True
        ch = event.unicode
        if ch and ch.isprintable() and len(self._value) < self.max_len:
            self._value += ch
            self.mark_dirty()
            return True
        return True


class Hotbar(UIWidget):
    """Horizontal Minecraft-style item/defense hotbar with numbered slots, costs, lock state, & selection."""

    def __init__(
        self,
        slots: Sequence[dict],
        selected_index: int = 0,
        on_select: Optional[Callable[[int], None]] = None,
        slot_size: Tuple[int, int] = (92, 68),
        gap: int = 8,
    ):
        """Each slot dict: {key, label, sublabel, color (r,g,b 0-255), unlocked (bool), affordable (bool)}."""
        super().__init__()
        self.slots: List[dict] = [dict(s) for s in slots]
        self._selected = max(0, min(len(self.slots) - 1, int(selected_index))) if self.slots else 0
        self.on_select = on_select
        self.slot_w, self.slot_h = slot_size
        self.gap = int(gap)
        self._hovered_idx = -1

    @property
    def selected_index(self) -> int:
        return self._selected

    @selected_index.setter
    def selected_index(self, idx: int) -> None:
        if not self.slots:
            return
        clamped = max(0, min(len(self.slots) - 1, int(idx)))
        if clamped != self._selected:
            self._selected = clamped
            self.mark_dirty()

    def update_slot(self, idx: int, **kwargs) -> None:
        if 0 <= idx < len(self.slots):
            changed = False
            for k, v in kwargs.items():
                if self.slots[idx].get(k) != v:
                    self.slots[idx][k] = v
                    changed = True
            if changed:
                self.mark_dirty()

    def measure(self, fonts: UIFonts) -> Tuple[int, int]:
        n = max(len(self.slots), 1)
        return (n * self.slot_w + (n - 1) * self.gap, self.slot_h)

    def _slot_rect(self, idx: int) -> pygame.Rect:
        x = self.rect.x + idx * (self.slot_w + self.gap)
        return pygame.Rect(x, self.rect.y, self.slot_w, self.slot_h)

    def draw(self, surf: pygame.Surface, fonts: UIFonts) -> None:
        for i, s in enumerate(self.slots):
            r = self._slot_rect(i)
            unlocked = bool(s.get("unlocked", True))
            affordable = bool(s.get("affordable", True))
            selected = i == self._selected and unlocked
            hovered = i == self._hovered_idx

            if not unlocked:
                bg = (14, 18, 28, 210)
                border = (64, 76, 98, 130)
                bw = 1
            elif selected:
                bg = (28, 56, 92, 238)
                border = (110, 248, 196, 245)
                bw = 2
            elif hovered:
                bg = (24, 42, 72, 225)
                border = (110, 185, 245, 200)
                bw = 2
            else:
                bg = (16, 24, 42, 215)
                border = (78, 130, 198, 125)
                bw = 1

            pygame.draw.rect(surf, bg, r, border_radius=7)
            pygame.draw.rect(surf, border, r, width=bw, border_radius=7)

            # Slot hotkey badge top-left
            key_txt = str(s.get("key", i + 1))
            ks = fonts.small.render(key_txt, True, (110, 245, 195) if unlocked else (110, 120, 140))
            surf.blit(ks, (r.x + 6, r.y + 4))

            # Color icon emblem in top-center
            col = s.get("color", (100, 210, 255))
            if not unlocked:
                col = (75, 84, 102)
            emblem = pygame.Rect(r.centerx - 11, r.y + 8, 22, 16)
            pygame.draw.rect(surf, (*col, 240), emblem, border_radius=4)
            pygame.draw.rect(surf, (240, 248, 255, 160 if unlocked else 70), emblem, width=1, border_radius=4)

            # Name centered
            lbl_col = (238, 246, 255) if unlocked else (120, 132, 152)
            ls = fonts.small.render(str(s.get("label", "")), True, lbl_col)
            surf.blit(ls, (r.centerx - ls.get_width() // 2, r.y + 29))

            # Bottom cost / LOCKED tag
            if not unlocked:
                sub = "LOCKED"
                scol = (235, 145, 95)
            else:
                sub = str(s.get("sublabel", ""))
                scol = (110, 245, 195) if affordable else (245, 105, 105)
            ss = fonts.small.render(sub, True, scol)
            surf.blit(ss, (r.centerx - ss.get_width() // 2, r.bottom - ss.get_height() - 5))

    def on_mouse_move(self, local_pos: Tuple[int, int]) -> bool:
        super().on_mouse_move(local_pos)
        new_h = -1
        for i in range(len(self.slots)):
            if self._slot_rect(i).collidepoint(local_pos):
                new_h = i
                break
        if new_h != self._hovered_idx:
            self._hovered_idx = new_h
            self.mark_dirty()
        return False

    def on_mouse_down(self, local_pos: Tuple[int, int], button: int) -> bool:
        if button != 1:
            return False
        for i in range(len(self.slots)):
            if self._slot_rect(i).collidepoint(local_pos):
                if self.slots[i].get("unlocked", True):
                    self._selected = i
                    self.mark_dirty()
                if self.on_select is not None:
                    self.on_select(i)
                return True
        return False


class Panel:
    """Anchored or draggable/collapsible 2D glass panel hosting UIWidgets with dirty-only redraw."""

    def __init__(
        self,
        title: Optional[str] = None,
        anchor: str = "bottom-left",
        margin: Tuple[int, int] = (16, 16),
        min_width: int = 240,
        visible: bool = True,
        border_color: Tuple[int, int, int, int] = (80, 150, 235, 115),
        bg_color: Tuple[int, int, int, int] = (8, 12, 22, 188),
        border_width: int = 1,
        collapsible: bool = False,
        collapsed: bool = False,
        draggable: bool = False,
        position: Optional[Tuple[int, int]] = None,
    ):
        self.title = title
        self.anchor = anchor
        self.margin = margin
        self.min_width = min_width
        self._visible = visible
        self.border_color = border_color
        self.bg_color = bg_color
        self.border_width = border_width
        self.collapsible = bool(collapsible)
        self._collapsed = bool(collapsed)
        self.draggable = bool(draggable)
        self.position: Optional[List[int]] = [int(position[0]), int(position[1])] if position is not None else None

        self.widgets: List[UIWidget] = []
        self.dirty = True
        self.screen_rect = pygame.Rect(0, 0, 0, 0)

        # Header interaction state
        self._header_rect = pygame.Rect(0, 0, 0, 0)
        self._collapse_rect = pygame.Rect(0, 0, 0, 0)
        self._collapse_hovered = False
        self._dragging = False
        self._drag_offset = (0, 0)
        self._position_dirty = False

        # Managed by UICanvas
        self._tex = None
        self._tex_size = (0, 0)
        self._vbo = None
        self._vao = None

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, val: bool) -> None:
        b = bool(val)
        if b != self._visible:
            self._visible = b
            self.dirty = True

    @property
    def collapsed(self) -> bool:
        return self._collapsed

    @collapsed.setter
    def collapsed(self, val: bool) -> None:
        b = bool(val)
        if b != self._collapsed:
            self._collapsed = b
            self.dirty = True

    def reset_position(self) -> None:
        """Snap a dragged panel back to its configured anchor."""
        self.position = None
        self._position_dirty = True

    def add(self, *widgets: UIWidget) -> "Panel":
        for w in widgets:
            w.panel = self
            self.widgets.append(w)
        self.dirty = True
        return self

    def layout_and_render_surface(self, fonts: UIFonts) -> pygame.Surface:
        pad_x, pad_y, gap = 14, 11, 5
        has_header = bool(self.title or self.collapsible or self.draggable)
        title_txt = self.title or ("PANEL" if has_header else "")
        title_s = fonts.title.render(title_txt, True, (125, 195, 255)) if has_header else None
        extra_header_w = 30 if self.collapsible else 0

        vis_widgets = [] if self._collapsed else [w for w in self.widgets if w.visible]
        all_vis = [w for w in self.widgets if w.visible]
        # Keep panel width consistent when collapsed
        width_measures = [w.measure(fonts) for w in all_vis]
        body_measures = [w.measure(fonts) for w in vis_widgets]

        inner_w = max(
            [self.min_width - pad_x * 2]
            + ([title_s.get_width() + extra_header_w] if title_s else [])
            + [m[0] for m in width_measures]
        )

        y = pad_y
        header_h = 0
        if title_s is not None:
            header_h = max(title_s.get_height() + 8, 22)
            y += header_h + (5 if vis_widgets else 0)

        for w, (_, wh) in zip(vis_widgets, body_measures):
            w.rect = pygame.Rect(pad_x, y, inner_w, wh)
            y += wh + gap

        total_w = inner_w + pad_x * 2
        if self._collapsed and title_s is not None:
            total_h = pad_y * 2 + title_s.get_height() + 4
        else:
            total_h = (y - gap if vis_widgets else y) + pad_y

        surf = pygame.Surface((total_w, total_h), pygame.SRCALPHA)
        pygame.draw.rect(surf, self.bg_color, (0, 0, total_w, total_h), border_radius=10)
        border_col = (110, 220, 255, 185) if self._dragging else self.border_color
        pygame.draw.rect(
            surf, border_col, (0, 0, total_w, total_h), width=self.border_width, border_radius=10
        )

        if title_s is not None:
            self._header_rect = pygame.Rect(0, 0, total_w, pad_y + header_h)
            # Subtle drag grip indicator for draggable panels
            tx = pad_x
            if self.draggable:
                for row in range(3):
                    for col in range(2):
                        pygame.draw.circle(
                            surf, (105, 155, 220, 145), (pad_x + col * 4, pad_y + 3 + row * 4), 1
                        )
                tx += 12
            surf.blit(title_s, (tx, pad_y))

            if self.collapsible:
                btn_w, btn_h = 20, 18
                bx = total_w - pad_x - btn_w
                by = pad_y - 1
                self._collapse_rect = pygame.Rect(bx, by, btn_w, btn_h)
                cbg = (46, 82, 134, 220) if self._collapse_hovered else (24, 40, 68, 195)
                pygame.draw.rect(surf, cbg, self._collapse_rect, border_radius=4)
                pygame.draw.rect(surf, (95, 175, 240, 130), self._collapse_rect, width=1, border_radius=4)
                cx, cy = self._collapse_rect.centerx, self._collapse_rect.centery
                if self._collapsed:
                    pts = [(cx - 3, cy - 4), (cx - 3, cy + 4), (cx + 4, cy)]
                else:
                    pts = [(cx - 4, cy - 2), (cx + 4, cy - 2), (cx, cy + 3)]
                pygame.draw.polygon(surf, (110, 245, 195), pts)
            else:
                self._collapse_rect = pygame.Rect(0, 0, 0, 0)

            if not self._collapsed:
                ly = pad_y + title_s.get_height() + 5
                pygame.draw.line(surf, (80, 150, 235, 70), (pad_x, ly), (total_w - pad_x, ly), 1)
        else:
            self._header_rect = pygame.Rect(0, 0, 0, 0)
            self._collapse_rect = pygame.Rect(0, 0, 0, 0)

        for w in vis_widgets:
            w.draw(surf, fonts)

        return surf

    def handle_header_mouse_down(self, local_pos: Tuple[int, int], screen_pos: Tuple[int, int], button: int) -> bool:
        if button != 1:
            return False
        if self.collapsible and self._collapse_rect.collidepoint(local_pos):
            self._collapsed = not self._collapsed
            self.dirty = True
            return True
        if self.draggable and self._header_rect.collidepoint(local_pos):
            if self.position is None:
                self.position = [self.screen_rect.x, self.screen_rect.y]
            self._dragging = True
            self._drag_offset = (screen_pos[0] - self.position[0], screen_pos[1] - self.position[1])
            self.dirty = True
            return True
        return False

    def handle_header_mouse_move(
        self, local_pos: Tuple[int, int], screen_pos: Tuple[int, int], win_size: Tuple[int, int]
    ) -> bool:
        if self.collapsible:
            now_h = self._collapse_rect.collidepoint(local_pos)
            if now_h != self._collapse_hovered:
                self._collapse_hovered = now_h
                self.dirty = True
        if self._dragging and self.position is not None:
            w, h = self._tex_size
            nx = screen_pos[0] - self._drag_offset[0]
            ny = screen_pos[1] - self._drag_offset[1]
            nx = max(4, min(max(4, win_size[0] - w - 4), nx))
            ny = max(4, min(max(4, win_size[1] - h - 4), ny))
            if nx != self.position[0] or ny != self.position[1]:
                self.position[0] = nx
                self.position[1] = ny
                self._position_dirty = True
            return True
        return False

    def handle_header_mouse_up(self, button: int) -> bool:
        if button == 1 and self._dragging:
            self._dragging = False
            self.dirty = True
            return True
        return False

    def compute_screen_origin(self, w: int, h: int, win_size: Tuple[int, int]) -> Tuple[int, int]:
        win_w, win_h = win_size
        if self.position is not None:
            px = max(4, min(max(4, win_w - w - 4), self.position[0]))
            py = max(4, min(max(4, win_h - h - 4), self.position[1]))
            self.position[0], self.position[1] = px, py
            return px, py

        mx, my = self.margin
        if self.anchor == "top-left":
            return mx, my
        if self.anchor == "top-right":
            return max(mx, win_w - w - mx), my
        if self.anchor == "bottom-left":
            return mx, max(my, win_h - h - my)
        if self.anchor == "bottom-right":
            return max(mx, win_w - w - mx), max(my, win_h - h - my)
        if self.anchor == "top-center":
            return max(mx, (win_w - w) // 2), my
        if self.anchor == "bottom-center":
            return max(mx, (win_w - w) // 2), max(my, win_h - h - my)
        if self.anchor == "center":
            return max(mx, (win_w - w) // 2), max(my, (win_h - h) // 2)
        return mx, my

    def release(self) -> None:
        if self._tex is not None:
            self._tex.release()
            self._tex = None
        if self._vao is not None:
            self._vao.release()
            self._vao = None
        if self._vbo is not None:
            self._vbo.release()
            self._vbo = None
