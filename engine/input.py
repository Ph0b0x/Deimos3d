"""Per-frame keyboard and mouse state manager with UI-aware event filtering."""

import math
from typing import Dict, Set, Tuple

import pygame


class InputManager:
    """Clean per-frame polling API for keyboard & mouse input.

    Automatically updated by EngineApp each frame. Events consumed by UICanvas do not
    trigger 3D presses or drags, while key/button releases always clear held state so
    controls never get stuck when the cursor crosses onto a UI panel.
    """

    def __init__(self):
        self._keys_down: Set[int] = set()
        self._keys_pressed: Set[int] = set()
        self._keys_released: Set[int] = set()

        self._buttons_down: Set[int] = set()
        self._buttons_pressed: Set[int] = set()
        self._buttons_released: Set[int] = set()
        self._press_pos: Dict[int, Tuple[int, int]] = {}
        self._drag_accum: Dict[int, float] = {}
        self._release_drag: Dict[int, float] = {}

        self.mouse_pos: Tuple[int, int] = (0, 0)
        self._has_mouse_pos: bool = False
        self.mouse_delta: Tuple[float, float] = (0.0, 0.0)
        self.scroll_delta: float = 0.0

    def reset(self) -> None:
        """Clear all held and per-frame state (e.g., on scene switch)."""
        self._keys_down.clear()
        self._keys_pressed.clear()
        self._keys_released.clear()
        self._buttons_down.clear()
        self._buttons_pressed.clear()
        self._buttons_released.clear()
        self._press_pos.clear()
        self._drag_accum.clear()
        self._release_drag.clear()
        self.mouse_delta = (0.0, 0.0)
        self.scroll_delta = 0.0

    def begin_frame(self) -> None:
        """Reset single-frame edge states and deltas before polling Pygame events."""
        self._keys_pressed.clear()
        self._keys_released.clear()
        self._buttons_pressed.clear()
        self._buttons_released.clear()
        self._release_drag.clear()
        self.mouse_delta = (0.0, 0.0)
        self.scroll_delta = 0.0

    def process_event(self, event: pygame.event.Event, ui_consumed: bool = False) -> None:
        etype = event.type

        if etype == pygame.KEYDOWN:
            if not ui_consumed:
                key = event.key
                if key not in self._keys_down:
                    self._keys_pressed.add(key)
                self._keys_down.add(key)

        elif etype == pygame.KEYUP:
            key = event.key
            if key in self._keys_down:
                self._keys_down.discard(key)
                self._keys_released.add(key)

        elif etype == pygame.MOUSEBUTTONDOWN:
            self.mouse_pos = event.pos
            self._has_mouse_pos = True
            btn = event.button
            if btn == 4:
                if not ui_consumed:
                    self.scroll_delta += 1.0
            elif btn == 5:
                if not ui_consumed:
                    self.scroll_delta -= 1.0
            elif not ui_consumed:
                if btn not in self._buttons_down:
                    self._buttons_pressed.add(btn)
                self._buttons_down.add(btn)
                self._press_pos[btn] = event.pos
                self._drag_accum[btn] = 0.0

        elif etype == pygame.MOUSEBUTTONUP:
            self.mouse_pos = event.pos
            self._has_mouse_pos = True
            btn = event.button
            if btn in self._buttons_down:
                self._buttons_down.discard(btn)
                self._buttons_released.add(btn)
                start = self._press_pos.pop(btn, event.pos)
                direct = math.hypot(event.pos[0] - start[0], event.pos[1] - start[1])
                accum = self._drag_accum.pop(btn, 0.0)
                self._release_drag[btn] = max(direct, accum)

        elif etype == pygame.MOUSEMOTION:
            if self._has_mouse_pos:
                dx = float(event.pos[0] - self.mouse_pos[0])
                dy = float(event.pos[1] - self.mouse_pos[1])
            else:
                rel = getattr(event, "rel", (0, 0))
                dx, dy = float(rel[0]), float(rel[1])
            self.mouse_pos = event.pos
            self._has_mouse_pos = True

            step = math.hypot(dx, dy)
            for btn in self._buttons_down:
                self._drag_accum[btn] = self._drag_accum.get(btn, 0.0) + step

            if not ui_consumed:
                self.mouse_delta = (self.mouse_delta[0] + dx, self.mouse_delta[1] + dy)

        elif etype == pygame.MOUSEWHEEL:
            if not ui_consumed:
                self.scroll_delta += float(event.y)

    # ---- Keyboard queries ----
    def is_down(self, key: int) -> bool:
        return key in self._keys_down

    def key_down(self, key: int) -> bool:
        return key in self._keys_down

    def just_pressed(self, key: int) -> bool:
        return key in self._keys_pressed

    def key_pressed(self, key: int) -> bool:
        return key in self._keys_pressed

    def just_released(self, key: int) -> bool:
        return key in self._keys_released

    def key_released(self, key: int) -> bool:
        return key in self._keys_released

    def axis(self, negative_key: int, positive_key: int) -> float:
        """Return -1.0, 0.0, or +1.0 from a pair of opposing keys (e.g., K_a / K_d)."""
        return float(positive_key in self._keys_down) - float(negative_key in self._keys_down)

    # ---- Mouse queries ----
    def mouse_down(self, button: int = 1) -> bool:
        return button in self._buttons_down

    def mouse_pressed(self, button: int = 1) -> bool:
        return button in self._buttons_pressed

    def mouse_released(self, button: int = 1) -> bool:
        return button in self._buttons_released

    def was_click(self, button: int = 1, max_drag_px: float = 6.0) -> bool:
        """True on the frame `button` is released if total pointer travel stayed within `max_drag_px`."""
        if button not in self._buttons_released:
            return False
        return self._release_drag.get(button, 9999.0) <= max_drag_px
