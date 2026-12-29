"""Core EngineApp lifecycle: Window, OpenGL 3.3 Core, InputManager, DebugDraw, SceneRenderer, and UICanvas."""

import time
from typing import Optional, Tuple

import moderngl
import pygame

from .assets import AssetManager
from .audio import AudioManager
from .debug_draw import DebugDraw
from .hot_reload import ShaderWatcher
from .input import InputManager
from .math3d import mat4_perspective
from .renderer import SceneRenderer
from .scene.scene import Scene
from .ui.canvas import UICanvas


class EngineApp:
    """Host application managing window, OpenGL context, input, scene switching, renderer, and UI."""

    def __init__(
        self,
        title: str = "EngineApp",
        size: Tuple[int, int] = (1280, 800),
        fov_deg: float = 45.0,
        near: float = 0.04,
        far: float = 100.0,
        vsync: bool = False,
        msaa_samples: int = 4,
    ):
        self.title = title
        self.win_w, self.win_h = size
        self.fov_deg = fov_deg
        self.near = near
        self.far = far
        self.vsync = vsync
        self.msaa_samples = msaa_samples

        self.ctx: moderngl.Context = None       # type: ignore[assignment]
        self.assets: AssetManager = None        # type: ignore[assignment]
        self.audio: AudioManager = None         # type: ignore[assignment]
        self.shaders: ShaderWatcher = None      # type: ignore[assignment]
        self.debug: DebugDraw = None            # type: ignore[assignment]
        self.renderer: SceneRenderer = None     # type: ignore[assignment]
        self.ui: UICanvas = None                # type: ignore[assignment]
        self.input = InputManager()

        self.scene: Optional[Scene] = None
        self._pending_scene: Optional[Scene] = None

        self.fb_w = self.win_w
        self.fb_h = self.win_h
        self.proj = mat4_perspective(fov_deg, self.win_w / max(self.win_h, 1), near, far)
        self.fps = 0.0
        self.fps_updated = False
        self.running = False

    def _init_window(self) -> None:
        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(
            pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE
        )
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, True)
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        if self.msaa_samples > 0:
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
            pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, self.msaa_samples)

        flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
        try:
            pygame.display.set_mode((self.win_w, self.win_h), flags, vsync=1 if self.vsync else 0)
        except TypeError:
            pygame.display.set_mode((self.win_w, self.win_h), flags)
        pygame.display.set_caption(self.title)

        self.ctx = moderngl.create_context()
        self.ctx.enable(
            moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE
        )
        self.fb_w, self.fb_h = self.ctx.viewport[2], self.ctx.viewport[3]
        self.proj = mat4_perspective(
            self.fov_deg, self.win_w / max(self.win_h, 1), self.near, self.far
        )
        self.assets = AssetManager(self.ctx)
        self.audio = AudioManager()
        self.shaders = ShaderWatcher(self.ctx)
        self.debug = DebugDraw(self.ctx)
        self.renderer = SceneRenderer(self.ctx, self.fb_w, self.fb_h, debug=self.debug)
        self.ui = UICanvas(self.ctx)

    def stop(self) -> None:
        self.running = False

    def set_scene(self, new_scene: Scene) -> None:
        """Schedule a clean transition to `new_scene` (safe to call from UI callbacks, on_event, or on_update)."""
        self._pending_scene = new_scene

    def _apply_pending_scene(self) -> bool:
        if self._pending_scene is None:
            return False
        next_scene = self._pending_scene
        self._pending_scene = None
        if self.scene is not None:
            self.scene.on_cleanup(self)
        self.ui.clear()
        self.input.reset()
        self.debug.clear()
        if self.shaders is not None:
            self.shaders.clear()
        if self.audio is not None:
            self.audio.stop_all()
        self.scene = next_scene
        self.scene.ui = self.ui
        self.scene.on_init(self)
        return True

    def run(self, scene: Scene) -> None:
        self._init_window()
        self.scene = scene
        self.scene.ui = self.ui
        self.scene.on_init(self)

        start_time = time.perf_counter()
        prev_time = start_time
        smooth_dt = 1.0 / 120.0
        fps_accum_time = 0.0
        fps_frames = 0
        self.running = True

        try:
            while self.running:
                now = time.perf_counter()
                raw_dt = now - prev_time
                prev_time = now
                dt = min(max(raw_dt, 1e-6), 0.05)
                smooth_dt = smooth_dt * 0.85 + dt * 0.15
                elapsed = now - start_time

                fps_accum_time += raw_dt
                fps_frames += 1
                self.fps_updated = False
                if fps_accum_time >= 0.15:
                    self.fps = fps_frames / fps_accum_time
                    fps_accum_time = 0.0
                    fps_frames = 0
                    self.fps_updated = True

                self.input.begin_frame()
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.running = False
                    elif event.type == pygame.VIDEORESIZE:
                        self.win_w = max(event.w, 1)
                        self.win_h = max(event.h, 1)
                        self.ctx.viewport = (0, 0, self.win_w, self.win_h)
                        self.fb_w, self.fb_h = self.ctx.viewport[2], self.ctx.viewport[3]
                        self.proj = mat4_perspective(
                            self.fov_deg, self.win_w / self.win_h, self.near, self.far
                        )
                        self.renderer.resize(self.fb_w, self.fb_h)
                        if self.scene is not None:
                            self.scene.on_resize(self, self.win_w, self.win_h, self.fb_w, self.fb_h)
                    else:
                        ui_consumed = bool(
                            self.scene is not None
                            and self.scene.ui is not None
                            and self.scene.ui.handle_event(event, (self.win_w, self.win_h))
                        )
                        self.input.process_event(event, ui_consumed=ui_consumed)
                        if not ui_consumed and self.scene is not None:
                            self.scene.on_event(self, event)

                self._apply_pending_scene()
                if not self.running or self.scene is None:
                    break

                self.scene.on_update(self, dt, smooth_dt, elapsed)
                self._apply_pending_scene()
                if not self.running or self.scene is None:
                    break

                self.scene.on_render(self, elapsed)
                pygame.display.flip()
        finally:
            if self.scene is not None:
                self.scene.on_cleanup(self)
                self.scene = None
            self.ui.release()
            self.debug.release()
            self.shaders.release()
            self.audio.release()
            self.renderer.release()
            self.assets.release()
            self.ctx.release()
            pygame.quit()
