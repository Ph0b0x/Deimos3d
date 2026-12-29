# Deimos3D (v1)

> **About this project:** **Deimos3D** is a fun, experimental proof-of-concept (POC) project built collaboratively with AI to explore how far a lightweight, modular 3D engine written in pure Python can go — from procedural Marching Cubes planets to a stylized 2.5D defense game. It is meant for learning, prototyping, and hacking rather than replacing production engines.

A modular, reusable **Python 3D Engine** built on **ModernGL** (OpenGL 3.3 Core Profile), **Pygame**, and **NumPy** *(Python import package: `engine`)*.

Designed for rapid prototyping of 3D visualizers, games, procedural worlds, and interactive tools — with zero heavyweight native engine dependencies beyond `moderngl`, `pygame`, and `numpy`.

---

## Table of Contents

1. [Feature Highlights](#feature-highlights)
2. [Installation & Project Setup](#installation--project-setup)
3. [5-Minute Quickstart](#5-minute-quickstart)
4. [Architecture & Module Map](#architecture--module-map)
5. [Core Subsystems Reference](#core-subsystems-reference)
   - [EngineApp & Scene Lifecycle](#1-engineapp--scene-lifecycle)
   - [Scene Graph, Transforms & Nodes](#2-scene-graph-transforms--nodes)
   - [Meshes, Materials & Custom Shaders](#3-meshes-materials--custom-shaders)
   - [Lighting, Shadows, Skybox & HDR Post-Processing](#4-lighting-shadows-skybox--hdr-post-processing)
   - [Cameras](#5-cameras)
   - [Input & UI-Aware Event Filtering](#6-input--ui-aware-event-filtering)
   - [Raycasting, Picking & Collider Overlaps](#7-raycasting-picking--collider-overlaps)
   - [GPU Particle System](#8-gpu-particle-system)
   - [Assets: glTF 2.0 / GLB, OBJ, Textures & Exporters](#9-assets-gltf-20--glb-obj-textures--exporters)
   - [Audio & 3D Spatial Sound](#10-audio--3d-spatial-sound)
   - [Shader Hot-Reload](#11-shader-hot-reload)
   - [Immediate-Mode 3D DebugDraw](#12-immediate-mode-3d-debugdraw)
   - [2D UI Canvas, Panels, Widgets & Hotbar](#13-2d-ui-canvas-panels-widgets--hotbar)
   - [Procedural Generation Utilities](#14-procedural-generation-utilities)
6. [AI Agent Quick-Reference & Invariants](#ai-agent-quick-reference--invariants)
   - [Conventions & Units](#conventions--units)
   - [Renderer Pass Order & Texture Units](#renderer-pass-order--texture-units)
   - [Auto-Injected Shader Uniforms & `render_ctx`](#auto-injected-shader-uniforms--render_ctx)
   - [Headless Verification & Screenshot Harness](#headless-verification--screenshot-harness)
   - [Important Gotchas](#important-gotchas)
7. [Reference Projects Built on `engine`](#reference-projects-built-on-engine)

---

## Feature Highlights

- **Hierarchical 3D Scene Graph:** `Node3D`, `Group`, `Transform` (TRS + raw 4×4 matrix), `MeshNode`, `LODMeshNode` (3-tier chunked LOD + frustum/horizon culling), `LineNode`, `PointCloudNode`, and `ParticleEmitterNode`.
- **Modern Rendering Pipeline:** Optional depth pre-pass, 2048×2048 3×3 PCF directional `ShadowMap`, `LitMaterial` (Blinn-Phong + 4 point lights + emissive HDR + diffuse texture), fullscreen ray-reconstructed `SkyboxNode` (procedural atmospheric sky or cubemap), and Float16 HDR `PostProcessor` (bright-pass + separable Gaussian Bloom + ACES/Reinhard tone-mapping + vignette).
- **Pure-Python Asset Pipeline:** glTF 2.0 / `.glb` hierarchical loader & `save_glb` procedural exporter, Wavefront `.OBJ` loader & `.OBJ`/`.MTL`/PNG exporters, plus `AudioManager` with 3D spatial stereo panning and procedural WAV synthesis.
- **Interactive Gameplay Primitives:** UI-aware `InputManager`, 3D raycasting & mouse picking, `BoxCollider` (rotated OBB)/`SphereCollider`/`PlaneCollider` overlap queries, GPU point-sprite particles with floor bounce, live `.vert`/`.frag` `ShaderWatcher` hot-reload, and immediate-mode `DebugDraw`.
- **Retained-Mode 2D UI System:** Anchored, collapsible, draggable `Panel`s with z-order focus, `Label`, `Button`, `Toggle`, `Slider`, `TextInput`, `ImageWidget`, `ProgressBar`, `Dropdown`, HSV `ColorPicker`, Minecraft-style `Hotbar`, plus a zero-stall GPU bitmap-atlas telemetry overlay.

---

## Installation & Project Setup

**Requirements:** Python `>=3.9` and an OpenGL 3.3 Core capable GPU (macOS, Linux, or Windows).

Install **Deimos3D** (package `engine`) in editable mode inside any project's virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install moderngl>=5.13.0 pygame>=2.6.0 numpy>=2.0.0
pip install --no-deps --no-build-isolation --no-use-pep517 -e /path/to/Deimos3d
```

Verify the install:

```bash
python -c "import engine; print(len(engine.__all__), 'exports ready')"
```

---

## 5-Minute Quickstart

```python
import pygame
from engine import (
    AmbientLight,
    BoxCollider,
    DirectionalLight,
    EngineApp,
    Label,
    LitMaterial,
    Mesh,
    MeshNode,
    OrbitCamera,
    Panel,
    ParticleEmitterNode,
    PostProcessConfig,
    Scene,
    SkyboxNode,
    Slider,
)


class QuickstartScene(Scene):
    def on_init(self, app: EngineApp) -> None:
        # 1. Camera & Environment (HDR Bloom + Procedural Sky)
        self.cam = OrbitCamera(yaw=0.6, pitch=0.35, distance=7.0, target=(0.0, 0.8, 0.0))
        self.set_camera(self.cam)
        self.environment.ambient_light = AmbientLight(color=(0.24, 0.28, 0.36), intensity=1.0)
        self.environment.post_process = PostProcessConfig(
            enabled=True, bloom_enabled=True, bloom_intensity=0.55, exposure=1.15
        )
        self.environment.add_sky(SkyboxNode(app.ctx))

        # 2. Shadow-casting Sun
        self.add_light(
            DirectionalLight(direction=(0.7, 1.2, 0.8), intensity=1.25, cast_shadows=True)
        )

        # 3. 3D Scene Nodes (floor + pickable emissive cube + fire particles)
        floor = MeshNode(
            "Floor",
            Mesh.plane(app.ctx, size=12.0),
            LitMaterial(app.ctx, color=(0.24, 0.28, 0.34)),
            casts_shadow=False,
        )
        self.cube = MeshNode(
            "Cube",
            Mesh.cube(app.ctx, size=1.0),
            LitMaterial(app.ctx, color=(0.95, 0.48, 0.22), emissive=(0.6, 0.2, 0.05)),
            collider=BoxCollider(size=(1.0, 1.0, 1.0)),
        )
        self.cube.transform.set_position(0.0, 0.6, 0.0)

        self.sparks = ParticleEmitterNode.sparks(app.ctx, floor_y=0.02)
        self.add(floor, self.cube, self.sparks)

        # 4. Anchored UI Panel
        panel = Panel("QUICKSTART", anchor="bottom-left", collapsible=True, draggable=True)
        panel.add(
            Label("Right-drag: Orbit | Scroll: Zoom | Click cube: Sparks"),
            Slider(
                "Cube Y",
                0.5,
                3.0,
                0.6,
                on_change=lambda v: self.cube.transform.set_position(0.0, v, 0.0),
            ),
        )
        self.ui.add_panel(panel)

    def on_update(self, app: EngineApp, dt: float, smooth_dt: float, elapsed: float) -> None:
        inp = app.input
        if inp.just_pressed(pygame.K_ESCAPE):
            app.stop()
            return
        if inp.mouse_down(3):  # Right-drag orbit
            dx, dy = inp.mouse_delta
            self.cam.orbit_delta(dx, dy)
        if inp.scroll_delta != 0.0:
            self.cam.zoom_delta(inp.scroll_delta)
        if inp.was_click(1):   # Left-click pick
            hit = self.pick(app)
            if hit is not None and hit.node is self.cube:
                self.sparks.burst(45, position=hit.point)

        self.cube.transform.rotate_local_y(smooth_dt * 0.9)
        self.cam.update(dt)
        self.world.update_world_matrices(None)
        self.sparks.update(smooth_dt)


if __name__ == "__main__":
    EngineApp(title="Deimos3D v1 Quickstart", size=(1280, 800)).run(QuickstartScene())
```

---

## Architecture & Module Map

```text
EngineApp (Window, OpenGL 3.3 Core, AssetManager, AudioManager, ShaderWatcher, DebugDraw, SceneRenderer, UICanvas)
└── Scene
    ├── Environment (background_color, AmbientLight, PostProcessConfig, sky_nodes[])
    ├── Camera      (OrbitCamera | FreeCamera | FollowGimbalCamera)
    ├── World       (Group root -> parent-to-child Transform propagation)
    │   ├── Lights   (DirectionalLight, PointLight, SpotLight)
    │   └── Entities (MeshNode, LODMeshNode, LineNode, PointCloudNode, ParticleEmitterNode)
    └── UICanvas    (GPU Telemetry Card + Anchored/Draggable Panels + Widgets)
```

| Module | Responsibility |
| --- | --- |
| `engine/app.py` | `EngineApp` window creation, OpenGL 3.3 Core setup, main loop, deferred `set_scene()`, clean shutdown |
| `engine/renderer.py` | `SceneRenderer` multi-pass pipeline, `ShadowMap` (PCF), `DepthTarget`, LOD/frustum culling helpers |
| `engine/postprocess.py` | `PostProcessConfig`, `PostProcessor` (Float16 HDR FBO, half-res ping-pong Bloom, ACES/Reinhard, vignette) |
| `engine/scene/scene.py` | `Scene` container, lifecycle hooks, `raycast()`, `pick()`, `overlap_node()`, `overlap_sphere()`, `overlap_aabb()` |
| `engine/scene/node.py` | `Node3D` (`add`, `remove`, `find`, `walk`, `update_world_matrices`) and `Group` |
| `engine/scene/transform.py` | `Transform` TRS + Euler/axis rotations + explicit 4×4 matrix override |
| `engine/scene/mesh.py` | `Mesh`, `Material`, `LitMaterial`, `UnlitMaterial`, primitive & file factories |
| `engine/scene/entities.py` | `RenderableNode`, `MeshNode`, `LODMeshNode`, `LineNode`, `PointCloudNode` |
| `engine/scene/lights.py` | `AmbientLight`, `DirectionalLight` (orthographic shadow frustum), `PointLight`, `SpotLight` |
| `engine/scene/environment.py` | `Environment` (clear color, ambient light, post-processing config, `sky_nodes`) |
| `engine/scene/skybox.py` | `SkyboxNode` (fullscreen ray-reconstructed procedural atmosphere or cubemap) |
| `engine/camera.py` | `CameraBase`, `OrbitCamera`, `FreeCamera`, `FollowGimbalCamera` |
| `engine/input.py` | `InputManager` (per-frame keyboard/mouse polling, click-vs-drag detection, UI event filtering) |
| `engine/raycast.py` | `Ray`, `RaycastHit`, `OverlapResult`, `BoxCollider`, `SphereCollider`, `PlaneCollider`, intersection & OBB overlap math |
| `engine/particles.py` | `ParticleEmitterNode` (vectorized NumPy simulation + single-batch GPU point sprites + presets) |
| `engine/assets.py` | `AssetManager` (cached textures, surfaces, GLSL programs, `.OBJ` & `.glb`/`.gltf` loaders) |
| `engine/gltf_loader.py` | Pure-Python glTF 2.0 / `.glb` loader (`load_gltf`, `load_gltf_arrays`) & procedural `.glb` writer (`save_glb`) |
| `engine/exporters.py` | `save_obj`, `save_node_obj` (`.OBJ` + `.MTL` + diffuse PNG), `save_texture` |
| `engine/audio.py` | `AudioManager` (`pygame.mixer` wrapper with 3D spatial stereo panning), `synth_waveform`, `save_wav` |
| `engine/hot_reload.py` | `ShaderWatcher` & `HotShaderProgram` (live `.vert`/`.frag` disk reload with compile-error fallback) |
| `engine/debug_draw.py` | `DebugDraw` (batched depth-tested & X-ray 3D lines, rays, axes, boxes, spheres, colliders) |
| `engine/ui/` | `UICanvas`, `GlyphFontAtlas`, `Panel`, and all interactive UI widgets (`widgets.py`) |
| `engine/procedural/` | `Noise3D`, `parse_seed`, `extract_marching_cubes_lod`, primitive builders (`create_cube`, `create_plane`, `create_uv_sphere`, `create_grid`, `create_starfield`, `build_box_mesh`) |
| `engine/math3d.py` | Column-vector 4×4 matrix builders, `mat4_perspective`, `mat4_ortho`, `mat4_look_at`, `mat4_from_quat`, `extract_frustum_planes`, `to_gl_bytes` |

All public classes and functions are re-exported from the top-level `engine` package (`from engine import ...`).

---

## Core Subsystems Reference

### 1. `EngineApp` & `Scene` Lifecycle

```python
app = EngineApp(
    title="My App",
    size=(1280, 800),
    fov_deg=45.0,
    near=0.04,
    far=100.0,
    vsync=False,
    msaa_samples=4,
)
app.run(MyScene())
```

`EngineApp` attaches ready-to-use services onto `app`:
- `app.ctx` (`moderngl.Context`), `app.assets` (`AssetManager`), `app.audio` (`AudioManager`), `app.shaders` (`ShaderWatcher`), `app.debug` (`DebugDraw`), `app.renderer` (`SceneRenderer`), `app.ui` (`UICanvas`), `app.input` (`InputManager`).
- `app.win_w`, `app.win_h` (logical window pixels), `app.fb_w`, `app.fb_h` (HiDPI framebuffer pixels), `app.proj` (projection matrix), `app.fps`, `app.fps_updated` (`True` every ~0.15s).

**Scene hooks to override:**
- `on_init(self, app)` — build lights, nodes, skybox, audio, and UI panels (`self.ui` is bound before `on_init`).
- `on_event(self, app, event)` — receives raw Pygame events *not* consumed by `UICanvas` (optional; most scenes poll `app.input` in `on_update`).
- `on_update(self, app, dt, smooth_dt, elapsed)` — gameplay logic, camera updates, particle updates, shader polling.
- `on_render(self, app, elapsed)` — submit per-frame `app.debug` lines or `self.ui.set_telemetry(...)`, then call `super().on_render(app, elapsed)`.
- `on_resize(self, app, win_w, win_h, fb_w, fb_h)` — optional resize callback (renderer & projection resize automatically).
- `on_cleanup(self, app)` — default releases `self.world` and `self.environment`.

**Switching scenes safely:**
Call `app.set_scene(NextScene())` from anywhere (button callback, `on_event`, or `on_update`). The transition is deferred to a safe frame boundary, automatically calling `on_cleanup`, clearing `ui`, `input`, `debug`, `shaders`, and stopping audio before calling `NextScene.on_init`.

---

### 2. Scene Graph, Transforms & Nodes

- **Hierarchy:** `scene.add(node1, node2)` attaches nodes to `scene.world`. Any `Node3D` or `Group` can hold children via `parent.add(child)`, remove via `parent.remove(child)`, look up recursively via `root.find("ChildName")`, and iterate via `root.walk(include_hidden=False)`.
- **Transforms (`node.transform`):** Chainable methods:
  - `set_position(x, y, z)`
  - `set_euler(rx, ry, rz)` / `set_rotation(rx, ry, rz)` / `set_rotation_y(angle)` *(radians)*
  - `rotate_local_x(angle)`, `rotate_local_y(angle)`, `rotate_local_z(angle)`, `rotate_world_axis(axis, angle)`
  - `set_scale(s)` or `set_scale(sx, sy, sz)`
  - `set_matrix(mat4)` *(bypasses TRS with an explicit 4×4 matrix)*
- **Node types:**
  - `MeshNode(name, mesh, material, transform=None, writes_depth_prepass=False, collider=None, casts_shadow=True)`
  - `LODMeshNode(...)` — 3-tier chunked LOD mesh (e.g., Marching Cubes planets) with `culling_enabled`, `lod_mode` (`-1` auto, `0`/`1`/`2` forced), and `hidden_line_wireframe`.
  - `LineNode(name, mesh, material)` — lines/orbits/grids (`casts_shadow=False`).
  - `PointCloudNode(name, mesh, material)` — starfields or static point clouds.
  - `ParticleEmitterNode(...)` — dynamic GPU particle system.

---

### 3. Meshes, Materials & Custom Shaders

**Built-in Mesh factories:**
- `Mesh.plane(ctx, size=10.0, subdivisions=8)`
- `Mesh.cube(ctx, size=1.0)`
- `Mesh.sphere(ctx, radius=1.0, stacks=40, slices=64, include_uv=True)`
- `Mesh.grid(ctx, size=10.0, divisions=10)` *(uses `moderngl.LINES`)*
- `Mesh.from_obj(ctx, path)` / `Mesh.from_gltf(ctx, path)`
- Custom VBO: `Mesh(ctx, np_array_f32, layout="3f 3f 2f", attributes=("in_pos", "in_normal", "in_uv"), primitive=moderngl.TRIANGLES)` — update dynamically via `mesh.update(new_array)`.

**Built-in Materials:**
- `LitMaterial(ctx, color=(0.75, 0.78, 0.85), alpha=1.0, shininess=36.0, specular=0.35, emissive=(0.0, 0.0, 0.0), receives_shadow=True, texture=None, render_order=0, cull_face="back")`
  - Supports 1 `DirectionalLight` (with 3×3 PCF shadows), up to 4 `PointLight`s, `AmbientLight`, diffuse `texture`, and HDR `emissive` (values `> 1.0` bloom automatically when `PostProcessConfig.enabled=True`).
  - Transparent materials (`alpha < 1.0`) automatically disable `depth_write`; give them a higher `render_order` (e.g., `50`–`80`) so they draw after opaque geometry.
- `UnlitMaterial(ctx, color=(r, g, b, a), render_order=50, depth_test=True, depth_write=False)`
- Custom `Material(program, render_order=0, blend_mode="alpha"|"additive"|"none", cull_face="back"|"front"|"none", depth_test=True, depth_write=True, wireframe=False, on_bind=callback, owns_program=False)`
  - `on_bind(program, render_ctx)` runs every frame before drawing the node.

---

### 4. Lighting, Shadows, Skybox & HDR Post-Processing

- **Ambient:** `scene.environment.ambient_light = AmbientLight(color=(0.2, 0.24, 0.3), intensity=1.0)`
- **Sun + Shadows:**
  ```python
  scene.add_light(DirectionalLight(
      direction=(0.6, 1.0, 0.7),
      color=(1.0, 0.96, 0.90),
      intensity=1.2,
      cast_shadows=True,
      shadow_size=14.0,      # half-extent of orthographic shadow frustum
      shadow_distance=24.0,
      shadow_target=(0.0, 0.0, 0.0),
      shadow_bias=0.0022,
      shadow_strength=0.82,
  ))
  ```
- **Local Lights:** `scene.add_light(PointLight(position=(2, 3, 2), color=(1.0, 0.7, 0.3), intensity=2.0, radius=12.0))` (up to 4 bound to `LitMaterial`).
- **Skybox:** `scene.environment.add_sky(SkyboxNode(app.ctx))` (auto-syncs `u_sun_dir` to the scene's `DirectionalLight`), or pass a `moderngl.TextureCube` via `SkyboxNode(app.ctx, cubemap=cube_tex)`. Custom sky nodes subclass `RenderableNode` and are added via `scene.environment.add_sky(...)`.
- **HDR Post-Processing (opt-in):**
  ```python
  scene.environment.post_process = PostProcessConfig(
      enabled=True,
      bloom_enabled=True,
      bloom_threshold=1.05,
      bloom_intensity=0.60,
      bloom_passes=5,
      exposure=1.18,
      tone_mapping="aces",  # "aces" | "reinhard" | "none"
      vignette=0.26,
      gamma=1.0,            # keep 1.0 for sRGB-authored material/skybox colors
  )
  ```

---

### 5. Cameras

All cameras inherit `CameraBase` (`update(dt)`, `basis() -> (eye, target, up, forward, right)`, `view_matrix()`, `screen_to_ray(...)`) and are assigned with `scene.set_camera(cam)`:
- **`OrbitCamera(yaw, pitch, distance, min_dist, max_dist, damping, target)`** — call `orbit_delta(dx, dy)` and `zoom_delta(steps)`.
- **`FreeCamera(position, yaw, pitch, move_speed, damping)`** — call `look_delta(dx, dy)` and `move_local(forward, right, up, dt)`.
- **`FollowGimbalCamera(host_node, back_offset, up_offset, ...)`** — follows a `Node3D`'s `world_matrix`; supports `attach(node)`, `pan_delta(dx, dy)`, `zoom_delta(steps)`, and `reset_gimbal()`.

---

### 6. Input & UI-Aware Event Filtering

`app.input` (`InputManager`) is automatically updated by `EngineApp` every frame. Events consumed by `UICanvas` panels never leak into 3D presses/drags, while key/button releases always clear held state so controls never stick:

- **Keyboard:** `is_down(key)`, `just_pressed(key)`, `just_released(key)`, `axis(neg_key, pos_key) -> -1.0|0.0|+1.0`.
- **Mouse:** `mouse_pos`, `mouse_delta`, `scroll_delta`, `mouse_down(btn)`, `mouse_pressed(btn)`, `mouse_released(btn)`, `was_click(btn=1, max_drag_px=6.0)` (distinguishes clean clicks from camera drags).

---

### 7. Raycasting, Picking & Collider Overlaps

Attach colliders to any `Node3D`:
- `BoxCollider(size=(w, h, d), center=(0, 0, 0))` — supports full rotated OBB intersection & overlap!
- `SphereCollider(radius=1.0, center=(0, 0, 0))`
- `PlaneCollider(normal=(0, 1, 0), offset=0.0)`

**Scene queries:**
- `ray = scene.screen_to_ray(app, mx, my)`
- `hit = scene.pick(app, predicate=...)` or `scene.raycast(ray)` / `scene.raycast_all(ray)` → `RaycastHit(node, distance, point, normal, collider)`
- `hits = scene.overlap_node(player_node)` → `List[OverlapResult(node_a, node_b, normal, penetration, point)]`
- `hits = scene.overlap_sphere(center, radius)` / `scene.overlap_aabb(box_min, box_max)`
- Standalone math helpers: `ray_intersect_plane`, `ray_intersect_aabb`, `ray_intersect_sphere`, `colliders_overlap`, `world_aabb_of`, `world_sphere_of`.

---

### 8. GPU Particle System

`ParticleEmitterNode` simulates particle pools in vectorized NumPy and uploads active particles into a single dynamic GPU VBO rendered as glowing point-sprite billboards:

```python
fire = ParticleEmitterNode.fire(app.ctx)
sparks = ParticleEmitterNode.sparks(app.ctx, floor_y=0.02)
smoke = ParticleEmitterNode.smoke(app.ctx)
scene.add(fire, sparks, smoke)

# In on_update:
fire.update(smooth_dt)
sparks.update(smooth_dt)
smoke.update(smooth_dt)

# One-shot bursts (e.g., explosions, impacts, weapon trails):
sparks.burst(
    60,
    position=(x, y, z),
    speed_scale=1.2,
    color_start=(1.0, 0.7, 0.2, 1.0),
    color_end=(1.0, 0.15, 0.04, 0.0),
    size_scale=1.1,
)
```

Shapes supported: `"glow"`, `"spark"`, `"smoke"`. Set `hdr_intensity > 1.0` with `blend_mode="additive"` for automatic HDR bloom.

---

### 9. Assets: glTF 2.0 / GLB, OBJ, Textures & Exporters

- **Loading via `app.assets` (`AssetManager`):**
  - `node = app.assets.load_gltf("model.glb", name=None, casts_shadow=True, auto_collider=False)` — returns a hierarchical `Group` preserving glTF node names (use `node.find("TurretHead")` to animate sub-parts!), embedded PNG/JPEG textures, baseColor, roughness/metallic, and emissive materials.
  - `mesh = Mesh.from_obj(app.ctx, "mesh.obj")` or `verts = app.assets.load_obj("mesh.obj")`
  - `tex = app.assets.load_texture("albedo.png", flip_y=True)`
  - `surf = app.assets.load_surface("icon.png")`
- **Procedural glTF `.glb` Export:**
  - `save_glb("asset.glb", parts=[{"name": "Body", "verts": arr_n8, "color": (r, g, b, a), "emissive": (r, g, b), "parent": 0, ...}])` — writes standard glTF 2.0 binary `.glb` files with full parent-child hierarchies and optional embedded `png_bytes` textures.
- **Wavefront `.OBJ` + `.MTL` & Texture Export:**
  - `save_obj("out.obj", mesh_or_node, apply_world_transform=True)` — reads back GPU VBO geometry and writes `.obj`, `.mtl`, and diffuse `.png`.
  - `save_node_obj("scene_part.obj", group_or_node)` — flattens an entire `Node3D` subtree into a world-space `.obj`.
  - `save_texture(gl_tex_or_surface_or_ndarray, "out.png")`.

---

### 10. Audio & 3D Spatial Sound

`app.audio` (`AudioManager`) wraps `pygame.mixer` safely (silently degrades if no audio device is available):

```python
app.audio.load_sound("boom", "assets/explode.wav")
app.audio.register_synth("ping", freq=880.0, duration=0.18, wave_type="sine", sweep_to=440.0)

# 2D SFX & music
app.audio.play_sfx("ping", volume=0.8, pan=0.0)
app.audio.play_music("assets/theme.ogg", volume=0.45, loops=-1)

# 3D spatial stereo panning & quadratic distance rolloff
eye, _, _, _, right = self.cam.basis()
app.audio.play_3d("boom", sound_pos=(x, y, z), listener_pos=eye, listener_right=right, max_distance=30.0)
```

To bake procedural SFX to disk, combine `synth_waveform(...)` (`"sine"`, `"square"`, `"triangle"`, `"saw"`, `"noise"`) with `save_wav(path, pcm)`.

---

### 11. Shader Hot-Reload

Watch `.vert`/`.frag` files on disk and live-reload materials & VAOs without restarting:

```python
hot = app.shaders.watch(
    "water",
    "shaders/water.vert",
    "shaders/water.frag",
    materials=[water_mat],
    nodes=[water_node],
)
# In on_update:
for key, ok, err in app.shaders.poll(elapsed):
    if not ok:
        print(f"Shader {key} error (kept last working program): {err}")
```

Compile errors are caught cleanly; the previously working shader stays active until fixed.

---

### 12. Immediate-Mode 3D `DebugDraw`

Submit per-frame wireframes anywhere in `on_update` or `on_render` (auto-rendered and cleared every frame right before the 2D UI pass):
- `app.debug.line(start, end, color=(r, g, b, a), depth_test=True)`
- `app.debug.ray(ray_or_origin, direction=None, length=10.0, color=...)`
- `app.debug.cross(point, size=0.14, color=...)`
- `app.debug.axes(origin, size=1.0, matrix=None)`
- `app.debug.box(center, size, matrix=None, color=...)` / `app.debug.aabb(box_min, box_max, color=...)`
- `app.debug.sphere(center, radius, color=...)`
- `app.debug.colliders(scene)` — draws every enabled collider wireframe in the scene.

Pass `depth_test=False` for X-ray overlays (selection boxes, targeting reticles, range arcs).

---

### 13. 2D UI Canvas, Panels, Widgets & Hotbar

`self.ui` (`UICanvas`) manages two layers:
1. **Top-left GPU Telemetry Card** (zero-stall bitmap-atlas VBO — ideal for 60–500+ FPS live stats):
   ```python
   self.ui.set_telemetry(
       header=f"MY GAME | FPS: {app.fps:5.1f}",
       lines=[("SCORE: 1200", (1.0, 0.85, 0.45)), ("Ready", (0.68, 0.92, 1.0))],
       win_size=(app.win_w, app.win_h),
       header_color=(0.43, 0.96, 0.76),
   )
   ```
2. **Retained-Mode `Panel`s** (re-rasterized only when `dirty=True`):
   - Anchors: `"top-left"`, `"top-right"`, `"top-center"`, `"bottom-left"`, `"bottom-right"`, `"bottom-center"`, `"center"`, or explicit `position=(x, y)`.
   - Supports `collapsible=True`, `collapsed=False`, `draggable=True`, `visible=True`, `min_width`, `margin=(mx, my)`, and click-to-front z-order focus.
   - **Widgets:**
     - `Label(text, badge=None, color=..., bold=False)`
     - `Button(label, on_click=fn, badge=None)`
     - `Toggle(label, value=False, on_change=fn, badge=None)`
     - `Slider(label, min_val, max_val, value, on_change=fn, fmt="{:.2f}")`
     - `TextInput(label, text="", on_submit=fn, placeholder="", max_chars=24)`
     - `ImageWidget(surface_or_path, size=(w, h))`
     - `ProgressBar(label, value=0.5, fill_color=(r, g, b))` *(value in `[0.0, 1.0]`)*
     - `Dropdown(label, options=[...], selected_index=0, on_change=fn)`
     - `ColorPicker(label, color=(r, g, b), on_change=fn)` *(0..1 RGB tuple)*
     - `Hotbar(slots=[{"key", "label", "sublabel", "color", "unlocked", "affordable"}], selected_index=0, on_select=fn, slot_size=(82, 66), gap=6)` — update slots dynamically with `hotbar.update_slot(idx, unlocked=..., affordable=...)`.
     - `Divider()`

---

### 14. Procedural Generation Utilities

Importable directly from `engine`:
- `Noise3D(seed=...)` — vectorized 3D gradient noise & fBm (`fbm`, `ridged`, etc.) for procedural terrain/planets/clouds.
- `parse_seed(text_or_int) -> int` — deterministic string/integer seed hashing.
- `extract_marching_cubes_lod(...)` — chunked 3-tier LOD Marching Cubes surface extractor compatible with `LODMeshNode`.
- `create_plane`, `create_cube`, `create_uv_sphere`, `create_grid`, `create_starfield`, `build_box_mesh`.

---

## AI Agent Quick-Reference & Invariants

If you are an AI coding agent building on `engine`, follow these exact contracts to avoid subtle bugs.

### Conventions & Units

- **Coordinate system:** Right-handed, **Y-up**, front faces are **CCW**.
- **Matrices:** Stored as 4×4 `np.float32` column-vector arrays (i.e., `M @ v`). Convert to OpenGL column-major bytes with `to_gl_bytes(mat)` (which transposes before `.tobytes()`).
- **Angles:**
  - `mat4_perspective(fov_deg, aspect, near, far)` and `EngineApp(fov_deg=45.0)` take **DEGREES**.
  - `Transform.set_euler`, `set_rotation`, `rotate_local_*`, `OrbitCamera.yaw`/`pitch`, and `mat4_rotate_*` take **RADIANS**.
- **Colors:**
  - 3D materials, lights, `DebugDraw`, particles, and `UICanvas.set_telemetry` use **0.0–1.0 floats** (HDR emissive/particles may exceed `1.0`).
  - `Panel` colors, `Label.color`, `ProgressBar.fill_color`, and `Hotbar` slot colors use **0–255 integers** (Pygame RGBA/RGB).
- **World matrices:** `SceneRenderer.render_scene` calls `scene.world.update_world_matrices(None)` every frame. If you read `node.world_matrix` or run `raycast()`/`overlap_*()` inside `on_update` *after* moving nodes, call `self.world.update_world_matrices(None)` first.

### Renderer Pass Order & Texture Units

`SceneRenderer.render_scene()` executes passes in this exact order:
1. **Transform Propagation & LOD Selection** (`scene.world.update_world_matrices(None)`).
2. **Directional Shadow Pass** *(if a `DirectionalLight` has `cast_shadows=True`)* → renders `casts_shadow=True` nodes into 2048×2048 `ShadowMap` (**Texture Unit 3**).
3. **Optional Depth Pre-Pass** *(if any node has `writes_depth_prepass=True`)* → renders into `DepthTarget` (**Texture Unit 1**).
4. **Main 3D Pass** *(binds HDR Float16 FBO if `post_process.enabled`, else `default_target`)*:
   - Renders `scene.environment.sky_nodes` first (`depth_test=False`, `depth_write=False`).
   - Renders visible `RenderableNode`s sorted ascending by `material.render_order`.
5. **HDR Post-Processing Composite** *(if `post_process.enabled`)* → bright-pass → ping-pong Gaussian blur → ACES/Reinhard + vignette composite to `target_fbo`.
6. **`DebugDraw` Pass** → depth-tested 3D lines, then X-ray (`depth_test=False`) lines, then clears buffers.
7. **`UICanvas` Pass** → 2D panels and top-left telemetry card drawn directly onto `target_fbo` (never bloomed or darkened by vignette).

**Reserved Texture Units (do not clobber in custom `on_bind` callbacks):**
- `Unit 0`: Available for custom shaders / UI / PostProcessor passes.
- `Unit 1`: `DepthTarget` (depth pre-pass texture, when used).
- `Unit 2`: `LitMaterial` diffuse texture (`u_tex`).
- `Unit 3`: `ShadowMap` (`u_shadow_map`).

### Auto-Injected Shader Uniforms & `render_ctx`

For every `RenderableNode`, `SceneRenderer` automatically writes these uniforms *if present* in the GLSL program:
- `u_model`, `u_view`, `u_proj` (`mat4`)

And passes `render_ctx: dict` to `material.on_bind(program, render_ctx)` containing:
- `cam_pos`, `cam_target`, `cam_up`, `cam_forward` (`np.ndarray`)
- `view`, `proj`, `view_proj`, `view_bytes`, `proj_bytes`
- `ambient_rgb`, `sun_dir`, `sun_rgb`, `point_lights`, `spot_lights`
- `shadow_enabled`, `shadow_map`, `light_space_bytes`, `shadow_bias`, `shadow_strength`
- `depth_target`, `elapsed`, `fb_w`, `fb_h`, `win_w`, `win_h`, `near`, `far`

`Mesh.make_vao(program)` automatically pads out any vertex attributes unused by `program` (so stripping an attribute during custom shader prototyping or hot-reload will not crash VAO creation).

### Headless Verification & Screenshot Harness

For automated testing or rendering verification screenshots without opening a window, use a standalone ModernGL context and redirect `renderer.default_target`:

```python
import moderngl, pygame
from engine import AssetManager, AudioManager, DebugDraw, InputManager, SceneRenderer, UICanvas, mat4_perspective

class HeadlessApp:
    def __init__(self, width=1280, height=720, fov_deg=45.0):
        pygame.init()
        pygame.font.init()
        self.win_w, self.win_h = width, height
        self.fb_w, self.fb_h = width, height
        self.near, self.far = 0.1, 200.0
        self.ctx = moderngl.create_standalone_context(require=330)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE | moderngl.PROGRAM_POINT_SIZE)
        self.fbo = self.ctx.simple_framebuffer((width, height), components=4)
        self.proj = mat4_perspective(fov_deg, width / height, self.near, self.far)
        self.input = InputManager()
        self.debug = DebugDraw(self.ctx)
        self.renderer = SceneRenderer(self.ctx, width, height, debug=self.debug)
        self.renderer.default_target = self.fbo
        self.ui = UICanvas(self.ctx)
        self.assets = AssetManager(self.ctx)
        self.audio = AudioManager()
        self.audio.set_muted(True)
        self.fps, self.fps_updated, self.scene = 60.0, False, None

    def set_scene(self, scene):
        if self.scene is not None:
            self.scene.on_cleanup(self)
        self.ui.clear()
        self.debug.clear()
        self.scene = scene
        self.scene.ui = self.ui
        self.scene.on_init(self)

    def render_png(self, out_path, elapsed=1.0):
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.win_w, self.win_h)
        self.scene.on_render(self, elapsed)
        raw = self.fbo.read(components=4)
        surf = pygame.image.frombytes(raw, (self.win_w, self.win_h), "RGBA", True)
        pygame.image.save(surf, str(out_path))
```

### Important Gotchas

1. **`PostProcessConfig.gamma` defaults to `1.0`:** Because `LitMaterial` and `SkyboxNode` colors are authored in sRGB space, setting `gamma=2.2` will double-gamma-encode and wash out colors. Keep `gamma=1.0` unless your shaders explicitly output linear RGB.
2. **Standalone headless contexts need `moderngl.PROGRAM_POINT_SIZE`:** `EngineApp` enables it automatically; custom headless scripts must enable it too or `ParticleEmitterNode` / `PointCloudNode` point sizes will render as 1px dots.
3. **`create_starfield()` vertex layout is `"3f 3f 1f"` (7 floats):** `(pos3, color3, size1)` — not 5 floats.
4. **Telemetry card font vs. `Panel` font:** `UICanvas.set_telemetry(...)` uses an ASCII-only GPU glyph atlas (`GlyphFontAtlas`) — stick to ASCII characters (`-`, `|`, etc., avoiding Unicode em-dashes `—`). `Panel` and its widgets use Pygame TTF fonts and support Unicode.
5. **Releasing dynamic nodes:** When removing temporary 3D nodes mid-scene (e.g., projectiles or enemies), call both `self.remove(node)` and `node.release()` to free GPU VBOs/VAOs immediately.
6. **Headless Pygame surfaces:** Never call `.convert_alpha()` unconditionally on loaded surfaces if running headless without `pygame.display.set_mode`; guard with `if pygame.display.get_surface() is not None:` (`AssetManager` and `gltf_loader` already do this).

---

## Reference Projects Built on Deimos3D

| Project | Highlights Demonstrated |
| --- | --- |
| `random-vizualizer` | Procedural Marching Cubes planet, `LODMeshNode` + frustum/horizon culling, transparent water & clouds, `FollowGimbalCamera` satellite PoV |
| `engine-tester` | 6-scene interactive showcase covering Phases 1–5 (Input/Raycast/DebugDraw, Shadows/HDR Bloom/Skybox/Hot-Reload, glTF/3D Audio, Collapsible UI/Dropdown/ColorPicker, GPU Particles/Collider Overlaps/OBJ+PNG Exporters) |
| `orbit-defense` (*Skyward Bastion*) | Full 2.5D Firewatch-styled defense game using hierarchical `.glb` models, `Hotbar`, Armory Store modal, guided missiles, hitscan beams, GPU particles, procedural WAV SFX, and a 3-phase Final Boss |
