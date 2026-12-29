"""Core OpenGL rendering pipeline: DepthTarget, ShadowMap, chunk culling/LOD, HDR PostProcess, and SceneRenderer."""

import math
from typing import List, Optional, Tuple, TYPE_CHECKING

import moderngl
import numpy as np

from .debug_draw import DebugDraw
from .math3d import extract_frustum_planes, mat4_identity, mat4_look_at, to_gl_bytes
from .postprocess import PostProcessor
from .scene.entities import LODMeshNode, RenderableNode

if TYPE_CHECKING:
    from .app import EngineApp
    from .scene.scene import Scene

DEPTH_VERT = """
#version 330 core

invariant gl_Position;

in vec3 in_pos;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    gl_Position = u_proj * u_view * world;
}
"""

DEPTH_FRAG = """
#version 330 core

void main() {
    // Hardware depth buffer written automatically
}
"""

SHADOW_VERT = """
#version 330 core

in vec3 in_pos;

uniform mat4 u_light_space;
uniform mat4 u_model;

void main() {
    gl_Position = u_light_space * u_model * vec4(in_pos, 1.0);
}
"""

SHADOW_FRAG = """
#version 330 core

void main() {
    // Depth written automatically to shadow depth texture
}
"""


class DepthTarget:
    """Auto-resizing offscreen depth-only framebuffer for depth pre-passes and water/fog effects."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int):
        self.ctx = ctx
        self.width = max(width, 1)
        self.height = max(height, 1)
        self.texture = None
        self.fbo = None
        self.program = ctx.program(vertex_shader=DEPTH_VERT, fragment_shader=DEPTH_FRAG)
        self._allocate(self.width, self.height)

    def _allocate(self, width: int, height: int) -> None:
        if self.fbo is not None:
            self.fbo.release()
        if self.texture is not None:
            self.texture.release()
        self.width = max(width, 1)
        self.height = max(height, 1)
        self.texture = self.ctx.depth_texture((self.width, self.height))
        self.texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.fbo = self.ctx.framebuffer(depth_attachment=self.texture)

    def resize(self, width: int, height: int) -> None:
        if max(width, 1) != self.width or max(height, 1) != self.height:
            self._allocate(width, height)

    def clear_only(self, target_fbo: moderngl.Framebuffer = None) -> None:
        self.fbo.use()
        self.fbo.clear(depth=1.0)
        (target_fbo if target_fbo is not None else self.ctx.screen).use()
        self.ctx.viewport = (0, 0, self.width, self.height)

    def bind_for_write(self) -> None:
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.width, self.height)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.front_face = "ccw"
        self.ctx.cull_face = "back"
        self.ctx.depth_mask = True
        self.ctx.depth_func = "<"
        self.ctx.wireframe = False
        self.fbo.clear(depth=1.0)

    def unbind_to_target(self, target_fbo: moderngl.Framebuffer = None) -> None:
        (target_fbo if target_fbo is not None else self.ctx.screen).use()
        self.ctx.viewport = (0, 0, self.width, self.height)

    def bind_texture(self, location: int = 1) -> None:
        self.texture.use(location=location)

    def release(self) -> None:
        if self.fbo is not None:
            self.fbo.release()
        if self.texture is not None:
            self.texture.release()
        self.program.release()


class ShadowMap:
    """Offscreen orthographic directional shadow-map framebuffer (GPU depth pass)."""

    def __init__(self, ctx: moderngl.Context, resolution: int = 2048):
        self.ctx = ctx
        self.resolution = max(int(resolution), 256)
        self.program = ctx.program(vertex_shader=SHADOW_VERT, fragment_shader=SHADOW_FRAG)
        self.texture = ctx.depth_texture((self.resolution, self.resolution))
        self.texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.texture.repeat_x = False
        self.texture.repeat_y = False
        self.fbo = ctx.framebuffer(depth_attachment=self.texture)

    def bind_for_write(self) -> None:
        self.fbo.use()
        self.ctx.viewport = (0, 0, self.resolution, self.resolution)
        self.ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        self.ctx.front_face = "ccw"
        self.ctx.cull_face = "back"
        self.ctx.depth_mask = True
        self.ctx.depth_func = "<"
        self.ctx.wireframe = False
        self.fbo.clear(depth=1.0)

    def bind_texture(self, location: int = 3) -> None:
        self.texture.use(location=location)

    def release(self) -> None:
        if self.fbo is not None:
            self.fbo.release()
        if self.texture is not None:
            self.texture.release()
        if self.program is not None:
            self.program.release()


def merge_draw_ranges(ranges: list) -> list:
    """Merge contiguous (first_v, count_v) spans in a shared VBO to minimize draw calls."""
    if len(ranges) <= 1:
        return ranges
    ranges_sorted = sorted(ranges, key=lambda r: r[0])
    merged = [ranges_sorted[0]]
    for fv, cv in ranges_sorted[1:]:
        prev_fv, prev_cv = merged[-1]
        if fv == prev_fv + prev_cv:
            merged[-1] = (prev_fv, prev_cv + cv)
        else:
            merged.append((fv, cv))
    return merged


def select_visible_chunks(
    chunk_data: dict,
    model_matrix: np.ndarray,
    cam_pos: np.ndarray,
    view_proj: np.ndarray,
    min_occluder_radius: float = 0.0,
    culling_enabled: bool = True,
    lod_mode: int = -1,
    lod_thresholds: Tuple[float, float] = (2.25, 3.65),
) -> Tuple[list, int, Tuple[int, int, int]]:
    """Vectorized per-chunk culling + dynamic 3-tier LOD selection."""
    n_chunks = chunk_data.get("count", 0)
    if n_chunks == 0:
        return [], 0, (0, 0, 0)

    lod_fv = chunk_data["lod_first_verts"]
    lod_vc = chunk_data["lod_vert_counts"]
    centers_l = chunk_data["centers"]
    radii = chunk_data["radii"]
    cone_axes_l = chunk_data["cone_axes"]
    cone_half_ang = chunk_data["cone_half_angles"]

    rot3 = model_matrix[:3, :3]
    origin_w = model_matrix[:3, 3]
    cam_rel = cam_pos - origin_w
    cam_local = (rot3.T @ cam_rel).astype(np.float32)
    vec_c = centers_l - cam_local
    dist_c = np.linalg.norm(vec_c, axis=1)
    safe_dist = np.maximum(dist_c, 1e-6)

    if culling_enabled:
        planes = extract_frustum_planes(view_proj)
        centers_w = centers_l @ rot3.T + origin_w
        signed_d = centers_w @ planes[:, :3].T + planes[:, 3]
        keep = np.all(signed_d >= -radii[:, None], axis=1)

        outside_sphere = dist_c > radii
        cam_dist = float(np.linalg.norm(cam_rel))
        if min_occluder_radius > 0.0 and cam_dist > min_occluder_radius * 1.02:
            h_cam = math.sqrt(
                max(cam_dist * cam_dist - min_occluder_radius * min_occluder_radius, 0.0)
            )
            core_half_ang = math.asin(min(min_occluder_radius / max(cam_dist, 1e-6), 0.9999))
            to_origin_local = -cam_local / max(cam_dist, 1e-6)

            cos_th = np.clip((vec_c @ to_origin_local) / safe_dist, -1.0, 1.0)
            theta = np.arccos(cos_th)
            chunk_ang = np.arcsin(np.minimum(radii / safe_dist, 1.0))
            occluded = (
                outside_sphere
                & ((dist_c - radii) > h_cam)
                & ((theta + chunk_ang) < core_half_ang)
            )
            keep &= ~occluded

        v_dir = -vec_c / safe_dist[:, None]
        view_ang = np.arccos(np.clip(np.sum(cone_axes_l * v_dir, axis=1), -1.0, 1.0))
        beta = np.arcsin(np.minimum(radii / safe_dist, 1.0))
        backfacing = (
            outside_sphere
            & (cone_half_ang < (math.pi * 0.49))
            & (view_ang > (math.pi * 0.5 + cone_half_ang + beta))
        )
        keep &= ~backfacing
        vis_idx = np.nonzero(keep)[0]
    else:
        vis_idx = np.arange(n_chunks, dtype=np.int32)

    if vis_idx.size == 0:
        return [], 0, (0, 0, 0)

    if lod_mode in (0, 1, 2):
        chosen_lod = np.full(vis_idx.size, lod_mode, dtype=np.int32)
    else:
        t0, t1 = lod_thresholds
        surf_d = np.maximum(dist_c[vis_idx] - radii[vis_idx], 0.0)
        chosen_lod = np.where(surf_d < t0, 0, np.where(surf_d < t1, 1, 2)).astype(np.int32)

    fvs = lod_fv[vis_idx, chosen_lod]
    vcs = lod_vc[vis_idx, chosen_lod]
    non_empty = vcs > 0
    fvs = fvs[non_empty]
    vcs = vcs[non_empty]
    chosen_lod = chosen_lod[non_empty]

    if fvs.size == 0:
        return [], 0, (0, 0, 0)

    lod_counts = (
        int(np.sum(chosen_lod == 0)),
        int(np.sum(chosen_lod == 1)),
        int(np.sum(chosen_lod == 2)),
    )
    vis_tris = int(vcs.sum()) // 3
    merged = merge_draw_ranges(list(zip(fvs.tolist(), vcs.tolist())))
    return merged, vis_tris, lod_counts


class SceneRenderer:
    """Multi-pass 3D scene-graph renderer (Depth -> Shadows -> Sky -> World -> Debug -> HDR Post -> UI)."""

    def __init__(
        self,
        ctx: moderngl.Context,
        fb_w: int,
        fb_h: int,
        default_target=None,
        debug: Optional[DebugDraw] = None,
        shadow_resolution: int = 2048,
    ):
        self.ctx = ctx
        self.fb_w = max(fb_w, 1)
        self.fb_h = max(fb_h, 1)
        self.default_target = default_target
        self.shadow_resolution = shadow_resolution
        self.depth_target = DepthTarget(ctx, self.fb_w, self.fb_h)
        self.shadow_map: Optional[ShadowMap] = None
        self.post_processor: Optional[PostProcessor] = None
        self._owns_debug = debug is None
        self.debug = debug if debug is not None else DebugDraw(ctx)

    def resize(self, fb_w: int, fb_h: int) -> None:
        self.fb_w = max(fb_w, 1)
        self.fb_h = max(fb_h, 1)
        self.depth_target.resize(self.fb_w, self.fb_h)
        if self.post_processor is not None:
            self.post_processor.resize(self.fb_w, self.fb_h)

    def _ensure_shadow_map(self) -> ShadowMap:
        if self.shadow_map is None:
            self.shadow_map = ShadowMap(self.ctx, resolution=self.shadow_resolution)
        return self.shadow_map

    def _ensure_post_processor(self) -> PostProcessor:
        if self.post_processor is None:
            self.post_processor = PostProcessor(self.ctx, self.fb_w, self.fb_h)
        return self.post_processor

    def _upload_common_matrices(
        self, prog: moderngl.Program, model_bytes: bytes, view_bytes: bytes, proj_bytes: bytes
    ) -> None:
        if "u_model" in prog:
            prog["u_model"].write(model_bytes)
        if "u_view" in prog:
            prog["u_view"].write(view_bytes)
        if "u_proj" in prog:
            prog["u_proj"].write(proj_bytes)

    def render_scene(
        self,
        scene: "Scene",
        app: "EngineApp",
        elapsed: float,
        target_fbo: moderngl.Framebuffer = None,
    ) -> None:
        ctx = self.ctx
        if target_fbo is None:
            target_fbo = self.default_target

        # 1. Propagate hierarchical transforms across the entire 3D world graph
        scene.world.update_world_matrices(None)

        cam_pos, cam_target, cam_up, cam_forward, _ = scene.camera.basis()
        view = mat4_look_at(cam_pos, cam_target, cam_up)
        view_proj = app.proj @ view
        view_bytes = to_gl_bytes(view)
        proj_bytes = to_gl_bytes(app.proj)

        # Collect visible renderable nodes & evaluate LOD/culling for LODMeshNodes
        renderables: List[RenderableNode] = []
        depth_writers: List[RenderableNode] = []
        for node in scene.world.walk(include_hidden=False):
            if isinstance(node, RenderableNode):
                if isinstance(node, LODMeshNode):
                    ranges, vis_tris, lod_counts = select_visible_chunks(
                        node.chunk_data,
                        node.world_matrix,
                        cam_pos,
                        view_proj,
                        min_occluder_radius=node.min_occluder_radius,
                        culling_enabled=node.culling_enabled,
                        lod_mode=node.lod_mode,
                        lod_thresholds=node.lod_thresholds,
                    )
                    node.last_ranges = ranges
                    node.last_vis_tris = vis_tris
                    node.last_lod_counts = lod_counts
                renderables.append(node)
                if node.writes_depth_prepass and not node.material.wireframe:
                    depth_writers.append(node)

        # Sort renderables by explicit material render_order (stable order within same bucket)
        renderables.sort(key=lambda n: n.material.render_order)

        # Gather lighting context shared with all Material.bind() callbacks
        dir_light = scene.get_directional_light()
        shadow_enabled = False
        light_space_bytes = to_gl_bytes(mat4_identity())
        shadow_bias = 0.0022
        shadow_strength = 0.82
        active_shadow_map = None

        if dir_light is not None:
            sun_dir = tuple(dir_light.direction.tolist())
            sun_rgb = tuple((dir_light.color * dir_light.intensity).tolist())
            if dir_light.cast_shadows:
                shadow_enabled = True
                light_space_bytes = to_gl_bytes(dir_light.light_space_matrix())
                shadow_bias = dir_light.shadow_bias
                shadow_strength = dir_light.shadow_strength
        else:
            sun_dir = (0.577, 0.577, 0.577)
            sun_rgb = (1.0, 1.0, 1.0)

        # 2a. Offscreen Depth Pre-Pass (for water depth transparency, cloud peak fade, atmosphere clip)
        if depth_writers:
            self.depth_target.bind_for_write()
            dprog = self.depth_target.program
            dprog["u_view"].write(view_bytes)
            dprog["u_proj"].write(proj_bytes)
            for node in depth_writers:
                dprog["u_model"].write(to_gl_bytes(node.world_matrix))
                dvao = node.ensure_depth_vao(dprog)
                if isinstance(node, LODMeshNode):
                    for fv, cv in node.last_ranges:
                        dvao.render(node.mesh.primitive, vertices=cv, first=fv)
                else:
                    dvao.render(node.mesh.primitive)
        else:
            self.depth_target.clear_only(target_fbo)

        # 2b. Directional Shadow Map Pass (GPU depth pass from DirectionalLight)
        if shadow_enabled:
            active_shadow_map = self._ensure_shadow_map()
            active_shadow_map.bind_for_write()
            sprog = active_shadow_map.program
            sprog["u_light_space"].write(light_space_bytes)
            for node in renderables:
                if not node.casts_shadow or node.material.wireframe:
                    continue
                if node.mesh.primitive not in (moderngl.TRIANGLES, moderngl.TRIANGLE_STRIP, moderngl.TRIANGLE_FAN):
                    continue
                sprog["u_model"].write(to_gl_bytes(node.world_matrix))
                svao = node.ensure_shadow_vao(sprog)
                if isinstance(node, LODMeshNode):
                    for fv, cv in node.last_ranges:
                        svao.render(node.mesh.primitive, vertices=cv, first=fv)
                else:
                    svao.render(node.mesh.primitive)

        amb = scene.environment.ambient_light
        ambient_rgb = tuple((amb.color * amb.intensity).tolist())
        point_lights = scene.get_point_lights()

        render_ctx = {
            "app": app,
            "scene": scene,
            "elapsed": elapsed,
            "cam_pos": cam_pos,
            "cam_forward": cam_forward,
            "view": view,
            "proj": app.proj,
            "view_bytes": view_bytes,
            "proj_bytes": proj_bytes,
            "sun_dir": sun_dir,
            "sun_rgb": sun_rgb,
            "ambient_rgb": ambient_rgb,
            "point_lights": point_lights,
            "depth_target": self.depth_target,
            "shadow_enabled": shadow_enabled,
            "shadow_map": active_shadow_map,
            "light_space_bytes": light_space_bytes,
            "shadow_bias": shadow_bias,
            "shadow_strength": shadow_strength,
            "fb_size": (float(self.fb_w), float(self.fb_h)),
            "near": app.near,
            "far": app.far,
        }

        # 3. Bind active 3D target FBO (Float16 HDR FBO if post-processing enabled, else main target)
        pp_cfg = scene.environment.post_process
        pp_active = bool(pp_cfg is not None and pp_cfg.enabled)
        if pp_active:
            pp = self._ensure_post_processor()
            pp.bind_hdr_target()
        else:
            (target_fbo if target_fbo is not None else ctx.screen).use()
            ctx.viewport = (0, 0, self.fb_w, self.fb_h)

        bg = scene.environment.background_color
        ctx.clear(bg[0], bg[1], bg[2], bg[3], depth=1.0)

        # 4. Sky / Environment Nodes (e.g. Starfield)
        for sky in scene.environment.sky_nodes:
            if not sky.visible or not isinstance(sky, RenderableNode):
                continue
            sky.material.apply_state(ctx)
            self._upload_common_matrices(
                sky.material.program, to_gl_bytes(sky.world_matrix), view_bytes, proj_bytes
            )
            sky.material.bind(render_ctx)
            sky.vao.render(sky.mesh.primitive)

        # 5. World 3D Renderables (sorted by render_order)
        for node in renderables:
            mat = node.material
            model_bytes = to_gl_bytes(node.world_matrix)
            render_ctx["node"] = node
            render_ctx["model_bytes"] = model_bytes

            # Optional hidden-line removal depth pre-pass for wireframe LOD meshes
            if isinstance(node, LODMeshNode) and mat.wireframe and node.hidden_line_wireframe:
                ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
                ctx.front_face = "ccw"
                ctx.cull_face = "back"
                ctx.color_mask = (False, False, False, False)
                ctx.depth_mask = True
                ctx.depth_func = "<"
                ctx.wireframe = False
                dprog = self.depth_target.program
                dprog["u_model"].write(model_bytes)
                dprog["u_view"].write(view_bytes)
                dprog["u_proj"].write(proj_bytes)
                dvao = node.ensure_depth_vao(dprog)
                for fv, cv in node.last_ranges:
                    dvao.render(node.mesh.primitive, vertices=cv, first=fv)
                ctx.color_mask = (True, True, True, True)
                mat.apply_state(ctx)
                ctx.depth_mask = False
                ctx.depth_func = "<="
            else:
                mat.apply_state(ctx)
                ctx.depth_func = "<"

            self._upload_common_matrices(mat.program, model_bytes, view_bytes, proj_bytes)
            mat.bind(render_ctx)

            if isinstance(node, LODMeshNode):
                for fv, cv in node.last_ranges:
                    node.vao.render(node.mesh.primitive, vertices=cv, first=fv)
            elif hasattr(node, "active_count"):
                if node.active_count > 0:
                    node.vao.render(node.mesh.primitive, vertices=node.active_count)
            else:
                node.vao.render(node.mesh.primitive)

            ctx.depth_mask = True
            ctx.depth_func = "<"
            ctx.wireframe = False

        # 6. Immediate-mode 3D DebugDraw Overlay
        if self.debug is not None:
            self.debug.render(view_bytes, proj_bytes, auto_clear=True)

        # 6.5 HDR Post-Processing (Bloom + ACES Tone-Mapping + Vignette -> final target)
        if pp_active and self.post_processor is not None:
            self.post_processor.apply(pp_cfg, target_fbo)

        # 7. 2D UI Canvas Overlay (always crisp on final target, unaffected by bloom/vignette)
        if scene.ui is not None:
            scene.ui.render((app.win_w, app.win_h))

    def release(self) -> None:
        if self._owns_debug and self.debug is not None:
            self.debug.release()
        if self.shadow_map is not None:
            self.shadow_map.release()
        if self.post_processor is not None:
            self.post_processor.release()
        self.depth_target.release()
