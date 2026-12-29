"""Scene container: owns Environment, 3D World graph, Lights, active Camera, and UICanvas."""

from typing import Callable, List, Optional, TYPE_CHECKING

import pygame

from ..camera import CameraBase, OrbitCamera
from ..raycast import (
    BoxCollider,
    OverlapResult,
    Ray,
    RaycastHit,
    SphereCollider,
    colliders_overlap,
    overlap_aabb_aabb,
    overlap_sphere_aabb,
    overlap_sphere_sphere,
    world_aabb_of,
    world_sphere_of,
)
from .environment import Environment
from .lights import DirectionalLight, Light, PointLight
from .node import Group, Node3D

if TYPE_CHECKING:
    from ..app import EngineApp
    from ..ui.canvas import UICanvas


class Scene:
    """Hierarchical scene hosting a 3D World graph, Environment, Lights, Camera, and 2D UICanvas.

    Subclasses can build scenes declaratively using scene.add(...), scene.add_light(...),
    scene.set_camera(...), and scene.ui.add_panel(...). EngineApp automatically dispatches
    UI input first and renders the entire scene graph via SceneRenderer.
    """

    def __init__(self):
        self.environment = Environment()
        self.world = Group("WorldRoot")
        self.lights: List[Light] = []
        self.camera: CameraBase = OrbitCamera()
        self.ui: Optional["UICanvas"] = None

    def add(self, *nodes: Node3D) -> Group:
        """Add one or more Node3D entities to the root 3D world graph."""
        self.world.add(*nodes)
        return self.world

    def remove(self, node: Node3D) -> None:
        self.world.remove(node)

    def add_light(self, light: Light) -> Light:
        self.lights.append(light)
        self.world.add(light)
        return light

    def set_camera(self, camera: CameraBase) -> CameraBase:
        self.camera = camera
        return camera

    def get_directional_light(self) -> Optional[DirectionalLight]:
        for light in self.lights:
            if isinstance(light, DirectionalLight) and light.visible:
                return light
        return None

    def get_point_lights(self) -> List[PointLight]:
        return [l for l in self.lights if isinstance(l, PointLight) and l.visible]

    # ---- 3D Raycasting & Picking ----
    def screen_to_ray(self, app: "EngineApp", screen_x: float, screen_y: float) -> Ray:
        """Unproject 2D window coordinates through the scene's active camera."""
        return self.camera.screen_to_ray(screen_x, screen_y, app.win_w, app.win_h, app.proj)

    def raycast_all(
        self,
        ray: Ray,
        max_distance: float = 1e6,
        predicate: Optional[Callable[[Node3D], bool]] = None,
        update_transforms: bool = True,
    ) -> List[RaycastHit]:
        """Cast a ray against all visible nodes with enabled colliders, sorted nearest-first."""
        if update_transforms:
            self.world.update_world_matrices(None)
        hits: List[RaycastHit] = []
        for node in self.world.walk(include_hidden=False):
            col = node.collider
            if col is None or not col.enabled:
                continue
            if predicate is not None and not predicate(node):
                continue
            res = col.intersect(ray, node.world_matrix)
            if res is None:
                continue
            dist, pt, normal = res
            if dist <= max_distance:
                hits.append(RaycastHit(node=node, distance=dist, point=pt, normal=normal, collider=col))
        hits.sort(key=lambda h: h.distance)
        return hits

    def raycast(
        self,
        ray: Ray,
        max_distance: float = 1e6,
        predicate: Optional[Callable[[Node3D], bool]] = None,
        update_transforms: bool = True,
    ) -> Optional[RaycastHit]:
        """Cast a ray against all colliders in the scene and return the closest hit, or None."""
        hits = self.raycast_all(
            ray,
            max_distance=max_distance,
            predicate=predicate,
            update_transforms=update_transforms,
        )
        return hits[0] if hits else None

    def pick(
        self,
        app: "EngineApp",
        screen_x: Optional[float] = None,
        screen_y: Optional[float] = None,
        max_distance: float = 1e6,
        predicate: Optional[Callable[[Node3D], bool]] = None,
    ) -> Optional[RaycastHit]:
        """Pick the closest scene node under `(screen_x, screen_y)` (defaults to current mouse pos)."""
        if screen_x is None or screen_y is None:
            mx, my = app.input.mouse_pos
            screen_x = float(mx) if screen_x is None else screen_x
            screen_y = float(my) if screen_y is None else screen_y
        ray = self.screen_to_ray(app, screen_x, screen_y)
        return self.raycast(ray, max_distance=max_distance, predicate=predicate)

    # ---- Collider-vs-Collider Overlap Queries (Game Triggers / Collisions) ----
    def overlap_node(
        self,
        node: Node3D,
        predicate: Optional[Callable[[Node3D], bool]] = None,
        update_transforms: bool = True,
    ) -> List[OverlapResult]:
        """Return all visible scene nodes whose colliders overlap `node`."""
        if node.collider is None or not node.collider.enabled:
            return []
        if update_transforms:
            self.world.update_world_matrices(None)
        results: List[OverlapResult] = []
        for other in self.world.walk(include_hidden=False):
            if other is node or other.collider is None or not other.collider.enabled:
                continue
            if predicate is not None and not predicate(other):
                continue
            hit = colliders_overlap(node, other)
            if hit is not None:
                results.append(hit)
        return results

    def overlap_sphere(
        self,
        center,
        radius: float,
        predicate: Optional[Callable[[Node3D], bool]] = None,
        update_transforms: bool = True,
    ) -> List[OverlapResult]:
        """Return all visible scene nodes overlapping a world-space sphere (blasts, pickups, triggers)."""
        if update_transforms:
            self.world.update_world_matrices(None)
        probe = Node3D("_SphereProbe", collider=SphereCollider(radius=radius))
        probe.transform.set_position(float(center[0]), float(center[1]), float(center[2]))
        probe.update_world_matrices(None)
        results: List[OverlapResult] = []
        for other in self.world.walk(include_hidden=False):
            if other.collider is None or not other.collider.enabled:
                continue
            if predicate is not None and not predicate(other):
                continue
            hit = colliders_overlap(probe, other)
            if hit is not None:
                results.append(hit)
        return results

    def overlap_aabb(
        self,
        box_min,
        box_max,
        predicate: Optional[Callable[[Node3D], bool]] = None,
        update_transforms: bool = True,
    ) -> List[OverlapResult]:
        """Return all visible scene nodes overlapping a world-space AABB trigger volume."""
        if update_transforms:
            self.world.update_world_matrices(None)
        results: List[OverlapResult] = []
        for other in self.world.walk(include_hidden=False):
            if other.collider is None or not other.collider.enabled:
                continue
            if predicate is not None and not predicate(other):
                continue
            omin, omax = world_aabb_of(other.collider, other.world_matrix)
            res = overlap_aabb_aabb(box_min, box_max, omin, omax)
            if res is not None:
                n, pen, pt = res
                results.append(
                    OverlapResult(node_a=None, node_b=other, normal=n, penetration=pen, point=pt)
                )
        return results

    # ---- Lifecycle hooks (override in subclasses) ----
    def on_init(self, app: "EngineApp") -> None:
        pass

    def on_event(self, app: "EngineApp", event: pygame.event.Event) -> None:
        pass

    def on_resize(self, app: "EngineApp", win_w: int, win_h: int, fb_w: int, fb_h: int) -> None:
        pass

    def on_update(self, app: "EngineApp", dt: float, smooth_dt: float, elapsed: float) -> None:
        self.camera.update(dt)

    def on_render(self, app: "EngineApp", elapsed: float) -> None:
        """Default render passes the Scene straight through app.renderer."""
        app.renderer.render_scene(self, app, elapsed)

    def on_cleanup(self, app: "EngineApp") -> None:
        self.world.release()
        self.environment.release()
