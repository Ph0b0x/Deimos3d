"""Renderable 3D scene-graph entities: MeshNode, LODMeshNode, LineNode, PointCloudNode."""

from typing import Optional, Tuple, TYPE_CHECKING

import moderngl
import numpy as np

from .mesh import Material, Mesh
from .node import Node3D
from .transform import Transform

if TYPE_CHECKING:
    from ..raycast import Collider


class RenderableNode(Node3D):
    """Base Node3D with a Mesh, Material, shadow flags, and GPU VertexArray lifecycle."""

    def __init__(
        self,
        name: str,
        mesh: Mesh,
        material: Material,
        transform: Optional[Transform] = None,
        writes_depth_prepass: bool = False,
        collider: Optional["Collider"] = None,
        casts_shadow: bool = True,
    ):
        super().__init__(name=name, transform=transform, collider=collider)
        self.mesh = mesh
        self.material = material
        self.writes_depth_prepass = writes_depth_prepass
        self.casts_shadow = casts_shadow
        self.vao: Optional[moderngl.VertexArray] = mesh.make_vao(material.program)
        self.depth_vao: Optional[moderngl.VertexArray] = None
        self.shadow_vao: Optional[moderngl.VertexArray] = None

    def ensure_depth_vao(self, depth_program: moderngl.Program) -> moderngl.VertexArray:
        if self.depth_vao is None:
            self.depth_vao = self.mesh.make_depth_vao(depth_program)
        return self.depth_vao

    def ensure_shadow_vao(self, shadow_program: moderngl.Program) -> moderngl.VertexArray:
        if self.shadow_vao is None:
            self.shadow_vao = self.mesh.make_depth_vao(shadow_program)
        return self.shadow_vao

    def rebuild_vao(self) -> None:
        """Rebuild the render VAO against the current `self.material.program` (used by shader hot-reload)."""
        if self.vao is not None:
            self.vao.release()
        self.vao = self.mesh.make_vao(self.material.program)

    def replace_mesh(self, new_mesh: Mesh) -> None:
        if self.vao is not None:
            self.vao.release()
        if self.depth_vao is not None:
            self.depth_vao.release()
            self.depth_vao = None
        if self.shadow_vao is not None:
            self.shadow_vao.release()
            self.shadow_vao = None
        if self.mesh is not None:
            self.mesh.release()
        self.mesh = new_mesh
        self.vao = self.mesh.make_vao(self.material.program)

    def release(self) -> None:
        if self.vao is not None:
            self.vao.release()
            self.vao = None
        if self.depth_vao is not None:
            self.depth_vao.release()
            self.depth_vao = None
        if self.shadow_vao is not None:
            self.shadow_vao.release()
            self.shadow_vao = None
        if self.mesh is not None:
            self.mesh.release()
        if self.material is not None:
            self.material.release()
        super().release()


class MeshNode(RenderableNode):
    """Standard 3D mesh entity (primitives, loaded .OBJ models, ocean, clouds, atmosphere, etc.)."""

    def __init__(
        self,
        name: str,
        mesh: Mesh,
        material: Material,
        transform: Optional[Transform] = None,
        writes_depth_prepass: bool = False,
        collider: Optional["Collider"] = None,
        casts_shadow: bool = True,
    ):
        super().__init__(
            name=name,
            mesh=mesh,
            material=material,
            transform=transform,
            writes_depth_prepass=writes_depth_prepass,
            collider=collider,
            casts_shadow=casts_shadow,
        )


class LODMeshNode(RenderableNode):
    """Chunked 3-tier LOD mesh with Frustum/Horizon/Normal-Cone culling & wireframe hidden-line support."""

    def __init__(
        self,
        name: str,
        mesh: Mesh,
        material: Material,
        chunk_data: dict,
        min_occluder_radius: float = 0.0,
        culling_enabled: bool = True,
        lod_mode: int = -1,
        lod_thresholds: Tuple[float, float] = (2.25, 3.65),
        writes_depth_prepass: bool = True,
        hidden_line_wireframe: bool = True,
        transform: Optional[Transform] = None,
    ):
        super().__init__(
            name=name,
            mesh=mesh,
            material=material,
            transform=transform,
            writes_depth_prepass=writes_depth_prepass,
        )
        self.chunk_data = chunk_data
        self.min_occluder_radius = min_occluder_radius
        self.culling_enabled = culling_enabled
        self.lod_mode = lod_mode
        self.lod_thresholds = lod_thresholds
        self.hidden_line_wireframe = hidden_line_wireframe

        # Live telemetry updated each frame by SceneRenderer
        self.last_ranges: list = []
        self.last_vis_tris: int = chunk_data.get("lod0_tris", 0)
        self.last_total_tris: int = chunk_data.get("lod0_tris", 0)
        self.last_lod_counts: Tuple[int, int, int] = (chunk_data.get("count", 0), 0, 0)

    def set_lod_mesh(
        self, new_mesh: Mesh, chunk_data: dict, min_occluder_radius: float = 0.0
    ) -> None:
        self.replace_mesh(new_mesh)
        self.chunk_data = chunk_data
        self.min_occluder_radius = min_occluder_radius
        self.last_total_tris = chunk_data.get("lod0_tris", 0)


class LineNode(RenderableNode):
    """3D line strip / loop / segment entity (orbits, reference grids, debug gizmos)."""

    def __init__(
        self,
        name: str,
        mesh: Mesh,
        material: Material,
        transform: Optional[Transform] = None,
    ):
        super().__init__(
            name=name,
            mesh=mesh,
            material=material,
            transform=transform,
            writes_depth_prepass=False,
            casts_shadow=False,
        )


class PointCloudNode(RenderableNode):
    """3D point-cloud / starfield / particle entity."""

    def __init__(
        self,
        name: str,
        mesh: Mesh,
        material: Material,
        transform: Optional[Transform] = None,
    ):
        super().__init__(
            name=name,
            mesh=mesh,
            material=material,
            transform=transform,
            writes_depth_prepass=False,
            casts_shadow=False,
        )
