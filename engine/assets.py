"""AssetManager: texture/image loading, Wavefront .OBJ model loader, and shader/font caching."""

from pathlib import Path
from typing import Dict, Tuple, Union

import moderngl
import numpy as np
import pygame


def load_obj_arrays(path: Union[str, Path]) -> np.ndarray:
    """Load a Wavefront .OBJ file into a float32 triangle array (pos3, normal3, uv2).

    Supports triangles, quads, and convex n-gons; generates flat normals if absent.
    """
    positions = []
    normals = []
    uvs = []
    out_verts = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                positions.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "vn" and len(parts) >= 4:
                normals.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif tag == "vt" and len(parts) >= 3:
                uvs.append((float(parts[1]), float(parts[2])))
            elif tag == "f" and len(parts) >= 4:
                face_verts = []
                for token in parts[1:]:
                    idx_parts = token.split("/")
                    vi = int(idx_parts[0])
                    vi = vi - 1 if vi > 0 else len(positions) + vi
                    ti = -1
                    ni = -1
                    if len(idx_parts) >= 2 and idx_parts[1]:
                        t_raw = int(idx_parts[1])
                        ti = t_raw - 1 if t_raw > 0 else len(uvs) + t_raw
                    if len(idx_parts) >= 3 and idx_parts[2]:
                        n_raw = int(idx_parts[2])
                        ni = n_raw - 1 if n_raw > 0 else len(normals) + n_raw
                    face_verts.append((vi, ti, ni))

                # Fan triangulate polygon faces
                for k in range(1, len(face_verts) - 1):
                    tri = (face_verts[0], face_verts[k], face_verts[k + 1])
                    p0 = np.array(positions[tri[0][0]], dtype=np.float32)
                    p1 = np.array(positions[tri[1][0]], dtype=np.float32)
                    p2 = np.array(positions[tri[2][0]], dtype=np.float32)
                    fallback_n = np.cross(p1 - p0, p2 - p0)
                    fn_len = float(np.linalg.norm(fallback_n))
                    fallback_n = fallback_n / fn_len if fn_len > 1e-6 else np.array([0, 1, 0], dtype=np.float32)

                    for vi, ti, ni in tri:
                        px, py, pz = positions[vi]
                        if 0 <= ni < len(normals):
                            nx, ny, nz = normals[ni]
                        else:
                            nx, ny, nz = float(fallback_n[0]), float(fallback_n[1]), float(fallback_n[2])
                        if 0 <= ti < len(uvs):
                            u, v = uvs[ti]
                        else:
                            u, v = 0.0, 0.0
                        out_verts.append((px, py, pz, nx, ny, nz, u, v))

    if not out_verts:
        return np.zeros((0, 8), dtype=np.float32)
    return np.array(out_verts, dtype=np.float32)


class AssetManager:
    """Caches OpenGL textures, shaders, images, and loaded .OBJ geometry with clean release."""

    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self._textures: Dict[str, moderngl.Texture] = {}
        self._programs: Dict[str, moderngl.Program] = {}
        self._surfaces: Dict[str, pygame.Surface] = {}

    def get_program(self, key: str, vertex_shader: str, fragment_shader: str) -> moderngl.Program:
        if key not in self._programs:
            self._programs[key] = self.ctx.program(
                vertex_shader=vertex_shader, fragment_shader=fragment_shader
            )
        return self._programs[key]

    def load_surface(self, path: Union[str, Path]) -> pygame.Surface:
        key = str(Path(path).resolve())
        if key not in self._surfaces:
            surf = pygame.image.load(key)
            if pygame.display.get_surface() is not None:
                surf = surf.convert_alpha()
            self._surfaces[key] = surf
        return self._surfaces[key]

    def load_texture(self, path: Union[str, Path], flip_y: bool = True) -> moderngl.Texture:
        key = f"{Path(path).resolve()}:{flip_y}"
        if key not in self._textures:
            surf = self.load_surface(path)
            raw = pygame.image.tostring(surf, "RGBA", flip_y)
            tex = self.ctx.texture(surf.get_size(), 4, raw)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._textures[key] = tex
        return self._textures[key]

    def create_texture_from_surface(
        self, key: str, surf: pygame.Surface, flip_y: bool = True
    ) -> moderngl.Texture:
        if key in self._textures:
            self._textures[key].release()
        raw = pygame.image.tostring(surf, "RGBA", flip_y)
        tex = self.ctx.texture(surf.get_size(), 4, raw)
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._textures[key] = tex
        return tex

    def load_obj(self, path: Union[str, Path]) -> np.ndarray:
        return load_obj_arrays(path)

    def load_gltf(
        self,
        path: Union[str, Path],
        name: str = None,
        casts_shadow: bool = True,
        auto_collider: bool = False,
    ):
        from .gltf_loader import load_gltf

        return load_gltf(
            self.ctx,
            path,
            name=name,
            casts_shadow=casts_shadow,
            auto_collider=auto_collider,
        )

    def save_texture(self, texture, path: Union[str, Path], flip_y: bool = True) -> Path:
        from .exporters import save_texture

        return save_texture(texture, path, flip_y=flip_y)

    def save_obj(self, path: Union[str, Path], source, **kwargs) -> Path:
        from .exporters import save_obj

        return save_obj(path, source, **kwargs)

    def release(self) -> None:
        for tex in self._textures.values():
            tex.release()
        for prog in self._programs.values():
            prog.release()
        self._textures.clear()
        self._programs.clear()
        self._surfaces.clear()
