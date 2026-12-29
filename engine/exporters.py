"""Asset Exporters: Wavefront .OBJ + .MTL mesh exporter and PNG/JPG GPU texture exporter."""

from pathlib import Path
from typing import Optional, Tuple, Union

import moderngl
import numpy as np
import pygame

from .scene.entities import MeshNode
from .scene.mesh import LitMaterial, Mesh
from .scene.node import Node3D


def save_texture(
    source: Union[moderngl.Texture, pygame.Surface, np.ndarray],
    path: Union[str, Path],
    flip_y: bool = True,
) -> Path:
    """Export a GPU moderngl.Texture, pygame.Surface, or NumPy image array to PNG/JPG on disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(source, moderngl.Texture):
        w, h = source.size
        comps = source.components
        raw = source.read()
        fmt = "RGBA" if comps == 4 else ("RGB" if comps == 3 else "RGBA")
        if comps not in (3, 4):
            arr = np.frombuffer(raw, dtype=np.uint8).reshape((h, w, comps))
            rgb = np.repeat(arr[:, :, :1], 3, axis=2)
            raw = rgb.tobytes()
            fmt = "RGB"
        surf = pygame.image.fromstring(raw, (w, h), fmt, flip_y)
        pygame.image.save(surf, str(out))
        return out

    if isinstance(source, pygame.Surface):
        pygame.image.save(source, str(out))
        return out

    arr = np.asarray(source, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    h, w, c = arr.shape
    fmt = "RGBA" if c == 4 else "RGB"
    surf = pygame.image.fromstring(np.ascontiguousarray(arr).tobytes(), (w, h), fmt, False)
    pygame.image.save(surf, str(out))
    return out


def _extract_mesh_arrays(mesh: Mesh) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Read interleaved float32 vertex data back from a Mesh's GPU VBO."""
    parts = mesh.layout.split()
    stride_floats = 0
    offsets = {}
    attr_idx = 0
    for p in parts:
        if p.endswith("f"):
            cnt = int(p[:-1])
            name = mesh.attributes[attr_idx]
            attr_idx += 1
            offsets[name] = (stride_floats, cnt)
            stride_floats += cnt
        elif p.endswith("x"):
            stride_floats += int(p[:-1]) // 4

    raw = mesh.vbo.read()
    arr = np.frombuffer(raw, dtype=np.float32).reshape((-1, stride_floats))
    po, pc = offsets["in_pos"]
    pos = arr[:, po : po + 3].copy()
    nrm = None
    uv = None
    if "in_normal" in offsets:
        no, _ = offsets["in_normal"]
        nrm = arr[:, no : no + 3].copy()
    if "in_uv" in offsets:
        uo, _ = offsets["in_uv"]
        uv = arr[:, uo : uo + 2].copy()
    return pos, nrm, uv


def save_obj(
    path: Union[str, Path],
    source: Union[MeshNode, Mesh, np.ndarray],
    name: Optional[str] = None,
    color: Optional[Tuple[float, float, float]] = None,
    texture: Optional[Union[moderngl.Texture, pygame.Surface, np.ndarray]] = None,
    write_mtl: bool = True,
    apply_world_transform: bool = False,
) -> Path:
    """Export a MeshNode, Mesh, or `(N, 8)` NumPy array to Wavefront .OBJ (+ optional .MTL & PNG texture)."""
    out_obj = Path(path)
    out_obj.parent.mkdir(parents=True, exist_ok=True)
    obj_name = name or out_obj.stem

    mat_color = color
    mat_tex = texture
    mat_spec = 0.35
    mat_shine = 36.0
    world_m = None

    if isinstance(source, MeshNode):
        pos, nrm, uv = _extract_mesh_arrays(source.mesh)
        obj_name = name or source.name
        if isinstance(source.material, LitMaterial):
            if mat_color is None:
                mat_color = source.material.color
            if mat_tex is None:
                mat_tex = source.material.texture
            mat_spec = source.material.specular
            mat_shine = source.material.shininess
        if apply_world_transform:
            world_m = source.world_matrix
    elif isinstance(source, Mesh):
        pos, nrm, uv = _extract_mesh_arrays(source)
    else:
        arr = np.asarray(source, dtype=np.float32)
        pos = arr[:, 0:3]
        nrm = arr[:, 3:6] if arr.shape[1] >= 6 else None
        uv = arr[:, 6:8] if arr.shape[1] >= 8 else None

    if world_m is not None:
        pos = (pos @ world_m[:3, :3].T + world_m[:3, 3]).astype(np.float32)
        if nrm is not None:
            inv_t = np.linalg.inv(world_m[:3, :3]).T.astype(np.float32)
            nrm = nrm @ inv_t.T
            nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)).astype(np.float32)

    n_verts = int(pos.shape[0])
    n_tris = n_verts // 3

    mtl_name = f"{out_obj.stem}_mat"
    has_mtl = bool(write_mtl and (mat_color is not None or mat_tex is not None))
    if has_mtl:
        out_mtl = out_obj.with_suffix(".mtl")
        tex_file = None
        if mat_tex is not None:
            tex_file = out_obj.with_name(f"{out_obj.stem}_diffuse.png")
            save_texture(mat_tex, tex_file)
        kd = mat_color if mat_color is not None else (1.0, 1.0, 1.0)
        mtl_lines = [
            f"# Exported by python-3d-engine",
            f"newmtl {mtl_name}",
            f"Kd {kd[0]:.4f} {kd[1]:.4f} {kd[2]:.4f}",
            f"Ks {mat_spec:.4f} {mat_spec:.4f} {mat_spec:.4f}",
            f"Ns {mat_shine:.2f}",
            "d 1.0000",
        ]
        if tex_file is not None:
            mtl_lines.append(f"map_Kd {tex_file.name}")
        out_mtl.write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")

    lines = [f"# Exported by python-3d-engine ({n_tris} triangles)"]
    if has_mtl:
        lines.append(f"mtllib {out_obj.with_suffix('.mtl').name}")
    lines.append(f"o {obj_name}")
    if has_mtl:
        lines.append(f"usemtl {mtl_name}")

    for v in pos:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    if uv is not None:
        for t in uv:
            lines.append(f"vt {t[0]:.6f} {t[1]:.6f}")
    if nrm is not None:
        for n in nrm:
            lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")

    for i in range(n_tris):
        a, b, c = i * 3 + 1, i * 3 + 2, i * 3 + 3
        if uv is not None and nrm is not None:
            lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}")
        elif nrm is not None:
            lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")
        elif uv is not None:
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
        else:
            lines.append(f"f {a} {b} {c}")

    out_obj.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_obj


def save_node_obj(path: Union[str, Path], root: Node3D) -> Path:
    """Export an entire Node3D / Group hierarchy (flattening all visible MeshNodes in world space) to .OBJ."""
    root.update_world_matrices(None)
    chunks = []
    first_color = None
    first_tex = None
    for node in root.walk(include_hidden=False):
        if isinstance(node, MeshNode):
            pos, nrm, uv = _extract_mesh_arrays(node.mesh)
            m = node.world_matrix
            pos_w = (pos @ m[:3, :3].T + m[:3, 3]).astype(np.float32)
            if nrm is None:
                nrm_w = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (pos_w.shape[0], 1))
            else:
                inv_t = np.linalg.inv(m[:3, :3]).T.astype(np.float32)
                nrm_w = nrm @ inv_t.T
                nrm_w = (nrm_w / np.maximum(np.linalg.norm(nrm_w, axis=1, keepdims=True), 1e-6)).astype(np.float32)
            uv_w = uv if uv is not None else np.zeros((pos_w.shape[0], 2), dtype=np.float32)
            chunks.append(np.hstack((pos_w, nrm_w, uv_w)).astype(np.float32))
            if isinstance(node.material, LitMaterial):
                if first_color is None:
                    first_color = node.material.color
                if first_tex is None and node.material.texture is not None:
                    first_tex = node.material.texture

    combined = np.vstack(chunks).astype(np.float32) if chunks else np.zeros((0, 8), dtype=np.float32)
    return save_obj(path, combined, name=root.name, color=first_color, texture=first_tex)
