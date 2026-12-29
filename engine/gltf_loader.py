"""Pure-Python + NumPy glTF 2.0 / GLB model loader (meshes, hierarchy, PBR materials, embedded textures)."""

import base64
import io
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import moderngl
import numpy as np
import pygame

from .math3d import mat4_from_quat, mat4_scale, mat4_translate
from .raycast import BoxCollider
from .scene.entities import MeshNode
from .scene.mesh import LitMaterial, Mesh
from .scene.node import Group, Node3D

_COMPONENT_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}

_TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

_NORM_DIVISORS = {
    5120: 127.0,
    5121: 255.0,
    5122: 32767.0,
    5123: 65535.0,
}


def _parse_gltf_container(path: Path) -> Tuple[dict, Optional[bytes]]:
    """Read either a binary .glb or JSON .gltf file and return (json_dict, bin_chunk_or_None)."""
    raw = path.read_bytes()
    if len(raw) >= 12 and raw[:4] == b"glTF":
        magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
        if version != 2:
            raise ValueError(f"Unsupported GLB version {version} in {path}")
        offset = 12
        gltf_json = None
        bin_chunk = None
        while offset + 8 <= min(len(raw), total_len):
            chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
            offset += 8
            chunk_data = raw[offset : offset + chunk_len]
            offset += chunk_len
            if chunk_type == 0x4E4F534A:  # JSON
                gltf_json = json.loads(chunk_data.decode("utf-8"))
            elif chunk_type == 0x004E4942:  # BIN
                bin_chunk = chunk_data
        if gltf_json is None:
            raise ValueError(f"Missing JSON chunk in GLB file {path}")
        return gltf_json, bin_chunk

    return json.loads(raw.decode("utf-8")), None


def _resolve_buffers(gltf: dict, base_dir: Path, bin_chunk: Optional[bytes]) -> List[bytes]:
    out: List[bytes] = []
    for idx, buf in enumerate(gltf.get("buffers", [])):
        uri = buf.get("uri")
        if uri is None:
            if idx == 0 and bin_chunk is not None:
                out.append(bin_chunk)
            else:
                out.append(b"")
        elif uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            out.append(base64.b64decode(b64))
        else:
            out.append((base_dir / uri).read_bytes())
    return out


def _read_accessor(gltf: dict, buffers: List[bytes], acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    comp_type = acc["componentType"]
    dtype = np.dtype(_COMPONENT_DTYPES[comp_type]).newbyteorder("<")
    n_comp = _TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    acc_offset = int(acc.get("byteOffset", 0))

    bv_idx = acc.get("bufferView")
    if bv_idx is None:
        arr = np.zeros((count, n_comp), dtype=np.float32)
        return arr[:, 0] if n_comp == 1 else arr

    bv = gltf["bufferViews"][bv_idx]
    buf = buffers[bv["buffer"]]
    bv_offset = int(bv.get("byteOffset", 0))
    stride = int(bv.get("byteStride", 0))
    elem_bytes = dtype.itemsize * n_comp
    start = bv_offset + acc_offset

    if stride == 0 or stride == elem_bytes:
        raw_slice = buf[start : start + count * elem_bytes]
        arr = np.frombuffer(raw_slice, dtype=dtype, count=count * n_comp).copy()
        if n_comp > 1:
            arr = arr.reshape((count, n_comp))
    else:
        arr = np.empty((count, n_comp) if n_comp > 1 else (count,), dtype=dtype)
        for i in range(count):
            pos = start + i * stride
            chunk = np.frombuffer(buf[pos : pos + elem_bytes], dtype=dtype, count=n_comp)
            arr[i] = chunk if n_comp > 1 else chunk[0]

    if acc.get("normalized", False) and comp_type in _NORM_DIVISORS:
        arr = np.clip(arr.astype(np.float32) / _NORM_DIVISORS[comp_type], -1.0, 1.0)
    return arr


def _triangulate_indices(indices: np.ndarray, mode: int) -> np.ndarray:
    idx = indices.astype(np.int64).reshape(-1)
    if mode == 4:  # TRIANGLES
        usable = (idx.size // 3) * 3
        return idx[:usable]
    if mode == 5:  # TRIANGLE_STRIP
        tris = []
        for i in range(idx.size - 2):
            if i % 2 == 0:
                tris.extend((idx[i], idx[i + 1], idx[i + 2]))
            else:
                tris.extend((idx[i + 1], idx[i], idx[i + 2]))
        return np.array(tris, dtype=np.int64)
    if mode == 6:  # TRIANGLE_FAN
        tris = []
        for i in range(1, idx.size - 1):
            tris.extend((idx[0], idx[i], idx[i + 1]))
        return np.array(tris, dtype=np.int64)
    raise ValueError(f"Unsupported glTF primitive mode {mode}")


def _decode_primitive_verts(gltf: dict, buffers: List[bytes], prim: dict) -> np.ndarray:
    """Decode one glTF primitive into unindexed float32 (N, 8) array: (pos3, normal3, uv2)."""
    attrs = prim.get("attributes", {})
    if "POSITION" not in attrs:
        return np.zeros((0, 8), dtype=np.float32)

    positions = _read_accessor(gltf, buffers, attrs["POSITION"]).astype(np.float32)
    n_verts = positions.shape[0]
    has_normals = "NORMAL" in attrs
    normals = (
        _read_accessor(gltf, buffers, attrs["NORMAL"]).astype(np.float32)
        if has_normals
        else None
    )
    if "TEXCOORD_0" in attrs:
        uvs = _read_accessor(gltf, buffers, attrs["TEXCOORD_0"]).astype(np.float32)
    else:
        uvs = np.zeros((n_verts, 2), dtype=np.float32)

    mode = int(prim.get("mode", 4))
    if "indices" in prim:
        raw_idx = _read_accessor(gltf, buffers, prim["indices"])
    else:
        raw_idx = np.arange(n_verts, dtype=np.int64)
    tri_idx = _triangulate_indices(raw_idx, mode)
    if tri_idx.size == 0:
        return np.zeros((0, 8), dtype=np.float32)

    p = positions[tri_idx]
    uv = uvs[tri_idx]
    # glTF UV origin is top-left while OpenGL textures loaded with flip_y=True expect bottom-left
    uv = np.column_stack((uv[:, 0], 1.0 - uv[:, 1])).astype(np.float32)

    if normals is not None:
        n = normals[tri_idx]
    else:
        # Compute flat face normals per triangle
        tris = p.reshape((-1, 3, 3))
        fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        lengths = np.linalg.norm(fn, axis=1, keepdims=True)
        fn = np.where(lengths > 1e-6, fn / np.maximum(lengths, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))
        n = np.repeat(fn, 3, axis=0).astype(np.float32)

    return np.hstack((p, n, uv)).astype(np.float32)


def _node_local_matrix(node_def: dict) -> np.ndarray:
    if "matrix" in node_def:
        # glTF stores 4x4 matrices in column-major order
        return np.array(node_def["matrix"], dtype=np.float32).reshape((4, 4)).T.copy()
    t = node_def.get("translation", (0.0, 0.0, 0.0))
    r = node_def.get("rotation", (0.0, 0.0, 0.0, 1.0))
    s = node_def.get("scale", (1.0, 1.0, 1.0))
    tm = mat4_translate(float(t[0]), float(t[1]), float(t[2]))
    rm = mat4_from_quat(float(r[0]), float(r[1]), float(r[2]), float(r[3]))
    sm = mat4_scale(float(s[0]), float(s[1]), float(s[2]))
    return (tm @ rm @ sm).astype(np.float32)


def _load_gltf_image_texture(
    ctx: moderngl.Context,
    gltf: dict,
    buffers: List[bytes],
    base_dir: Path,
    img_idx: int,
) -> Optional[moderngl.Texture]:
    images = gltf.get("images", [])
    if img_idx < 0 or img_idx >= len(images):
        return None
    img = images[img_idx]
    surf = None
    if "bufferView" in img:
        bv = gltf["bufferViews"][img["bufferView"]]
        buf = buffers[bv["buffer"]]
        start = int(bv.get("byteOffset", 0))
        length = int(bv["byteLength"])
        raw_img = buf[start : start + length]
        mime = img.get("mimeType", "image/png")
        ext = "jpg" if "jpeg" in mime or "jpg" in mime else "png"
        surf = pygame.image.load(io.BytesIO(raw_img), f"embedded.{ext}")
    elif "uri" in img:
        uri = img["uri"]
        if uri.startswith("data:"):
            header, b64 = uri.split(",", 1)
            raw_img = base64.b64decode(b64)
            ext = "jpg" if "jpeg" in header or "jpg" in header else "png"
            surf = pygame.image.load(io.BytesIO(raw_img), f"data.{ext}")
        else:
            surf = pygame.image.load(str(base_dir / uri))

    if surf is None:
        return None
    if pygame.display.get_surface() is not None:
        surf = surf.convert_alpha()
    raw = pygame.image.tostring(surf, "RGBA", True)
    tex = ctx.texture(surf.get_size(), 4, raw)
    tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
    tex.build_mipmaps()
    return tex


def load_gltf_arrays(path: Union[str, Path]) -> np.ndarray:
    """Load all meshes in a .glb/.gltf file into one flattened world-space float32 (N, 8) array."""
    p = Path(path).resolve()
    gltf, bin_chunk = _parse_gltf_container(p)
    buffers = _resolve_buffers(gltf, p.parent, bin_chunk)

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    scenes = gltf.get("scenes", [])
    scene_idx = int(gltf.get("scene", 0))
    root_indices = (
        scenes[scene_idx].get("nodes", [])
        if scenes and scene_idx < len(scenes)
        else list(range(len(nodes)))
    )

    chunks: List[np.ndarray] = []

    def visit(n_idx: int, parent_m: np.ndarray) -> None:
        ndef = nodes[n_idx]
        world_m = (parent_m @ _node_local_matrix(ndef)).astype(np.float32)
        if "mesh" in ndef:
            mdef = meshes[ndef["mesh"]]
            rot_inv_t = np.linalg.inv(world_m[:3, :3]).T.astype(np.float32)
            for prim in mdef.get("primitives", []):
                verts = _decode_primitive_verts(gltf, buffers, prim)
                if verts.shape[0] == 0:
                    continue
                pos = verts[:, :3] @ world_m[:3, :3].T + world_m[:3, 3]
                nrm = verts[:, 3:6] @ rot_inv_t.T
                nl = np.linalg.norm(nrm, axis=1, keepdims=True)
                nrm = nrm / np.maximum(nl, 1e-6)
                chunks.append(np.hstack((pos, nrm, verts[:, 6:8])).astype(np.float32))
        for c_idx in ndef.get("children", []):
            visit(c_idx, world_m)

    if nodes:
        ident = np.eye(4, dtype=np.float32)
        for r_idx in root_indices:
            visit(r_idx, ident)
    else:
        for mdef in meshes:
            for prim in mdef.get("primitives", []):
                verts = _decode_primitive_verts(gltf, buffers, prim)
                if verts.shape[0] > 0:
                    chunks.append(verts)

    if not chunks:
        return np.zeros((0, 8), dtype=np.float32)
    return np.vstack(chunks).astype(np.float32)


def load_gltf(
    ctx: moderngl.Context,
    path: Union[str, Path],
    name: Optional[str] = None,
    casts_shadow: bool = True,
    auto_collider: bool = False,
) -> Group:
    """Load a .glb / .gltf 2.0 file as a hierarchical Group of MeshNodes with materials & textures."""
    p = Path(path).resolve()
    gltf, bin_chunk = _parse_gltf_container(p)
    buffers = _resolve_buffers(gltf, p.parent, bin_chunk)

    root = Group(name or p.stem)
    texture_cache: Dict[int, Optional[moderngl.Texture]] = {}
    owned_textures: List[moderngl.Texture] = []

    def get_texture(tex_idx: int) -> Optional[moderngl.Texture]:
        if tex_idx in texture_cache:
            return texture_cache[tex_idx]
        textures = gltf.get("textures", [])
        if tex_idx < 0 or tex_idx >= len(textures):
            return None
        src = textures[tex_idx].get("source")
        if src is None:
            return None
        tex = _load_gltf_image_texture(ctx, gltf, buffers, p.parent, int(src))
        texture_cache[tex_idx] = tex
        if tex is not None:
            owned_textures.append(tex)
        return tex

    def make_material(mat_idx: Optional[int]) -> LitMaterial:
        color = (0.78, 0.80, 0.85)
        alpha = 1.0
        specular = 0.35
        shininess = 36.0
        emissive = (0.0, 0.0, 0.0)
        cull_face = "back"
        texture = None

        materials = gltf.get("materials", [])
        if mat_idx is not None and 0 <= mat_idx < len(materials):
            mdef = materials[mat_idx]
            pbr = mdef.get("pbrMetallicRoughness", {})
            bcf = pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
            color = (float(bcf[0]), float(bcf[1]), float(bcf[2]))
            alpha = float(bcf[3]) if len(bcf) > 3 else 1.0
            rough = float(pbr.get("roughnessFactor", 0.55))
            metal = float(pbr.get("metallicFactor", 0.0))
            specular = float(np.clip(0.15 + (1.0 - rough) * 0.65 + metal * 0.25, 0.08, 1.0))
            shininess = float(np.clip(8.0 + (1.0 - rough) * 84.0, 8.0, 96.0))
            em = mdef.get("emissiveFactor", [0.0, 0.0, 0.0])
            em_str = float(mdef.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.0))
            emissive = (float(em[0]) * em_str, float(em[1]) * em_str, float(em[2]) * em_str)
            if mdef.get("doubleSided", False):
                cull_face = "none"
            bct = pbr.get("baseColorTexture")
            if bct is not None and "index" in bct:
                texture = get_texture(int(bct["index"]))

        return LitMaterial(
            ctx,
            color=color,
            alpha=alpha,
            shininess=shininess,
            specular=specular,
            emissive=emissive,
            texture=texture,
            cull_face=cull_face,
        )

    nodes_def = gltf.get("nodes", [])
    meshes_def = gltf.get("meshes", [])
    scenes_def = gltf.get("scenes", [])
    scene_idx = int(gltf.get("scene", 0))
    root_indices = (
        scenes_def[scene_idx].get("nodes", [])
        if scenes_def and scene_idx < len(scenes_def)
        else list(range(len(nodes_def)))
    )

    def build_node(n_idx: int) -> Node3D:
        ndef = nodes_def[n_idx]
        node_name = ndef.get("name", f"Node_{n_idx}")
        grp = Group(node_name)
        if "matrix" in ndef:
            grp.transform.set_matrix(_node_local_matrix(ndef))
        else:
            t = ndef.get("translation", (0.0, 0.0, 0.0))
            r = ndef.get("rotation", (0.0, 0.0, 0.0, 1.0))
            s = ndef.get("scale", (1.0, 1.0, 1.0))
            grp.transform.set_position(float(t[0]), float(t[1]), float(t[2]))
            grp.transform.rotation_matrix = mat4_from_quat(
                float(r[0]), float(r[1]), float(r[2]), float(r[3])
            )
            grp.transform.set_scale(float(s[0]), float(s[1]), float(s[2]))

        if "mesh" in ndef:
            mdef = meshes_def[ndef["mesh"]]
            mesh_name = mdef.get("name", node_name)
            prims = mdef.get("primitives", [])
            for pi, prim in enumerate(prims):
                verts = _decode_primitive_verts(gltf, buffers, prim)
                if verts.shape[0] == 0:
                    continue
                gpu_mesh = Mesh(ctx, verts, "3f 3f 2f", ("in_pos", "in_normal", "in_uv"))
                mat = make_material(prim.get("material"))
                collider = None
                if auto_collider:
                    pmin = verts[:, :3].min(axis=0)
                    pmax = verts[:, :3].max(axis=0)
                    size = np.maximum(pmax - pmin, 0.05)
                    center = (pmin + pmax) * 0.5
                    collider = BoxCollider(
                        size=(float(size[0]), float(size[1]), float(size[2])),
                        center=(float(center[0]), float(center[1]), float(center[2])),
                    )
                pname = mesh_name if len(prims) == 1 else f"{mesh_name}_prim{pi}"
                mnode = MeshNode(
                    pname, gpu_mesh, mat, casts_shadow=casts_shadow, collider=collider
                )
                grp.add(mnode)

        for c_idx in ndef.get("children", []):
            grp.add(build_node(c_idx))
        return grp

    for r_idx in root_indices:
        root.add(build_node(r_idx))

    # Keep track of embedded textures so root.release() frees them cleanly
    orig_release = root.release

    def _release_with_textures() -> None:
        orig_release()
        for tex in owned_textures:
            tex.release()
        owned_textures.clear()

    root.release = _release_with_textures  # type: ignore[method-assign]
    return root


def save_glb(
    path: Union[str, Path],
    parts: Sequence[Dict[str, Any]],
) -> Path:
    """Export one or more procedural parts into a valid glTF 2.0 binary (.glb) file.

    Each part dict supports:
      - name: str
      - verts: np.ndarray of shape (N, 8) float32 -> (pos3, normal3, uv2)
      - translation / rotation (quat xyzw) / scale: optional tuples
      - parent: optional int index of parent part
      - color: (r, g, b, a), roughness: float, metallic: float, emissive: (r, g, b), emissive_strength: float
      - png_bytes: optional raw PNG bytes embedded as baseColorTexture
    """
    bin_blob = bytearray()
    buffer_views: List[dict] = []
    accessors: List[dict] = []
    meshes_json: List[dict] = []
    materials_json: List[dict] = []
    images_json: List[dict] = []
    textures_json: List[dict] = []
    nodes_json: List[dict] = []

    def pad4(buf: bytearray, pad_byte: int = 0) -> None:
        rem = len(buf) % 4
        if rem:
            buf.extend(bytes([pad_byte]) * (4 - rem))

    def add_view(raw: bytes, target: Optional[int] = None) -> int:
        pad4(bin_blob)
        off = len(bin_blob)
        bin_blob.extend(raw)
        bv: Dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    for idx, part in enumerate(parts):
        verts = np.ascontiguousarray(part["verts"], dtype=np.float32)
        pos = np.ascontiguousarray(verts[:, 0:3], dtype=np.float32)
        nrm = np.ascontiguousarray(verts[:, 3:6], dtype=np.float32)
        uv_gl = verts[:, 6:8]
        # Flip V back to glTF top-left convention when exporting
        uv = np.ascontiguousarray(np.column_stack((uv_gl[:, 0], 1.0 - uv_gl[:, 1])), dtype=np.float32)

        bv_pos = add_view(pos.tobytes(), target=34962)
        bv_nrm = add_view(nrm.tobytes(), target=34962)
        bv_uv = add_view(uv.tobytes(), target=34962)

        acc_pos = len(accessors)
        accessors.append(
            {
                "bufferView": bv_pos,
                "componentType": 5126,
                "count": int(pos.shape[0]),
                "type": "VEC3",
                "min": [float(x) for x in pos.min(axis=0)],
                "max": [float(x) for x in pos.max(axis=0)],
            }
        )
        acc_nrm = len(accessors)
        accessors.append(
            {
                "bufferView": bv_nrm,
                "componentType": 5126,
                "count": int(nrm.shape[0]),
                "type": "VEC3",
            }
        )
        acc_uv = len(accessors)
        accessors.append(
            {
                "bufferView": bv_uv,
                "componentType": 5126,
                "count": int(uv.shape[0]),
                "type": "VEC2",
            }
        )

        col = part.get("color", (0.8, 0.8, 0.8, 1.0))
        if len(col) == 3:
            col = (col[0], col[1], col[2], 1.0)
        pbr: Dict[str, Any] = {
            "baseColorFactor": [float(c) for c in col],
            "metallicFactor": float(part.get("metallic", 0.15)),
            "roughnessFactor": float(part.get("roughness", 0.45)),
        }
        if part.get("png_bytes"):
            bv_img = add_view(part["png_bytes"])
            img_idx = len(images_json)
            images_json.append({"bufferView": bv_img, "mimeType": "image/png"})
            tex_idx = len(textures_json)
            textures_json.append({"source": img_idx})
            pbr["baseColorTexture"] = {"index": tex_idx}

        mat_dict: Dict[str, Any] = {
            "name": f"{part.get('name', f'Part_{idx}')}_Mat",
            "pbrMetallicRoughness": pbr,
        }
        em = part.get("emissive")
        if em is not None:
            mat_dict["emissiveFactor"] = [float(em[0]), float(em[1]), float(em[2])]
            em_str = float(part.get("emissive_strength", 1.0))
            if em_str != 1.0:
                mat_dict["extensions"] = {
                    "KHR_materials_emissive_strength": {"emissiveStrength": em_str}
                }
        mat_idx = len(materials_json)
        materials_json.append(mat_dict)

        mesh_idx = len(meshes_json)
        meshes_json.append(
            {
                "name": part.get("name", f"Part_{idx}"),
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": acc_pos,
                            "NORMAL": acc_nrm,
                            "TEXCOORD_0": acc_uv,
                        },
                        "material": mat_idx,
                        "mode": 4,
                    }
                ],
            }
        )

        node_dict: Dict[str, Any] = {"name": part.get("name", f"Part_{idx}"), "mesh": mesh_idx}
        if "translation" in part:
            node_dict["translation"] = [float(v) for v in part["translation"]]
        if "rotation" in part:
            node_dict["rotation"] = [float(v) for v in part["rotation"]]
        if "scale" in part:
            node_dict["scale"] = [float(v) for v in part["scale"]]
        nodes_json.append(node_dict)

    # Link parent -> children and compute scene roots
    root_nodes: List[int] = []
    for idx, part in enumerate(parts):
        p_idx = part.get("parent")
        if p_idx is not None:
            nodes_json[p_idx].setdefault("children", []).append(idx)
        else:
            root_nodes.append(idx)

    pad4(bin_blob)
    gltf_doc: Dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "python-3d-engine"},
        "scene": 0,
        "scenes": [{"nodes": root_nodes}],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "materials": materials_json,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_blob)}],
    }
    if images_json:
        gltf_doc["images"] = images_json
        gltf_doc["textures"] = textures_json

    json_bytes = bytearray(json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8"))
    pad4(json_bytes, pad_byte=0x20)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        f.write(bin_blob)
    return out_path
