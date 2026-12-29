"""Generic watertight 3D Marching Cubes with spatial chunking, 3-tier LOD, and radial skirts."""

import math
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

# =============================================================================
# Watertight Marching Cubes Lookup Table (256 cases, implicit disambiguation)
# =============================================================================
_CORNERS = np.array(
    [
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ],
    dtype=np.int32,
)
_EDGES = np.array(
    [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ],
    dtype=np.int32,
)
_EDGE_IDX = {}
for _idx, (_a, _b) in enumerate(_EDGES.tolist()):
    _EDGE_IDX[(_a, _b)] = _idx
    _EDGE_IDX[(_b, _a)] = _idx

_FACES = (
    (0, 3, 2, 1),  # -z
    (4, 5, 6, 7),  # +z
    (0, 1, 5, 4),  # -y
    (2, 3, 7, 6),  # +y
    (0, 4, 7, 3),  # -x
    (1, 2, 6, 5),  # +x
)


def _build_marching_cubes_table() -> Tuple[np.ndarray, np.ndarray]:
    """Build exact 256-case watertight Marching Cubes triangle table (max 5 tris/cube)."""
    tri_table = np.full((256, 15), -1, dtype=np.int32)
    tri_counts = np.zeros(256, dtype=np.int32)

    for mask in range(256):
        nxt = {}
        for face in _FACES:
            bits = [(mask >> c) & 1 for c in face]
            out_to_in = []
            in_to_out = []
            for k in range(4):
                a, b = face[k], face[(k + 1) % 4]
                if bits[k] == 0 and bits[(k + 1) % 4] == 1:
                    out_to_in.append((k, _EDGE_IDX[(a, b)]))
                elif bits[k] == 1 and bits[(k + 1) % 4] == 0:
                    in_to_out.append((k, _EDGE_IDX[(a, b)]))
            if len(out_to_in) == 1:
                nxt[out_to_in[0][1]] = in_to_out[0][1]
            elif len(out_to_in) == 2:
                for k, e_start in out_to_in:
                    kn = (k + 1) % 4
                    e_end = _EDGE_IDX[(face[kn], face[(kn + 1) % 4])]
                    nxt[e_start] = e_end

        visited = set()
        tris = []
        for start in nxt:
            if start in visited:
                continue
            loop = []
            cur = start
            while cur not in visited:
                visited.add(cur)
                loop.append(cur)
                cur = nxt[cur]
            n = len(loop)
            if n == 3:
                tris.extend([loop[0], loop[1], loop[2]])
            elif n == 4:
                tris.extend([loop[0], loop[1], loop[2], loop[0], loop[2], loop[3]])
            elif n == 5:
                tris.extend([
                    loop[0], loop[1], loop[2],
                    loop[0], loop[2], loop[3],
                    loop[0], loop[3], loop[4],
                ])
            elif n == 6:
                tris.extend([
                    loop[0], loop[1], loop[2],
                    loop[2], loop[3], loop[4],
                    loop[4], loop[5], loop[0],
                    loop[0], loop[2], loop[4],
                ])
            elif n == 7:
                tris.extend([
                    loop[0], loop[1], loop[2],
                    loop[2], loop[3], loop[4],
                    loop[4], loop[5], loop[6],
                    loop[0], loop[2], loop[4],
                    loop[0], loop[4], loop[6],
                ])
            else:
                for i in range(1, n - 1):
                    tris.extend([loop[0], loop[i], loop[i + 1]])

        if tris:
            tri_table[mask, : len(tris)] = tris
            tri_counts[mask] = len(tris) // 3

    return tri_table, tri_counts


MC_TRI_TABLE, MC_TRI_COUNTS = _build_marching_cubes_table()


def compute_sdf_gradients_and_ao(
    sdf: np.ndarray, step: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth 3D SDF gradients (gx, gy, gz) and Laplacian-based cavity AO."""
    gx, gy, gz = np.gradient(sdf, step, edge_order=1)
    ao_grid = np.ones_like(sdf, dtype=np.float32)
    nbr_avg = (
        sdf[:-2, 1:-1, 1:-1]
        + sdf[2:, 1:-1, 1:-1]
        + sdf[1:-1, :-2, 1:-1]
        + sdf[1:-1, 2:, 1:-1]
        + sdf[1:-1, 1:-1, :-2]
        + sdf[1:-1, 1:-1, 2:]
    ) / 6.0
    lap = (nbr_avg - sdf[1:-1, 1:-1, 1:-1]) / max(step, 1e-5)
    ao_grid[1:-1, 1:-1, 1:-1] = np.clip(0.86 + lap * 0.55, 0.42, 1.15)
    return gx, gy, gz, ao_grid


def _extract_single_lod(
    sdf_s: np.ndarray,
    gx_s: np.ndarray,
    gy_s: np.ndarray,
    gz_s: np.ndarray,
    ao_s: np.ndarray,
    lin_s: np.ndarray,
    chunk_divs: int,
    extra_attribs_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]],
    skirt_scale: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract vectorized Marching Cubes triangles for one LOD level, partitioned by chunk."""
    c0 = sdf_s[:-1, :-1, :-1]
    c1 = sdf_s[1:, :-1, :-1]
    c2 = sdf_s[1:, 1:, :-1]
    c3 = sdf_s[:-1, 1:, :-1]
    c4 = sdf_s[:-1, :-1, 1:]
    c5 = sdf_s[1:, :-1, 1:]
    c6 = sdf_s[1:, 1:, 1:]
    c7 = sdf_s[:-1, 1:, 1:]

    masks = (
        ((c0 < 0.0).astype(np.int32) << 0)
        | ((c1 < 0.0).astype(np.int32) << 1)
        | ((c2 < 0.0).astype(np.int32) << 2)
        | ((c3 < 0.0).astype(np.int32) << 3)
        | ((c4 < 0.0).astype(np.int32) << 4)
        | ((c5 < 0.0).astype(np.int32) << 5)
        | ((c6 < 0.0).astype(np.int32) << 6)
        | ((c7 < 0.0).astype(np.int32) << 7)
    )

    active = (masks > 0) & (masks < 255)
    ai, aj, ak = np.nonzero(active)
    amasks = masks[ai, aj, ak]

    if amasks.size == 0:
        return (
            np.zeros((0, 7), dtype=np.float32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            0.0,
        )

    cube_edges_2d = MC_TRI_TABLE[amasks]
    valid_slot = cube_edges_2d >= 0
    cube_repeat_idx = np.nonzero(valid_slot)[0]
    edge_ids = cube_edges_2d[valid_slot]

    ci = ai[cube_repeat_idx]
    cj = aj[cube_repeat_idx]
    ck = ak[cube_repeat_idx]

    e_c0 = _EDGES[edge_ids, 0]
    e_c1 = _EDGES[edge_ids, 1]

    i0 = ci + _CORNERS[e_c0, 0]
    j0 = cj + _CORNERS[e_c0, 1]
    k0 = ck + _CORNERS[e_c0, 2]

    i1 = ci + _CORNERS[e_c1, 0]
    j1 = cj + _CORNERS[e_c1, 1]
    k1 = ck + _CORNERS[e_c1, 2]

    v0 = sdf_s[i0, j0, k0]
    v1 = sdf_s[i1, j1, k1]
    denom = v1 - v0
    t = np.where(np.abs(denom) > 1e-6, -v0 / denom, 0.5)
    t = np.clip(t, 0.0, 1.0).astype(np.float32)

    px = lin_s[i0] + t * (lin_s[i1] - lin_s[i0])
    py = lin_s[j0] + t * (lin_s[j1] - lin_s[j0])
    pz = lin_s[k0] + t * (lin_s[k1] - lin_s[k0])
    pos = np.column_stack((px, py, pz)).astype(np.float32)

    nx_g = gx_s[i0, j0, k0] + t * (gx_s[i1, j1, k1] - gx_s[i0, j0, k0])
    ny_g = gy_s[i0, j0, k0] + t * (gy_s[i1, j1, k1] - gy_s[i0, j0, k0])
    nz_g = gz_s[i0, j0, k0] + t * (gz_s[i1, j1, k1] - gz_s[i0, j0, k0])
    grad_n = np.column_stack((nx_g, ny_g, nz_g)).astype(np.float32)
    grad_n /= np.maximum(np.linalg.norm(grad_n, axis=1, keepdims=True), 1e-6)

    p_tris = pos.reshape(-1, 3, 3)
    face_n_tri = np.cross(p_tris[:, 1] - p_tris[:, 0], p_tris[:, 2] - p_tris[:, 0])
    face_n_tri /= np.maximum(np.linalg.norm(face_n_tri, axis=1, keepdims=True), 1e-6)
    face_n = np.repeat(face_n_tri, 3, axis=0)

    normals = 0.78 * grad_n + 0.22 * face_n
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-6)

    ao = (ao_s[i0, j0, k0] + t * (ao_s[i1, j1, k1] - ao_s[i0, j0, k0])).astype(np.float32)

    if extra_attribs_fn is not None:
        extra = extra_attribs_fn(pos, normals, ao)
        vertex_data = np.column_stack((pos, normals, extra)).astype(np.float32)
    else:
        vertex_data = np.column_stack((pos, normals, ao)).astype(np.float32)

    stride_floats = vertex_data.shape[1]
    n_cells = sdf_s.shape[0] - 1
    cell_span = n_cells / float(chunk_divs)
    ch_i = np.minimum((ci[::3] / cell_span).astype(np.int32), chunk_divs - 1)
    ch_j = np.minimum((cj[::3] / cell_span).astype(np.int32), chunk_divs - 1)
    ch_k = np.minimum((ck[::3] / cell_span).astype(np.int32), chunk_divs - 1)
    tri_chunk_ids = ch_i * (chunk_divs * chunk_divs) + ch_j * chunk_divs + ch_k

    order = np.argsort(tri_chunk_ids, kind="stable")
    sorted_ids = tri_chunk_ids[order]
    sorted_verts = np.ascontiguousarray(
        vertex_data.reshape(-1, 3, stride_floats)[order].reshape(-1, stride_floats),
        dtype=np.float32,
    )

    unique_ids, start_indices, chunk_tri_counts = np.unique(
        sorted_ids, return_index=True, return_counts=True
    )
    min_r = float(np.min(np.linalg.norm(pos, axis=1)))

    if skirt_scale >= 1.0:
        return sorted_verts, unique_ids, start_indices, chunk_tri_counts, min_r

    # Add inward radial skirts along chunk-boundary edges to prevent mixed-LOD T-junction cracks
    q_pos = np.round(sorted_verts[:, :3] * 10000.0).astype(np.int64)
    v_hash = (q_pos[:, 0] * 73856093) ^ (q_pos[:, 1] * 19349663) ^ (q_pos[:, 2] * 83492791)
    v_hash_tris = v_hash.reshape(-1, 3)

    final_chunks_verts = []
    new_starts = np.empty_like(start_indices)
    new_counts = np.empty_like(chunk_tri_counts)
    tri_cursor = 0

    for idx, (st_t, cnt_t) in enumerate(zip(start_indices.tolist(), chunk_tri_counts.tolist())):
        c_verts = sorted_verts[st_t * 3 : (st_t + cnt_t) * 3]
        c_h = v_hash_tris[st_t : st_t + cnt_t]

        directed = {}
        for t_i in range(cnt_t):
            h0, h1, h2 = int(c_h[t_i, 0]), int(c_h[t_i, 1]), int(c_h[t_i, 2])
            base = t_i * 3
            directed[(h0, h1)] = (base, base + 1)
            directed[(h1, h2)] = (base + 1, base + 2)
            directed[(h2, h0)] = (base + 2, base)

        skirt_tris = []
        for (a, b), (ia, ib) in directed.items():
            if (b, a) not in directed:
                va = c_verts[ia]
                vb = c_verts[ib]
                sa = va.copy()
                sb = vb.copy()
                sa[:3] *= skirt_scale
                sb[:3] *= skirt_scale
                skirt_tris.extend((vb, va, sa, vb, sa, sb))

        if skirt_tris:
            combined = np.vstack((c_verts, np.asarray(skirt_tris, dtype=np.float32)))
        else:
            combined = c_verts

        final_chunks_verts.append(combined)
        n_t = combined.shape[0] // 3
        new_starts[idx] = tri_cursor
        new_counts[idx] = n_t
        tri_cursor += n_t

    out_verts = np.ascontiguousarray(np.vstack(final_chunks_verts), dtype=np.float32)
    return out_verts, unique_ids, new_starts, new_counts, min_r


def extract_marching_cubes_lod(
    sdf: np.ndarray,
    lin: np.ndarray,
    chunk_divs: int = 6,
    lod_strides: Sequence[int] = (1, 2, 4),
    extra_attribs_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = None,
    skirt_scale: float = 0.968,
) -> Tuple[np.ndarray, dict, int, float]:
    """Build a multi-tier LOD Marching Cubes mesh packed into one contiguous vertex array.

    Args:
        sdf: 3D float32 signed distance field (negative inside, positive outside).
             (sdf.shape[0] - 1) should be divisible by chunk_divs * max(lod_strides).
        lin: 1D float32 grid coordinates matching each axis of sdf.
        chunk_divs: Spatial subdivision count per axis (e.g. 6 -> 6x6x6 chunks).
        lod_strides: Stride per LOD level (e.g. (1, 2, 4) for 3-tier LOD).
        extra_attribs_fn: Optional callback (pos, normals, ao) -> extra float32 columns
                          appended after (pos3, normal3). If omitted, appends ao (1 float).
        skirt_scale: Radial scale (< 1.0) for inward chunk boundary skirts preventing LOD cracks.
                     Set >= 1.0 to disable skirts.

    Returns:
        all_verts: Contiguous float32 vertex array containing all LOD levels.
        chunk_data: Dict with per-chunk LOD VBO ranges, bounding spheres, and normal cones.
        lod0_tris: Total triangle count at LOD 0.
        min_radius: Minimum distance of LOD 0 vertices from origin (for horizon culling).
    """
    step = float(lin[1] - lin[0])
    gx, gy, gz, ao_grid = compute_sdf_gradients_and_ao(sdf, step)

    n_lods = len(lod_strides)
    lod_verts_list = []
    lod_maps = []
    lod0_ids = None
    lod0_starts = None
    lod0_counts = None
    min_radius = 0.0
    vbo_offset = 0

    for lod_idx, stride in enumerate(lod_strides):
        sv, uids, starts, counts, mr = _extract_single_lod(
            sdf[::stride, ::stride, ::stride],
            gx[::stride, ::stride, ::stride],
            gy[::stride, ::stride, ::stride],
            gz[::stride, ::stride, ::stride],
            ao_grid[::stride, ::stride, ::stride],
            lin[::stride],
            chunk_divs,
            extra_attribs_fn,
            skirt_scale,
        )
        lod_verts_list.append(sv)
        cmap = {}
        for cid, st, cnt in zip(uids.tolist(), starts.tolist(), counts.tolist()):
            cmap[cid] = (vbo_offset + st * 3, cnt * 3)
        lod_maps.append(cmap)
        if lod_idx == 0:
            lod0_ids = uids
            lod0_starts = starts
            lod0_counts = counts
            min_radius = mr
        vbo_offset += sv.shape[0]

    if lod0_ids is None or lod0_ids.size == 0:
        empty_chunks = {
            "count": 0,
            "lod_first_verts": np.zeros((0, n_lods), dtype=np.int32),
            "lod_vert_counts": np.zeros((0, n_lods), dtype=np.int32),
            "centers": np.zeros((0, 3), dtype=np.float32),
            "radii": np.zeros(0, dtype=np.float32),
            "cone_axes": np.zeros((0, 3), dtype=np.float32),
            "cone_half_angles": np.zeros(0, dtype=np.float32),
            "lod0_tris": 0,
        }
        cols = lod_verts_list[0].shape[1] if lod_verts_list else 7
        return np.zeros((0, cols), dtype=np.float32), empty_chunks, 0, 0.0

    all_verts = np.ascontiguousarray(np.vstack(lod_verts_list), dtype=np.float32)
    lod0_verts = lod_verts_list[0]
    n_chunks = lod0_ids.size

    lod_first_verts = np.zeros((n_chunks, n_lods), dtype=np.int32)
    lod_vert_counts = np.zeros((n_chunks, n_lods), dtype=np.int32)
    centers = np.empty((n_chunks, 3), dtype=np.float32)
    radii = np.empty(n_chunks, dtype=np.float32)
    cone_axes = np.empty((n_chunks, 3), dtype=np.float32)
    cone_half_angles = np.empty(n_chunks, dtype=np.float32)

    for idx, (cid, start_t, cnt_t) in enumerate(
        zip(lod0_ids.tolist(), lod0_starts.tolist(), lod0_counts.tolist())
    ):
        first_v0 = start_t * 3
        count_v0 = cnt_t * 3
        c_pos = lod0_verts[first_v0 : first_v0 + count_v0, :3]
        center = (0.5 * (c_pos.min(axis=0) + c_pos.max(axis=0))).astype(np.float32)
        radius = float(np.max(np.linalg.norm(c_pos - center, axis=1))) + 1e-4

        c_tris = c_pos.reshape(-1, 3, 3)
        c_fn = np.cross(c_tris[:, 1] - c_tris[:, 0], c_tris[:, 2] - c_tris[:, 0])
        c_fn /= np.maximum(np.linalg.norm(c_fn, axis=1, keepdims=True), 1e-6)
        cone_axis = c_fn.mean(axis=0).astype(np.float32)
        axis_len = float(np.linalg.norm(cone_axis))
        if axis_len > 1e-4:
            cone_axis /= axis_len
            min_dot = float(np.min(c_fn @ cone_axis))
            cone_half_angle = math.acos(max(-1.0, min(1.0, min_dot)))
        else:
            cone_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            cone_half_angle = math.pi

        for li in range(n_lods):
            fv, cv = lod_maps[li].get(cid, (0, 0))
            lod_first_verts[idx, li] = fv
            lod_vert_counts[idx, li] = cv

        centers[idx] = center
        radii[idx] = radius
        cone_axes[idx] = cone_axis
        cone_half_angles[idx] = cone_half_angle

    lod0_tris = int(lod_vert_counts[:, 0].sum()) // 3
    chunk_data = {
        "count": n_chunks,
        "lod_first_verts": lod_first_verts,
        "lod_vert_counts": lod_vert_counts,
        "centers": centers,
        "radii": radii,
        "cone_axes": cone_axes,
        "cone_half_angles": cone_half_angles,
        "lod0_tris": lod0_tris,
    }
    return all_verts, chunk_data, lod0_tris, min_radius
