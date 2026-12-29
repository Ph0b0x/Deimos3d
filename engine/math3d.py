"""Right-handed 3D linear algebra helpers for OpenGL (column-major byte export)."""

import math
from typing import Tuple

import numpy as np


def mat4_identity() -> np.ndarray:
    return np.eye(4, dtype=np.float32)


def mat4_translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    return m


def mat4_scale(sx: float, sy: float, sz: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[1, 1], m[2, 2] = sx, sy, sz
    return m


def mat4_perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-5)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def mat4_ortho(
    left: float, right: float, bottom: float, top: float, near: float, far: float
) -> np.ndarray:
    """Right-handed OpenGL orthographic projection matrix."""
    m = np.zeros((4, 4), dtype=np.float32)
    rl = max(right - left, 1e-6)
    tb = max(top - bottom, 1e-6)
    fn = max(far - near, 1e-6)
    m[0, 0] = 2.0 / rl
    m[1, 1] = 2.0 / tb
    m[2, 2] = -2.0 / fn
    m[0, 3] = -(right + left) / rl
    m[1, 3] = -(top + bottom) / tb
    m[2, 3] = -(far + near) / fn
    m[3, 3] = 1.0
    return m


def mat4_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(float(np.linalg.norm(f)), 1e-6)
    s = np.cross(f, up)
    s = s / max(float(np.linalg.norm(s)), 1e-6)
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def mat4_rotate_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    m = np.eye(4, dtype=np.float32)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def mat4_rotate_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def mat4_rotate_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    m = np.eye(4, dtype=np.float32)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def mat4_from_euler(rx: float, ry: float, rz: float) -> np.ndarray:
    return (mat4_rotate_y(ry) @ mat4_rotate_x(rx) @ mat4_rotate_z(rz)).astype(np.float32)


def mat4_from_quat(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to a 4x4 right-handed rotation matrix."""
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-8:
        return np.eye(4, dtype=np.float32)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = 1.0 - 2.0 * (yy + zz)
    m[0, 1] = 2.0 * (xy - wz)
    m[0, 2] = 2.0 * (xz + wy)
    m[1, 0] = 2.0 * (xy + wz)
    m[1, 1] = 1.0 - 2.0 * (xx + zz)
    m[1, 2] = 2.0 * (yz - wx)
    m[2, 0] = 2.0 * (xz - wy)
    m[2, 1] = 2.0 * (yz + wx)
    m[2, 2] = 1.0 - 2.0 * (xx + yy)
    return m


def mat4_rotate_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    """Right-handed rotation matrix around an arbitrary unit 3D axis."""
    ax = np.asarray(axis, dtype=np.float32)
    n = float(np.linalg.norm(ax))
    if n < 1e-6 or abs(angle) < 1e-8:
        return np.eye(4, dtype=np.float32)
    x, y, z = ax / n
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    m = np.eye(4, dtype=np.float32)
    m[0, 0] = t * x * x + c
    m[0, 1] = t * x * y - s * z
    m[0, 2] = t * x * z + s * y
    m[1, 0] = t * x * y + s * z
    m[1, 1] = t * y * y + c
    m[1, 2] = t * y * z - s * x
    m[2, 0] = t * x * z - s * y
    m[2, 1] = t * y * z + s * x
    m[2, 2] = t * z * z + c
    return m


def orthonormalize_mat4(m: np.ndarray) -> np.ndarray:
    """Re-orthonormalize upper-left 3x3 rotation block to prevent floating-point drift."""
    x = m[:3, 0]
    x = x / max(float(np.linalg.norm(x)), 1e-6)
    y = m[:3, 1] - np.dot(m[:3, 1], x) * x
    y = y / max(float(np.linalg.norm(y)), 1e-6)
    z = np.cross(x, y)
    out = m.copy().astype(np.float32)
    out[:3, 0] = x
    out[:3, 1] = y
    out[:3, 2] = z
    return out


def to_gl_bytes(m: np.ndarray) -> bytes:
    """Convert row-major NumPy mat4 to column-major bytes for GLSL uniform upload."""
    return np.ascontiguousarray(m.T, dtype=np.float32).tobytes()


def extract_frustum_planes(view_proj: np.ndarray) -> np.ndarray:
    """Extract 6 inward-facing normalized frustum planes (a, b, c, d) from proj @ view."""
    r0, r1, r2, r3 = view_proj[0], view_proj[1], view_proj[2], view_proj[3]
    planes = np.array(
        [
            r3 + r0,  # Left
            r3 - r0,  # Right
            r3 + r1,  # Bottom
            r3 - r1,  # Top
            r3 + r2,  # Near
            r3 - r2,  # Far
        ],
        dtype=np.float32,
    )
    norms = np.linalg.norm(planes[:, :3], axis=1, keepdims=True)
    planes /= np.maximum(norms, 1e-6)
    return planes


def normalize3(v: Tuple[float, float, float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    return arr / max(float(np.linalg.norm(arr)), 1e-6)
