"""3D Transform component (position, rotation matrix / Euler angles, scale -> 4x4 matrix)."""

from typing import Tuple, Union

import numpy as np

from ..math3d import (
    mat4_from_euler,
    mat4_identity,
    mat4_rotate_axis,
    mat4_rotate_x,
    mat4_rotate_y,
    mat4_rotate_z,
    mat4_scale,
    mat4_translate,
    orthonormalize_mat4,
)


class Transform:
    """Local 3D transform supporting both TRS (position/rotation/scale) and raw 4x4 matrices."""

    def __init__(
        self,
        position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: Union[float, Tuple[float, float, float]] = 1.0,
    ):
        self.position = np.array(position, dtype=np.float32)
        self.rotation_matrix = mat4_from_euler(*rotation)
        if isinstance(scale, (int, float)):
            self.scale = np.array([scale, scale, scale], dtype=np.float32)
        else:
            self.scale = np.array(scale, dtype=np.float32)
        self._override_matrix = None

    def set_position(self, x: float, y: float, z: float) -> "Transform":
        self._override_matrix = None
        self.position[:] = (x, y, z)
        return self

    def set_euler(self, rx: float, ry: float, rz: float) -> "Transform":
        self._override_matrix = None
        self.rotation_matrix = mat4_from_euler(rx, ry, rz)
        return self

    def set_rotation(self, rx: float, ry: float, rz: float) -> "Transform":
        """Alias for set_euler(rx, ry, rz)."""
        return self.set_euler(rx, ry, rz)

    def set_rotation_y(self, angle: float) -> "Transform":
        self._override_matrix = None
        self.rotation_matrix = mat4_rotate_y(angle)
        return self

    def rotate_world_axis(self, axis: np.ndarray, angle: float) -> "Transform":
        self._override_matrix = None
        r = mat4_rotate_axis(axis, angle)
        self.rotation_matrix = orthonormalize_mat4(r @ self.rotation_matrix)
        return self

    def rotate_local_x(self, angle: float) -> "Transform":
        self._override_matrix = None
        self.rotation_matrix = orthonormalize_mat4(self.rotation_matrix @ mat4_rotate_x(angle))
        return self

    def rotate_local_y(self, angle: float) -> "Transform":
        self._override_matrix = None
        self.rotation_matrix = orthonormalize_mat4(self.rotation_matrix @ mat4_rotate_y(angle))
        return self

    def rotate_local_z(self, angle: float) -> "Transform":
        self._override_matrix = None
        self.rotation_matrix = orthonormalize_mat4(self.rotation_matrix @ mat4_rotate_z(angle))
        return self

    def set_scale(self, sx: float, sy: float = None, sz: float = None) -> "Transform":
        self._override_matrix = None
        if sy is None or sz is None:
            self.scale[:] = (sx, sx, sx)
        else:
            self.scale[:] = (sx, sy, sz)
        return self

    def set_matrix(self, m: np.ndarray) -> "Transform":
        """Directly assign an explicit 4x4 local transform matrix (e.g. orbit orientation)."""
        self._override_matrix = np.asarray(m, dtype=np.float32).copy()
        return self

    def local_matrix(self) -> np.ndarray:
        if self._override_matrix is not None:
            return self._override_matrix
        t = mat4_translate(float(self.position[0]), float(self.position[1]), float(self.position[2]))
        s = mat4_scale(float(self.scale[0]), float(self.scale[1]), float(self.scale[2]))
        return (t @ self.rotation_matrix @ s).astype(np.float32)

    def reset(self) -> None:
        self._override_matrix = None
        self.position[:] = (0.0, 0.0, 0.0)
        self.rotation_matrix = mat4_identity()
        self.scale[:] = (1.0, 1.0, 1.0)
