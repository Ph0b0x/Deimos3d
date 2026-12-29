"""Damped 3D cameras: CameraBase, OrbitCamera, FreeCamera (WASD), and FollowGimbalCamera."""

import math
from typing import Optional, Tuple

import numpy as np

from .math3d import mat4_look_at, mat4_rotate_axis
from .raycast import Ray, screen_to_ray


class CameraBase:
    """Base camera interface used by Scene and SceneRenderer."""

    def update(self, dt: float) -> None:
        pass

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (eye, target, up, forward, right)."""
        raise NotImplementedError

    def view_matrix(self) -> np.ndarray:
        eye, target, up, _, _ = self.basis()
        return mat4_look_at(eye, target, up)

    def screen_to_ray(
        self, screen_x: float, screen_y: float, win_w: int, win_h: int, proj: np.ndarray
    ) -> Ray:
        """Unproject 2D screen coordinates through this camera into a world-space 3D Ray."""
        return screen_to_ray(screen_x, screen_y, win_w, win_h, self.view_matrix(), proj)


class OrbitCamera(CameraBase):
    """Spherical orbit camera with frame-rate-independent exponential damping."""

    def __init__(
        self,
        yaw: float = 0.65,
        pitch: float = 0.28,
        distance: float = 3.65,
        min_dist: float = 1.75,
        max_dist: float = 15.0,
        damping: float = 22.0,
        target: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ):
        self.yaw = yaw
        self.pitch = pitch
        self.distance = distance
        self.yaw_target = yaw
        self.pitch_target = pitch
        self.distance_target = distance
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.damping = damping
        self.target = np.array(target, dtype=np.float32)

    def orbit_delta(self, dx: float, dy: float, sensitivity: float = 0.0065) -> None:
        self.yaw_target -= dx * sensitivity
        self.pitch_target = max(-1.35, min(1.35, self.pitch_target + dy * sensitivity))

    def zoom_delta(self, steps: float, speed: float = 0.22) -> None:
        self.distance_target = max(
            self.min_dist, min(self.max_dist, self.distance_target - steps * speed)
        )

    def update(self, dt: float) -> None:
        alpha = 1.0 - math.exp(-dt * self.damping)
        self.yaw += (self.yaw_target - self.yaw) * alpha
        self.pitch += (self.pitch_target - self.pitch) * alpha
        self.distance += (self.distance_target - self.distance) * alpha

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cx = self.distance * math.cos(self.pitch) * math.sin(self.yaw)
        cy = self.distance * math.sin(self.pitch)
        cz = self.distance * math.cos(self.pitch) * math.cos(self.yaw)
        eye = self.target + np.array([cx, cy, cz], dtype=np.float32)
        fwd = self.target - eye
        fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= max(float(np.linalg.norm(right)), 1e-6)
        up = np.cross(right, fwd)
        up /= max(float(np.linalg.norm(up)), 1e-6)
        return eye, self.target, up, fwd, right


class FreeCamera(CameraBase):
    """First-person free-flying camera (WASD + mouse look) with smooth damping."""

    def __init__(
        self,
        position: Tuple[float, float, float] = (0.0, 2.0, 5.0),
        yaw: float = 0.0,
        pitch: float = -0.25,
        move_speed: float = 4.0,
        damping: float = 20.0,
    ):
        self.pos = np.array(position, dtype=np.float32)
        self.pos_target = self.pos.copy()
        self.yaw = yaw
        self.pitch = pitch
        self.yaw_target = yaw
        self.pitch_target = pitch
        self.move_speed = move_speed
        self.damping = damping

    def look_delta(self, dx: float, dy: float, sensitivity: float = 0.005) -> None:
        self.yaw_target -= dx * sensitivity
        self.pitch_target = max(-1.45, min(1.45, self.pitch_target - dy * sensitivity))

    def move_local(self, forward: float, right: float, up: float, dt: float) -> None:
        _, _, u, f, r = self.basis()
        delta = (f * forward + r * right + u * up) * (self.move_speed * dt)
        self.pos_target += delta

    def update(self, dt: float) -> None:
        alpha = 1.0 - math.exp(-dt * self.damping)
        self.pos += (self.pos_target - self.pos) * alpha
        self.yaw += (self.yaw_target - self.yaw) * alpha
        self.pitch += (self.pitch_target - self.pitch) * alpha

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cp = math.cos(self.pitch)
        fwd = np.array(
            [-math.sin(self.yaw) * cp, math.sin(self.pitch), -math.cos(self.yaw) * cp],
            dtype=np.float32,
        )
        fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= max(float(np.linalg.norm(right)), 1e-6)
        up = np.cross(right, fwd)
        up /= max(float(np.linalg.norm(up)), 1e-6)
        return self.pos, self.pos + fwd, up, fwd, right


class FollowGimbalCamera(CameraBase):
    """Camera attached to a Node3D (or explicit host transform) with smooth gimbal pan & zoom."""

    def __init__(
        self,
        host_node=None,
        back_offset: float = 0.34,
        up_offset: float = 0.14,
        min_back: float = 0.16,
        max_back: float = 0.85,
        damping: float = 22.0,
    ):
        self.host_node = host_node
        self.back = back_offset
        self.back_target = back_offset
        self.base_back = back_offset
        self.up_offset = up_offset
        self.min_back = min_back
        self.max_back = max_back
        self.damping = damping

        self.look_yaw = 0.0
        self.look_pitch = 0.0
        self.look_yaw_target = 0.0
        self.look_pitch_target = 0.0

    def attach(self, node) -> None:
        self.host_node = node

    def reset_gimbal(self) -> None:
        self.look_yaw = 0.0
        self.look_pitch = 0.0
        self.look_yaw_target = 0.0
        self.look_pitch_target = 0.0

    def pan_delta(self, dx: float, dy: float, sensitivity: float = 0.005) -> None:
        self.look_yaw_target = max(-1.1, min(1.1, self.look_yaw_target - dx * sensitivity))
        self.look_pitch_target = max(-0.75, min(0.75, self.look_pitch_target - dy * sensitivity))

    def zoom_delta(self, steps: float, speed: float = 0.04) -> None:
        self.back_target = max(self.min_back, min(self.max_back, self.back_target - steps * speed))

    def update(self, dt: float) -> None:
        alpha = 1.0 - math.exp(-dt * self.damping)
        self.look_yaw += (self.look_yaw_target - self.look_yaw) * alpha
        self.look_pitch += (self.look_pitch_target - self.look_pitch) * alpha
        self.back += (self.back_target - self.back) * alpha

    def basis(
        self,
        host_pos: Optional[np.ndarray] = None,
        host_model: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if host_model is None and self.host_node is not None:
            host_model = self.host_node.world_matrix
            host_pos = host_model[:3, 3]
        if host_model is None or host_pos is None:
            eye = np.array([0.0, 0.0, 3.0], dtype=np.float32)
            fwd = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            return eye, eye + fwd, up, fwd, right

        h_right = host_model[:3, 0]
        h_up = host_model[:3, 1]
        h_fwd = host_model[:3, 2]
        eye = host_pos - h_fwd * self.back + h_up * (self.up_offset * (self.back / self.base_back))
        look_dir = h_fwd.copy()
        if abs(self.look_yaw) > 1e-5:
            look_dir = (mat4_rotate_axis(h_up, self.look_yaw)[:3, :3] @ look_dir).astype(np.float32)
        if abs(self.look_pitch) > 1e-5:
            look_dir = (mat4_rotate_axis(h_right, self.look_pitch)[:3, :3] @ look_dir).astype(np.float32)
        look_dir /= max(float(np.linalg.norm(look_dir)), 1e-6)
        target = eye + look_dir
        right = np.cross(look_dir, h_up)
        right /= max(float(np.linalg.norm(right)), 1e-6)
        up = np.cross(right, look_dir)
        up /= max(float(np.linalg.norm(up)), 1e-6)
        return eye, target, up, look_dir, right
