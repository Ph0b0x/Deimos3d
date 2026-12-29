"""Light nodes for 3D scenes (AmbientLight, DirectionalLight, PointLight, SpotLight)."""

from typing import Tuple

import numpy as np

from ..math3d import mat4_look_at, mat4_ortho, normalize3
from .node import Node3D


class Light(Node3D):
    """Base light node in the scene graph."""

    def __init__(
        self,
        name: str = "Light",
        color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        intensity: float = 1.0,
    ):
        super().__init__(name=name)
        self.color = np.array(color, dtype=np.float32)
        self.intensity = float(intensity)


class AmbientLight(Light):
    """Global ambient/hemisphere fill light."""

    def __init__(
        self,
        color: Tuple[float, float, float] = (0.16, 0.20, 0.28),
        intensity: float = 1.0,
        name: str = "AmbientLight",
    ):
        super().__init__(name=name, color=color, intensity=intensity)


class DirectionalLight(Light):
    """Infinite-distance directional light (e.g. sun) with optional orthographic shadow map settings."""

    def __init__(
        self,
        direction: Tuple[float, float, float] = (1.0, 0.6, 0.8),
        color: Tuple[float, float, float] = (1.0, 0.98, 0.94),
        intensity: float = 1.15,
        name: str = "DirectionalLight",
        cast_shadows: bool = False,
        shadow_size: float = 11.0,
        shadow_distance: float = 20.0,
        shadow_near: float = 0.5,
        shadow_far: float = 50.0,
        shadow_target: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        shadow_bias: float = 0.0022,
        shadow_strength: float = 0.82,
    ):
        super().__init__(name=name, color=color, intensity=intensity)
        self.direction = normalize3(direction)
        self.cast_shadows = cast_shadows
        self.shadow_size = float(shadow_size)
        self.shadow_distance = float(shadow_distance)
        self.shadow_near = float(shadow_near)
        self.shadow_far = float(shadow_far)
        self.shadow_target = np.array(shadow_target, dtype=np.float32)
        self.shadow_bias = float(shadow_bias)
        self.shadow_strength = float(shadow_strength)

    def set_direction(self, direction: Tuple[float, float, float]) -> None:
        self.direction = normalize3(direction)

    def light_space_matrix(self) -> np.ndarray:
        """Compute orthographic light-space projection * view matrix for directional shadow mapping."""
        d = normalize3(self.direction)
        target = self.shadow_target
        eye = target + d * self.shadow_distance
        up = (
            np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if abs(float(d[1])) > 0.95
            else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        )
        view = mat4_look_at(eye, target, up)
        s = self.shadow_size
        proj = mat4_ortho(-s, s, -s, s, self.shadow_near, self.shadow_far)
        return (proj @ view).astype(np.float32)


class PointLight(Light):
    """Local omnidirectional point light with distance attenuation."""

    def __init__(
        self,
        position: Tuple[float, float, float] = (2.0, 2.0, 2.0),
        color: Tuple[float, float, float] = (1.0, 0.95, 0.85),
        intensity: float = 1.5,
        radius: float = 12.0,
        name: str = "PointLight",
    ):
        super().__init__(name=name, color=color, intensity=intensity)
        self.transform.set_position(*position)
        self.radius = float(radius)


class SpotLight(PointLight):
    """Focused cone spotlight."""

    def __init__(
        self,
        position: Tuple[float, float, float] = (0.0, 4.0, 2.0),
        direction: Tuple[float, float, float] = (0.0, -1.0, -0.5),
        color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        intensity: float = 2.0,
        radius: float = 16.0,
        cutoff_deg: float = 28.0,
        name: str = "SpotLight",
    ):
        super().__init__(
            position=position, color=color, intensity=intensity, radius=radius, name=name
        )
        self.direction = normalize3(direction)
        self.cutoff_deg = float(cutoff_deg)
