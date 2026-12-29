"""Global scene Environment (background color, ambient light, post-processing, and skybox/starfield nodes)."""

from typing import List, Optional, Tuple

from ..postprocess import PostProcessConfig
from .lights import AmbientLight
from .node import Node3D


class Environment:
    """Global atmosphere/background and post-processing settings for a Scene."""

    def __init__(
        self,
        background_color: Tuple[float, float, float, float] = (0.012, 0.016, 0.032, 1.0),
        ambient_light: Optional[AmbientLight] = None,
        post_process: Optional[PostProcessConfig] = None,
    ):
        self.background_color = background_color
        self.ambient_light = ambient_light if ambient_light is not None else AmbientLight()
        self.post_process = post_process if post_process is not None else PostProcessConfig()
        self.sky_nodes: List[Node3D] = []

    def add_sky(self, node: Node3D) -> Node3D:
        """Add a skybox/starfield node rendered behind the 3D world with depth testing disabled."""
        self.sky_nodes.append(node)
        return node

    def release(self) -> None:
        for node in self.sky_nodes:
            node.release()
        self.sky_nodes.clear()
