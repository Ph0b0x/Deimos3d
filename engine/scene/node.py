"""Hierarchical 3D scene-graph base node (Node3D) and Group container."""

from typing import Iterator, List, Optional, TYPE_CHECKING

import numpy as np

from ..math3d import mat4_identity
from .transform import Transform

if TYPE_CHECKING:
    from ..raycast import Collider


class Node3D:
    """Base node in the 3D scene graph. Children automatically inherit parent transforms."""

    def __init__(
        self,
        name: str = "Node3D",
        transform: Optional[Transform] = None,
        collider: Optional["Collider"] = None,
    ):
        self.name = name
        self.transform = transform if transform is not None else Transform()
        self.collider: Optional["Collider"] = collider
        self.parent: Optional["Node3D"] = None
        self.children: List["Node3D"] = []
        self.visible = True
        self.world_matrix = mat4_identity()

    def add(self, *nodes: "Node3D") -> "Node3D":
        for node in nodes:
            if node.parent is not None:
                node.parent.remove(node)
            node.parent = self
            self.children.append(node)
        return self

    def remove(self, node: "Node3D") -> None:
        if node in self.children:
            self.children.remove(node)
            node.parent = None

    def find(self, name: str) -> Optional["Node3D"]:
        if self.name == name:
            return self
        for child in self.children:
            found = child.find(name)
            if found is not None:
                return found
        return None

    def update_world_matrices(self, parent_world: Optional[np.ndarray] = None) -> None:
        local = self.transform.local_matrix()
        if parent_world is None:
            self.world_matrix = local
        else:
            self.world_matrix = (parent_world @ local).astype(np.float32)
        for child in self.children:
            child.update_world_matrices(self.world_matrix)

    def walk(self, include_hidden: bool = False) -> Iterator["Node3D"]:
        if not include_hidden and not self.visible:
            return
        yield self
        for child in self.children:
            yield from child.walk(include_hidden=include_hidden)

    def release(self) -> None:
        for child in self.children:
            child.release()


class Group(Node3D):
    """Empty pivot/container node for grouping and transforming child nodes together."""

    def __init__(self, name: str = "Group", transform: Optional[Transform] = None):
        super().__init__(name=name, transform=transform)
