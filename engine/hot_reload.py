"""GLSL Shader Hot-Reload: watch .vert/.frag files on disk and safely recompile live."""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union, TYPE_CHECKING

import moderngl

if TYPE_CHECKING:
    from .scene.entities import RenderableNode
    from .scene.mesh import Material


class HotShaderProgram:
    """File-backed GLSL shader program that recompiles on file modification with safe fallback."""

    def __init__(
        self,
        ctx: moderngl.Context,
        vert_path: Union[str, Path],
        frag_path: Union[str, Path],
        materials: Optional[Sequence["Material"]] = None,
        nodes: Optional[Sequence["RenderableNode"]] = None,
        on_reload: Optional[Callable[[moderngl.Program], None]] = None,
    ):
        self.ctx = ctx
        self.vert_path = Path(vert_path).resolve()
        self.frag_path = Path(frag_path).resolve()
        self.materials: List["Material"] = list(materials) if materials else []
        self.nodes: List["RenderableNode"] = list(nodes) if nodes else []
        self.on_reload = on_reload

        self._vert_mtime = self._mtime(self.vert_path)
        self._frag_mtime = self._mtime(self.frag_path)
        self.reload_count = 0
        self.last_error: Optional[str] = None
        self.program: moderngl.Program = self._compile_from_disk()

    @staticmethod
    def _mtime(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return 0

    def _compile_from_disk(self) -> moderngl.Program:
        vert_src = self.vert_path.read_text(encoding="utf-8")
        frag_src = self.frag_path.read_text(encoding="utf-8")
        return self.ctx.program(vertex_shader=vert_src, fragment_shader=frag_src)

    def bind(
        self,
        material: Optional["Material"] = None,
        nodes: Optional[Sequence["RenderableNode"]] = None,
    ) -> None:
        if material is not None and material not in self.materials:
            self.materials.append(material)
        if nodes:
            for n in nodes:
                if n not in self.nodes:
                    self.nodes.append(n)

    def check_reload(self, force: bool = False) -> Tuple[bool, Optional[str]]:
        """Check timestamps (or force reload). Returns (did_attempt_or_change, error_or_None)."""
        vm = self._mtime(self.vert_path)
        fm = self._mtime(self.frag_path)
        if not force and vm == self._vert_mtime and fm == self._frag_mtime:
            return False, None

        self._vert_mtime = vm
        self._frag_mtime = fm
        try:
            new_prog = self._compile_from_disk()
        except Exception as exc:
            self.last_error = str(exc).splitlines()[-1] if str(exc) else repr(exc)
            return True, self.last_error

        old_prog = self.program
        self.program = new_prog
        self.reload_count += 1
        self.last_error = None

        for mat in self.materials:
            mat.set_program(new_prog, owns_program=False)
        for node in self.nodes:
            node.rebuild_vao()
        if self.on_reload is not None:
            self.on_reload(new_prog)
        if old_prog is not None:
            old_prog.release()
        return True, None

    def release(self) -> None:
        if self.program is not None:
            self.program.release()
            self.program = None


class ShaderWatcher:
    """Manages multiple HotShaderProgram entries with throttled disk polling."""

    def __init__(self, ctx: moderngl.Context, poll_interval: float = 0.25):
        self.ctx = ctx
        self.poll_interval = float(poll_interval)
        self._entries: Dict[str, HotShaderProgram] = {}
        self._last_poll: float = -1e9

    def watch(
        self,
        key: str,
        vert_path: Union[str, Path],
        frag_path: Union[str, Path],
        materials: Optional[Sequence["Material"]] = None,
        nodes: Optional[Sequence["RenderableNode"]] = None,
        on_reload: Optional[Callable[[moderngl.Program], None]] = None,
    ) -> HotShaderProgram:
        if key in self._entries:
            self._entries[key].release()
        entry = HotShaderProgram(
            self.ctx,
            vert_path,
            frag_path,
            materials=materials,
            nodes=nodes,
            on_reload=on_reload,
        )
        self._entries[key] = entry
        return entry

    def get(self, key: str) -> Optional[HotShaderProgram]:
        return self._entries.get(key)

    def poll(
        self, elapsed: float, force: bool = False
    ) -> List[Tuple[str, bool, Optional[str]]]:
        """Poll watched shader files. Returns list of `(key, ok, error)` for changed shaders."""
        if not force and (elapsed - self._last_poll) < self.poll_interval:
            return []
        self._last_poll = elapsed
        events: List[Tuple[str, bool, Optional[str]]] = []
        for key, entry in self._entries.items():
            changed, err = entry.check_reload(force=force)
            if changed:
                events.append((key, err is None, err))
        return events

    def clear(self) -> None:
        for entry in self._entries.values():
            entry.release()
        self._entries.clear()

    def release(self) -> None:
        self.clear()
