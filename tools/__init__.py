import asyncio
import importlib
import inspect
import json
import pkgutil
import threading
from functools import partial
from pathlib import Path

from google.genai import types

from src.config import Config
from tools.base import BaseTool


_DISCOVERED_CLASSES: list[type[BaseTool]] | None = None


def _discover_tool_classes() -> list[type[BaseTool]]:
    """Escanea el paquete tools/ una sola vez y retorna las clases BaseTool encontradas."""
    classes: list[type[BaseTool]] = []
    package_dir = Path(__file__).resolve().parent
    for module_info in pkgutil.iter_modules([str(package_dir)]):
        if module_info.name == "base":
            continue
        module = importlib.import_module(f"tools.{module_info.name}")
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if not issubclass(obj, BaseTool) or obj is BaseTool:
                continue
            classes.append(obj)
    return classes


class ToolRegistry:
    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self._tools: dict[str, BaseTool] = {}
        self.close_requested = False
        self.call_finished_event: threading.Event | None = None
        self._timeout_seconds = timeout_seconds

    def discover(self, config: Config, **services) -> None:
        global _DISCOVERED_CLASSES
        if _DISCOVERED_CLASSES is None:
            _DISCOVERED_CLASSES = _discover_tool_classes()

        available = {"config": config, **services}
        for cls in _DISCOVERED_CLASSES:
            instance = self._try_instantiate(cls, available)
            if instance is not None:
                self._tools[instance.name] = instance

    @staticmethod
    def _try_instantiate(cls: type, available: dict) -> BaseTool | None:
        if "__init__" not in cls.__dict__:
            return cls()
        sig = inspect.signature(cls.__init__)
        params = [p for p in sig.parameters.values() if p.name != "self"]
        required = [p.name for p in params if p.default is inspect.Parameter.empty]
        if not all(r in available for r in required):
            return None
        kwargs = {p.name: available[p.name] for p in params if p.name in available}
        return cls(**kwargs)

    def get_gemini_tools(self) -> list[types.Tool]:
        declarations = [tool.get_declaration() for tool in self._tools.values()]
        if not declarations:
            return []
        return [types.Tool(function_declarations=declarations)]

    def get_instructions(self) -> str:
        parts = [t.instruction for t in self._tools.values() if t.instruction]
        return " ".join(parts)

    def execute(self, name: str, **kwargs) -> str:
        return self._tools[name].execute(**kwargs)

    async def execute_async(self, name: str, **kwargs) -> str:
        """Run tool.execute() in a thread con timeout, sin bloquear el event loop."""
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(None, partial(self._tools[name].execute, **kwargs)),
                timeout=self._timeout_seconds,
            )
        except asyncio.TimeoutError:
            return json.dumps({
                "ok": False,
                "error": "tool_timeout",
                "next_step": (
                    "Hubo un problema tecnico ejecutando la herramienta. "
                    "Informa al usuario que tuviste un inconveniente y preguntale "
                    "si quiere reintentar o en que mas puedes ayudar."
                ),
            }, ensure_ascii=False)
