"""Startup import optimizer for vllm-metal-lmstudio (parent & EngineCore)."""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys
from typing import Any


def _chain_system_sitecustomize() -> None:
    """Execute the underlying Python installation's sitecustomize.py if present."""
    this_dir = os.path.dirname(os.path.abspath(__file__))
    for entry in sys.path:
        if not entry:
            continue
        try:
            if os.path.abspath(entry) == this_dir:
                continue
        except OSError:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location(
                "_system_sitecustomize", candidate
            )
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            break


class _TransformersNoTorchvisionFinder(importlib.abc.MetaPathFinder):
    """Lazily disable transformers' eager torchvision import for text-only LLMs."""

    _TARGET = "transformers.utils.import_utils"

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Any:
        if fullname != self._TARGET:
            return None
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        orig_exec = spec.loader.exec_module

        def _wrapped_exec(module: Any) -> None:
            orig_exec(module)
            if hasattr(module, "is_torchvision_available"):
                module.is_torchvision_available = lambda: False
            if hasattr(module, "is_torchvision_v2_available"):
                module.is_torchvision_v2_available = lambda: False

        spec.loader.exec_module = _wrapped_exec  # type: ignore[method-assign]
        return spec


def install_text_only_import_optimizations() -> None:
    if os.environ.get("VLLM_LMSTUDIO_SKIP_TORCHVISION") != "1":
        return
    if any(
        isinstance(f, _TransformersNoTorchvisionFinder) for f in sys.meta_path
    ):
        return
    sys.meta_path.insert(0, _TransformersNoTorchvisionFinder())


_chain_system_sitecustomize()
install_text_only_import_optimizations()
