"""Access to the upstream (official) code that lives at the repository root.

Upstream modules (``model``, ``utils``, ``onnx/cpu``) are imported lazily through
``importlib`` so that ``hojo_jp.export`` imports without torch-heavy side effects and so that
mypy does not type-check the upstream tree.

Note on ``onnx``: the repository root has an ``onnx/`` directory without ``__init__.py``.
With the PyPI ``onnx`` package installed, a regular package wins over a namespace
directory regardless of ``sys.path`` order, but without it ``import onnx`` silently yields
that empty namespace. :func:`import_onnx` checks for that.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
_WRAPPERS_PATH = REPO_ROOT / "onnx" / "cpu" / "sessions" / "wrappers.py"


def ensure_repo_on_path() -> None:
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def import_upstream(name: str) -> ModuleType:
    """Import an upstream module such as ``model.hf_load``."""
    ensure_repo_on_path()
    return importlib.import_module(name)


def onnx_wrappers() -> ModuleType:
    """``onnx/cpu/sessions/wrappers.py`` (QwenPrefill, QwenDecodeStep, DitFrame, ...).

    Loaded from its file path so that ``onnx/`` is never put on ``sys.path``.
    """
    name = "hojo_upstream_onnx_wrappers"
    if name in sys.modules:
        return sys.modules[name]
    ensure_repo_on_path()
    spec = importlib.util.spec_from_file_location(name, _WRAPPERS_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {_WRAPPERS_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def import_onnx() -> ModuleType:
    """The PyPI ``onnx`` package (not the repository's ``onnx/`` directory)."""
    module = importlib.import_module("onnx")
    if not hasattr(module, "load"):
        raise ImportError(
            "`import onnx` resolved to the repository's onnx/ directory; install the PyPI "
            "package: uv pip install --python .venv/bin/python onnx"
        )
    return module
