"""Resolve ``"package.module:attr"`` targets from the config."""

from __future__ import annotations

import importlib
from typing import Any


def import_object(target: str) -> Any:
    module_name, _, attr = target.partition(":")
    if not module_name or not attr:
        raise ValueError(f"target must look like 'pkg.module:attr', got {target!r}")
    obj: Any = importlib.import_module(module_name)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj
