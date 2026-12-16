"""Atomic checkpoints (tmp file -> fsync -> rename), keep-last-N, model state selection."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

_NAME_RE = re.compile(r"^step-(\d{8,})\.pt$")


def _fsync_dir(directory: Path) -> None:
    if os.name != "posix":
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_torch_save(obj: Any, path: str | Path) -> Path:
    """Write ``obj`` to ``path`` so that ``path`` is either the old or the complete new file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise
    _fsync_dir(path.parent)
    return path


def git_info(repo_dir: str | Path | None = None) -> dict[str, Any]:
    cwd = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent
    info: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        info["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        info["dirty"] = bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return info


class CheckpointManager:
    """``<dir>/step-00000100.pt``; the latest is the highest step. Keeps the last N files."""

    def __init__(self, directory: str | Path, keep_last: int = 3) -> None:
        self.directory = Path(directory)
        self.keep_last = keep_last

    def path_for(self, step: int) -> Path:
        return self.directory / f"step-{step:08d}.pt"

    def list(self) -> list[tuple[int, Path]]:
        if not self.directory.is_dir():
            return []
        found = []
        for p in self.directory.iterdir():
            m = _NAME_RE.match(p.name)
            if m and p.is_file():
                found.append((int(m.group(1)), p))
        return sorted(found)

    def latest(self) -> Path | None:
        items = self.list()
        return items[-1][1] if items else None

    def save(self, state: Mapping[str, Any], step: int) -> Path:
        path = atomic_torch_save(dict(state), self.path_for(step))
        for _, old in self.list()[: -self.keep_last]:
            with contextlib.suppress(FileNotFoundError):
                old.unlink()
        for stale in self.directory.glob(".step-*.pt.tmp-*"):
            if not stale.name.endswith(f"-{os.getpid()}"):
                with contextlib.suppress(FileNotFoundError):
                    stale.unlink()
        return path

    @staticmethod
    def load(path: str | Path) -> dict[str, Any]:
        # Our own files: they contain RNG states (numpy / python), so weights_only=False.
        state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
        return state


def trainable_state_keys(model: nn.Module) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def model_state_for_save(model: nn.Module, mode: str) -> dict[str, torch.Tensor]:
    """``full``: ``model.state_dict()``; ``trainable``: only parameters with requires_grad."""
    state = model.state_dict()
    if mode == "full":
        return {k: v.detach().clone() for k, v in state.items()}
    if mode != "trainable":
        raise ValueError(f"unknown model state mode {mode!r}")
    keys = trainable_state_keys(model)
    missing = [k for k in keys if k not in state]
    if missing:
        raise KeyError(f"trainable parameters missing from state_dict: {missing[:5]}")
    return {k: state[k].detach().clone() for k in keys}


def load_model_state(model: nn.Module, state: Mapping[str, torch.Tensor], mode: str) -> None:
    if mode == "trainable":
        missing = [k for k in trainable_state_keys(model) if k not in state]
        if missing:
            raise KeyError(f"checkpoint lacks trainable parameters: {missing[:5]}")
        model.load_state_dict(dict(state), strict=False)
    else:
        model.load_state_dict(dict(state), strict=True)
