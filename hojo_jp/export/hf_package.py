"""Write trained weights back into the published Hojo-TTS-Light V2 HF package layout.

The output is read unchanged by ``infer.py`` (CUDA) and ``onnx/infer.py`` (CPU) through
``model/hf_load.py::load_model_from_hf``:

- ``cuda/llm/model.safetensors``, ``cuda/llm/online_adapters.safetensors``,
  ``cuda/dit/model.safetensors`` are rebuilt from the given state dict with the base
  package's key set and per-tensor dtypes (LM bf16, scalars / adapters / DiT fp32).
- Everything else (VAE, ECAPA, locenc, tokenizer, README, ...) is copied from the base as
  regular files (symlinks are resolved, never recreated).
- ``onnx/``: re-exported from the weights (default), copied, or left out.
- ``hojo_jp_export.json`` records provenance (base revision, training commit, date, hashes).

Vocabulary extension itself (SentencePiece pieces, row initialisation) belongs to
``hojo_jp.tokenizer`` (``export_extended_hf_package`` / ``extend_tokenizer_dir``). The
recommended flow is to train from the package that function writes and pass it here as
``base_snapshot``: its tokenizer and ``config.json`` (``extended_vocab_size`` and the
``hojo_jp`` record) are then taken over as they are. Only when the base is the original
package and a longer tokenizer is passed does this module touch ``config.json``, and then
only ``architecture.extended_vocab_size`` (the key the official strict load depends on).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from hojo_jp.export._upstream import REPO_ROOT
from hojo_jp.export.layout import (
    ADAPTERS_FILE,
    CONFIG_FILE,
    DIT_FILE,
    EMBED_KEY,
    EXPORT_META_FILE,
    LLM_FILE,
    LOCENC_FILE,
    MERGED_FILES,
    META_FILE,
    ONNX_DIR,
    TOKENIZER_DIR,
    WEIGHT_FILES,
    affects_onnx,
    to_hf_state_dict,
)

OnnxMode = Literal["export", "copy", "none"]
_ONNX_MODES = ("export", "copy", "none")
# export_meta.json field prefix for each weight file.
_EXPORT_META_FIELDS = {
    LLM_FILE: "llm",
    DIT_FILE: "dit",
    LOCENC_FILE: "locenc",
    ADAPTERS_FILE: "online_adapter",
}
_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
}


@runtime_checkable
class TokenizerLike(Protocol):
    """What the exporter needs from a tokenizer object (e.g. HojoSentencePieceTokenizer)."""

    def __len__(self) -> int: ...

    def save_pretrained(self, save_directory: str) -> Any: ...


@dataclass(frozen=True)
class TensorSpec:
    dtype: torch.dtype
    shape: tuple[int, ...]


@dataclass(frozen=True)
class ExportResult:
    out_dir: Path
    meta_path: Path
    vocab_size: int
    onnx_files: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Reading packages
# ---------------------------------------------------------------------------


def read_specs(path: Path) -> tuple[dict[str, TensorSpec], dict[str, str] | None]:
    """Per-tensor dtype / shape and the metadata of a safetensors file (header only)."""
    specs: dict[str, TensorSpec] = {}
    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata()
        for key in handle.keys():
            sl = handle.get_slice(key)
            dtype = sl.get_dtype()
            if dtype not in _DTYPES:
                raise ValueError(f"unsupported dtype {dtype} for {key} in {path}")
            specs[key] = TensorSpec(_DTYPES[dtype], tuple(int(d) for d in sl.get_shape()))
    return specs, metadata


def load_package_state(hf_dir: str | Path) -> dict[str, torch.Tensor]:
    """The state dict the official loader builds (``merge_online_tts_weights``)."""
    root = Path(hf_dir).expanduser()
    state: dict[str, torch.Tensor] = {}
    for rel in MERGED_FILES:
        state.update(load_file(str(root / rel)))
    return state


def load_hojo_tokenizer(tok_dir: str | Path) -> Any:
    """Load a tokenizer dir with the official HojoSentencePieceTokenizer."""
    from hojo_jp.export._upstream import ensure_repo_on_path

    ensure_repo_on_path()
    from hojo_jp.tokenizer import load_hf_tokenizer

    return load_hf_tokenizer(tok_dir)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file(src: Path, dst: Path) -> None:
    """Copy the file content (following symlinks), never a link."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst, follow_symlinks=True)


def _walk_files(root: Path) -> list[Path]:
    """All files below ``root`` (relative), following directory symlinks."""
    found: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=True):
        for name in filenames:
            found.append((Path(dirpath) / name).relative_to(root))
    return sorted(found)


def _git_info() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain") if commit else None
    return {"git_commit": commit, "git_dirty": None if status is None else bool(status)}


def _base_identity(base: Path) -> dict[str, Any]:
    resolved = base.resolve()
    info: dict[str, Any] = {"path": str(base), "repo_id": None, "revision": None}
    parts = resolved.parts
    if len(parts) >= 3 and parts[-2] == "snapshots":
        info["revision"] = parts[-1]
        match = re.fullmatch(r"models--(.+?)--(.+)", parts[-3])
        if match:
            info["repo_id"] = f"{match.group(1)}/{match.group(2)}"
    meta = base / EXPORT_META_FILE
    if meta.is_file():
        info["export_meta"] = json.loads(meta.read_text(encoding="utf-8"))
    return info


def _state_from(obj: Mapping[str, torch.Tensor] | torch.nn.Module) -> dict[str, torch.Tensor]:
    raw = obj.state_dict() if isinstance(obj, torch.nn.Module) else obj
    return to_hf_state_dict(raw)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def export_hf_package(
    state_dict_or_model: Mapping[str, torch.Tensor] | torch.nn.Module,
    tokenizer: TokenizerLike | str | Path | None,
    out_dir: str | Path,
    base_snapshot: str | Path,
    *,
    onnx_mode: OnnxMode = "export",
    training_commit: str | None = None,
    extra_meta: Mapping[str, Any] | None = None,
    allow_missing: bool = False,
    tokenizer_length: int | None = None,
) -> ExportResult:
    """Write ``state_dict_or_model`` as an HF package in the official layout.

    Args:
        state_dict_or_model: ``OnlineWavTtsModel`` (or its state dict, with or without
            DDP / Fabric / compile prefixes) or a state dict with package keys.
        tokenizer: ``None`` to take the base package's tokenizer, a tokenizer directory to
            copy, or a tokenizer object (``save_pretrained`` is used). Its length must equal
            the number of embedding rows.
        out_dir: must not exist or be empty.
        base_snapshot: package to take layout, dtypes and unchanged files from (the
            published snapshot, or the extended package from ``hojo_jp.tokenizer``).
        onnx_mode: ``"export"`` rebuilds the Qwen prefill / decode and DiT graphs from the
            given weights (VAE graph copied); ``"copy"`` copies the base graphs (refused if a
            tensor baked into them changed); ``"none"`` writes no ``onnx/``.
        training_commit: recorded in the meta file (default: ``git rev-parse HEAD``).
        extra_meta: free-form JSON-serialisable provenance (checkpoint path, step, ...).
        allow_missing: fill tensors missing from the state dict from the base (recorded).
        tokenizer_length: length of a tokenizer directory (skips loading it).
    """
    if onnx_mode not in _ONNX_MODES:
        raise ValueError(f"onnx_mode must be one of {_ONNX_MODES}, got {onnx_mode!r}")
    base = Path(base_snapshot).expanduser()
    out = Path(out_dir).expanduser()
    for rel in (CONFIG_FILE, *MERGED_FILES):
        if not (base / rel).is_file():
            raise FileNotFoundError(f"base package is missing {rel}: {base}")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"out_dir is not empty: {out}")

    state = _state_from(state_dict_or_model)
    base_specs: dict[str, dict[str, TensorSpec]] = {}
    base_meta: dict[str, dict[str, str] | None] = {}
    for rel in WEIGHT_FILES:
        if (base / rel).is_file():
            base_specs[rel], base_meta[rel] = read_specs(base / rel)
    owner = {key: rel for rel, specs in base_specs.items() for key in specs}

    unknown = sorted(k for k in state if k not in owner)
    if unknown:
        raise ValueError(f"keys not in the base package: {unknown[:20]}")
    # locenc is only rewritten if the state dict carries it (V2 inference does not use it).
    write_files = [r for r in WEIGHT_FILES if r in base_specs and r != LOCENC_FILE]
    if any(owner[k] == LOCENC_FILE for k in state):
        write_files.append(LOCENC_FILE)

    # --- validate and cast -----------------------------------------------------------
    filled: list[str] = []
    outputs: dict[str, dict[str, torch.Tensor]] = {rel: {} for rel in write_files}
    base_tensors: dict[str, dict[str, torch.Tensor]] = {}

    def base_tensor(rel: str, key: str) -> torch.Tensor:
        if rel not in base_tensors:
            base_tensors[rel] = load_file(str(base / rel))
        return base_tensors[rel][key]

    base_vocab = base_specs[LLM_FILE][EMBED_KEY].shape[0]
    for rel in write_files:
        for key, spec in base_specs[rel].items():
            if key not in state:
                if not allow_missing:
                    raise ValueError(f"state dict is missing {key} (for {rel})")
                filled.append(key)
                outputs[rel][key] = base_tensor(rel, key)
                continue
            value = state[key].detach().to("cpu")
            shape = tuple(value.shape)
            if key == EMBED_KEY:
                if len(shape) != 2 or shape[1] != spec.shape[1]:
                    raise ValueError(f"{key}: shape {shape} vs base {spec.shape}")
                if shape[0] < base_vocab:
                    raise ValueError(f"{key}: vocabulary cannot shrink ({shape[0]} < {base_vocab})")
            elif shape != spec.shape:
                raise ValueError(f"{key}: shape {shape} does not match base {spec.shape}")
            outputs[rel][key] = value.to(spec.dtype).contiguous()

    vocab = int(outputs[LLM_FILE][EMBED_KEY].shape[0])

    # --- tokenizer length must match the embedding (official loader resizes otherwise) --
    if tokenizer is None:
        tok_len = base_vocab
    elif isinstance(tokenizer, (str, Path)):
        tok_len = (
            tokenizer_length
            if tokenizer_length is not None
            else len(load_hojo_tokenizer(tokenizer))
        )
    else:
        tok_len = len(tokenizer)
    if tok_len != vocab:
        raise ValueError(
            f"tokenizer has {tok_len} tokens but the embedding has {vocab} rows; pass the "
            "extended tokenizer (hojo_jp.tokenizer) or use its package as base_snapshot"
        )

    if onnx_mode == "copy":
        changed = []
        for rel in write_files:
            for key, value in outputs[rel].items():
                if affects_onnx(key) and not torch.equal(value, base_tensor(rel, key)):
                    changed.append(key)
        if changed:
            raise ValueError(
                "onnx_mode='copy' but tensors baked into the ONNX graphs changed "
                f"(use onnx_mode='export'): {changed[:10]}"
            )

    # --- write -------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    written: set[Path] = set()
    for rel in write_files:
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(outputs[rel], str(path), metadata=base_meta[rel])
        written.add(Path(rel))

    # config.json: byte copy unless the vocabulary size changed.
    config_text = (base / CONFIG_FILE).read_text(encoding="utf-8")
    config = json.loads(config_text)
    arch = config.setdefault("architecture", {})
    if int(arch.get("extended_vocab_size", base_vocab)) != vocab:
        arch["extended_vocab_size"] = vocab
        config_text = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    (out / CONFIG_FILE).write_text(config_text, encoding="utf-8")
    written.add(Path(CONFIG_FILE))

    # export_meta.json: byte copy unless tensor counts / sizes changed.
    if (base / EXPORT_META_FILE).is_file():
        meta_text = (base / EXPORT_META_FILE).read_text(encoding="utf-8")
        export_meta = json.loads(meta_text)
        changed_meta = False
        for rel in write_files:
            prefix = _EXPORT_META_FIELDS[rel]
            old_n = len(base_specs[rel])
            old_numel = sum(_numel(s.shape) for s in base_specs[rel].values())
            new_n = len(outputs[rel])
            new_numel = sum(t.numel() for t in outputs[rel].values())
            if (old_n, old_numel) != (new_n, new_numel):
                export_meta[f"{prefix}_tensors"] = new_n
                export_meta[f"{prefix}_numel_m"] = round(new_numel / 1e6, 3)
                changed_meta = True
        if changed_meta:
            meta_text = json.dumps(export_meta, ensure_ascii=False, indent=2) + "\n"
        (out / EXPORT_META_FILE).write_text(meta_text, encoding="utf-8")
        written.add(Path(EXPORT_META_FILE))

    # tokenizer/
    tok_out = out / TOKENIZER_DIR
    if tokenizer is None or isinstance(tokenizer, (str, Path)):
        src = base / TOKENIZER_DIR if tokenizer is None else Path(tokenizer).expanduser()
        for rel_file in _walk_files(src):
            _copy_file(src / rel_file, tok_out / rel_file)
    else:
        tok_out.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(tok_out))
    written.update(Path(TOKENIZER_DIR) / p for p in _walk_files(tok_out))

    # everything else from the base (resolving symlinks); onnx/ handled below.
    for rel_path in _walk_files(base):
        if rel_path in written or rel_path.parts[0] in (ONNX_DIR, TOKENIZER_DIR):
            continue
        if rel_path.name == META_FILE:
            continue
        _copy_file(base / rel_path, out / rel_path)

    onnx_files: list[str] = []
    if onnx_mode == "copy":
        for rel_path in _walk_files(base / ONNX_DIR):
            _copy_file(base / ONNX_DIR / rel_path, out / ONNX_DIR / rel_path)
            onnx_files.append(str(Path(ONNX_DIR) / rel_path))
    elif onnx_mode == "export":
        from hojo_jp.export.onnx_export import export_package_onnx

        paths = export_package_onnx(out, base / ONNX_DIR, weights=state)
        onnx_files = sorted(str(p.relative_to(out)) for p in paths)

    # --- provenance --------------------------------------------------------------------
    training = _git_info()
    if training_commit is not None:
        training["git_commit"] = training_commit
    meta: dict[str, Any] = {
        "format_version": 1,
        "tool": "hojo_jp.export.export_hf_package",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base": _base_identity(base),
        "training": training,
        "vocab": {"base_vocab_size": int(base_vocab), "vocab_size": vocab},
        "filled_from_base": sorted(filled),
        "onnx": {"mode": onnx_mode, "files": onnx_files},
        "versions": {"torch": torch.__version__},
        "extra": dict(extra_meta or {}),
        "files": {
            str(rel): {"sha256": _sha256(out / rel), "bytes": (out / rel).stat().st_size}
            for rel in _walk_files(out)
            if rel.name != META_FILE
        },
    }
    meta_path = out / META_FILE
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return ExportResult(
        out_dir=out, meta_path=meta_path, vocab_size=vocab, onnx_files=tuple(onnx_files)
    )


def _numel(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n
