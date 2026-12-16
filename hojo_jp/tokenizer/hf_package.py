"""Write an extended copy of the published HF package that the official loader accepts.

``model/hf_load.py::load_model_from_hf`` -> ``modeling._construct_hojo_qwen_lm``:

1. builds the backbone and resizes it to ``config.json["architecture"]["extended_vocab_size"]``,
2. strict-loads ``qwen_backbone.*`` from ``cuda/llm/model.safetensors``,
3. resizes again to ``len(tokenizer)`` if that differs (new rows get HF's mean init).

So the package written here sets ``extended_vocab_size`` to the extended vocabulary size and
stores the already initialised ``[vocab_size, 1024]`` embedding. Step 2 then loads our rows and
step 3 is a no-op. Everything that does not change (DiT, adapters, VAE, speaker encoder, ONNX)
is symlinked by default, so the package costs only the ~174 MB LLM file.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import sentencepiece as spm
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from hojo_jp.tokenizer.embedding_init import (
    InitStrategy,
    RowInit,
    extend_embedding_matrix,
    initialize_new_rows,
)
from hojo_jp.tokenizer.reserved import ReservedTokenConfig
from hojo_jp.tokenizer.sentencepiece_ext import TokenizerExtension, extend_tokenizer_dir

EMBED_KEY = "qwen_backbone.embed_tokens.weight"
LLM_REL = Path("cuda") / "llm" / "model.safetensors"


@dataclass(frozen=True)
class PackageExport:
    root: Path
    tokenizer: TokenizerExtension
    rows: tuple[RowInit, ...]
    sp_model: spm.SentencePieceProcessor


def _place(src: Path, dst: Path, *, link: bool) -> None:
    if link:
        os.symlink(src, dst, target_is_directory=src.is_dir())
    elif src.is_dir():
        shutil.copytree(src, dst, symlinks=False)
    else:
        shutil.copy2(src, dst)


def export_extended_hf_package(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    pieces: Sequence[str] | None = None,
    strategy: InitStrategy | str = InitStrategy.RELATED,
    reserved: ReservedTokenConfig | None = None,
    noise_std: float = 0.01,
    seed: int = 0,
    link_unchanged: bool = True,
) -> PackageExport:
    """Extend tokenizer + text embedding of a published package into ``dst_dir``.

    ``dst_dir`` must not exist (or be empty). With ``link_unchanged=False`` the unchanged files
    are copied instead of symlinked (needed when the package is moved to another machine).
    """
    src = Path(src_dir).expanduser().resolve()
    dst = Path(dst_dir).expanduser().resolve()
    if dst == src or src in dst.parents:
        raise ValueError("dst_dir must be outside src_dir")
    if dst.exists() and any(dst.iterdir()):
        raise ValueError(f"dst_dir is not empty: {dst}")
    for rel in ("config.json", "tokenizer/tokenizer.model", str(LLM_REL)):
        if not (src / rel).is_file():
            raise FileNotFoundError(f"missing {rel} in {src}")
    config: dict[str, Any] = json.loads((src / "config.json").read_text(encoding="utf-8"))

    dst.mkdir(parents=True, exist_ok=True)
    info = extend_tokenizer_dir(src / "tokenizer", dst / "tokenizer", pieces, reserved=reserved)
    architecture = config["architecture"]
    if int(architecture.get("extended_vocab_size", 0)) != info.base_vocab_size:
        raise ValueError(
            f"config extended_vocab_size={architecture.get('extended_vocab_size')} does not "
            f"match the tokenizer ({info.base_vocab_size})"
        )
    sp = spm.SentencePieceProcessor(model_file=str(dst / "tokenizer" / "tokenizer.model"))

    # --- LLM weights with the enlarged, initialised text embedding ----------------------
    with safe_open(str(src / LLM_REL), framework="pt") as handle:
        metadata = handle.metadata()
    tensors = load_file(str(src / LLM_REL))
    embed = tensors[EMBED_KEY]
    if int(embed.shape[0]) != info.base_vocab_size:
        raise ValueError(f"{EMBED_KEY} has {embed.shape[0]} rows, expected {info.base_vocab_size}")
    new_embed = extend_embedding_matrix(embed, info.vocab_size)
    rows = initialize_new_rows(
        new_embed,
        sp,
        info.added,
        strategy,
        base_vocab_size=info.base_vocab_size,
        noise_std=noise_std,
        seed=seed,
    )
    tensors[EMBED_KEY] = new_embed.contiguous()
    (dst / LLM_REL).parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst / LLM_REL), metadata=metadata)

    # --- config.json -------------------------------------------------------------------
    architecture["extended_vocab_size"] = info.vocab_size
    config["hojo_jp"] = {
        "tokenizer_extension": asdict(info),
        "embedding_init": {
            "strategy": InitStrategy(strategy).value,
            "noise_std": noise_std,
            "seed": seed,
        },
    }
    (dst / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # --- everything else: link (or copy) -------------------------------------------------
    for entry in sorted(src.iterdir()):
        if entry.name in ("config.json", "tokenizer", "cuda"):
            continue
        _place(entry, dst / entry.name, link=link_unchanged)
    for entry in sorted((src / "cuda").iterdir()):
        if entry.name != "llm":
            _place(entry, dst / "cuda" / entry.name, link=link_unchanged)
    for entry in sorted((src / "cuda" / "llm").iterdir()):
        if entry.name != LLM_REL.name:
            _place(entry, dst / "cuda" / "llm" / entry.name, link=link_unchanged)

    return PackageExport(root=dst, tokenizer=info, rows=tuple(rows), sp_model=sp)
