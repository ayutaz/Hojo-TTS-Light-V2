"""Round trip with the published weights (skipped when the snapshot is not on disk)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file

from hojo_jp.export.hf_package import export_hf_package, load_package_state
from hojo_jp.export.layout import EMBED_KEY, LLM_FILE

WEIGHT_FILES = (
    "cuda/llm/model.safetensors",
    "cuda/llm/online_adapters.safetensors",
    "cuda/dit/model.safetensors",
    "cuda/locenc/model.safetensors",
    "cuda/audio_vae/model.safetensors",
    "cuda/speaker_encoder/model.safetensors",
)


def _assert_same_tensors(out: Path, base: Path) -> int:
    checked = 0
    for rel in WEIGHT_FILES:
        new = load_file(str(out / rel))
        ref = load_file(str(base / rel))
        assert set(new) == set(ref), rel
        for key, value in ref.items():
            assert new[key].dtype == value.dtype, (rel, key)
            assert new[key].shape == value.shape, (rel, key)
            assert torch.equal(new[key], value), (rel, key)
            checked += 1
    return checked


def _assert_same_small_files(out: Path, base: Path) -> None:
    assert json.loads((out / "config.json").read_text()) == json.loads(
        (base / "config.json").read_text()
    )
    for path in base.rglob("*"):
        rel = path.relative_to(base)
        if path.is_dir() or rel.parts[0] == "onnx" or path.suffix == ".safetensors":
            continue
        assert (out / rel).read_bytes() == path.read_bytes(), rel
        assert not (out / rel).is_symlink(), rel


def test_published_state_roundtrip(snapshot_dir: Path, scratch_dir: Path) -> None:
    out = scratch_dir / "pkg"
    state = load_package_state(snapshot_dir)
    export_hf_package(state, None, out, snapshot_dir, onnx_mode="none")
    assert _assert_same_tensors(out, snapshot_dir) == 84 + 3 + 61 + 24 + 243 + 221
    _assert_same_small_files(out, snapshot_dir)


@pytest.mark.slow
def test_loaded_model_roundtrip(cpu_model: Any, snapshot_dir: Path, scratch_dir: Path) -> None:
    """OnlineWavTtsModel.state_dict() (fp32 on CPU) -> package == published package."""
    out = scratch_dir / "pkg"
    export_hf_package(cpu_model, None, out, snapshot_dir, onnx_mode="none")
    _assert_same_tensors(out, snapshot_dir)
    _assert_same_small_files(out, snapshot_dir)


def _ext_base(snapshot_dir: Path, root: Path) -> Path:
    """Extended base made by the tokenizer side (symlinks unchanged files, 16428 rows)."""
    from hojo_jp.tokenizer.hf_package import export_extended_hf_package

    ext = root / "ext_base"
    export_extended_hf_package(snapshot_dir, ext, link_unchanged=True)
    return ext


def _trained_state(base: Path) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Simulate fine-tuning: change the new embedding rows."""
    state = load_package_state(base)
    new_rows = torch.randn(state[EMBED_KEY].shape[0] - 16385, 1024).bfloat16()
    state[EMBED_KEY] = torch.cat([state[EMBED_KEY][:16385], new_rows])
    return state, new_rows


def test_extended_base_package(snapshot_dir: Path, scratch_dir: Path) -> None:
    """Train on hojo_jp.tokenizer's extended package, then write the trained weights back."""
    from hojo_jp.tokenizer import load_hf_tokenizer

    ext = _ext_base(snapshot_dir, scratch_dir)
    assert (ext / "cuda" / "dit").is_symlink()
    state, new_rows = _trained_state(ext)
    vocab = state[EMBED_KEY].shape[0]

    out = scratch_dir / "pkg"
    export_hf_package(state, None, out, ext, onnx_mode="none")

    for path in out.rglob("*"):
        assert not path.is_symlink(), path
    # config.json (extended_vocab_size and the hojo_jp record) is taken over unchanged.
    assert (out / "config.json").read_bytes() == (ext / "config.json").read_bytes()
    assert (
        json.loads((out / "config.json").read_text())["architecture"]["extended_vocab_size"]
        == vocab
    )
    for rel in ("tokenizer/tokenizer.model", "cuda/dit/model.safetensors"):
        assert (out / rel).read_bytes() == (ext / rel).read_bytes(), rel
    assert len(load_hf_tokenizer(out / "tokenizer")) == vocab
    llm = load_file(str(out / LLM_FILE))
    assert torch.equal(llm[EMBED_KEY][16385:], new_rows)


def test_original_base_with_extended_tokenizer_dir(snapshot_dir: Path, scratch_dir: Path) -> None:
    """Original base + tokenizer dir from extend_tokenizer_dir: only extended_vocab_size changes."""
    from hojo_jp.tokenizer import extend_tokenizer_dir

    info = extend_tokenizer_dir(snapshot_dir / "tokenizer", scratch_dir / "tok")
    state = load_package_state(snapshot_dir)
    new_rows = torch.randn(info.vocab_size - 16385, 1024).bfloat16()
    state[EMBED_KEY] = torch.cat([state[EMBED_KEY], new_rows])

    out = scratch_dir / "pkg"
    export_hf_package(state, scratch_dir / "tok", out, snapshot_dir, onnx_mode="none")
    config = json.loads((out / "config.json").read_text())
    base_config = json.loads((snapshot_dir / "config.json").read_text())
    base_config["architecture"]["extended_vocab_size"] = info.vocab_size
    assert config == base_config
    assert (out / "tokenizer/tokenizer.model").read_bytes() == (
        scratch_dir / "tok/tokenizer.model"
    ).read_bytes()

    with pytest.raises(ValueError, match="tokenizer"):  # base tokenizer is too short
        export_hf_package(state, None, scratch_dir / "bad", snapshot_dir, onnx_mode="none")


@pytest.mark.slow
def test_extended_package_loads_with_official_loader(snapshot_dir: Path, scratch_dir: Path) -> None:
    """model/hf_load.load_model_from_hf (used by infer.py / onnx/infer.py) accepts it."""
    from hojo_jp.export.onnx_export import load_cpu_model

    ext = _ext_base(snapshot_dir, scratch_dir)
    state, new_rows = _trained_state(ext)
    out = scratch_dir / "pkg"
    export_hf_package(state, None, out, ext, onnx_mode="none")

    model = load_cpu_model(out)
    embed = model.lm.model.embed_tokens.weight
    assert embed.shape == state[EMBED_KEY].shape
    assert torch.equal(embed[16385:], new_rows.float())
    assert torch.equal(embed[:16385], state[EMBED_KEY][:16385].float())
