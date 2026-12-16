"""export_hf_package on a synthetic base package (no real weights needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from hojo_jp.export.hf_package import export_hf_package, load_package_state
from hojo_jp.export.layout import ADAPTERS_FILE, DIT_FILE, EMBED_KEY, LLM_FILE, META_FILE

from .conftest import FAKE_VOCAB, FakeTokenizer, fake_tensors

TRAINABLE = (LLM_FILE, ADAPTERS_FILE, DIT_FILE)


def _base_state() -> dict[str, torch.Tensor]:
    tensors = fake_tensors()
    state: dict[str, torch.Tensor] = {}
    for rel in TRAINABLE:
        state.update(tensors[rel])
    return state


def _all_files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def test_roundtrip_is_exact(fake_base: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_hf_package(load_package_state(fake_base), None, out, fake_base, onnx_mode="none")

    for rel, tensors in fake_tensors().items():
        written = load_file(str(out / rel))
        assert set(written) == set(tensors), rel
        for key, value in tensors.items():
            assert written[key].dtype == value.dtype, key
            assert torch.equal(written[key], value), key
    # Unchanged files are byte copies (config, tokenizer, VAE / ECAPA configs, README...).
    for rel in (
        "config.json",
        "export_meta.json",
        "README.md",
        "tokenizer/tokenizer.model",
        "tokenizer/added_tokens.json",
        "cuda/audio_vae/latent_stats.json",
        "cuda/speaker_encoder/model.safetensors",
    ):
        assert (out / rel).read_bytes() == (fake_base / rel).read_bytes(), rel
    expected = [f for f in _all_files(fake_base) if not f.startswith("onnx/")] + [META_FILE]
    assert _all_files(out) == sorted(expected)


def test_outputs_are_regular_files_not_symlinks(fake_base: Path, tmp_path: Path) -> None:
    assert (fake_base / "config.json").is_symlink()
    out = tmp_path / "out"
    export_hf_package(_base_state(), None, out, fake_base, onnx_mode="copy")
    for path in out.rglob("*"):
        assert not path.is_symlink(), path


def test_safetensors_metadata_is_preserved(fake_base: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_hf_package(_base_state(), None, out, fake_base, onnx_mode="none")
    with safe_open(str(out / "cuda/speaker_encoder/model.safetensors"), "pt") as handle:
        assert handle.metadata() == {"format": "pt"}


def test_tensors_are_cast_to_base_dtype(fake_base: Path, tmp_path: Path) -> None:
    state = {k: v.float() for k, v in _base_state().items()}  # fp32 master weights
    state["vae_to_lm.weight"] = state["vae_to_lm.weight"].bfloat16()
    out = tmp_path / "out"
    export_hf_package(state, None, out, fake_base, onnx_mode="none")
    llm = load_file(str(out / LLM_FILE))
    assert llm["qwen_backbone.norm.weight"].dtype == torch.bfloat16
    assert llm["speech_scaling_factor"].dtype == torch.float32
    adapters = load_file(str(out / ADAPTERS_FILE))
    assert adapters["vae_to_lm.weight"].dtype == torch.float32


def test_accepts_module_with_training_key_names(fake_base: Path, tmp_path: Path) -> None:
    base = _base_state()
    renamed = {}
    for key, value in base.items():
        if key.startswith("qwen_backbone."):
            key = "lm.model." + key[len("qwen_backbone.") :]
        elif key.startswith("head."):
            key = "audio_diffusion_head." + key[len("head.") :]
        renamed["module." + key] = value
    renamed["module.lm.lm_head.weight"] = base[EMBED_KEY]
    renamed["module.audio_head.weight"] = torch.zeros(2)
    renamed["module.wav_encoder.encoder.x"] = torch.zeros(2)

    class Wrapped(torch.nn.Module):
        def state_dict(self, *args: object, **kwargs: object) -> dict[str, torch.Tensor]:  # type: ignore[override]
            return dict(renamed)

    out = tmp_path / "out"
    export_hf_package(Wrapped(), None, out, fake_base, onnx_mode="none")
    llm = load_file(str(out / LLM_FILE))
    assert torch.equal(llm[EMBED_KEY], base[EMBED_KEY])


def test_missing_keys_raise_unless_allowed(fake_base: Path, tmp_path: Path) -> None:
    state = _base_state()
    del state["head.in_proj.bias"]
    with pytest.raises(ValueError, match=r"head\.in_proj\.bias"):
        export_hf_package(state, None, tmp_path / "a", fake_base, onnx_mode="none")

    out = tmp_path / "b"
    export_hf_package(state, None, out, fake_base, onnx_mode="none", allow_missing=True)
    dit = load_file(str(out / DIT_FILE))
    assert torch.equal(dit["head.in_proj.bias"], fake_tensors()[DIT_FILE]["head.in_proj.bias"])
    meta = json.loads((out / META_FILE).read_text())
    assert meta["filled_from_base"] == ["head.in_proj.bias"]


def test_unexpected_shape_raises(fake_base: Path, tmp_path: Path) -> None:
    state = _base_state()
    state["stop_predictor.weight"] = torch.zeros(3, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="stop_predictor.weight"):
        export_hf_package(state, None, tmp_path / "out", fake_base, onnx_mode="none")


def test_unknown_package_key_raises(fake_base: Path, tmp_path: Path) -> None:
    state = _base_state()
    state["head.brand_new.weight"] = torch.zeros(1)
    with pytest.raises(ValueError, match="head.brand_new.weight"):
        export_hf_package(state, None, tmp_path / "out", fake_base, onnx_mode="none")


def test_vocab_extension(fake_base: Path, tmp_path: Path) -> None:
    state = _base_state()
    extra = torch.ones(2, 4, dtype=torch.bfloat16)
    state[EMBED_KEY] = torch.cat([state[EMBED_KEY], extra])
    new_vocab = FAKE_VOCAB + 2

    # The base tokenizer has FAKE_VOCAB tokens: refusing protects the strict load.
    with pytest.raises(ValueError, match="tokenizer"):
        export_hf_package(state, None, tmp_path / "a", fake_base, onnx_mode="none")
    with pytest.raises(ValueError, match="tokenizer"):
        export_hf_package(
            state, FakeTokenizer(new_vocab + 1), tmp_path / "b", fake_base, onnx_mode="none"
        )

    out = tmp_path / "c"
    export_hf_package(state, FakeTokenizer(new_vocab), out, fake_base, onnx_mode="none")
    config = json.loads((out / "config.json").read_text())
    assert config["architecture"]["extended_vocab_size"] == new_vocab
    # Everything else in config.json is untouched.
    base_config = json.loads((fake_base / "config.json").read_text())
    base_config["architecture"]["extended_vocab_size"] = new_vocab
    assert config == base_config
    assert (out / "tokenizer/tokenizer.model").read_bytes() == b"extended-sp-model"
    assert not (out / "tokenizer/special_tokens_map.json").exists()  # not mixed with base files
    llm = load_file(str(out / LLM_FILE))
    assert llm[EMBED_KEY].shape == (new_vocab, 4)
    assert torch.equal(llm[EMBED_KEY][-2:], extra)
    meta = json.loads((out / META_FILE).read_text())
    assert meta["vocab"] == {"base_vocab_size": FAKE_VOCAB, "vocab_size": new_vocab}
    export_meta = json.loads((out / "export_meta.json").read_text())
    expected_numel = sum(v.numel() for v in llm.values()) / 1e6
    assert export_meta["llm_numel_m"] == pytest.approx(expected_numel, abs=1e-3)
    assert export_meta["llm_tensors"] == len(llm)


def test_vocab_cannot_shrink(fake_base: Path, tmp_path: Path) -> None:
    state = _base_state()
    state[EMBED_KEY] = state[EMBED_KEY][:-1]
    with pytest.raises(ValueError, match="shrink"):
        export_hf_package(
            state, FakeTokenizer(FAKE_VOCAB - 1), tmp_path / "out", fake_base, onnx_mode="none"
        )


def test_tokenizer_directory_is_copied(fake_base: Path, tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.model").write_bytes(b"from-dir")
    state = _base_state()
    out = tmp_path / "out"
    export_hf_package(state, tok_dir, out, fake_base, onnx_mode="none", tokenizer_length=FAKE_VOCAB)
    assert (out / "tokenizer/tokenizer.model").read_bytes() == b"from-dir"


def test_meta_file(fake_base: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = export_hf_package(
        _base_state(),
        None,
        out,
        fake_base,
        onnx_mode="none",
        training_commit="0123abc",
        extra_meta={"checkpoint": "step_1000.pt", "step": 1000},
    )
    assert result.meta_path == out / META_FILE
    meta = json.loads(result.meta_path.read_text())
    assert meta["base"]["repo_id"] == "Org/Fake"
    assert meta["base"]["revision"] == "ab" * 20
    assert meta["base"]["export_meta"]["model"] == "Fake"
    assert meta["training"]["git_commit"] == "0123abc"
    assert meta["extra"] == {"checkpoint": "step_1000.pt", "step": 1000}
    assert meta["created_at"].endswith("Z")
    assert meta["onnx"]["mode"] == "none"
    assert set(meta["files"]) >= {LLM_FILE, ADAPTERS_FILE, DIT_FILE, "config.json"}
    assert len(meta["files"][LLM_FILE]["sha256"]) == 64


def test_training_commit_is_detected_from_git(fake_base: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    export_hf_package(_base_state(), None, out, fake_base, onnx_mode="none")
    meta = json.loads((out / META_FILE).read_text())
    commit = meta["training"]["git_commit"]
    assert commit is None or len(commit) == 40
    assert "git_dirty" in meta["training"]


def test_refuses_non_empty_out_dir(fake_base: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    with pytest.raises(FileExistsError):
        export_hf_package(_base_state(), None, out, fake_base, onnx_mode="none")


def test_onnx_copy_mode(fake_base: Path, tmp_path: Path) -> None:
    out = tmp_path / "a"
    export_hf_package(_base_state(), None, out, fake_base, onnx_mode="copy")
    for rel in _all_files(fake_base / "onnx"):
        assert (out / "onnx" / rel).read_bytes() == (fake_base / "onnx" / rel).read_bytes()


def test_onnx_copy_mode_allows_torch_side_only_changes(fake_base: Path, tmp_path: Path) -> None:
    # Embedding rows, speaker projection and stop head are evaluated in torch, not ONNX.
    state = _base_state()
    state[EMBED_KEY] = state[EMBED_KEY] + 1
    state["stop_predictor.weight"] = state["stop_predictor.weight"] * 2
    export_hf_package(state, None, tmp_path / "out", fake_base, onnx_mode="copy")


def test_onnx_copy_mode_refuses_changed_graph_weights(fake_base: Path, tmp_path: Path) -> None:
    state = _base_state()
    state["head.in_proj.weight"] = state["head.in_proj.weight"] + 1
    with pytest.raises(ValueError, match="head.in_proj.weight"):
        export_hf_package(state, None, tmp_path / "out", fake_base, onnx_mode="copy")


def test_invalid_onnx_mode(fake_base: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="onnx_mode"):
        export_hf_package(_base_state(), None, tmp_path / "o", fake_base, onnx_mode="bogus")  # type: ignore[arg-type]
