"""Fixtures for hojo_jp.export tests.

- ``fake_base``: a tiny synthetic HF package (same layout / key names / dtypes as the
  published one, but with toy shapes). Files are symlinks into a ``blobs`` dir, like the
  Hugging Face cache, so tests can check that the exporter copies real files.
- ``snapshot_dir``: the real published snapshot. Tests that need it are skipped when it
  is not on disk (CI never downloads weights).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

_DEFAULT_REPO_CACHE = (
    Path.home() / ".cache" / "huggingface" / "hub" / "models--HojoAI--Hojo-TTS-Light-V2"
)


def find_snapshot() -> Path | None:
    env = os.environ.get("HOJO_TTS_SNAPSHOT")
    if env:
        path = Path(env).expanduser()
        return path if (path / "config.json").is_file() else None
    snapshots = _DEFAULT_REPO_CACHE / "snapshots"
    if not snapshots.is_dir():
        return None
    for candidate in sorted(snapshots.iterdir()):
        if (candidate / "config.json").is_file() and (
            candidate / "cuda" / "llm" / "model.safetensors"
        ).is_file():
            return candidate
    return None


@pytest.fixture(scope="session")
def snapshot_dir() -> Path:
    path = find_snapshot()
    if path is None:
        pytest.skip("published Hojo-TTS-Light-V2 snapshot is not available")
    return path


@pytest.fixture(scope="session")
def cpu_model(snapshot_dir: Path) -> Any:
    """Published weights loaded the way onnx/infer.py does (CPU, fp32)."""
    from hojo_jp.export.onnx_export import load_cpu_model

    return load_cpu_model(snapshot_dir)


# ---------------------------------------------------------------------------
# Synthetic base package
# ---------------------------------------------------------------------------

FAKE_VOCAB = 10


def fake_tensors() -> dict[str, dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(0)

    def rnd(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.randn(*shape, generator=gen).to(dtype)

    bf16 = torch.bfloat16
    return {
        "cuda/llm/model.safetensors": {
            "qwen_backbone.embed_tokens.weight": rnd(FAKE_VOCAB, 4, dtype=bf16),
            "qwen_backbone.layers.0.mlp.up_proj.weight": rnd(6, 4, dtype=bf16),
            "qwen_backbone.norm.weight": rnd(4, dtype=bf16),
            "lm_speaker_linear.weight": rnd(4, 3, dtype=bf16),
            "stop_predictor.weight": rnd(2, 4, dtype=bf16),
            "stop_predictor.bias": rnd(2, dtype=bf16),
            "speech_scaling_factor": torch.tensor(0.3),
            "speech_bias_factor": torch.tensor(0.1),
        },
        "cuda/llm/online_adapters.safetensors": {
            "vae_to_lm.weight": rnd(4, 2),
            "vae_input_norm.weight": rnd(4),
            "vae_input_norm.bias": rnd(4),
        },
        "cuda/dit/model.safetensors": {
            "head.in_proj.weight": rnd(4, 2),
            "head.in_proj.bias": rnd(4),
        },
        "cuda/locenc/model.safetensors": {
            "locenc.in_proj.weight": rnd(4, 2),
        },
        "cuda/audio_vae/model.safetensors": {
            "decoder.model.0.bias": rnd(2),
        },
        "cuda/speaker_encoder/model.safetensors": {
            "linear.weight": rnd(2, 2),
        },
    }


def fake_config() -> dict[str, Any]:
    return {
        "model_type": "hojo",
        "variant": "distill",
        "architecture": {"extended_vocab_size": FAKE_VOCAB, "lm_keep_num_hidden_layers": 1},
        "inference_defaults": {"cfg_strength": 2.0},
    }


def _write_fake_base(root: Path) -> Path:
    blobs = root / "blobs"
    snap = root / "models--Org--Fake" / "snapshots" / ("ab" * 20)
    blobs.mkdir(parents=True)
    counter = 0

    def put(rel: str, writer: Callable[[Path], object]) -> None:
        nonlocal counter
        counter += 1
        blob = blobs / f"blob{counter}"
        writer(blob)
        link = snap / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(os.path.relpath(blob, link.parent), link)

    for rel, tensors in fake_tensors().items():
        meta = {"format": "pt"} if "speaker_encoder" in rel else None

        def write_st(p: Path, t: dict[str, torch.Tensor] = tensors, m: Any = meta) -> None:
            save_file(t, str(p), metadata=m)

        put(rel, write_st)

    def text(content: str) -> Callable[[Path], object]:
        return lambda p: p.write_text(content, encoding="utf-8")

    def raw(content: bytes) -> Callable[[Path], object]:
        return lambda p: p.write_bytes(content)

    put("config.json", text(json.dumps(fake_config(), indent=2)))
    put(
        "export_meta.json",
        text(
            json.dumps(
                {
                    "model": "Fake",
                    "llm_tensors": 8,
                    "llm_numel_m": 0.0,
                    "dit_tensors": 2,
                    "dit_numel_m": 0.0,
                },
                indent=2,
            )
        ),
    )
    put("README.md", text("# fake\n"))
    put("cuda/audio_vae/config.json", text("{}"))
    put("cuda/audio_vae/latent_stats.json", text('{"speech_scaling_factor": 0.3}'))
    put("cuda/speaker_encoder/config.json", text("{}"))
    put("tokenizer/tokenizer.model", lambda p: p.write_bytes(b"fake-sp-model"))
    put("tokenizer/tokenizer_config.json", text("{}"))
    put("tokenizer/added_tokens.json", text('{"<|endofprompt|>": 9}'))
    put("tokenizer/special_tokens_map.json", text("{}"))
    for name in ("hojo_qwen_prefill", "hojo_qwen_decode_256", "audio_vae_decode_chunk"):
        put(f"onnx/{name}.onnx", raw(name.encode()))
        put(f"onnx/{name}.json", text("{}"))
    put("onnx/hojo_dit_frame_cached_1.onnx", lambda p: p.write_bytes(b"dit"))
    return snap


@pytest.fixture
def fake_base(tmp_path: Path) -> Path:
    return _write_fake_base(tmp_path / "hub")


class FakeTokenizer:
    """Duck-typed tokenizer: length + save_pretrained (what the exporter relies on)."""

    def __init__(self, length: int) -> None:
        self.length = length

    def __len__(self) -> int:
        return self.length

    def save_pretrained(self, save_directory: str | Path) -> tuple[str, ...]:
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        (out / "tokenizer.model").write_bytes(b"extended-sp-model")
        (out / "added_tokens.json").write_text(json.dumps({"len": self.length}))
        return (str(out / "tokenizer.model"),)


@pytest.fixture
def scratch_dir(tmp_path: Path) -> Iterator[Path]:
    """A directory that is removed after the test (large ONNX / weight outputs)."""
    import shutil

    path = tmp_path / "scratch"
    path.mkdir()
    yield path
    shutil.rmtree(path, ignore_errors=True)
