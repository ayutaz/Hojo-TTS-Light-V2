"""Checks against the official code and the real weights (skipped when not downloaded).

- packing == official ``OnlineWavTtsModel._compile_batch`` (needs only the tokenizer)
- slow: real model built on CPU; hojo_jp loss == probe loss; one optimizer step is finite
- slow: tiny pipeline shard ($HOJO_TINY_SHARD) -> build_train_data -> loss
"""

from __future__ import annotations

import os
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from hojo_jp.train.packing import (
    collate_packed,
    pack_example,
    prompt_spec_from_tokenizer,
    text_segment_ids,
)

from .hojo_fakes import load_probe_losses

SNAPSHOT_GLOB = "models--HojoAI--Hojo-TTS-Light-V2/snapshots"


def _find(*required: str) -> Path | None:
    cands: list[Path] = []
    if os.environ.get("HOJO_TTS_HF_DIR"):
        cands.append(Path(os.environ["HOJO_TTS_HF_DIR"]).expanduser())
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    snaps = hub / SNAPSHOT_GLOB
    if snaps.is_dir():
        cands.extend(sorted(snaps.iterdir()))
    for c in cands:
        if all((c / r).exists() for r in required):
            return c
    return None


@pytest.fixture(scope="module")
def tokenizer_dir() -> Path:
    found = _find("tokenizer/tokenizer.model")
    if found is None:
        pytest.skip("Hojo tokenizer not found (set HOJO_TTS_HF_DIR)")
    return found


@pytest.fixture(scope="module")
def weights_dir() -> Path:
    found = _find(
        "config.json",
        "cuda/llm/model.safetensors",
        "cuda/dit/model.safetensors",
        "cuda/llm/online_adapters.safetensors",
        "cuda/audio_vae/model.safetensors",
        "cuda/speaker_encoder/model.safetensors",
    )
    if found is None:
        pytest.skip("Hojo weights not found (set HOJO_TTS_HF_DIR)")
    return found


def _official_compile(
    tokenizer: Any,
    texts: list[str],
    targets: list[torch.Tensor],
    refs: list[torch.Tensor],
    spk: torch.Tensor,
    max_seq_len: int,
) -> dict[str, torch.Tensor]:
    """Run the official ``_compile_batch`` with the encoders replaced by given latents."""
    from hojo_jp.export._upstream import ensure_repo_on_path

    ensure_repo_on_path()
    from model.tts.core import modeling

    cls = modeling.OnlineWavTtsModel
    fake = types.SimpleNamespace(
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        audio_bits_dim=64,
        audio_pad_token_id=modeling._HOJO_AUDIO_PAD_TOKEN_ID,
        lm=torch.nn.Linear(1, 1),
    )
    for name in ("_tokenize_text", "_append_segment", "_append_speaker_slot"):
        setattr(fake, name, getattr(cls, name).__get__(fake))
    fake._append_audio_segment = cls._append_audio_segment.__get__(fake)
    calls = iter([targets, refs])
    fake._encode_wav_batch = lambda wav, lens: next(calls)
    fake._encode_speaker_embeddings = lambda wav, lens: spk
    dummy = torch.zeros(len(texts), 10)
    compile_batch: Any = cls._compile_batch
    out: dict[str, torch.Tensor] = compile_batch(
        fake, texts, dummy, None, ref_wav=dummy, ref_wav_lengths=None
    )
    return out


@pytest.mark.parametrize("max_seq_len", [2048, 120])
def test_packing_matches_official_compile_batch(tokenizer_dir: Path, max_seq_len: int) -> None:
    from hojo_jp.train.model_builder import load_tokenizer

    tok = load_tokenizer(tokenizer_dir, 2048)
    spec = prompt_spec_from_tokenizer(tok)
    g = torch.Generator().manual_seed(0)
    texts = ["キョ'ーワ/イ'ー/テ'ンキデスネ。", "ホ'ンヨミ/ザ'クロ。", "テ'スト"]
    targets = [torch.randn(n, 64, generator=g) for n in (30, 12, 51)]
    refs = [torch.randn(n, 64, generator=g) for n in (20, 44, 9)]
    spk = torch.randn(3, 256, generator=g)
    ref = _official_compile(tok, texts, targets, refs, spk, max_seq_len)
    rows = []
    for i in range(3):
        row: dict[str, Any] = pack_example(
            spec, text_segment_ids(tok, spec, texts[i]), targets[i], refs[i], spk[i], max_seq_len
        )
        rows.append(row)
    ours = collate_packed(rows, spec)
    assert set(ref) <= set(ours)
    for k, v in ref.items():
        assert ours[k].dtype == v.dtype, k
        torch.testing.assert_close(ours[k], v, rtol=0, atol=0, msg=k)


@pytest.mark.slow
def test_real_model_loss_matches_probe_and_steps(weights_dir: Path, tmp_path: Path) -> None:
    from hojo_jp.train.losses import FlowMatchingStopLoss
    from hojo_jp.train.model_builder import build_online_tts_model, load_tokenizer

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    model: Any = build_online_tts_model(str(weights_dir), work_dir=str(tmp_path))
    assert model.vae_to_lm.weight.dtype == torch.float32
    assert model.vae_input_norm.weight.dtype == torch.float32
    model.train()
    tok = load_tokenizer(weights_dir)
    spec = prompt_spec_from_tokenizer(tok)
    g = torch.Generator().manual_seed(0)
    texts = ["キョ'ーワ/イ'ー/テ'ンキデスネ。", "ホ'ンヨミ。"]
    rows = []
    for i, text in enumerate(texts):
        tgt = torch.randn(20 + 5 * i, 64, generator=g) * 3
        ref = torch.randn(25, 64, generator=g) * 3
        spk = torch.nn.functional.normalize(torch.randn(256, generator=g), dim=0)
        rows.append(pack_example(spec, text_segment_ids(tok, spec, text), tgt, ref, spk, 2048))
    batch = collate_packed(rows, spec)

    probe = load_probe_losses()
    plain = {k: v for k, v in batch.items() if k not in ("meta", "target_frames")}
    with torch.no_grad():
        torch.manual_seed(1)
        theirs = probe.FlowMatchingStopLoss()(model, plain)
        torch.manual_seed(1)
        mine = FlowMatchingStopLoss()(model, batch)
    for k in ("total", "fm", "stop"):
        assert float(mine[k]) == float(theirs[k]), k
    torch.manual_seed(1)
    ours = FlowMatchingStopLoss()(model, batch)
    assert float(ours["total"]) == float(mine["total"])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5)
    ours["total"].backward()
    assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
    opt.step()
    torch.manual_seed(2)
    again = FlowMatchingStopLoss()(model, batch)
    assert torch.isfinite(again["total"])


@pytest.mark.slow
def test_tiny_shard_dataset(weights_dir: Path) -> None:
    root = os.environ.get("HOJO_TINY_SHARD")
    if not root or not Path(root, "latents", "meta.json").is_file():
        pytest.skip("set HOJO_TINY_SHARD to a make_tiny_shard.py output")
    from hojo_jp.train.datasets import build_train_data

    td = build_train_data(root, hf_dir=str(weights_dir), pad_silence_frames=6)
    ds = td.dataset
    assert len(ds) >= 2  # type: ignore[arg-type]
    item = ds[(0, 0)]
    assert item["meta"]["frontend_id"].startswith("mecari-")
    assert item["meta"]["ref_id"] != item["meta"]["utt_id"]
    batch = td.collate_fn([ds[(i, 0)] for i in range(2)])  # type: ignore[misc]
    assert batch["speaker_embeddings"].shape == (2, 256)
