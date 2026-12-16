"""Fixtures for the tokenizer extension tests.

- ``tiny_tokenizer_dir``: a small SentencePiece BPE model (byte fallback, NFKC) laid out like
  the published ``tokenizer/`` directory. Built in a fraction of a second, so the core logic
  is tested on CI without model weights.
- ``hf_snapshot_dir``: the published Hojo-TTS-Light V2 snapshot from the local Hugging Face
  cache (or ``$HOJO_TTS_HF_DIR``). Tests that need it are skipped when it is absent.
"""

from __future__ import annotations

import io
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import sentencepiece as spm

# Same user-defined specials (and therefore ids 4..14) as the published tokenizer.
SPECIAL_PIECES = (
    "<|im_start|>",
    "<|im_end|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|vision_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|audio_pad|>",
    "<user_inst>",
    "</user_inst>",
)

# Kana that the tiny model must NOT learn (they fall back to bytes, like ホ/ヨ/ザ upstream).
TINY_MISSING = ("ヨ", "ホ", "ザ", "ゾ", "ユ", "よ")

_TINY_CORPUS = (
    "キョーワ テンキデスネ",
    "アイウエオ カキクケコ サシスセソ タチツテト ナニヌネノ ハヒフヘ マミムメモ",
    "ヤ ャ ュ ョ ラリルレロ ワヲン ガギグゲゴ ジズゼ ダヂヅデド バビブベボ パピプペポ ー",
    "ァィゥェォッ ヴ ほ ざ ぞ ゆ ゃゅょ ' / | ^ ] #",
    "きょうは いい てんき です ね",
    "the quick brown fox jumps over the lazy dog",
    "你好世界 今天天气很好",
)


def _write_hf_files(tok_dir: Path, sp_size: int) -> None:
    """Write the HF side files the published package ships (endofprompt = sp_size)."""
    special = {
        "lstrip": False,
        "normalized": False,
        "rstrip": False,
        "single_word": False,
    }
    decoder = {
        str(i): {"content": name, **special, "special": True}
        for i, name in enumerate(["<unk>", "<s>", "</s>", "<pad>", "<|im_start|>", "<|im_end|>"])
    }
    decoder[str(sp_size)] = {"content": "<|endofprompt|>", **special, "special": True}
    extra = ["<|im_start|>", "<|im_end|>", "<|endofprompt|>"]
    config = {
        "added_tokens_decoder": decoder,
        "additional_special_tokens": extra,
        "backend": "custom",
        "bos_token": "<s>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "</s>",
        "model_max_length": 16384,
        "pad_token": "<pad>",
        "tokenizer_class": "HojoSentencePieceTokenizer",
        "unk_token": "<unk>",
    }
    (tok_dir / "tokenizer_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (tok_dir / "added_tokens.json").write_text(
        json.dumps({"<|endofprompt|>": sp_size}), encoding="utf-8"
    )
    special_map = {
        "additional_special_tokens": [{"content": c, **special} for c in extra],
        "bos_token": {"content": "<s>", **special},
        "eos_token": {"content": "</s>", **special},
        "pad_token": {"content": "<pad>", **special},
        "unk_token": {"content": "<unk>", **special},
    }
    (tok_dir / "special_tokens_map.json").write_text(json.dumps(special_map), encoding="utf-8")


@pytest.fixture(scope="session")
def tiny_tokenizer_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tok_dir = tmp_path_factory.mktemp("tiny_tokenizer")
    corpus = [line for line in _TINY_CORPUS for _ in range(40)]
    for line in corpus:
        assert not any(ch in line for ch in TINY_MISSING), line
    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus),
        model_writer=buf,
        vocab_size=420,
        model_type="bpe",
        byte_fallback=True,
        character_coverage=1.0,
        normalization_rule_name="nmt_nfkc",
        split_by_unicode_script=True,
        user_defined_symbols=list(SPECIAL_PIECES),
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        minloglevel=2,
    )
    (tok_dir / "tokenizer.model").write_bytes(buf.getvalue())
    sp = spm.SentencePieceProcessor(model_proto=buf.getvalue())
    _write_hf_files(tok_dir, sp.get_piece_size())
    return tok_dir


def _candidate_snapshots() -> Iterator[Path]:
    env = os.environ.get("HOJO_TTS_HF_DIR")
    if env:
        yield Path(env).expanduser()
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    for repo in ("models--HojoAI--Hojo-TTS-Light-V2", "models--HojoAI--Hojo-TTS-Light-v2"):
        snapshots = hub / repo / "snapshots"
        if snapshots.is_dir():
            yield from sorted(snapshots.iterdir())


def _find_snapshot(*required: str) -> Path | None:
    for cand in _candidate_snapshots():
        if all((cand / rel).exists() for rel in required):
            return cand
    return None


@pytest.fixture(scope="session")
def hf_snapshot_dir() -> Path:
    """Published package with at least the tokenizer (skip when not downloaded)."""
    found = _find_snapshot("config.json", "tokenizer/tokenizer.model")
    if found is None:
        pytest.skip("Hojo-TTS-Light V2 snapshot not found (set HOJO_TTS_HF_DIR)")
    return found


@pytest.fixture(scope="session")
def hf_weights_dir() -> Path:
    """Published package including the Torch weights (skip when not downloaded)."""
    found = _find_snapshot(
        "config.json",
        "tokenizer/tokenizer.model",
        "cuda/llm/model.safetensors",
        "cuda/dit/model.safetensors",
        "cuda/llm/online_adapters.safetensors",
        "cuda/audio_vae/model.safetensors",
        "cuda/speaker_encoder/model.safetensors",
    )
    if found is None:
        pytest.skip("Hojo-TTS-Light V2 weights not found (set HOJO_TTS_HF_DIR)")
    return found
