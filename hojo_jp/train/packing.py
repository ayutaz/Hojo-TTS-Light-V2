"""Voice-clone prompt packing from precomputed latents (same layout as ``_compile_batch``).

The official ``OnlineWavTtsModel._compile_batch`` encodes wavs with the frozen VAE / ECAPA
and then packs::

    prefix text | speaker slot | <|im_end|>\\n<|im_start|> | ref latents |
    "<|im_end|>\\ntext input:\\n{text}\\n<|endofprompt|>" | target latents

and shifts by one to get the labels. :func:`pack_example` does exactly the same from
precomputed latents and an L2-normalized ECAPA embedding (one example), so the packing can
run in DataLoader workers; :func:`collate_packed` pads like the official code.
``tests/train/test_hojo_packing.py`` checks equality with the official function.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

PACKED_TENSOR_KEYS = (
    "input_text_ids",
    "input_audio_bits",
    "text_labels",
    "audio_labels",
    "audio_loss_mask",
    "stop_labels",
    "speech_mask",
    "speaker_linear_mask",
    "attention_mask",
)


@dataclass(frozen=True)
class PromptSpec:
    """Token ids and constants of the official prompt (read once from ``modeling``)."""

    prefix_ids: tuple[int, ...]
    after_speaker_ids: tuple[int, ...]
    text_template: str  # contains "{text}"
    audio_pad_token_id: int
    pad_token_id: int
    ignore_index: int
    latent_dim: int = 64

    def fixed_len(self) -> int:
        return len(self.prefix_ids) + 1 + len(self.after_speaker_ids)


def prompt_spec_from_tokenizer(tokenizer: Any) -> PromptSpec:
    """Build the spec with the official constants (imports ``model.tts.core.modeling``)."""
    from hojo_jp.export._upstream import ensure_repo_on_path

    ensure_repo_on_path()
    from model.tts.core import constants, modeling

    def enc(text: str) -> tuple[int, ...]:
        return tuple(int(i) for i in tokenizer.encode(text, add_special_tokens=False))

    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer pad_token_id is None.")
    return PromptSpec(
        prefix_ids=enc(modeling._VOICE_CLONE_PREFIX),
        after_speaker_ids=enc(modeling._VOICE_CLONE_AFTER_SPEAKER),
        text_template="<|im_end|>\ntext input:\n{text}\n" + modeling._HOJO_TEXT_SUFFIX_TOKEN,
        audio_pad_token_id=int(modeling._HOJO_AUDIO_PAD_TOKEN_ID),
        pad_token_id=int(tokenizer.pad_token_id),
        ignore_index=int(constants.LOSS_IGNORE_TOKEN_ID),
        latent_dim=int(modeling._AUDIO_LATENT_DIM),
    )


def text_segment_ids(tokenizer: Any, spec: PromptSpec, text: str) -> list[int]:
    return [
        int(i)
        for i in tokenizer.encode(spec.text_template.format(text=text), add_special_tokens=False)
    ]


def pack_example(
    spec: PromptSpec,
    text_ids: Sequence[int],
    target: torch.Tensor,
    ref: torch.Tensor,
    speaker: torch.Tensor,
    max_seq_len: int,
) -> dict[str, torch.Tensor]:
    """One packed row (unpadded, 1-D / 2-D tensors) + ``speaker_embeddings`` [D]."""
    if target.numel() == 0 or ref.numel() == 0:
        raise ValueError("empty target or reference latents")
    d = spec.latent_dim
    ids: list[torch.Tensor] = []
    bits: list[torch.Tensor] = []
    speech: list[torch.Tensor] = []
    spk: list[torch.Tensor] = []

    def text(tok: Sequence[int]) -> None:
        n = len(tok)
        ids.append(torch.tensor(list(tok), dtype=torch.long))
        bits.append(torch.zeros((n, d), dtype=torch.float32))
        speech.append(torch.zeros(n, dtype=torch.bool))
        spk.append(torch.zeros(n, dtype=torch.bool))

    def audio(lat: torch.Tensor) -> None:
        n = int(lat.shape[0])
        ids.append(torch.full((n,), spec.audio_pad_token_id, dtype=torch.long))
        bits.append(lat.to(torch.float32))
        speech.append(torch.ones(n, dtype=torch.bool))
        spk.append(torch.zeros(n, dtype=torch.bool))

    text(spec.prefix_ids)
    ids.append(torch.tensor([spec.audio_pad_token_id], dtype=torch.long))  # speaker slot
    bits.append(torch.zeros((1, d), dtype=torch.float32))
    speech.append(torch.zeros(1, dtype=torch.bool))
    spk.append(torch.ones(1, dtype=torch.bool))
    text(spec.after_speaker_ids)
    audio(ref)
    text(text_ids)
    start = sum(int(p.shape[0]) for p in ids)
    audio(target)
    end = start + int(target.shape[0])

    full_ids = torch.cat(ids)[:max_seq_len]
    full_bits = torch.cat(bits)[:max_seq_len]
    full_speech = torch.cat(speech)[:max_seq_len]
    full_spk = torch.cat(spk)[:max_seq_len]
    length = int(full_ids.shape[0])
    start, end = min(start, length), min(end, length)
    if length < 2 or end <= start:
        raise ValueError("packing produced no target frames (max_seq_len too small)")
    target_mask = torch.zeros(length, dtype=torch.bool)
    target_mask[start:end] = True
    input_ids = full_ids[:-1]
    stop = torch.zeros_like(input_ids, dtype=torch.long)
    last = end - 1
    if 0 <= last - 1 < stop.shape[0]:
        stop[last - 1] = 1
    return {
        "input_text_ids": input_ids,
        "input_audio_bits": full_bits[:-1],
        "text_labels": torch.full_like(input_ids, spec.ignore_index),
        "audio_labels": full_bits[1:].clone(),
        "audio_loss_mask": target_mask[1:].clone(),
        "stop_labels": stop,
        "speech_mask": full_speech[:-1],
        "speaker_linear_mask": full_spk[:-1],
        "attention_mask": torch.ones_like(input_ids),
        "speaker_embeddings": speaker.to(torch.float32).reshape(-1),
    }


def collate_packed(rows: Sequence[dict[str, Any]], spec: PromptSpec) -> dict[str, Any]:
    """Pad packed rows like ``_compile_batch``; non-tensor keys go to ``batch["meta"]``."""
    pad = torch.nn.utils.rnn.pad_sequence
    values: dict[str, float | int | bool] = {
        "input_text_ids": spec.pad_token_id,
        "input_audio_bits": 0.0,
        "text_labels": spec.ignore_index,
        "audio_labels": 0.0,
        "audio_loss_mask": False,
        "stop_labels": 0,
        "speech_mask": False,
        "speaker_linear_mask": False,
        "attention_mask": 0,
    }
    out: dict[str, Any] = {
        k: pad([r[k] for r in rows], batch_first=True, padding_value=v) for k, v in values.items()
    }
    out["speaker_embeddings"] = torch.stack([r["speaker_embeddings"] for r in rows], dim=0)
    if all("target_frames" in r for r in rows):
        out["target_frames"] = torch.tensor([int(r["target_frames"]) for r in rows])
    meta_keys = sorted({k for r in rows for k in r.get("meta", {})})
    out["meta"] = {k: [r.get("meta", {}).get(k) for r in rows] for k in meta_keys}
    return out
